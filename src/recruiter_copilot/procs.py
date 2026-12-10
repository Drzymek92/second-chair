"""Child-process + port helpers shared by the workspace app and a desktop launcher.

One definition of the rules every spawner keeps (D14, #1563/#2023/#2027):

- **Ports:** pick the first free loopback port in a range, never a reserved one (it belongs to
  another local service — never bind or signal it) and never one the caller already uses. The
  range itself is the caller's (the workspace app reads ``Settings.cockpit_ports()``).
- **Detach:** a child runs in its own session (a terminal Ctrl-C reaches only the parent, which
  forwards exactly ONE SIGINT — a second one would be uvicorn's force quit, skipping the transcript
  drain) with ``PR_SET_PDEATHSIG=SIGINT`` (a parent killed outright still lets ``serve`` persist
  and release ``.serve.lock``). The kernel sends it when the THREAD that forked exits, so spawn
  from the main / event-loop thread, never a worker thread.
- **Stop:** ONE SIGINT (serve's clean path), a bounded wait, SIGTERM only if that times out.
  Never SIGKILL.

- **One home per workspace root (W6b #2382, D28):** the workspace home writes a small run file
  into its root once it listens (pid, port, URL, start time; atomic, 0600) and clears it on a
  clean stop. A launcher reads it first: a live pid whose URL answers as THIS root's home is
  reused (the browser opens it, no process starts); anything else is stale and a fresh home
  starts. Homes on different roots never see each other's file.

This module depends on the standard library only; a desktop launcher (not part of this package)
may import it, never the other way round.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import socket
import subprocess
import time
import urllib.request
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESERVED_PORTS = frozenset({8787})  # another local service — never bind or signal it
STOP_WAIT_S = 15.0  # serve's own bound is 5 s graceful + 4 s drain (#2023/#2027)
PR_SET_PDEATHSIG = 1  # linux/prctl.h
LOOPBACK = "127.0.0.1"
# W6a (#2371): the workspace home a cockpit child links back to. The spawner puts it in the
# child's ENVIRONMENT (as it does the api keys); a ``serve`` started by hand has none → no link.
HOME_URL_ENV = "SECOND_CHAIR_HOME_URL"
_HOME_URL = re.compile(r"^http://(?:127\.0\.0\.1|localhost|\[::1\]):(\d{1,5})$")
# W6b (#2382): the run file inside the workspace ROOT (D18: workspace data stays in the
# workspace, never ~/.config), the app id it and the identity route carry, and that route.
HOME_RUN_FILE = ".second-chair-home.json"
HOME_APP_ID = "second-chair-workspace-home"
HOME_IDENTITY_PATH = "/api/workspace/identity"
HOME_PROBE_TIMEOUT_S = 2.0


def home_url(port: int, host: str = LOOPBACK) -> str:
    """The workspace home's origin as a cockpit child links to it (loopback, D14)."""
    return f"http://{host}:{port}"


def parse_home_url(value: str | None) -> str | None:
    """``value`` when it is a loopback ``http://host:port`` origin (D14), else None — so a stray
    or hostile value never becomes a link in the cockpit."""
    m = _HOME_URL.match((value or "").strip())
    if m is None or not 0 < int(m.group(1)) < 65536:
        return None
    return m.group(0)


class NoFreePort(RuntimeError):
    """Every port in the range is reserved, taken or busy."""


def port_is_free(port: int, host: str = LOOPBACK) -> bool:
    """True when nothing accepts connections on ``host:port`` (bounded: 0.5 s)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


def pick_port(
    ports: Iterable[int],
    *,
    skip: Collection[int] = (),
    reserved: Collection[int] = RESERVED_PORTS,
    port_free: Callable[[int], bool] = port_is_free,
) -> int:
    """The first port in ``ports`` that is not reserved, not in ``skip`` and free.

    Raises ``NoFreePort`` naming the range (``first..last``)."""
    seen: list[int] = []
    for port in ports:
        seen.append(port)
        if port in reserved or port in skip:
            continue
        if port_free(port):
            return port
    span = f"{seen[0]}..{seen[-1]}" if seen else "(empty range)"
    raise NoFreePort(f"no free port in {span}")


def detach_with_parent_death_signal() -> None:  # pragma: no cover — runs in the forked child
    """``preexec_fn`` for a child (Linux): own session + ``PR_SET_PDEATHSIG=SIGINT``."""
    os.setsid()
    try:
        import ctypes  # noqa: PLC0415

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGINT)
    except OSError:
        pass  # not Linux glibc: the parent's own handlers still forward a clean stop


def wait_listening(
    port: int,
    proc: Any,
    timeout_s: float,
    *,
    poll_s: float = 0.2,
    port_free: Callable[[int], bool] = port_is_free,
) -> bool:
    """Bounded: True once ``port`` accepts connections, False when ``proc`` exits or time runs out."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        if not port_free(port):
            return True
        time.sleep(poll_s)
    return False


def stop_process(
    proc: Any,
    wait_s: float = STOP_WAIT_S,
    *,
    on_escalate: Callable[[], None] | None = None,
) -> int | None:
    """ONE SIGINT (only while it runs), a bounded wait, then SIGTERM if it ignored the SIGINT.

    ``on_escalate`` is called just before the SIGTERM (the caller logs or prints it)."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
    try:
        return proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        if on_escalate is not None:
            on_escalate()
        proc.terminate()
        return proc.wait(timeout=wait_s)


# ── W6b (#2382, D28): one workspace home per root ───────────────────────────────────────────


def url_host(host: str) -> str:
    """The loopback name a browser uses for a home bound on ``host`` (a wildcard → 127.0.0.1)."""
    if host == "localhost":
        return host
    if host == "::1":
        return "[::1]"
    return LOOPBACK


def home_run_path(root: Path) -> Path:
    return Path(root).expanduser() / HOME_RUN_FILE


def write_home_run_file(
    root: Path,
    port: int,
    *,
    host: str = LOOPBACK,
    pid: int | None = None,
    started_at: str | None = None,
) -> Path:
    """Write the run file atomically: a new 0600 temp file in the same folder (``O_EXCL``, the
    mode set at creation — never a chmod after), fsynced, then ONE ``os.replace``. A reader sees
    the old file or the new one, never half of one. Returns the path."""
    root = Path(root).expanduser()
    path = home_run_path(root)
    data = {
        "app": HOME_APP_ID,
        "pid": pid if pid is not None else os.getpid(),
        "port": port,
        "url": home_url(port, url_host(host)) + "/",
        "started_at": started_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root.resolve()),
    }
    tmp = root / f"{HOME_RUN_FILE}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_home_run_file(root: Path) -> dict[str, Any] | None:
    """The run file's record, ``{}`` when it is unreadable or not a home's (wrong app, a pid or
    port that is not a number, a URL that is not this port's loopback origin), None if absent."""
    try:
        text = home_run_path(root).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(data, dict) or data.get("app") != HOME_APP_ID:
        return {}
    pid, port, url = data.get("pid"), data.get("port"), data.get("url")
    if not (isinstance(pid, int) and pid > 0 and isinstance(port, int) and 0 < port < 65536):
        return {}
    origin = parse_home_url(url.removesuffix("/") if isinstance(url, str) else None)
    if origin is None or not origin.endswith(f":{port}"):
        return {}  # D14: never probe an address that is not this port on loopback
    return data


def clear_home_run_file(root: Path, pid: int | None = None) -> bool:
    """Remove the run file only when it names ``pid`` (default: this process) — another home's
    file, or one that cannot be read, is left alone. True when it was removed."""
    data = read_home_run_file(root)
    if not data or data["pid"] != (pid if pid is not None else os.getpid()):
        return False
    try:
        home_run_path(root).unlink()
    except FileNotFoundError:
        return False
    return True


def home_answers(url: str, root: Path, pid: int, timeout_s: float = HOME_PROBE_TIMEOUT_S) -> bool:
    """ONE bounded loopback GET of the identity route: True when ``url`` is a Second Chair home
    for ``root`` run by ``pid``. No proxy (a loopback request never leaves the machine, D14)."""
    if parse_home_url(url.removesuffix("/")) is None:
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.removesuffix("/") + HOME_IDENTITY_PATH, timeout=timeout_s) as r:
            data = json.loads(r.read(65536).decode("utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("app") != HOME_APP_ID or data.get("pid") != pid:
        return False
    try:
        return Path(str(data.get("root"))).resolve() == Path(root).expanduser().resolve()
    except OSError:
        return False


@dataclass(frozen=True)
class HomeDecision:
    """``reuse`` → open ``url``, start nothing; ``start`` → a fresh home (``stale`` says why an
    existing run file was not used; "" when there was none)."""

    action: str  # "reuse" | "start"
    url: str | None = None
    stale: str = ""


def decide_home(
    root: Path,
    *,
    alive: Callable[[int], bool],
    answers: Callable[[str, Path, int], bool] = home_answers,
) -> HomeDecision:
    """The launcher's rule (pure: both probes injected). Reuse only when the run file is a
    home's, its pid runs AND its URL answers as this root's home with that pid. ``alive`` is the
    caller's (``session_lock.pid_alive``: this module stays standard-library only)."""
    data = read_home_run_file(root)
    if data is None:
        return HomeDecision("start")
    if not data:
        return HomeDecision("start", stale="the run file is unreadable")
    if not alive(data["pid"]):
        return HomeDecision("start", stale=f"PID {data['pid']} is not running")
    if not answers(data["url"], root, data["pid"]):
        return HomeDecision(
            "start", stale=f"{data['url']} does not answer as this workspace's home"
        )
    return HomeDecision("reuse", url=data["url"])
