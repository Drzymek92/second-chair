"""W6b (#2382, D28): one workspace home per root — the run file, the launcher's decision, the
identity route, and the home writing/clearing the file around listening.

No browser ever opens (``webbrowser.open`` is stubbed), no real launcher child starts (``Popen``
is stubbed or asserted never called). The one real server here is a uvicorn ``HomeServer`` on a
free loopback port in a thread, over a ``tmp_path`` workspace, stopped by ``should_exit``.
"""

from __future__ import annotations

import functools
import http.server
import importlib.util
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recruiter_copilot import procs
from recruiter_copilot.config import Settings
from recruiter_copilot.session_lock import pid_alive
from recruiter_copilot.workspace_app import create_workspace_app, home_server

BASE = "http://127.0.0.1:8765"
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "launch_cockpit.py"


# ── the run file ────────────────────────────────────────────────────────────────────────────


def test_run_file_is_written_atomically_0600_and_read_back(tmp_path: Path) -> None:
    path = procs.write_home_run_file(tmp_path, 8765, pid=4242, started_at="2026-12-08T10:00:00")
    assert path == tmp_path / procs.HOME_RUN_FILE
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    data = procs.read_home_run_file(tmp_path)
    assert data == {
        "app": procs.HOME_APP_ID,
        "pid": 4242,
        "port": 8765,
        "url": "http://127.0.0.1:8765/",
        "started_at": "2026-12-08T10:00:00",
        "root": str(tmp_path.resolve()),
    }
    assert [p.name for p in tmp_path.iterdir()] == [procs.HOME_RUN_FILE]  # no temp file left
    # a second write replaces it whole (one os.replace), still 0600
    procs.write_home_run_file(tmp_path, 8770, pid=4243)
    again = procs.read_home_run_file(tmp_path)
    assert again["pid"] == 4243 and again["url"] == "http://127.0.0.1:8770/"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_failed_write_leaves_the_old_file_and_no_temp(tmp_path: Path, monkeypatch) -> None:
    procs.write_home_run_file(tmp_path, 8765, pid=11)
    before = (tmp_path / procs.HOME_RUN_FILE).read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(procs.os, "replace", boom)
    with pytest.raises(OSError):
        procs.write_home_run_file(tmp_path, 8799, pid=12)
    assert (tmp_path / procs.HOME_RUN_FILE).read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [procs.HOME_RUN_FILE]


def test_the_url_follows_the_bind_host(tmp_path: Path) -> None:
    for host, url in [
        ("127.0.0.1", "http://127.0.0.1:9000/"),
        ("localhost", "http://localhost:9000/"),
        ("::1", "http://[::1]:9000/"),
        ("0.0.0.0", "http://127.0.0.1:9000/"),  # the container wildcard → loopback
    ]:
        procs.write_home_run_file(tmp_path, 9000, host=host)
        assert procs.read_home_run_file(tmp_path)["url"] == url


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1, 2]",
        json.dumps({"app": "something-else", "pid": 1, "port": 8765, "url": BASE + "/"}),
        json.dumps({"app": procs.HOME_APP_ID, "pid": "1", "port": 8765, "url": BASE + "/"}),
        json.dumps({"app": procs.HOME_APP_ID, "pid": 1, "port": 0, "url": BASE + "/"}),
        # D14: a tampered URL is never probed — not loopback, or another port than recorded
        json.dumps(
            {"app": procs.HOME_APP_ID, "pid": 1, "port": 80, "url": "http://evil.example:80/"}
        ),
        json.dumps(
            {"app": procs.HOME_APP_ID, "pid": 1, "port": 8765, "url": "http://127.0.0.1:9/"}
        ),
    ],
)
def test_an_unreadable_or_foreign_run_file_reads_as_empty(tmp_path: Path, content: str) -> None:
    (tmp_path / procs.HOME_RUN_FILE).write_text(content, encoding="utf-8")
    assert procs.read_home_run_file(tmp_path) == {}
    assert procs.decide_home(tmp_path, alive=lambda p: True, answers=lambda *a: True) == (
        procs.HomeDecision("start", stale="the run file is unreadable")
    )


def test_clear_removes_only_this_pids_file(tmp_path: Path) -> None:
    assert procs.read_home_run_file(tmp_path) is None
    assert procs.clear_home_run_file(tmp_path) is False  # nothing there
    procs.write_home_run_file(tmp_path, 8765, pid=os.getpid() + 1)
    assert procs.clear_home_run_file(tmp_path) is False  # another home's file stays
    assert (tmp_path / procs.HOME_RUN_FILE).is_file()
    procs.write_home_run_file(tmp_path, 8765)  # this process
    assert procs.clear_home_run_file(tmp_path) is True
    assert not (tmp_path / procs.HOME_RUN_FILE).exists()
    (tmp_path / procs.HOME_RUN_FILE).write_text("garbage", encoding="utf-8")
    assert procs.clear_home_run_file(tmp_path) is False  # unreadable: left for the next home


# ── the launcher's decision (pure; probes injected) ─────────────────────────────────────────


def test_decide_home(tmp_path: Path) -> None:
    def decide(alive: bool, answers: bool) -> procs.HomeDecision:
        return procs.decide_home(tmp_path, alive=lambda p: alive, answers=lambda *a: answers)

    assert decide(True, True) == procs.HomeDecision("start")  # no file: start, nothing stale
    procs.write_home_run_file(tmp_path, 8765, pid=4242)
    assert decide(True, True) == procs.HomeDecision("reuse", url="http://127.0.0.1:8765/")
    assert decide(False, True) == procs.HomeDecision("start", stale="PID 4242 is not running")
    assert decide(True, False) == procs.HomeDecision(
        "start", stale="http://127.0.0.1:8765/ does not answer as this workspace's home"
    )
    seen = []
    procs.decide_home(
        tmp_path, alive=lambda p: seen.append(("alive", p)) or True,
        answers=lambda u, r, p: seen.append(("answers", u, r, p)) or True,
    )  # fmt: skip
    assert seen == [("alive", 4242), ("answers", "http://127.0.0.1:8765/", tmp_path, 4242)]


# ── the identity route + the real probe ─────────────────────────────────────────────────────


def test_identity_route_names_the_app_pid_and_root(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    client = TestClient(create_workspace_app(Settings(), root), base_url=BASE)
    r = client.get(procs.HOME_IDENTITY_PATH)
    assert r.status_code == 200
    assert r.json() == {"app": procs.HOME_APP_ID, "pid": os.getpid(), "root": str(root.resolve())}


class _Identity(http.server.BaseHTTPRequestHandler):
    body = b"{}"

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a) -> None:
        pass


@pytest.fixture
def identity_server():
    """A loopback HTTP server answering every GET with ``handler.body`` (set by the test)."""
    handler = type("H", (_Identity,), {})
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield handler, f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()
    t.join(5)


def test_home_answers_only_for_this_root_and_pid(identity_server, tmp_path: Path) -> None:
    handler, url = identity_server
    ident = {"app": procs.HOME_APP_ID, "pid": 4242, "root": str(tmp_path.resolve())}
    handler.body = json.dumps(ident).encode()
    assert procs.home_answers(url, tmp_path, 4242) is True
    assert procs.home_answers(url, tmp_path, 4243) is False  # another process on the port
    assert procs.home_answers(url, tmp_path / "other", 4242) is False  # another root's home
    handler.body = b"<html>some other app</html>"
    assert procs.home_answers(url, tmp_path, 4242) is False
    handler.body = json.dumps({**ident, "app": "not-second-chair"}).encode()
    assert procs.home_answers(url, tmp_path, 4242) is False
    assert procs.home_answers("http://evil.example:80/", tmp_path, 4242) is False  # never sent
    free = procs.pick_port(range(18900, 18940))
    assert procs.home_answers(f"http://127.0.0.1:{free}/", tmp_path, 4242, 0.5) is False


# ── the home writes it on listen, clears it on stop ─────────────────────────────────────────


def test_the_home_writes_the_run_file_once_listening_and_clears_it_on_stop(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    port = procs.pick_port(range(18950, 18990))
    settings = Settings(port=port)
    app = create_workspace_app(settings, root)
    server = home_server(app, settings, app.state.root)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    run_file = root / procs.HOME_RUN_FILE
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not run_file.exists():
        time.sleep(0.05)
    try:
        assert run_file.exists(), "no run file after the home started listening"
        assert not procs.port_is_free(port)  # written AFTER the bind: a launcher can connect
        assert stat.S_IMODE(run_file.stat().st_mode) == 0o600
        data = procs.read_home_run_file(root)
        assert data["pid"] == os.getpid() and data["port"] == port
        # the real decision against the real home: alive + answers → reuse
        assert procs.decide_home(root, alive=pid_alive) == procs.HomeDecision(
            "reuse", url=data["url"]
        )
        # another root on the same machine is not this home (its own file decides)
        assert procs.decide_home(tmp_path / "other", alive=pid_alive).action == "start"
    finally:
        server.should_exit = True
        t.join(15)
    assert not t.is_alive()
    assert not run_file.exists()  # cleared on the clean stop
    assert procs.port_is_free(port)


# ── the launcher (the lab-only script; skipped in the public copy) ──────────────────────────


@pytest.fixture
def launcher(monkeypatch):
    if not SCRIPT.exists():
        pytest.skip("desktop launcher is not shipped in the public repository")
    spec = importlib.util.spec_from_file_location("launch_cockpit_w6b", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    opened: list[str] = []
    monkeypatch.setattr(mod.webbrowser, "open", lambda url, *a, **k: opened.append(url))
    mod.opened = opened
    return mod


class _FakeProc:
    pid = 31337

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


def _probes(monkeypatch, mod, *, alive: bool, answers_for: set[Path]) -> None:
    monkeypatch.setattr(
        mod,
        "decide_home",
        functools.partial(
            procs.decide_home,
            alive=lambda pid: alive,
            answers=lambda url, root, pid: Path(root).resolve() in answers_for,
        ),
    )


def _spawns(monkeypatch, mod) -> list[list[str]]:
    started: list[list[str]] = []

    def popen(cmd, **kw):
        started.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    monkeypatch.setattr(mod, "wait_until_listening", lambda port, proc, timeout_s=60.0: False)
    monkeypatch.setattr(mod, "pick_port", lambda: 18999)
    return started


def test_launcher_reuses_a_live_home_and_spawns_nothing(
    launcher, monkeypatch, tmp_path: Path, capsys
) -> None:
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    procs.write_home_run_file(root, 8765, pid=4242)
    _probes(monkeypatch, launcher, alive=True, answers_for={root})

    def no_popen(*a, **k):
        raise AssertionError("a live home must be reused — no process may start")

    monkeypatch.setattr(launcher.subprocess, "Popen", no_popen)
    assert launcher.run(None, open_browser=True, workspace=root) == 0
    assert launcher.opened == ["http://127.0.0.1:8765/"]
    assert "already running" in capsys.readouterr().out
    # --no-browser: still nothing starts, nothing opens
    assert launcher.run(None, open_browser=False, workspace=root) == 0
    assert launcher.opened == ["http://127.0.0.1:8765/"]


@pytest.mark.parametrize(
    "alive,answers,why",
    [(False, True, "PID 4242 is not running"), (True, False, "does not answer")],
)
def test_launcher_starts_a_fresh_home_over_a_stale_file(
    launcher, monkeypatch, tmp_path: Path, capsys, alive: bool, answers: bool, why: str
) -> None:
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    procs.write_home_run_file(root, 8765, pid=4242)
    _probes(monkeypatch, launcher, alive=alive, answers_for={root} if answers else set())
    started = _spawns(monkeypatch, launcher)
    assert launcher.run(None, open_browser=True, workspace=root) == 0
    assert len(started) == 1 and started[0][3:] == [
        "serve",
        "--workspace",
        str(root),
        "--port",
        "18999",
    ]
    out = capsys.readouterr().out
    stale = [line for line in out.splitlines() if "stale home run file" in line]
    assert len(stale) == 1 and why in stale[0]  # ONE line says so
    assert launcher.opened == []  # the fake never listened: nothing to open


def test_launcher_gives_a_different_root_its_own_home(
    launcher, monkeypatch, tmp_path: Path, capsys
) -> None:
    a, b = (tmp_path / "a").resolve(), (tmp_path / "b").resolve()
    a.mkdir()
    b.mkdir()
    procs.write_home_run_file(a, 8765, pid=4242)
    _probes(monkeypatch, launcher, alive=True, answers_for={a})
    started = _spawns(monkeypatch, launcher)
    assert launcher.run(None, workspace=b) == 0  # b has no home yet → its own
    assert len(started) == 1 and started[0][started[0].index("--workspace") + 1] == str(b)
    assert "stale" not in capsys.readouterr().out  # no file there is not a stale file
    assert launcher.run(None, workspace=a) == 0  # a's live home → reused, nothing new
    assert len(started) == 1 and launcher.opened == ["http://127.0.0.1:8765/"]


def test_launcher_cockpit_mode_is_unchanged(launcher, monkeypatch, tmp_path: Path) -> None:
    """``--session`` never reads a home run file: one bundle, ``.serve.lock`` rules (W6b note)."""
    monkeypatch.setattr(
        launcher, "decide_home", lambda root: pytest.fail("cockpit mode read a run file")
    )
    started = _spawns(monkeypatch, launcher)
    assert launcher.run(tmp_path / "bundle", open_browser=False) == 0
    assert started[0][3:5] == ["serve", str(tmp_path / "bundle")]
