"""#2053 (SI3, D18, D24, D25, D28): live capture keeps each role's raw audio when KEEP_AUDIO=1.

Off by default and nothing written when off. On: one WAV per role per capture in
``<bundle>/audio/<role>_<capture-start-UTC>.wav`` — exactly the PCM16 bytes received, written to a
``.part`` and finalized on Stop / disconnect / shutdown. Stub STT only: no model, no GPU.
"""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
import signal
import subprocess
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recruiter_copilot import server
from recruiter_copilot.cli import build_parser, main, settings_from_args
from recruiter_copilot.config import Settings, load_settings
from recruiter_copilot.live import PART_SUFFIX, KeptAudio, kept_audio_path
from recruiter_copilot.server import create_app
from recruiter_copilot.session_lock import LOCK_FILE, SessionLocked, acquire, release
from recruiter_copilot.store import load_session, purge_bundle
from recruiter_copilot.workspace_app import CockpitChildren
from test_live import FakeVad, StubStt, _hello, _pcm, _utterance
from test_session_lock import (
    _bundle,
    _free_port,
    _spawn_serve,
    _wait_for_audio_seconds,
    _wait_until_serving,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COCKPIT_HTML = PROJECT_ROOT / "src" / "recruiter_copilot" / "static" / "cockpit.html"


def _settings(tmp_path: Path, keep: bool) -> Settings:
    return load_settings(overrides={"keep_audio": keep}, env_file=tmp_path / "none")


def _bound(tmp_path: Path, keep: bool, name: str = "demo_session"):
    folder = tmp_path / name
    shutil.copytree(PROJECT_ROOT / "examples" / "demo_session", folder)
    settings = _settings(tmp_path, keep)
    app = create_app(
        settings, load_session(folder), session_dir=folder, stt_provider=StubStt(), vad=FakeVad()
    )
    return app, folder, settings


def _read_wav(path: Path) -> tuple[tuple[int, int, int], int, bytes]:
    with wave.open(str(path), "rb") as wf:
        params = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
        n = wf.getnframes()
        return params, n, wf.readframes(n)


def _capture(client: TestClient, role: str, audio: bytes, chunk: int = 3200) -> None:
    """One browser-like capture of one role: hello, odd-sized-ish chunks, then Stop."""
    with client.websocket_connect(f"/audio?role={role}") as ws:
        ws.send_text(_hello())
        assert ws.receive_json()["type"] == "ready"
        for i in range(0, len(audio), chunk):
            ws.send_bytes(audio[i : i + chunk])
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json()["type"] == "ended"


def _wavs(folder: Path) -> list[Path]:
    return sorted((folder / "audio").glob("*.wav"))


# ── pure: the writer and the name ───────────────────────────────────────────────────────────


def test_kept_audio_part_is_readable_mid_call_and_finalize_renames(tmp_path: Path) -> None:
    """A process killed mid-call leaves a ``.part`` that ``wave`` reads with every chunk so far."""
    settings = _settings(tmp_path, True)
    data = _pcm(settings, 1.0, 0.3, seed=3)
    kept = KeptAudio(tmp_path / "candidate_x.wav", settings.sample_rate)
    kept.write(data[:6400])
    kept.write(data[6400:])
    # as a crash would leave it: no finalize, the .part only
    assert not kept.path.exists() and kept.part.exists()
    params, n, frames = _read_wav(kept.part)
    assert params == (1, 2, 16000) and n == len(data) // 2 and frames == data
    assert kept.finalize() == kept.path
    assert kept.finalize() is None  # idempotent
    assert not kept.part.exists()
    params, n, frames = _read_wav(kept.path)
    assert params == (1, 2, 16000) and n == len(data) // 2 and frames == data


def test_kept_audio_path_never_reuses_a_name(tmp_path: Path) -> None:
    started = datetime(2026, 11, 25, 10, 15, 30, tzinfo=timezone.utc)
    first = kept_audio_path(tmp_path, "candidate", started)
    assert first.name == "candidate_20261125T101530Z.wav"
    first.write_bytes(b"")
    second = kept_audio_path(tmp_path, "candidate", started)
    assert second.name == "candidate_20261125T101530Z-2.wav"
    (tmp_path / (second.name + PART_SUFFIX)).write_bytes(b"")  # a crashed capture's .part
    third = kept_audio_path(tmp_path, "candidate", started)
    assert third.name == "candidate_20261125T101530Z-3.wav"
    assert kept_audio_path(tmp_path, "interviewer", started).name.startswith("interviewer_")


# ── the cockpit app (TestClient, stub STT) ──────────────────────────────────────────────────


def test_keep_on_writes_one_wav_per_role_exactly_as_received(tmp_path: Path) -> None:
    app, folder, settings = _bound(tmp_path, keep=True)
    sent = {
        "interviewer": _utterance(settings),
        "candidate": _pcm(settings, 2.0, 0.3, seed=7) + _pcm(settings, 0.5, 0.0),
    }
    with TestClient(app) as client:
        assert client.get("/session").json()["live"]["keep_audio"] is True
        assert not (folder / "audio").exists()  # nothing until a capture opens
        for role, audio in sent.items():
            _capture(client, role, audio, chunk=3202)  # chunks not aligned to VAD frames
        files = _wavs(folder)
        assert [p.name.split("_")[0] for p in files] == ["candidate", "interviewer"]
        assert not list((folder / "audio").glob(f"*{PART_SUFFIX}"))
        for path in files:
            role = path.name.split("_")[0]
            params, n, frames = _read_wav(path)
            assert params == (1, 2, settings.sample_rate)
            assert n == len(sent[role]) // 2 and frames == sent[role]

        # D25: a second capture adds NEW files and leaves the first ones untouched
        before = {p: p.read_bytes() for p in files}
        time.sleep(1.05)  # a new capture-start second (a same-second one would get "-2")
        _capture(client, "candidate", sent["candidate"])
        after = _wavs(folder)
        assert len(after) == 3 and set(files) < set(after)
        assert all(p.read_bytes() == b for p, b in before.items())
    assert app.state.cockpit.live.kept == {}


def test_keep_off_writes_nothing(tmp_path: Path) -> None:
    app, folder, settings = _bound(tmp_path, keep=False)
    with TestClient(app) as client:
        assert client.get("/session").json()["live"]["keep_audio"] is False
        _capture(client, "interviewer", _utterance(settings))
    assert (folder / "transcript.json").exists()  # the capture itself ran and was saved
    assert not (folder / "audio").exists()


def test_keep_on_but_unbound_cockpit_writes_nothing(tmp_path: Path) -> None:
    settings = _settings(tmp_path, True)
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")
    app = create_app(settings, session, stt_provider=StubStt(), vad=FakeVad())
    with TestClient(app) as client:
        assert client.get("/session").json()["live"]["keep_audio"] is False
        _capture(client, "candidate", _utterance(settings))
    assert app.state.cockpit.live.audio_dir is None and app.state.cockpit.live.kept_files == []


def test_shutdown_finalizes_a_wav_left_open(tmp_path: Path) -> None:
    """The lifespan safety net: a writer still open at shutdown is finalized (no .part left)."""
    app, folder, settings = _bound(tmp_path, keep=True)
    live = app.state.cockpit.live
    with TestClient(app):
        live.open_stream("candidate")  # as if its handler was cancelled before closing it
        live.kept["candidate"].write(_pcm(settings, 0.5, 0.3, seed=1))
    files = _wavs(folder)
    assert len(files) == 1 and _read_wav(files[0])[1] == 8000
    assert not list((folder / "audio").glob(f"*{PART_SUFFIX}"))


def test_purge_removes_kept_audio_and_is_refused_while_served(tmp_path: Path) -> None:
    app, folder, settings = _bound(tmp_path, keep=True)
    with TestClient(app) as client:
        _capture(client, "candidate", _utterance(settings))
    assert len(_wavs(folder)) == 1
    acquire(folder)  # a live serve holds the bundle (this PID)
    try:
        with pytest.raises(SessionLocked):
            purge_bundle(folder)
        assert len(_wavs(folder)) == 1
    finally:
        release(folder)
    removed = purge_bundle(folder)
    assert not folder.exists() and removed


def test_cockpit_line_shows_only_when_keep_audio_is_on() -> None:
    html = COCKPIT_HTML.read_text(encoding="utf-8")
    # hidden until the server says; the text is a catalogue key (#2062)
    assert '<p class="note" id="live-keep-audio" hidden data-i18n="live.keep_audio">' in html
    assert "Audio is being kept in this interview's folder" in html
    assert '$("live-keep-audio").hidden = lv.keep_audio !== true || stopped.length > 0;' in html
    # #2068: the "no longer kept" line, its text from the catalogue (role + reason)
    assert '<p class="note" id="live-keep-audio-stopped" role="status" hidden></p>' in html
    assert 't("live.keep_audio_stopped", {' in html and 't("live.keep_audio_disk_full")' in html


class _DiskFullAfter(KeptAudio):
    """#2068: a kept WAV whose writes fail (ENOSPC) after ``ok`` chunks — no real disk tricks."""

    ok = 2

    def __init__(self, path: Path, sample_rate: int) -> None:
        super().__init__(path, sample_rate)
        real, calls = self._wav.writeframes, [0]

        def writeframes(data: bytes) -> None:
            calls[0] += 1
            if calls[0] > self.ok:
                raise OSError(errno.ENOSPC, "No space left on device")
            real(data)

        self._wav.writeframes = writeframes  # type: ignore[method-assign]


def test_a_failing_wav_write_stops_keeping_but_not_the_capture(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """#2068: a write error was only logged, so the cockpit kept saying "audio is being kept".
    Now: that role stops being kept (what was written is finalized), the capture and its
    transcript go on, the snapshot says which role and why, and the role stays stopped."""
    from recruiter_copilot import live as live_mod

    monkeypatch.setattr(live_mod, "KeptAudio", _DiskFullAfter)
    app, folder, settings = _bound(tmp_path, keep=True)
    audio = _utterance(settings)
    chunk = 3200
    assert len(audio) > 4 * chunk
    with caplog.at_level("WARNING", logger="recruiter_copilot.live"):
        with TestClient(app) as client:
            _capture(client, "candidate", audio, chunk=chunk)
            state = client.get("/session").json()
            lv = state["live"]
            assert lv["keep_audio"] is True
            assert lv["keep_audio_stopped"] == [
                {"role": "candidate", "reason": "No space left on device", "errno": errno.ENOSPC}
            ]
            # the capture went on past the failure: every frame reached the stream + transcript
            assert lv["roles"]["candidate"]["seconds"] == pytest.approx(
                len(audio) / 2 / settings.sample_rate, abs=0.01
            )
            deadline = time.monotonic() + 5
            while not client.get("/session").json()["transcript"] and time.monotonic() < deadline:
                time.sleep(0.02)
            assert any(
                line["speaker"] == "candidate"
                for line in client.get("/session").json()["transcript"]
            )
            # the chunks written before the failure are kept as a finished WAV
            files = _wavs(folder)
            assert len(files) == 1 and _read_wav(files[0])[1] == 2 * chunk // 2
            # a 2nd capture of that role keeps nothing new; the other role is still kept
            time.sleep(1.05)
            _capture(client, "candidate", audio[: 2 * chunk])
            monkeypatch.setattr(_DiskFullAfter, "ok", 10**6)  # the disk has room again
            _capture(client, "interviewer", audio)
            names = [p.name.split("_")[0] for p in _wavs(folder)]
            assert names == ["candidate", "interviewer"]
            stopped = client.get("/session").json()["live"]["keep_audio_stopped"]
            assert [s["role"] for s in stopped] == ["candidate"]
    assert sum("no longer keeping the candidate audio" in r.message for r in caplog.records) == 1


# ── settings: CLI > env > config > default off; workspace children inherit ──────────────────


def test_serve_keep_audio_flag_beats_env_and_defaults_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("KEEP_AUDIO", raising=False)
    none = ["--env-file", str(tmp_path / "none")]
    parse = build_parser().parse_args
    assert settings_from_args(parse(["serve", "x", *none])).keep_audio is False
    monkeypatch.setenv("KEEP_AUDIO", "1")
    assert settings_from_args(parse(["serve", "x", *none])).keep_audio is True
    assert settings_from_args(parse(["serve", "x", "--no-keep-audio", *none])).keep_audio is False
    monkeypatch.setenv("KEEP_AUDIO", "0")
    assert settings_from_args(parse(["serve", "x", "--keep-audio", *none])).keep_audio is True


def test_analyse_keep_audio_flag_has_serves_precedence_and_defaults_off(
    tmp_path: Path, monkeypatch
) -> None:
    """#2068: ``analyse --keep-audio/--no-keep-audio`` — flag > env > config (env file) > off."""
    monkeypatch.delenv("KEEP_AUDIO", raising=False)
    none = ["--env-file", str(tmp_path / "none")]
    parse = build_parser().parse_args
    assert settings_from_args(parse(["analyse", "x", *none])).keep_audio is False  # default
    config = tmp_path / "keep.env"
    config.write_text("KEEP_AUDIO=1\n", encoding="utf-8")
    on_file = ["--env-file", str(config)]
    assert settings_from_args(parse(["analyse", "x", *on_file])).keep_audio is True  # config
    monkeypatch.setenv("KEEP_AUDIO", "0")
    assert settings_from_args(parse(["analyse", "x", *on_file])).keep_audio is False  # env > cfg
    assert settings_from_args(parse(["analyse", "x", "--keep-audio", *on_file])).keep_audio is True
    monkeypatch.setenv("KEEP_AUDIO", "1")
    args = parse(["analyse", "x", "--no-keep-audio", *none])
    assert settings_from_args(args).keep_audio is False  # flag > env
    assert parse(["analyse", "x"]).keep_audio is None  # unset flag = no override


@pytest.mark.parametrize("keep", [True, False])
def test_workspace_cockpit_child_inherits_the_parents_effective_value(
    tmp_path: Path, monkeypatch, keep: bool
) -> None:
    """The child's argv carries the parent's value, so it wins over whatever env the child sees."""
    kids = CockpitChildren(Settings(keep_audio=keep), popen=lambda cmd: None)
    cmd = kids.command(tmp_path, 8766)
    assert ("--keep-audio" if keep else "--no-keep-audio") in cmd
    monkeypatch.setenv("KEEP_AUDIO", "0" if keep else "1")  # the opposite in the child's env
    argv = [*cmd[cmd.index("serve") :], "--env-file", str(tmp_path / "none")]
    assert settings_from_args(build_parser().parse_args(argv)).keep_audio is keep


def test_serve_prints_the_keep_audio_line(tmp_path: Path, monkeypatch) -> None:
    folder = _bundle(tmp_path)
    monkeypatch.setattr(server, "serve", lambda *a, **k: None)
    out = io.StringIO()
    argv = ["serve", str(folder), "--keep-audio", "--env-file", str(tmp_path / "none")]
    assert main(argv, out=out) == 0
    assert f"KEEP_AUDIO on: each role's live audio is kept in {folder / 'audio'}" in out.getvalue()
    out = io.StringIO()
    assert main(["serve", str(folder), "--env-file", str(tmp_path / "none")], out=out) == 0
    assert "KEEP_AUDIO" not in out.getvalue()
    assert not (folder / "audio").exists()


# ── a REAL serve process: Stop, and one SIGTERM mid-stream ──────────────────────────────────


def _stream(port: int, role: str, audio: bytes, end: bool):
    """Open ``/audio`` on a real serve and send ``audio`` in 100 ms chunks; ``end`` sends Stop."""
    from websockets.sync.client import connect

    ws = connect(f"ws://127.0.0.1:{port}/audio?role={role}", open_timeout=5, close_timeout=2)
    ws.send(json.dumps({"type": "hello", "sample_rate": 16000}))
    assert json.loads(ws.recv(timeout=5))["type"] == "ready"
    for i in range(0, len(audio), 3200):
        ws.send(audio[i : i + 3200])
    if end:
        ws.send(json.dumps({"type": "end"}))
        assert json.loads(ws.recv(timeout=10))["type"] == "ended"
        ws.close()
    return ws


def _speech(seconds: float, seed: int) -> bytes:
    from test_session_lock import _pcm16

    return _pcm16(1.0, 0.0005) + _pcm16(seconds, 0.3, seed) + _pcm16(1.0, 0.0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics (see test_session_lock)")
def test_real_serve_keeps_audio_on_stop_and_a_second_capture_adds_files(tmp_path: Path) -> None:
    folder = _bundle(tmp_path)
    port = _free_port()
    log = tmp_path / "serve.log"
    proc = _spawn_serve(tmp_path, folder, port, log, stub_stt_delay=0, extra_args=["--keep-audio"])
    try:
        _wait_until_serving(proc, folder, port, log)
        first = {"interviewer": _speech(2.0, 1), "candidate": _speech(3.0, 2)}
        for role, audio in first.items():
            _stream(port, role, audio, end=True)
        files = _wavs(folder)  # finalized on Stop, while the server is still running
        assert len(files) == 2 and not list((folder / "audio").glob(f"*{PART_SUFFIX}"))
        for path in files:
            _params, n, frames = _read_wav(path)
            assert frames == first[path.name.split("_")[0]] and n == len(frames) // 2
        time.sleep(1.05)
        _stream(port, "candidate", _speech(1.0, 3), end=True)  # D25: a 2nd capture
        assert len(_wavs(folder)) == 3
        os.kill(proc.pid, signal.SIGINT)  # ONE SIGINT: serve's clean stop
        code = proc.wait(timeout=15)
        assert code == 0, log.read_text(encoding="utf-8")[-2000:]
        assert not (folder / LOCK_FILE).exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics (see test_session_lock)")
def test_real_serve_sigterm_mid_stream_finalizes_the_wav_within_the_bounds(tmp_path: Path) -> None:
    folder = _bundle(tmp_path)
    port = _free_port()
    log = tmp_path / "serve.log"
    proc = _spawn_serve(tmp_path, folder, port, log, stub_stt_delay=0, extra_args=["--keep-audio"])
    try:
        _wait_until_serving(proc, folder, port, log)
        audio = _speech(3.0, 5) + _speech(2.0, 6)  # 9 s, still streaming (no Stop sent)
        ws = _stream(port, "candidate", audio, end=False)
        try:
            _wait_for_audio_seconds(port, "candidate", len(audio) / 32000, proc)
            assert list((folder / "audio").glob(f"*.wav{PART_SUFFIX}"))  # being written
            sent = time.monotonic()
            os.kill(proc.pid, signal.SIGTERM)  # only the exact PID we spawned; client connected
            try:
                code = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pytest.fail("serve did not exit within 15 s of one SIGTERM with /audio open")
            took = time.monotonic() - sent
        finally:
            ws.close()
        out = log.read_text(encoding="utf-8")
        print(f"SIGTERM -> exit {code} in {took:.2f} s")  # shown with -rP (the measured bound)
        assert code == 0, out[-2000:]
        assert not (folder / LOCK_FILE).exists(), "SIGTERM leaked the lock"
        assert took < server.GRACEFUL_SHUTDOWN_S + server.LIVE_DRAIN_TIMEOUT_S, f"{took:.1f} s"
        files = _wavs(folder)
        assert len(files) == 1 and not list((folder / "audio").glob(f"*{PART_SUFFIX}"))
        params, n, frames = _read_wav(files[0])
        assert params == (1, 2, 16000) and n == len(audio) // 2 and frames == audio
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal semantics (see test_session_lock)")
def test_real_serve_without_keep_audio_writes_no_audio_folder(tmp_path: Path) -> None:
    folder = _bundle(tmp_path)
    port = _free_port()
    log = tmp_path / "serve.log"
    proc = _spawn_serve(tmp_path, folder, port, log, stub_stt_delay=0)
    try:
        _wait_until_serving(proc, folder, port, log)
        _stream(port, "candidate", _speech(2.0, 1), end=True)
        os.kill(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=15) == 0
        assert (folder / "transcript.json").exists() and not (folder / "audio").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
