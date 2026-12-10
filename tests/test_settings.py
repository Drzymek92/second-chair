"""#2372 — the Settings page's config layer and routes (new decision + D12/SI1 amendments proposed).

Every test runs with ``SECOND_CHAIR_CONFIG_DIR`` pointed at its own ``tmp_path`` folder
(``conftest.isolated_config_dir``); ``conftest.real_config_dir_untouched`` checks the real
``~/.config/second-chair`` is neither created nor changed by the suite (names + mtimes only).
Only DUMMY key strings are used. No model, no GPU, no network.
"""

from __future__ import annotations

import io
import json
import logging
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_cli import _stub_posthoc
from test_prep import OFFER, StubChat, good_reply
from test_workspace_app import BASE, FakeProc, editor_body, wait_task

from recruiter_copilot import config, workspace_app
from recruiter_copilot.cli import main
from recruiter_copilot.config import (
    CONFIG_DIR_ENV,
    KEYS_FILE,
    SETTINGS_FILE,
    KeyStore,
    Settings,
    SettingsError,
    api_key_env,
    default_config_dir,
    load_settings,
    read_remembered_keys,
    read_settings_file,
    write_private_json,
    write_remembered_keys,
    write_settings_file,
)
from recruiter_copilot.models import Profile
from recruiter_copilot.workspace_app import CockpitChildren, create_workspace_app

DUMMY = "sk-test-DUMMY-anthropic-not-a-real-key-0001"
DUMMY_OPENAI = "sk-test-DUMMY-openai-not-a-real-key-0002"
SAME = {"origin": BASE}  # a same-origin write, as the page's fetch sends it


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def no_dummy_under(folder: Path, *keys: str) -> list[str]:
    """Every file under ``folder`` whose bytes contain one of ``keys`` (names only)."""
    hits = []
    for p in folder.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            if any(k.encode() in data for k in keys or (DUMMY, DUMMY_OPENAI)):
                hits.append(str(p))
    return hits


def fake_children(settings: Settings) -> tuple[CockpitChildren, list[FakeProc]]:
    """Cockpit children with a fake popen whose port 'listens' once spawned (no real serve)."""
    procs: list[FakeProc] = []
    listening: set[int] = set()

    def popen(cmd):
        procs.append(FakeProc(cmd))
        listening.add(int(cmd[cmd.index("--port") + 1]))
        return procs[-1]

    kids = CockpitChildren(settings, popen=popen, port_free=lambda p: p not in listening)
    return kids, procs


def app_for(root: Path, settings: Settings | None = None, **kw) -> TestClient:
    s = settings if settings is not None else load_settings(env_file=None)
    app = create_workspace_app(s, root, chat_factory=lambda: StubChat(good_reply()), **kw)
    return TestClient(app, base_url=BASE)


# ── config layer ────────────────────────────────────────────────────────────────────────────


def test_the_config_dir_comes_from_the_env_var(isolated_config_dir: Path) -> None:
    assert default_config_dir() == isolated_config_dir  # conftest: the whole suite
    assert default_config_dir({CONFIG_DIR_ENV: "/tmp/x-sc"}) == Path("/tmp/x-sc")
    assert Settings().config_dir == isolated_config_dir
    assert load_settings(environ={}).config_dir == isolated_config_dir
    assert not isolated_config_dir.exists()  # reading creates nothing


def test_the_default_config_dir_is_under_the_home(monkeypatch) -> None:
    monkeypatch.delenv(CONFIG_DIR_ENV)
    assert default_config_dir({}) == Path.home() / ".config" / "second-chair"  # never touched


def test_precedence_cli_env_settings_file_env_file_default(tmp_path: Path) -> None:
    """CLI > env > settings file > env_file > defaults, and each field says where it came from."""
    cfg = tmp_path / "cfg"
    env_file = tmp_path / ".env"
    env_file.write_text("KEEP_AUDIO=1\nMATCHER_ROUTE=hybrid\n", encoding="utf-8")
    assert load_settings(env_file=env_file, environ={}, config_dir=cfg).keep_audio is True
    write_settings_file(cfg, {"keep_audio": False, "interviewer_name": "Ann Recruiter"})
    s = load_settings(env_file=env_file, environ={}, config_dir=cfg)
    assert s.keep_audio is False and s.sources["keep_audio"] == "settings"  # beats env_file
    assert s.matcher_route == "hybrid" and s.sources["matcher_route"] == "env_file"
    assert s.interviewer_name == "Ann Recruiter" and s.sources["interviewer_name"] == "settings"
    assert "profile" not in s.sources  # the default
    e = load_settings(env_file=env_file, environ={"KEEP_AUDIO": "1"}, config_dir=cfg)
    assert e.keep_audio is True and e.sources["keep_audio"] == "env"  # env beats the file
    c = load_settings(overrides={"keep_audio": False}, environ={"KEEP_AUDIO": "1"}, config_dir=cfg)
    assert c.keep_audio is False and c.sources["keep_audio"] == "cli"
    assert "sources" not in c.redacted() and c.redacted()["config_dir"] == str(cfg)


def test_a_bad_settings_file_never_stops_the_app_and_is_not_echoed(tmp_path: Path, caplog) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / SETTINGS_FILE).write_text("{not json PLANTED-TEXT", encoding="utf-8")
    caplog.set_level(logging.DEBUG)
    assert load_settings(environ={}, config_dir=cfg).interviewer_name == ""
    bad = {
        "schema": 1,
        "values": {
            "keep_audio": "yes",
            "default_primary_language": "xx",
            "interviewer_name": "x" * 500,
            "openai_base_url": "http://PLANTED-TEXT.example",  # never page-settable
        },
    }
    (cfg / SETTINGS_FILE).write_text(json.dumps(bad), encoding="utf-8")
    s = load_settings(environ={}, config_dir=cfg)
    assert s.keep_audio is False and s.default_primary_language == "pl"
    assert s.openai_base_url == "https://api.openai.com/v1"
    assert "PLANTED-TEXT" not in caplog.text and "x" * 50 not in caplog.text


def test_files_are_written_0600_in_a_0700_dir_from_the_start(tmp_path: Path, monkeypatch) -> None:
    """Modes come from creation (umask 0 would widen anything created loosely), never from a
    chmod after the write — os.chmod is booby-trapped for a fresh folder."""
    cfg = tmp_path / "nested" / "cfg"
    monkeypatch.setattr(config.os, "chmod", lambda *a, **k: pytest.fail("chmod after write"))
    old = os.umask(0)
    try:
        write_remembered_keys(cfg, {"anthropic": DUMMY})
        write_settings_file(cfg, {"keep_audio": True})
    finally:
        os.umask(old)
    assert mode(cfg) == 0o700 and mode(cfg / KEYS_FILE) == 0o600
    assert mode(cfg / SETTINGS_FILE) == 0o600
    assert sorted(p.name for p in cfg.iterdir()) == [KEYS_FILE, SETTINGS_FILE]  # no temp left
    assert read_remembered_keys(cfg) == {"anthropic": DUMMY}
    assert read_settings_file(cfg) == {"keep_audio": True}


def test_a_wide_existing_dir_is_tightened_before_the_write(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o755)
    os.chmod(cfg, 0o755)
    write_private_json(cfg / "x.json", {"a": 1})
    assert mode(cfg) == 0o700 and mode(cfg / "x.json") == 0o600


def test_a_wide_or_linked_keys_file_is_refused_without_echoing_it(tmp_path: Path, caplog) -> None:
    cfg = tmp_path / "cfg"
    write_remembered_keys(cfg, {"openai": DUMMY_OPENAI})
    os.chmod(cfg / KEYS_FILE, 0o644)
    caplog.set_level(logging.DEBUG)
    assert read_remembered_keys(cfg) == {}
    assert load_settings(environ={}, config_dir=cfg).openai_api_key == ""
    os.chmod(cfg / KEYS_FILE, 0o600)
    other = tmp_path / "other"
    (cfg / KEYS_FILE).rename(other)
    (cfg / KEYS_FILE).symlink_to(other)
    assert read_remembered_keys(cfg) == {}  # O_NOFOLLOW
    assert DUMMY_OPENAI not in caplog.text and "refused" in caplog.text


def test_keystore_memory_remember_forget_and_restart(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    s = load_settings(environ={}, config_dir=cfg)
    ks = KeyStore(s)
    assert ks.view()["anthropic"] == {
        "set": False,
        "source": None,
        "remembered": False,
        "env_var": "ANTHROPIC_API_KEY",
    }
    ks.put("anthropic", DUMMY, remember=False)  # memory only: nothing on disk
    assert s.anthropic_api_key == DUMMY and ks.source["anthropic"] == "memory"
    assert not (cfg / KEYS_FILE).exists()
    assert load_settings(environ={}, config_dir=cfg).anthropic_api_key == ""  # restart: gone
    ks.remember("anthropic", True)
    assert mode(cfg / KEYS_FILE) == 0o600 and read_remembered_keys(cfg) == {"anthropic": DUMMY}
    again = load_settings(environ={}, config_dir=cfg)  # restart: back, as "remembered"
    assert again.anthropic_api_key == DUMMY and KeyStore(again).source["anthropic"] == "remembered"
    ks.put("openai", DUMMY_OPENAI, remember=True)
    ks.remember("anthropic", False)  # untick: off disk, still in memory
    assert read_remembered_keys(cfg) == {"openai": DUMMY_OPENAI} and s.anthropic_api_key == DUMMY
    ks.forget("openai")
    ks.forget("anthropic")
    assert not (cfg / KEYS_FILE).exists() and not s.api_key_present()
    assert all(v["set"] is False for v in ks.view().values())


def test_an_environment_key_wins_over_a_remembered_one(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    write_remembered_keys(cfg, {"anthropic": DUMMY})
    s = load_settings(environ={"ANTHROPIC_API_KEY": "sk-test-DUMMY-env-key-0003"}, config_dir=cfg)
    assert (
        s.anthropic_api_key == "sk-test-DUMMY-env-key-0003"
        and s.sources["anthropic_api_key"] == "env"
    )
    ks = KeyStore(s)
    assert ks.env_locked("anthropic") and ks.view()["anthropic"]["source"] == "env"
    assert KeyStore(Settings(openai_api_key=DUMMY_OPENAI)).env_locked("openai")  # set in code


def test_a_remembered_key_satisfies_the_api_profile_and_the_message_is_current(
    tmp_path: Path,
) -> None:
    cfg = tmp_path / "cfg"
    with pytest.raises(SettingsError) as e:
        load_settings(environ={"PROFILE": "api"}, config_dir=cfg)
    assert "never stored" not in str(e.value) and "Settings page" in str(e.value)
    with pytest.raises(SettingsError, match="PREP_PROFILE=api needs .*Settings page"):
        load_settings(environ={"PREP_PROFILE": "api"}, config_dir=cfg)
    write_remembered_keys(cfg, {"openai": DUMMY_OPENAI})
    s = load_settings(environ={"PROFILE": "api"}, config_dir=cfg)
    assert s.profile is Profile.API and s.chat_provider_name() == "openai-compatible"
    assert DUMMY_OPENAI not in json.dumps(s.redacted()) and DUMMY_OPENAI not in repr(s.redacted())


def test_api_key_env_puts_held_keys_in_and_takes_unheld_ones_out() -> None:
    s = Settings(anthropic_api_key=DUMMY)
    env = api_key_env(s, {"PATH": "/bin", "OPENAI_API_KEY": "stale", "ANTHROPIC_API_KEY": ""})
    assert env == {"PATH": "/bin", "ANTHROPIC_API_KEY": DUMMY}


# ── routes ──────────────────────────────────────────────────────────────────────────────────


def test_the_home_and_job_headers_link_to_settings(tmp_path: Path) -> None:
    # W6a (#2371): the link is the shared top bar's (workspace.js draws it into data-topbar)
    c = app_for(tmp_path / "ws")
    for url in ("/", "/job/anything"):
        header = c.get(url).text.split("</header>", 1)[0]
        assert 'data-topbar="home"' in header, url
    js = c.get("/static/workspace.js").text
    assert '{ id: "settings", href: "/settings", key: "nav.settings" }' in js
    page = c.get("/settings")
    assert (
        page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
    )


def test_get_settings_shows_set_and_source_never_the_key(tmp_path: Path) -> None:
    c = app_for(tmp_path / "ws")
    v = c.get("/api/settings").json()
    assert v["schema"] == 2 and set(v) >= {"keys", "fields", "runs", "languages", "config_dir"}
    assert v["keys"]["anthropic"]["set"] is False and v["keys"]["openai"]["source"] is None
    assert v["fields"]["keep_audio"] == {"value": False, "source": "default", "locked": False}
    assert v["fields"]["default_languages"]["value"] == {
        "primary": "pl",
        "secondary": "en",
        "assess_language": "en",
    }
    pre_w3b = {
        "profile": "local",
        "profile_source": "default",
        "prep_profile": "local",
        "prep_follows_profile": True,
        "prep_profile_source": "default",
        "data_leaves_machine": False,
    }
    assert {k: v["runs"][k] for k in pre_w3b} == pre_w3b  # the pre-W3b keys stay
    assert v["runs"]["editable"] is True and v["runs"]["mode"] == "local"
    assert [row["name"] for row in v["runs"]["features"]] == [
        "prep",
        "pl_wording",  # W4b (#2374)
        "analysis",
        "matcher_llm",
        "stt_live",
        "stt_posthoc",
    ]
    r = c.put("/api/settings", json={"keys": {"anthropic": {"value": DUMMY}}}, headers=SAME)
    assert r.status_code == 200 and DUMMY not in r.text
    got = c.get("/api/settings")
    assert DUMMY not in got.text
    assert got.json()["keys"]["anthropic"] == {
        "set": True,
        "source": "memory",
        "remembered": False,
        "env_var": "ANTHROPIC_API_KEY",
    }
    assert DUMMY not in c.get("/settings").text and DUMMY not in c.get("/").text


def test_settings_writes_need_a_proven_same_origin(tmp_path: Path) -> None:
    """D14 lets an Origin-less write through elsewhere; settings refuse it unless the browser
    says Sec-Fetch-Site: same-origin. A foreign Origin is refused either way."""
    c = app_for(tmp_path / "ws")
    body = {"fields": {"interviewer_name": "Ann"}}
    assert c.put("/api/settings", json=body).status_code == 403  # no Origin
    assert c.delete("/api/settings/keys/openai").status_code == 403
    for origin in ("http://evil.example", "http://127.0.0.1:9999", "null"):
        assert c.put("/api/settings", json=body, headers={"origin": origin}).status_code == 403
    evil_but_claims = {"origin": "http://evil.example", "sec-fetch-site": "same-origin"}
    assert c.put("/api/settings", json=body, headers=evil_but_claims).status_code == 403
    assert (
        c.put("/api/settings", json=body, headers={"sec-fetch-site": "cross-site"}).status_code
        == 403
    )
    r = c.put("/api/settings", json=body, headers={"sec-fetch-site": "same-origin"})
    assert r.status_code == 200 and r.json()["fields"]["interviewer_name"]["value"] == "Ann"
    assert c.put("/api/settings", json=body, headers=SAME).status_code == 200
    pl = c.put("/api/settings", json=body, headers={"x-ui-lang": "pl"})
    assert pl.status_code == 403 and pl.json()["message"].startswith("zmiany ustawień")
    # the general D14 rule is unchanged elsewhere: an Origin-less job write still works
    assert c.post("/api/jobs", json={"title": "Plain"}).status_code == 200


def test_remember_writes_0600_and_a_restart_keeps_only_remembered_keys(
    tmp_path: Path, isolated_config_dir: Path
) -> None:
    c = app_for(tmp_path / "ws")
    keys = {"anthropic": {"value": DUMMY, "remember": True}, "openai": {"value": DUMMY_OPENAI}}
    assert c.put("/api/settings", json={"keys": keys}, headers=SAME).status_code == 200
    assert mode(isolated_config_dir) == 0o700 and mode(isolated_config_dir / KEYS_FILE) == 0o600
    assert read_remembered_keys(isolated_config_dir) == {"anthropic": DUMMY}  # openai: memory
    restarted = app_for(tmp_path / "ws")  # a new app instance = a restart
    v = restarted.get("/api/settings").json()["keys"]
    assert v["anthropic"]["source"] == "remembered" and v["openai"]["set"] is False
    # Forget: from memory AND disk; the file goes when no key is left
    r = restarted.delete("/api/settings/keys/anthropic", headers=SAME)
    assert r.status_code == 200 and r.json()["keys"]["anthropic"]["set"] is False
    assert not (isolated_config_dir / KEYS_FILE).exists()
    assert app_for(tmp_path / "ws").get("/api/settings").json()["keys"]["anthropic"]["set"] is False
    # the tick alone (no new key) moves the held key on / off disk
    c.put("/api/settings", json={"keys": {"openai": {"remember": True}}}, headers=SAME)
    assert read_remembered_keys(isolated_config_dir) == {"openai": DUMMY_OPENAI}
    c.put("/api/settings", json={"keys": {"openai": {"remember": False}}}, headers=SAME)
    assert not (isolated_config_dir / KEYS_FILE).exists()
    assert c.get("/api/settings").json()["keys"]["openai"]["source"] == "memory"


def test_an_environment_key_wins_and_the_page_cannot_change_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_OPENAI)
    c = app_for(tmp_path / "ws")
    v = c.get("/api/settings")
    assert DUMMY_OPENAI not in v.text and v.json()["keys"]["openai"]["source"] == "env"
    for body in (
        {"keys": {"openai": {"value": DUMMY}}},
        {"keys": {"openai": {"remember": True}}},
    ):
        r = c.put("/api/settings", json=body, headers=SAME)
        assert r.status_code == 409 and "set by the environment" in r.json()["error"]
        assert DUMMY not in r.text and DUMMY_OPENAI not in r.text
    assert c.delete("/api/settings/keys/openai", headers=SAME).status_code == 409


def test_bad_keys_are_refused_without_echoing_them(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    c = app_for(tmp_path / "ws")
    planted = ["sk-test-DUMMY with space", "sk-test-DUMMY\nInjected: 1", "short", "x" * 600]
    for value in planted:
        r = c.put("/api/settings", json={"keys": {"anthropic": {"value": value}}}, headers=SAME)
        assert r.status_code == 422, value
        assert value not in r.text and value[:12] not in r.json()["error"]
    nothing = c.put("/api/settings", json={"keys": {"anthropic": {"remember": True}}}, headers=SAME)
    assert nothing.status_code == 422  # nothing to remember yet
    for bad in (
        {"keys": {"mistral": {"value": DUMMY}}},
        {"keys": {"anthropic": "flat"}},
        {"keys": {"anthropic": {"value": DUMMY, "remember": "yes"}}},
        {"other": 1},
    ):
        r = c.put("/api/settings", json=bad, headers=SAME)
        assert r.status_code == 422 and DUMMY not in r.text, bad
    assert c.get("/api/settings").json()["keys"]["anthropic"]["set"] is False
    assert all(v not in caplog.text for v in planted) and DUMMY not in caplog.text


def test_non_secret_fields_persist_and_reach_the_workspace(
    tmp_path: Path, isolated_config_dir
) -> None:
    c = app_for(tmp_path / "ws")
    body = {
        "fields": {
            "interviewer_name": "Ann Recruiter",
            "default_languages": {"primary": "en", "secondary": "de", "assess_language": "de"},
            "keep_audio": True,
        }
    }
    r = c.put("/api/settings", json=body, headers=SAME)
    assert r.status_code == 200, r.text
    on_disk = json.loads((isolated_config_dir / SETTINGS_FILE).read_text(encoding="utf-8"))
    assert on_disk == {
        "schema": 2,  # W3b: schema 2 adds mode + features (none saved here)
        "values": {
            "interviewer_name": "Ann Recruiter",
            "default_primary_language": "en",
            "default_secondary_language": "de",
            "default_assess_language": "de",
            "keep_audio": True,
        },
    }
    assert mode(isolated_config_dir / SETTINGS_FILE) == 0o600
    assert c.get("/api/workspace").json()["defaults"]["languages"] == {
        "primary": "en",
        "secondary": "de",
        "assess_language": "de",
    }
    again = app_for(tmp_path / "ws").get("/api/settings").json()["fields"]
    assert again["interviewer_name"] == {
        "value": "Ann Recruiter",
        "source": "settings",
        "locked": False,
    }
    assert again["keep_audio"]["value"] is True
    for bad in (
        {"fields": {"keep_audio": "on"}},
        {"fields": {"interviewer_name": "x" * 201}},
        {"fields": {"default_languages": {"primary": "en", "assess_language": "pl"}}},
        {"fields": {"default_languages": {"primary": "zz"}}},
        {"fields": {"openai_base_url": "http://elsewhere.example"}},  # never page-settable
        {"fields": {"default_languages": "en"}},
    ):
        assert c.put("/api/settings", json=bad, headers=SAME).status_code == 422, bad


def test_fields_set_by_the_cli_or_environment_are_shown_locked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KEEP_AUDIO", "1")
    c = app_for(tmp_path / "ws")
    f = c.get("/api/settings").json()["fields"]["keep_audio"]
    assert f == {"value": True, "source": "env", "locked": True}
    r = c.put("/api/settings", json={"fields": {"keep_audio": False}}, headers=SAME)
    assert r.status_code == 409 and r.json()["error"] == (
        "keep_audio is set by the environment — change it there"
    )
    assert r.json()["message"] == "keep_audio is set by the environment — change it there"
    pl = c.put(
        "/api/settings", json={"fields": {"keep_audio": False}}, headers={**SAME, "x-ui-lang": "pl"}
    )
    assert "w środowisku" in pl.json()["message"]
    cli = load_settings(overrides={"keep_audio": False})
    v = app_for(tmp_path / "ws2", cli).get("/api/settings").json()["fields"]["keep_audio"]
    assert v == {"value": False, "source": "cli", "locked": True}
    other = c.put("/api/settings", json={"fields": {"interviewer_name": "Ann"}}, headers=SAME)
    assert other.status_code == 200  # the other fields stay editable


def test_a_config_dir_inside_the_workspace_is_never_written(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    s = load_settings(environ={}, config_dir=root / "cfg")
    c = app_for(root, s)
    r = c.put("/api/settings", json={"keys": {"openai": {"value": DUMMY_OPENAI}}}, headers=SAME)
    assert r.status_code == 409 and "SECOND_CHAIR_CONFIG_DIR" in r.json()["error"]
    assert not (root / "cfg").exists() and not s.openai_api_key


def test_setting_a_key_switches_no_profile_and_shows_the_picker(tmp_path: Path) -> None:
    c = app_for(tmp_path / "ws")
    slug = c.post("/api/jobs", json={"title": "Backend", "primary": "en"}).json()["slug"]
    assert c.get(f"/api/jobs/{slug}").json()["prep"]["api_available"] is False
    c.put("/api/settings", json={"keys": {"anthropic": {"value": DUMMY}}}, headers=SAME)
    # W3b: a key alone changes nothing — local-only mode keeps the cloud choice off
    assert c.get(f"/api/jobs/{slug}").json()["prep"]["api_available"] is False
    assert c.get("/api/settings").json()["runs"]["mode"] == "local"
    r = c.put("/api/settings", json={"runs": {"mode": "mix"}}, headers=SAME)
    assert r.status_code == 200, r.text
    job = c.get(f"/api/jobs/{slug}").json()
    assert job["prep"]["api_available"] is True and job["prep"]["default"] == "local"
    assert job["prep"]["api"]["provider"] == "anthropic"
    ws = c.get("/api/workspace").json()
    assert ws["disclosure"]["profile"] == "local" and ws["disclosure"]["data_left_machine"] is False
    assert c.get("/api/settings").json()["runs"]["profile"] == "local"


# ── cockpit children: the key through the environment only ──────────────────────────────────


def test_a_page_key_reaches_a_cockpit_child_through_its_environment_only(
    tmp_path: Path, monkeypatch
) -> None:
    seen: dict = {}

    def fake_popen(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return FakeProc(cmd)

    monkeypatch.setattr(workspace_app.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("OPENAI_API_KEY", "")  # an empty inherited value is dropped, not passed
    s = load_settings(environ={})
    kids = CockpitChildren(s, port_free=lambda p: True)
    c = app_for(tmp_path / "ws", s, children=kids)
    c.put("/api/settings", json={"keys": {"anthropic": {"value": DUMMY}}}, headers=SAME)
    child = kids._default_popen(kids.command(tmp_path / "iv", 8766))
    assert child.cmd == seen["cmd"] and DUMMY not in " ".join(seen["cmd"])  # never argv
    assert seen["env"]["ANTHROPIC_API_KEY"] == DUMMY and "OPENAI_API_KEY" not in seen["env"]
    assert seen["env"][CONFIG_DIR_ENV] == os.environ[CONFIG_DIR_ENV]
    c.delete("/api/settings/keys/anthropic", headers=SAME)
    assert "ANTHROPIC_API_KEY" not in kids.child_env()  # Forget: the next child gets none
    c.put("/api/settings", json={"fields": {"keep_audio": True}}, headers=SAME)
    assert "--keep-audio" in kids.command(tmp_path / "iv", 8766)  # the page's KEEP_AUDIO


# ── the leak sweep ──────────────────────────────────────────────────────────────────────────


def test_the_key_never_lands_in_files_logs_replies_or_argv(
    tmp_path: Path, isolated_config_dir: Path, monkeypatch, caplog
) -> None:
    """A dummy key set on the page (remembered) and used for an API job draft, an interview, a
    cockpit spawn and an api-profile report: the key is in NO reply, log record, exception
    text, job.json / bundle / report file under the workspace, or child argv — only in keys.json
    (0600, outside the workspace) and the child's environment."""
    caplog.set_level(logging.DEBUG)
    replies: list[str] = []
    root = tmp_path / "ws"
    s = load_settings(environ={})
    kids, procs = fake_children(s)
    built: list[bool] = []

    def factory(use_api: bool) -> StubChat:
        built.append(use_api)
        return StubChat(good_reply())

    app = create_workspace_app(
        s, root, prep_chat_factory=factory, children=kids, local_probe=lambda: True
    )
    c = TestClient(app, base_url=BASE)

    def call(method: str, url: str, **kw):
        r = c.request(method, url, **kw)
        replies.append(r.text)
        return r

    keys = {"anthropic": {"value": DUMMY, "remember": True}}
    # W3b: the key and the switch to a cloud prep row in ONE Save (the new key satisfies it)
    runs = {"mode": "mix", "features": {"prep": {"backend": "cloud"}}}
    body = {"keys": keys, "runs": runs}
    assert call("PUT", "/api/settings", json=body, headers=SAME).status_code == 200
    call("PUT", "/api/settings", json={"keys": {"anthropic": {"value": "bad key"}}}, headers=SAME)
    call("PUT", "/api/settings", json={"keys": {"openai": {"remember": True}}}, headers=SAME)
    slug = call(
        "POST",
        "/api/jobs",
        json={"title": "Backend Developer", "primary": "pl", "secondary": "en"},
    ).json()["slug"]
    call("POST", f"/api/jobs/{slug}/paste", json={"text": OFFER})
    r = call(
        "POST",
        f"/api/jobs/{slug}/generate",
        json={"target_minutes": 45, "n_questions": 3, "draft_with": "api"},
    )
    assert r.status_code == 200, r.text
    task = wait_task(c, r.json())
    replies.append(json.dumps(task))
    assert task["state"] == "done" and built == [True], task
    draft = call("GET", f"/api/jobs/{slug}/draft").json()
    accepted = call("POST", f"/api/jobs/{slug}/draft/accept", json=editor_body(draft))
    assert accepted.status_code == 200
    form = {
        "candidate": "Eve Example",
        "consent": {"informed_by": "Ann", "method": "call", "candidate_agreed": True},
    }
    name = call("POST", f"/api/jobs/{slug}/interviews", json=form).json()["name"]
    pages = ("/", "/settings", f"/job/{slug}")
    for url in (*pages, "/api/workspace", f"/api/jobs/{slug}", "/api/settings"):
        call("GET", url)
    assert call("POST", f"/api/interviews/{slug}/{name}/cockpit").status_code == 200
    # an api-profile report on the bundle by the CLI, the key read from keys.json (remembered)
    folder = root / "jobs" / slug / "interviews" / name
    _stub_posthoc(monkeypatch, tmp_path)
    # W3b: a cloud analysis on the remembered Anthropic key (cloud STT would need an OpenAI one)
    monkeypatch.setenv("SECOND_CHAIR_MODE", "mix")
    monkeypatch.setenv("SECOND_CHAIR_BACKEND_ANALYSIS", "cloud")
    out = io.StringIO()
    env_file = str(tmp_path / "none")
    assert main(["analyse", str(folder), "--audio", "x.wav", "--env-file", env_file], out=out) == 0
    replies.append(out.getvalue())
    assert list(folder.glob("report_*.html")) and list(folder.glob("report_*.md"))

    assert procs and all(DUMMY not in " ".join(p.cmd) for p in procs)
    assert kids.child_env()["ANTHROPIC_API_KEY"] == DUMMY  # the environment is the one route
    leaks = [i for i, text in enumerate(replies) if DUMMY in text]
    assert not leaks, f"the key is in {len(leaks)} replies"
    for rec in caplog.records:
        assert DUMMY not in rec.getMessage() and DUMMY not in (rec.exc_text or ""), rec.name
    assert DUMMY not in caplog.text
    assert no_dummy_under(root, DUMMY) == []  # job.json, drafts, bundle, transcript, reports
    assert no_dummy_under(isolated_config_dir, DUMMY) == [str(isolated_config_dir / KEYS_FILE)]


# ── the local profile end to end with no key ────────────────────────────────────────────────


def test_the_local_profile_runs_end_to_end_with_no_key(tmp_path: Path, isolated_config_dir) -> None:
    s = load_settings(environ={})
    assert not s.api_key_present() and s.profile is Profile.LOCAL
    kids, procs = fake_children(s)
    c = app_for(tmp_path / "ws", s, children=kids)
    for url in ("/", "/settings"):
        assert c.get(url).status_code == 200
    assert c.get("/api/settings").json()["keys"]["anthropic"]["set"] is False
    job_form = {"title": "Backend", "primary": "pl", "secondary": "en"}
    slug = c.post("/api/jobs", json=job_form).json()["slug"]
    c.post(f"/api/jobs/{slug}/paste", json={"text": OFFER})
    job = c.get(f"/api/jobs/{slug}").json()
    assert job["prep"]["api_available"] is False
    r = c.post(f"/api/jobs/{slug}/generate", json={"target_minutes": 45, "n_questions": 3})
    assert wait_task(c, r.json())["state"] == "done"
    refused = c.post(f"/api/jobs/{slug}/generate", json={"draft_with": "api"})
    assert refused.status_code == 422 and "Settings page" in refused.json()["error"]
    draft = c.get(f"/api/jobs/{slug}/draft").json()
    assert c.post(f"/api/jobs/{slug}/draft/accept", json=editor_body(draft)).status_code == 200
    form = {
        "candidate": "Eve",
        "consent": {"informed_by": "Ann", "method": "call", "candidate_agreed": True},
    }
    name = c.post(f"/api/jobs/{slug}/interviews", json=form).json()["name"]
    assert c.post(f"/api/interviews/{slug}/{name}/cockpit").status_code == 200
    cmd = procs[0].cmd
    assert cmd[cmd.index("--profile") + 1] == "local"
    env = kids.child_env()
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env
    assert not isolated_config_dir.exists()  # a keyless local run writes no config at all
