"""G30 / G31: every JSON data file the package reads ships in the wheel and is not git-ignored.

G30: ``pyproject.toml`` package-data must list ``pl_terms.json`` (the PL term list the review
reads) next to the static assets and i18n catalogues. G31: a blanket ``*.json`` ignore hid the
term list, the i18n catalogues and the test fixtures; credentials are ignored by name instead.
Reads the project's own files only — no build, no network.
"""

from __future__ import annotations

import tomllib
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "recruiter_copilot"


def _package_data() -> list[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["setuptools"]["package-data"]["recruiter_copilot"]


def _shipped_json() -> list[Path]:
    return sorted(p for p in PKG.rglob("*.json") if "__pycache__" not in p.parts)


def test_pl_terms_is_package_data():
    assert "pl_terms.json" in _package_data()


def test_every_package_json_is_package_data():
    globs = _package_data()
    shipped = _shipped_json()
    assert shipped, "the package has JSON data files (pl_terms, i18n)"
    for path in shipped:
        rel = path.relative_to(PKG).as_posix()
        assert any(fnmatch(rel, g) for g in globs), f"{rel} missing from package-data"


def _ignore_patterns() -> list[str]:
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "!"))]


def test_gitignore_has_no_blanket_json():
    assert "*.json" not in _ignore_patterns()


def test_data_json_is_not_ignored_by_name():
    patterns = [p for p in _ignore_patterns() if "/" not in p.rstrip("/")]
    files = [*_shipped_json(), *sorted((ROOT / "tests" / "fixtures").rglob("*.json"))]
    for path in files:
        hits = [p for p in patterns if fnmatch(path.name, p)]
        assert not hits, f"{path.relative_to(ROOT)} is ignored by {hits}"
