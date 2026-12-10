"""Shared fixtures. Tests never need a microphone, a GPU, or a network (F8 post-hoc path)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_session_dir() -> Path:
    return PROJECT_ROOT / "examples" / "sample_session"


def write_text_pdf(path: Path, lines: list[str]) -> Path:
    """A tiny synthetic PDF with a real text layer (Helvetica, ASCII lines). D28 intake tests."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    ops = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
    for line in lines:
        ops.append(f"({esc(line)}) Tj T*")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(out))
    return path


def write_scanned_pdf(path: Path) -> Path:
    """A synthetic PDF page with no text layer (what a scanner produces, minus the image)."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as fh:
        writer.write(fh)
    return path


def write_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> Path:
    """A tiny synthetic DOCX (python-docx) with paragraphs and an optional table."""
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table:
        t = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                t.cell(r, c).text = value
    document.save(str(path))
    return path


@pytest.fixture(autouse=True)
def isolated_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """D28: no test may touch the real ~/SecondChair — the env default points under tmp_path."""
    root = tmp_path / "default-workspace"
    monkeypatch.setenv("SECOND_CHAIR_WORKSPACE", str(root))
    return root


REAL_CONFIG_DIR = Path.home() / ".config" / "second-chair"


def config_dir_fingerprint(folder: Path) -> tuple | None:
    """Entry names + mtimes + modes of ``folder`` (and its own) — NEVER a file's contents."""
    if not folder.exists():
        return None
    st = folder.stat()
    entries = sorted(
        (e.name, e.stat(follow_symlinks=False).st_mtime_ns, e.stat(follow_symlinks=False).st_mode)
        for e in os.scandir(folder)
    )
    return (st.st_mode, st.st_mtime_ns, tuple(entries))


@pytest.fixture(autouse=True, scope="session")
def real_config_dir_untouched():
    """#2372: no test may create or change the real ~/.config/second-chair (it may hold the
    user's real key). Compared by names + mtimes + modes before/after the whole suite."""
    before = config_dir_fingerprint(REAL_CONFIG_DIR)
    yield
    after = config_dir_fingerprint(REAL_CONFIG_DIR)
    assert after == before, "the test suite created or changed ~/.config/second-chair"


@pytest.fixture(autouse=True)
def isolated_config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """#2372: SECOND_CHAIR_CONFIG_DIR → a fresh tmp folder per test (settings.json, keys.json)."""
    folder = tmp_path / "sc-config"
    monkeypatch.setenv("SECOND_CHAIR_CONFIG_DIR", str(folder))
    return folder


@pytest.fixture(autouse=True)
def no_local_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """#2381: `analyse` asks Ollama for the model's baked window and nvidia-smi for GPU users;
    tests get "Ollama did not answer" and "no GPU users" unless they patch these themselves."""
    from recruiter_copilot import cli, llm

    monkeypatch.setattr(llm, "baked_context_tokens", lambda settings, timeout=5.0: (False, None))
    monkeypatch.setattr(cli, "_gpu_mib_by_pid", lambda: {})
    # G15: `info` / `analyse` ask /api/tags whether OLLAMA_MODEL is installed — "no answer" here
    monkeypatch.setattr(cli, "installed_models", lambda settings, timeout=1.5: None)
    # #2370: the Settings page's model picker asks Ollama (tags + show) and nvidia-smi
    monkeypatch.setattr(llm, "ollama_models", lambda settings, **_kw: None)
    monkeypatch.setattr(cli, "gpu_free_mib", lambda: None)


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """SI1: a test must never accidentally reach a cloud provider. W3b: no run mode or
    per-feature route leaks in from the shell either."""
    from recruiter_copilot.config import FEATURE_NAMES, feature_env_vars

    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "SECOND_CHAIR_MODE"):
        monkeypatch.delenv(var, raising=False)
    for name in FEATURE_NAMES:
        for var in feature_env_vars(name):
            monkeypatch.delenv(var, raising=False)
