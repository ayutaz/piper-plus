"""Tests for scripts/check_ort_session_contract.py (Issues #1055).

The gate must look at code, not prose: an env var named only in a docstring or
a log message, or a constant written only in a docstring, must not satisfy it.
Each mutation below is applied to a copy of ``ort_utils.py`` and must fail.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_ort_session_contract as gate  # noqa: E402


ORT_UTILS_REL = Path("src/python/piper_train/ort_utils.py")
CONTRACT_REL = Path("docs/spec/ort-session-contract.toml")


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ort_utils: str) -> int:
    """Run the gate against a copy of the tree with ``ort_utils`` swapped in."""
    (tmp_path / ORT_UTILS_REL).parent.mkdir(parents=True)
    (tmp_path / ORT_UTILS_REL).write_text(ort_utils, encoding="utf-8")
    (tmp_path / CONTRACT_REL).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / CONTRACT_REL, tmp_path / CONTRACT_REL)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "ORT_UTILS_PATH", tmp_path / ORT_UTILS_REL)
    monkeypatch.setattr(gate, "CONTRACT_PATH", tmp_path / CONTRACT_REL)
    monkeypatch.setattr(sys, "argv", ["check_ort_session_contract.py"])
    return gate.main()


def _source() -> str:
    return (REPO_ROOT / ORT_UTILS_REL).read_text(encoding="utf-8")


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (
        f"fixture drifted: {old!r} occurs {text.count(old)} times"
    )
    return text.replace(old, new)


def test_repository_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _run(monkeypatch, tmp_path, _source()) == 0


def test_disable_warmup_read_replaced_by_if_false_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The Issue #1055 reproduction: the docstring still says
    # ``PIPER_PLUS_DISABLE_WARMUP=1``, but nothing reads the variable.
    src = _replace_once(
        _source(),
        'if os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "").lower() in ("1", "true", "yes"):',
        "if False:",
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_disable_cache_read_under_another_name_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The log message still names PIPER_PLUS_DISABLE_CACHE.
    src = _replace_once(
        _source(),
        'os.environ.get("PIPER_PLUS_DISABLE_CACHE", "")',
        'os.environ.get("PIPER_PLUS_NO_CACHE", "")',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_intra_threads_named_only_in_comment_and_log_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(),
        'env_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")',
        "env_threads = None",
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_dynamic_block_base_only_in_comment_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(),
        'opts.add_session_config_entry("session.dynamic_block_base", "4")',
        '# opts.add_session_config_entry("session.dynamic_block_base", "4")',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_dynamic_block_base_value_must_be_the_config_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # "4" elsewhere in the file must not stand in for the config value.
    src = _replace_once(
        _source(),
        'opts.add_session_config_entry("session.dynamic_block_base", "4")',
        'opts.add_session_config_entry("session.dynamic_block_base", "8")\n'
        '    _unused = "4"',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_constant_only_in_docstring_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(), "\nMAX_INTRA_THREADS = 4\n", "\nMAX_INTRA_THREADS_RENAMED = 4\n"
    )
    src = src.replace('"""', '"""\nMAX_INTRA_THREADS = 4\n', 1)
    assert _run(monkeypatch, tmp_path, src) == 1


@pytest.mark.parametrize(
    "call",
    [
        'os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "")',
        'os.getenv("PIPER_PLUS_DISABLE_WARMUP", "")',
        'os.environ.get(\n        "PIPER_PLUS_DISABLE_WARMUP", ""\n    )',
        'environ["PIPER_PLUS_DISABLE_WARMUP"]',
    ],
)
def test_env_read_call_shapes_are_accepted(call: str) -> None:
    code = f"def f():\n    if {call}.lower():\n        return\n"
    assert gate.reads_env_var(code, "PIPER_PLUS_DISABLE_WARMUP")


@pytest.mark.parametrize(
    "code",
    [
        '"""Set ``PIPER_PLUS_DISABLE_WARMUP=1`` to skip."""\n',
        '# os.environ.get("PIPER_PLUS_DISABLE_WARMUP")\n',
        'log.info("disabled via PIPER_PLUS_DISABLE_WARMUP")\n',
        'os.environ.get("PIPER_PLUS_DISABLE_WARMUP_X")\n',
    ],
)
def test_prose_is_not_an_env_read(code: str) -> None:
    assert not gate.reads_env_var(code, "PIPER_PLUS_DISABLE_WARMUP")
