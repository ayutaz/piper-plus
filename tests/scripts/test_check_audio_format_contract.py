"""Tests for scripts/check_audio_format_contract.py (Issue #1060, item 9).

Each test copies the real contract into a temporary repo root, breaks one
thing, and runs the gate's ``main()`` against that root. Before #1060 the
gate only checked that the contract agreed with itself: moving
``sample_rate`` to offset 26 or ``byte_rate`` to offset 30 still exited 0,
and its list of implementation files was a hand-written copy that left out
``src/cpp/piper.cpp`` and ``webui.py``.
"""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_audio_format_contract.py"
CONTRACT_REL = "docs/spec/audio-format-contract.toml"
REAL_CONTRACT = (REPO_ROOT / CONTRACT_REL).read_text(encoding="utf-8")

SAMPLE_RATE_FIELD = '{ offset = 24, name = "sample_rate",     width = "u32"    }'
BYTE_RATE_FIELD = '{ offset = 28, name = "byte_rate",       width = "u32"    }'


def _load_gate():
    spec = importlib.util.spec_from_file_location("check_audio_format_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _implementation_paths(contract_text: str) -> list[str]:
    table = tomllib.loads(contract_text).get("implementations", {})
    return [path for paths in table.values() for path in paths]


def _run(
    tmp_path: Path, monkeypatch, capsys, contract_text: str, *, drop: str | None = None
):
    """Run the gate on a repo root holding ``contract_text``.

    Every implementation file the real contract names exists in the root,
    except ``drop``.
    """
    contract = tmp_path / CONTRACT_REL
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(contract_text, encoding="utf-8")
    for rel in _implementation_paths(REAL_CONTRACT):
        if rel == drop:
            continue
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")

    gate = _load_gate()
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "CONTRACT_PATH", contract)
    code = gate.main()
    return code, capsys.readouterr().err


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"fixture drifted: {old!r} not found exactly once"
    return text.replace(old, new)


def test_real_contract_passes(tmp_path, monkeypatch, capsys):
    code, err = _run(tmp_path, monkeypatch, capsys, REAL_CONTRACT)
    assert code == 0, err


def test_real_contract_passes_against_the_real_tree(capsys):
    assert _load_gate().main() == 0, capsys.readouterr().err


# --- offsets are the running sum of the field widths -----------------------


def test_sample_rate_moved_to_offset_26_fails(tmp_path, monkeypatch, capsys):
    text = _replace_once(
        REAL_CONTRACT, SAMPLE_RATE_FIELD, SAMPLE_RATE_FIELD.replace("24", "26")
    )
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "sample_rate" in err


def test_sample_rate_narrowed_to_u16_fails(tmp_path, monkeypatch, capsys):
    text = _replace_once(
        REAL_CONTRACT, SAMPLE_RATE_FIELD, SAMPLE_RATE_FIELD.replace('"u32"', '"u16"')
    )
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "sample_rate" in err


def test_byte_rate_moved_to_offset_30_fails(tmp_path, monkeypatch, capsys):
    text = _replace_once(
        REAL_CONTRACT, BYTE_RATE_FIELD, BYTE_RATE_FIELD.replace("28", "30")
    )
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "byte_rate" in err


def test_swapped_fields_fail(tmp_path, monkeypatch, capsys):
    """Two u32 fields swapped keep every offset consistent; the order must not."""
    text = _replace_once(REAL_CONTRACT, SAMPLE_RATE_FIELD, "@@SR@@")
    text = _replace_once(text, BYTE_RATE_FIELD, SAMPLE_RATE_FIELD.replace("24", "28"))
    text = text.replace("@@SR@@", BYTE_RATE_FIELD.replace("28", "24"))
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "byte_rate" in err


# --- sample_rate comes from [forward_compat], not a literal 22050 ----------


def _with_sample_rate(rate: int, supported: list[int]) -> str:
    text = _replace_once(
        REAL_CONTRACT, "sample_rate = 22050 ", f"sample_rate = {rate} "
    )
    text = _replace_once(text, "byte_rate = 44100 ", f"byte_rate = {rate * 2} ")
    return _replace_once(
        text,
        "current_supported_sample_rates = [22050]",
        f"current_supported_sample_rates = {supported}",
    )


def test_zero_sample_rate_fails(tmp_path, monkeypatch, capsys):
    """sample_rate=0 with byte_rate=0 is self-consistent but not a real rate."""
    code, err = _run(tmp_path, monkeypatch, capsys, _with_sample_rate(0, [22050]))
    assert code == 1
    assert "sample_rate" in err


def test_unsupported_sample_rate_fails(tmp_path, monkeypatch, capsys):
    code, err = _run(tmp_path, monkeypatch, capsys, _with_sample_rate(16000, [22050]))
    assert code == 1
    assert "current_supported_sample_rates" in err


def test_another_supported_sample_rate_passes(tmp_path, monkeypatch, capsys):
    """The contract parameterizes sample_rate; the gate must not pin 22050."""
    code, err = _run(tmp_path, monkeypatch, capsys, _with_sample_rate(16000, [16000]))
    assert code == 0, err


def test_supported_rate_outside_planned_fails(tmp_path, monkeypatch, capsys):
    code, err = _run(tmp_path, monkeypatch, capsys, _with_sample_rate(48000, [48000]))
    assert code == 1
    assert "planned_supported_sample_rates" in err


# --- the implementation list comes from the contract -----------------------


@pytest.mark.parametrize(
    "rel", ["src/cpp/piper.cpp", "src/python_run/piper_plus/webui.py"]
)
def test_missing_implementation_named_by_contract_fails(
    tmp_path, monkeypatch, capsys, rel
):
    code, err = _run(tmp_path, monkeypatch, capsys, REAL_CONTRACT, drop=rel)
    assert code == 1
    assert rel in err


def test_new_contract_entry_is_checked_without_editing_the_gate(
    tmp_path, monkeypatch, capsys
):
    text = _replace_once(
        REAL_CONTRACT,
        'go = ["src/go/piperplus/synthesize.go"]',
        'go = ["src/go/piperplus/synthesize.go", "src/go/piperplus/not_there.go"]',
    )
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "src/go/piperplus/not_there.go" in err


def test_empty_implementation_table_fails(tmp_path, monkeypatch, capsys):
    start = REAL_CONTRACT.index("[implementations]\n")
    end = REAL_CONTRACT.index("# ======", start)
    text = REAL_CONTRACT[:start] + "[implementations]\n\n" + REAL_CONTRACT[end:]
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "[implementations]" in err


def test_implementation_key_outside_applies_to_fails(tmp_path, monkeypatch, capsys):
    text = _replace_once(
        REAL_CONTRACT,
        'go = ["src/go/piperplus/synthesize.go"]',
        'golang = ["src/go/piperplus/synthesize.go"]',
    )
    code, err = _run(tmp_path, monkeypatch, capsys, text)
    assert code == 1
    assert "golang" in err
