"""Tests for scripts/check_srt_rounding_parity.py.

The gate used to compare [output_formats.srt.rounding_impl] with a set of
runtimes written in the gate (EXPECTED_RUNTIMES) and a per-runtime comment
table (LINE_COMMENT). A runtime added to the contract's [implementations]
was never asked for its SRT rounding. The runtimes now come from the
contract: rounding_impl must name exactly the runtimes of [implementations]
(which [runtime_labels] ties to scripts/runtime_registry.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_srt_rounding_parity as gate  # noqa: E402


FORMATTER = "src/py/timing.py"
FORMATTER_TEXT = (
    "def fmt(ms):\n"
    "    ms = max(ms, 0.0)\n"
    "    whole = int(ms)\n"
    "    return whole + (1 if ms - whole >= 0.5 else 0)\n"
)
TEST_FILE = "src/py/test_timing.py"
TEST_TEXT = "def test_fmt():\n    assert fmt(0.5) == 1\n"


def _contract(impls: list[str], rounding: list[str]) -> str:
    lines = ["[implementations]"]
    for rt in impls:
        lines += [f"[implementations.{rt}]", f'file = "{FORMATTER}"']
    lines += [
        "[output_formats.srt]",
        'rounding = "half_away_from_zero"',
        'negative_input = "clamp_to_zero_before_rounding"',
        'negative_cases = [{ ms = -1.0, timestamp = "00:00:00,000" }]',
        'rounding_cases = [{ ms = 0.5, timestamp = "00:00:00,001" }]',
        "[output_formats.srt.rounding_impl]",
    ]
    for rt in rounding:
        lines.append(
            f'{rt} = {{ file = "{FORMATTER}", idiom = "ms - whole >= 0.5", '
            f'clamp_idiom = "max(ms, 0.0)", test_file = "{TEST_FILE}" }}'
        )
    return "\n".join(lines) + "\n"


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for rel, text in ((FORMATTER, FORMATTER_TEXT), (TEST_FILE, TEST_TEXT)):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    contract = tmp_path / "docs/spec/phoneme-timing-contract.toml"
    contract.parent.mkdir(parents=True)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "CONTRACT", contract)

    def _run(impls: list[str], rounding: list[str]) -> int:
        contract.write_text(_contract(impls, rounding), encoding="utf-8")
        return gate.main()

    return _run


def test_the_gate_keeps_no_runtime_list_of_its_own() -> None:
    assert not hasattr(gate, "EXPECTED_RUNTIMES")
    assert not hasattr(gate, "LINE_COMMENT")


def test_rounding_impl_for_every_implementation_passes(run) -> None:
    assert run(["alpha", "beta"], ["alpha", "beta"]) == 0


def test_an_implementation_without_rounding_impl_fails(run, capsys) -> None:
    """A runtime the contract implements must state its SRT rounding."""
    assert run(["alpha", "beta"], ["alpha"]) != 0
    assert "beta" in capsys.readouterr().err


def test_rounding_impl_for_a_runtime_not_implemented_fails(run, capsys) -> None:
    assert run(["alpha"], ["alpha", "gamma"]) != 0
    assert "gamma" in capsys.readouterr().err


def test_zero_runtimes_fail(run, capsys) -> None:
    assert run([], []) != 0


def test_the_real_contract_passes() -> None:
    assert gate.main() == 0
