from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_japanese_n_variant_contract as gate


ROOT = Path(__file__).resolve().parents[2]


def test_rule_consumers_match_contract(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])
    assert gate.main() == 0


def test_rust_n_variant_branch_drift_is_detected(tmp_path, capsys):
    source = (ROOT / "src/rust/piper-plus-g2p/src/japanese.rs").read_text(
        encoding="utf-8"
    )
    drifted = source.replace(
        'Some(ph) if ALVEOLAR.contains(ph) => "N_n"',
        'Some(ph) if ALVEOLAR.contains(ph) => "N_uvular"',
        1,
    )
    assert drifted != source
    # Exercise the extractor directly so this regression remains package-free
    # and focused; the gate's real source mapping is covered by the first test.
    actual = gate.extract_runtime_trigger_phonemes(drifted)
    expected = gate.load_contract()["rules"]["N_n"]["trigger_phonemes"]
    assert actual.get("N_n") != expected
    assert actual.get("N_uvular") != expected
    capsys.readouterr()
