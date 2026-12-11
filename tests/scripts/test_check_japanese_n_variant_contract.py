from __future__ import annotations

import copy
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


def test_missing_trigger_declaration_fails_closed(monkeypatch, capsys):
    contract = copy.deepcopy(gate.load_contract())
    del contract["rules"]["N_n"]["trigger_phonemes"]
    monkeypatch.setattr(gate, "load_contract", lambda: contract)
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])

    assert gate.main() == 1
    assert "rules.N_n" in capsys.readouterr().err


def test_empty_and_duplicate_trigger_lists_fail_closed(monkeypatch, capsys):
    contract = copy.deepcopy(gate.load_contract())
    contract["rules"]["N_m"]["trigger_phonemes"] = []
    contract["rules"]["N_ng"]["trigger_phonemes"] = ["k", "k"]
    contract["rule_sources"]["cpp"] = ""
    monkeypatch.setattr(gate, "load_contract", lambda: contract)
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])

    assert gate.main() == 1
    output = capsys.readouterr().err
    assert "N_m" in output
    assert "N_ng" in output
    assert "rule_sources" in output


def test_missing_rule_source_fails_closed(monkeypatch, capsys):
    contract = copy.deepcopy(gate.load_contract())
    del contract["rule_sources"]["wasm"]
    monkeypatch.setattr(gate, "load_contract", lambda: contract)
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])

    assert gate.main() == 1
    assert "[rule_sources].wasm" in capsys.readouterr().err


def test_all_rule_consumers_associate_both_n_uvular_fallbacks():
    contract = gate.load_contract()
    expected = set(contract["rules"]["N_uvular"]["default_branches"])
    sources = {"python_canonical": contract["meta"]["canonical_source"]}
    sources.update(contract["rule_sources"])

    for runtime_label, rel_path in sources.items():
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        assert gate.extract_runtime_default_branches(source, runtime_label) == expected


def test_n_uvular_end_fallback_drift_is_detected_for_every_consumer():
    contract = gate.load_contract()
    sources = {"python_canonical": contract["meta"]["canonical_source"]}
    sources.update(contract["rule_sources"])
    replacements = {
        "python_canonical": ('result[i] = "N_uvular"', 'result[i] = "N_n"'),
        "python_runtime": ('result.append("N_uvular")', 'result.append("N_n")'),
        "rust": ('None => "N_uvular"', 'None => "N_n"'),
        "rust_core": ('None => "N_uvular"', 'None => "N_n"'),
        "csharp": ('result.Add("N_uvular")', 'result.Add("N_n")'),
        "go": ('result = append(result, "N_uvular")', 'result = append(result, "N_n")'),
        "cpp": ('tokens[i] = "N_uvular"', 'tokens[i] = "N_n"'),
        "wasm": ('result.push("N_uvular")', 'result.push("N_n")'),
    }

    for runtime_label, rel_path in sources.items():
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        needle, replacement = replacements[runtime_label]
        drifted = source.replace(needle, replacement, 1)
        assert drifted != source, runtime_label
        assert gate.extract_runtime_default_branches(drifted, runtime_label) == {"other"}
