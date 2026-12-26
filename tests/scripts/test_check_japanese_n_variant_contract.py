from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# The gate imports its sibling helpers (platform_utils, contract_consumers)
# by bare name, as it does when run as scripts/<gate>.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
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
    # The runtime still has a gap row and its pua-map.js inventory file; the
    # inventory does not stand in for the classification rule.
    contract = copy.deepcopy(gate.load_contract())
    del contract["rule_sources"]["wasm"]
    monkeypatch.setattr(gate, "load_contract", lambda: contract)
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])

    assert gate.main() == 1
    assert (
        "runtime 'WASM npm (G2P)' has a 'gap' row but no [rule_sources] file"
        in capsys.readouterr().err
    )


def test_all_rule_consumers_associate_both_n_uvular_fallbacks():
    contract = gate.load_contract()
    expected = set(contract["rules"]["N_uvular"]["default_branches"])
    sources = [(contract["meta"]["canonical_source"], "python_canonical")]
    sources += [
        (path, gate.syntax_of(path)) for path in contract["rule_sources"].values()
    ]

    for rel_path, syntax in sources:
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        assert gate.extract_runtime_default_branches(source, syntax) == expected, (
            rel_path
        )


def test_n_uvular_end_fallback_drift_is_detected_for_every_consumer():
    contract = gate.load_contract()
    sources = [(contract["meta"]["canonical_source"], "python_canonical")]
    sources += [
        (path, gate.syntax_of(path)) for path in contract["rule_sources"].values()
    ]
    replacements = {
        "python_canonical": ('result[i] = "N_uvular"', 'result[i] = "N_n"'),
        "python": ('result.append("N_uvular")', 'result.append("N_n")'),
        "rust": ('None => "N_uvular"', 'None => "N_n"'),
        "csharp": ('result.Add("N_uvular")', 'result.Add("N_n")'),
        "go": ('result = append(result, "N_uvular")', 'result = append(result, "N_n")'),
        "cpp": ('tokens[i] = "N_uvular"', 'tokens[i] = "N_n"'),
        "js": ('result.push("N_uvular")', 'result.push("N_n")'),
    }

    for rel_path, syntax in sources:
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        needle, replacement = replacements[syntax]
        drifted = source.replace(needle, replacement, 1)
        assert drifted != source, rel_path
        assert gate.extract_runtime_default_branches(drifted, syntax) == {"other"}


# ---------------------------------------------------------------------------
# [[consumers]] rows and the runtimes of scripts/runtime_registry.py
# ---------------------------------------------------------------------------
# REQUIRED_RULE_SOURCES was a hand-written list of seven runtime keys: a
# runtime added to the registry was never asked for, and the list said
# nothing about whether any test reads the golden. The rows now come from the
# registry and the rule files are tied to them by path.


def _run_with(monkeypatch, capsys, mutate=None, registry_extra=None):
    contract = copy.deepcopy(gate.load_contract())
    if mutate is not None:
        mutate(contract)
    monkeypatch.setattr(gate, "load_contract", lambda: contract)
    if registry_extra is not None:
        import contract_impl_sources

        real = contract_impl_sources.read_registry

        def read_registry(root):
            runtimes, errors = real(root)
            return [*runtimes, registry_extra], errors

        monkeypatch.setattr(contract_impl_sources, "read_registry", read_registry)
    monkeypatch.setattr(sys, "argv", ["check_japanese_n_variant_contract"])
    rc = gate.main()
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def _labels(row):
    return row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]]


def _rows_of(contract, label):
    return [row for row in contract.get("consumers", []) if label in _labels(row)]


def _drop_runtime(contract, label):
    for row in list(contract.get("consumers", [])):
        if label in _labels(row):
            rest = [x for x in _labels(row) if x != label]
            if rest:
                row["runtime"] = rest
            else:
                contract["consumers"].remove(row)


def test_every_registry_runtime_has_a_row(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: _drop_runtime(c, "Swift G2P"))
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Swift G2P'" in out


def test_zero_rows_fail(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: c.pop("consumers", None))
    assert rc == 1
    assert "no [[consumers]] rows" in out


def test_covered_row_whose_test_skips_the_entry_point_fails(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "Python runtime")[0]
        assert row["status"] == "covered"
        row["entry_points"] = ["entry_point_the_test_never_calls"]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "does not call entry_point_the_test_never_calls()" in out


def test_covered_row_whose_test_skips_the_golden_fails(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "C API")[0]
        assert row["status"] == "covered"
        # A test that runs Japanese but reads a fixture with no N variant.
        row["test"] = "src/cpp/tests/test_c_api_g2p_golden.cpp"
        row["entry_points"] = ["piper_plus_g2p_phonemize"]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "does not read tests/fixtures/g2p/ja_openjtalk_runtime_ids.json" in out


def test_runtime_added_to_the_registry_fails_until_it_has_a_row(monkeypatch, capsys):
    import contract_consumers

    extra = contract_consumers.Runtime("Zig runtime", "src/zig/")
    rc, out = _run_with(monkeypatch, capsys, registry_extra=extra)
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Zig runtime'" in out


def test_rule_runtime_cannot_be_n_a(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "Go runtime")[0]
        for key in ("test", "entry_points", "literals"):
            row.pop(key, None)
        row["status"] = "n/a"
        row["reason"] = "pretend Go has no Japanese"
        contract["implementation_via"].pop("Go runtime", None)

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "runtime 'Go G2P' is n/a but holds the rule" in out
