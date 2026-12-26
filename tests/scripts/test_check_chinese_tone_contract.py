"""Focused regressions for the C++ Chinese tone PUA declarations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_chinese_tone_contract.py"


def _load():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_chinese_tone_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cpp_tone_declarations_are_identity_keyed(tmp_path):
    gate = _load()
    source = tmp_path / "chinese_phonemize.cpp"
    source.write_text(
        "\n".join(
            [
                "constexpr Phoneme PUA_TONE1 = 0xE047;",
                "constexpr Phoneme PUA_TONE2 = 0xE046;",
                "constexpr Phoneme PUA_TONE3 = 0xE048;",
                "constexpr Phoneme PUA_TONE4 = 0xE049;",
                "// constexpr Phoneme PUA_TONE5 = 0xE04A;",
            ]
        ),
        encoding="utf-8",
    )
    missing = gate.verify_runtime_has_symbols(
        source, list(gate.PUA_CODEPOINT_BY_SYMBOL)
    )
    assert any("tone1" in item and "E046" in item for item in missing)
    assert any("tone2" in item and "E047" in item for item in missing)
    assert any("tone5" in item and "missing" in item for item in missing)


def test_rust_token_map_is_identity_keyed(tmp_path):
    gate = _load()
    source = tmp_path / "token_map.rs"
    source.write_text(
        "\n".join(
            [
                '("tone1", 0xE047),',
                '("tone2", 0xE046),',
                '("tone3", 0xE048),',
                '("tone4", 0xE049),',
                '("tone5", 0xE04A),',
            ]
        ),
        encoding="utf-8",
    )
    missing = gate.verify_runtime_has_symbols(
        source, list(gate.PUA_CODEPOINT_BY_SYMBOL)
    )
    assert any("tone1" in item and "E047" in item for item in missing)
    assert any("tone2" in item and "E046" in item for item in missing)


def test_wasm_pua_map_is_identity_keyed(tmp_path):
    gate = _load()
    source = tmp_path / "pua-map.js"
    source.write_text(
        "\n".join(
            [
                r'tone1: "\uE047",',
                r'tone2: "\uE046",',
                r'tone3: "\uE048",',
                r'tone4: "\uE049",',
                r'tone5: "\uE04A",',
            ]
        ),
        encoding="utf-8",
    )
    missing = gate.verify_runtime_has_symbols(
        source, list(gate.PUA_CODEPOINT_BY_SYMBOL)
    )
    assert any("tone1" in item and "E047" in item for item in missing)
    assert any("tone2" in item and "E046" in item for item in missing)


# ---------------------------------------------------------------------------
# [[consumers]] rows and the runtimes of scripts/runtime_registry.py
# ---------------------------------------------------------------------------
# The gate used to check only the files of [runtime_sources]. A runtime that
# phonemizes Chinese with no test reading the golden, or a runtime added to
# the registry, passed. These hold the rows to the registry and to the files.


def _run_with(monkeypatch, capsys, mutate=None, registry_extra=None):
    import copy

    gate = _load()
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
    monkeypatch.setattr(sys, "argv", ["check_chinese_tone_contract.py"])
    rc = gate.main()
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def _rows_of(contract, label):
    return [
        row
        for row in contract.get("consumers", [])
        if label
        in (row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]])
    ]


def _drop_runtime(contract, label):
    for row in list(contract.get("consumers", [])):
        labels = (
            row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]]
        )
        if label in labels:
            rest = [x for x in labels if x != label]
            if rest:
                row["runtime"] = rest
            else:
                contract["consumers"].remove(row)


def test_contract_gate_passes(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys)
    assert rc == 0, out


def test_every_registry_runtime_has_a_row(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: _drop_runtime(c, "Go G2P"))
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Go G2P'" in out


def test_zero_rows_fail(monkeypatch, capsys):
    rc, out = _run_with(monkeypatch, capsys, lambda c: c.pop("consumers", None))
    assert rc == 1
    assert "no [[consumers]] rows" in out


def test_covered_row_whose_test_skips_the_entry_point_fails(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "Rust G2P")[0]
        assert row["status"] == "covered"
        row["entry_points"] = ["entry_point_the_test_never_calls"]

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "does not call entry_point_the_test_never_calls()" in out


def test_runtime_added_to_the_registry_fails_until_it_has_a_row(monkeypatch, capsys):
    import contract_consumers

    extra = contract_consumers.Runtime("Zig runtime", "src/zig/")
    rc, out = _run_with(monkeypatch, capsys, registry_extra=extra)
    assert rc == 1
    assert "no [[consumers]] row for runtime 'Zig runtime'" in out


def test_covered_runtime_needs_an_implementation_file_or_via(monkeypatch, capsys):
    def mutate(contract):
        assert contract["implementation_via"].pop("Go runtime")

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "runtime 'Go runtime' has a 'gap' row but no [runtime_sources] file" in out


def test_runtime_holding_the_tone_table_cannot_be_n_a(monkeypatch, capsys):
    def mutate(contract):
        row = _rows_of(contract, "C API")[0]
        assert row["runtime"] == "C API"
        for key in ("test", "entry_points", "literals"):
            row.pop(key, None)
        row["status"] = "n/a"
        row["reason"] = "pretend the C API has no Chinese"

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "runtime 'C API' is n/a but holds the rule" in out


def test_source_outside_every_runtime_fails(monkeypatch, capsys):
    def mutate(contract):
        # A real file that names every tone, so only the runtime mapping fails.
        contract["runtime_sources"]["stray"] = "scripts/check_chinese_tone_contract.py"

    rc, out = _run_with(monkeypatch, capsys, mutate)
    assert rc == 1
    assert "stray = scripts/check_chinese_tone_contract.py is under no runtime" in out
