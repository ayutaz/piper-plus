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
    missing = gate.verify_runtime_has_symbols(source, list(gate.PUA_CODEPOINT_BY_SYMBOL))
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
    missing = gate.verify_runtime_has_symbols(source, list(gate.PUA_CODEPOINT_BY_SYMBOL))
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
    missing = gate.verify_runtime_has_symbols(source, list(gate.PUA_CODEPOINT_BY_SYMBOL))
    assert any("tone1" in item and "E047" in item for item in missing)
    assert any("tone2" in item and "E046" in item for item in missing)
