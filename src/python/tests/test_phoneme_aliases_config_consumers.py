"""Configs with phoneme aliases through the training-side config tools.

Contract: docs/spec/phoneme-alias-contract.toml ``[config]``. The alias keys
are ordinary ``phoneme_id_map`` keys, and ``phoneme_id_aliases`` names each
alias's canonical key as written in the map. Expected values come from the
fixture (tests/fixtures/phoneme_aliases/cases.json), generated from the
training side.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_train.infer_onnx import _load_config, text_to_phoneme_ids_and_prosody
from piper_train.ort_utils import config_num_symbols
from piper_train.tools.phoneme_aliases import apply_to_config
from piper_train.update_model_config import update_phoneme_id_map


pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (ROOT / "tests/fixtures/phoneme_aliases/cases.json").read_text(encoding="utf-8")
)
ZS_V1_CONFIG = ROOT / FIXTURE["base_config"]


def _zs_v1_with_aliases() -> dict:
    config = json.loads(ZS_V1_CONFIG.read_text(encoding="utf-8"))
    apply_to_config(config)
    return config


def _assert_aliases_resolve(config: dict) -> None:
    id_map = config["phoneme_id_map"]
    aliases = config["phoneme_id_aliases"]
    assert set(aliases) == set(FIXTURE["phoneme_id_aliases"])
    for alias, canonical in aliases.items():
        assert alias in id_map, alias
        assert canonical in id_map, (alias, canonical)
        assert id_map[alias] == id_map[canonical], alias
        assert id_map[alias] == FIXTURE["phoneme_id_map"][alias], alias


def _assert_text_cases(config: dict) -> None:
    for case in FIXTURE["text_cases"]:
        ids, _ = text_to_phoneme_ids_and_prosody(
            case["text"],
            config["phoneme_id_map"],
            language=case["language"],
            language_id_map=config.get("language_id_map"),
            phoneme_type=config.get("phoneme_type"),
        )
        assert list(ids) == case["phoneme_ids"], case


def test_fixture_config_starts_with_a_two_code_point_canonical_key():
    # The case update_model_config has to follow: the zs-v1 config writes
    # ɐ̃ as two code points, and ã is its alias.
    config = _zs_v1_with_aliases()
    assert config["phoneme_id_aliases"]["\u00e3"] == "\u0250\u0303"


def test_update_phoneme_id_map_rewrites_alias_canonical_keys():
    config = _zs_v1_with_aliases()
    assert update_phoneme_id_map(config, strict=True) is True
    assert all(len(key) == 1 for key in config["phoneme_id_map"])
    assert all(
        len(key) == 1 and len(value) == 1
        for key, value in config["phoneme_id_aliases"].items()
    )
    _assert_aliases_resolve(config)
    assert config["num_symbols"] == FIXTURE["num_symbols"]
    _assert_text_cases(config)


def test_update_phoneme_id_map_without_aliases_writes_no_alias_key():
    config = json.loads(ZS_V1_CONFIG.read_text(encoding="utf-8"))
    update_phoneme_id_map(config, strict=True)
    assert "phoneme_id_aliases" not in config


def test_update_model_config_cli_keeps_aliases_valid(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx.json"
    path.write_text(
        json.dumps(_zs_v1_with_aliases(), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr("sys.argv", ["update_model_config", "--no-backup", str(path)])
    from piper_train.update_model_config import main

    assert main() == 0
    config = _load_config(path)
    _assert_aliases_resolve(config)
    _assert_text_cases(config)


def test_infer_onnx_loads_aliased_config(tmp_path):
    path = tmp_path / "model.onnx.json"
    path.write_text(
        json.dumps(_zs_v1_with_aliases(), ensure_ascii=False), encoding="utf-8"
    )
    config = _load_config(path)
    assert config["phoneme_id_aliases"] == FIXTURE["phoneme_id_aliases"]
    assert config["phoneme_id_map"] == FIXTURE["phoneme_id_map"]
    assert config_num_symbols(config) == FIXTURE["num_symbols"]
    _assert_text_cases(config)


def test_config_num_symbols_counts_ids_not_keys():
    config = {
        "phoneme_id_map": FIXTURE["phoneme_id_map"],
        "phoneme_id_aliases": FIXTURE["phoneme_id_aliases"],
    }
    assert len(config["phoneme_id_map"]) > FIXTURE["num_symbols"]
    assert config_num_symbols(config) == FIXTURE["num_symbols"]
