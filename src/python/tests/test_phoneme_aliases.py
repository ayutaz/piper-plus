"""Tests for piper_train.tools.phoneme_aliases (contract docs/spec/phoneme-alias-contract.toml).

Tokens the phoneme table lacks (word-boundary space, punctuation, pt ``ã``,
es ``ʝ``, fr ``ɥ``) are mapped onto symbols already in the table, so
``num_symbols`` (and the embedding size) does not change. Expected ids come
from tests/fixtures/phoneme_aliases/cases.json, generated from the training
side by scripts/build_phoneme_alias_fixture.py.
"""

import copy
import json
from pathlib import Path

import pytest

from piper_plus_g2p.base import ProsodyInfo
from piper_plus_g2p.encode.encoder import PiperEncoder
from piper_plus_g2p.encode.id_maps import get_phoneme_id_map
from piper_plus_g2p.encode.pua import map_token
from piper_train.tools.phoneme_aliases import (
    ALIASES,
    CONFIG_KEY,
    AliasSelectionError,
    alias_table,
    apply_to_config,
    extend_id_map,
    main,
    remap_row,
    select_aliases,
)


pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (ROOT / "tests/fixtures/phoneme_aliases/cases.json").read_text(encoding="utf-8")
)
ZS_V1_CONFIG = ROOT / "huggingface-space/zs-v1/base.onnx.json"
LEGACY_CONFIG = ROOT / "test/models/multilingual-test-medium.onnx.json"

ID_MAP = get_phoneme_id_map("ja-en-zh-es-fr-pt")
NASAL_A = "\u0250\u0303"  # ɐ̃ (two code points; PUA in the built-in table)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _distinct_ids(id_map: dict) -> set[int]:
    return {i for ids in id_map.values() for i in ids}


def _ids(*tokens):
    return [ID_MAP[map_token(t)][0] for t in tokens]


def _row(phonemes, phoneme_ids, prosody, language_id=1):
    return {
        "text": "x",
        "language_id": language_id,
        "phonemes": phonemes,
        "phoneme_ids": phoneme_ids,
        "prosody_features": prosody,
    }


P = {"a1": 0, "a2": 0, "a3": 1}
Q = {"a1": 0, "a2": 2, "a3": 2}


def _old_row():
    # tokens: a ␠ b ,   -> ' ' and ',' dropped by the table without aliases
    bos, pad, eos = _ids("^", "_", "$")
    a, b = _ids("ə", "b")
    ids = [bos, pad, a, pad, b, pad, eos]
    pros = [None, None, P, None, Q, None, None]
    return _row(["ə", " ", "b", ","], ids, pros)


def _alias_map():
    return extend_id_map(ID_MAP)[0]


# ---------------------------------------------------------------------------
# extend_id_map / alias_table
# ---------------------------------------------------------------------------


def test_extend_id_map_keeps_symbol_count_and_maps_to_existing_ids():
    ext, table = extend_id_map(ID_MAP)
    assert _distinct_ids(ext) == _distinct_ids(ID_MAP)
    for k, v in ID_MAP.items():
        assert ext[k] == v
    assert ext[" "] == ID_MAP["#"]
    assert ext[","] == ID_MAP["_"]
    assert ext["ã"] == ID_MAP[map_token(NASAL_A)]
    assert ext["ʝ"] == ID_MAP["j"]
    assert ext["ɥ"] == ID_MAP["y"]
    assert all(len(k) == 1 for k in ext)
    assert set(table) == {map_token(raw) for raw in ALIASES}
    for key, canonical in table.items():
        assert ext[key] == ID_MAP[canonical]


def test_extend_id_map_does_not_modify_its_input():
    before = copy.deepcopy(ID_MAP)
    extend_id_map(ID_MAP)
    assert before == ID_MAP


def test_aliases_only_cover_tokens_missing_from_builtin_table():
    for raw in ALIASES:
        assert map_token(raw) not in ID_MAP


def test_question_mark_is_not_an_alias():
    assert "?" not in ALIASES
    assert "?" not in alias_table(ID_MAP)


def test_token_with_its_own_id_is_not_aliased_legacy_173():
    config = _load(LEGACY_CONFIG)
    assert config["num_symbols"] == 173
    id_map = config["phoneme_id_map"]
    assert alias_table(id_map) == {}
    before = copy.deepcopy(config)
    table = apply_to_config(config)
    assert table == {}
    assert config["phoneme_id_map"] == before["phoneme_id_map"]
    assert config["num_symbols"] == before["num_symbols"]


def test_table_without_canonical_key_skips_the_alias_japanese():
    ja_map = get_phoneme_id_map("ja")
    table = alias_table(ja_map)
    assert "ã" not in table
    ext, _ = extend_id_map(ja_map)
    assert "ã" not in ext
    assert _distinct_ids(ext) == _distinct_ids(ja_map)
    # aliases whose canonical key the table does have still apply
    assert table[" "] == "#"
    assert table[","] == "_"


@pytest.mark.parametrize("source", ["zs-v1", "builtin"])
def test_nasal_a_gets_the_id_of_its_ipa_in_both_spellings(source):
    if source == "zs-v1":
        id_map = _load(ZS_V1_CONFIG)["phoneme_id_map"]
        canonical = NASAL_A  # stored as two code points
        assert NASAL_A in id_map
        assert map_token(NASAL_A) not in id_map
    else:
        id_map = ID_MAP
        canonical = map_token(NASAL_A)  # stored as its PUA code point
        assert canonical in id_map
        assert NASAL_A not in id_map
    ext, table = extend_id_map(id_map)
    assert table["ã"] == canonical
    assert ext["ã"] == id_map[canonical]


# ---------------------------------------------------------------------------
# apply_to_config
# ---------------------------------------------------------------------------


def test_apply_to_config_keeps_num_symbols_and_ids():
    config = _load(ZS_V1_CONFIG)
    num_symbols = config["num_symbols"]
    ids = _distinct_ids(config["phoneme_id_map"])
    table = apply_to_config(config)
    assert config["num_symbols"] == num_symbols
    assert _distinct_ids(config["phoneme_id_map"]) == ids
    assert config[CONFIG_KEY] == table
    for key, canonical in table.items():
        assert config["phoneme_id_map"][key] == config["phoneme_id_map"][canonical]


def test_apply_to_config_twice_is_a_no_op():
    config = _load(ZS_V1_CONFIG)
    first_table = apply_to_config(config)
    once = copy.deepcopy(config)
    second_table = apply_to_config(config)
    assert config == once
    assert second_table == first_table


def test_apply_to_config_writes_num_symbols_when_missing():
    config = {"phoneme_id_map": copy.deepcopy(ID_MAP)}
    apply_to_config(config)
    assert config["num_symbols"] == max(_distinct_ids(ID_MAP)) + 1
    assert config["num_symbols"] == len(ID_MAP)


def test_apply_to_config_matches_fixture():
    config = _load(ROOT / FIXTURE["base_config"])
    table = apply_to_config(config)
    assert table == FIXTURE["phoneme_id_aliases"]
    assert config[CONFIG_KEY] == FIXTURE["phoneme_id_aliases"]
    assert config["phoneme_id_map"] == FIXTURE["phoneme_id_map"]
    assert config["num_symbols"] == FIXTURE["num_symbols"]
    assert sorted(table) == FIXTURE["phoneme_silence_aliases"]


# ---------------------------------------------------------------------------
# Encoding (fixture)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", FIXTURE["token_cases"], ids=[c["name"] for c in FIXTURE["token_cases"]]
)
def test_token_cases_encode_like_fixture(case):
    encoder = PiperEncoder(FIXTURE["phoneme_id_map"])
    assert encoder.encode(case["tokens"]) == case["phoneme_ids"]


def test_aliased_tokens_are_dropped_without_aliases():
    # The reason for the aliases: the table alone drops the space and comma.
    config = _load(ROOT / FIXTURE["base_config"])
    case = next(
        c for c in FIXTURE["token_cases"] if c["name"] == "word_boundary_and_comma"
    )
    plain = PiperEncoder(config["phoneme_id_map"]).encode(case["tokens"])
    assert plain != case["phoneme_ids"]
    assert len(plain) < len(case["phoneme_ids"])


def test_reverse_map_skips_alias_keys_like_fixture():
    id_map = FIXTURE["phoneme_id_map"]
    aliases = FIXTURE["phoneme_id_aliases"]
    reverse: dict[str, str] = {}
    for key in sorted(id_map):
        if key in aliases:
            continue
        for i in id_map[key]:
            reverse.setdefault(str(i), key)
    for i, name in FIXTURE["reverse_map_collisions"].items():
        assert reverse[i] == name
    # without skipping, an alias sorts first for some ids (e.g. ' ' for '#')
    naive: dict[str, str] = {}
    for key in sorted(id_map):
        for i in id_map[key]:
            naive.setdefault(str(i), key)
    assert any(
        naive[i] != name for i, name in FIXTURE["reverse_map_collisions"].items()
    )


# ---------------------------------------------------------------------------
# remap_row
# ---------------------------------------------------------------------------


def test_remap_with_original_map_is_identity():
    row = _old_row()
    assert remap_row(copy.deepcopy(row), ID_MAP, ID_MAP) == row


def test_remap_inserts_boundary_and_pause_with_null_prosody():
    out = remap_row(_old_row(), ID_MAP, _alias_map())
    bos, pad, eos, hsh = _ids("^", "_", "$", "#")
    a, b = _ids("ə", "b")
    assert out["phoneme_ids"] == [bos, pad, a, pad, hsh, pad, b, pad, pad, eos]
    assert out["prosody_features"] == [
        None,
        None,
        P,
        None,
        None,
        None,
        Q,
        None,
        None,
        None,
    ]


def test_remap_matches_encoder_with_alias_map():
    row = _old_row()
    out = remap_row(row, ID_MAP, _alias_map())
    assert out["phoneme_ids"] == PiperEncoder(_alias_map()).encode(row["phonemes"])


def test_remap_keeps_final_question_mark_as_eos():
    # Rows ending in '?' use it as the EOS: no pad after it and no '$'
    bos, pad, q, hsh = _ids("^", "_", "?", "#")
    a, b = _ids("ə", "b")
    row = _row(
        ["ə", " ", "b", "?"],
        [bos, pad, a, pad, b, pad, q],
        [None, None, P, None, Q, None, None],
    )
    out = remap_row(row, ID_MAP, _alias_map())
    assert out["phoneme_ids"] == [bos, pad, a, pad, hsh, pad, b, pad, q]
    assert out["prosody_features"] == [None, None, P, None, None, None, Q, None, None]


PI = ProsodyInfo(a1=0, a2=0, a3=1)
QI = ProsodyInfo(a1=0, a2=2, a3=2)


def _encode_row(phonemes, pros, id_map, eos="$"):
    ids, out_pros = PiperEncoder(id_map).encode_with_prosody(
        phonemes, pros, eos_token=eos
    )
    return ids, PiperEncoder.prosody_to_dicts(out_pros)


@pytest.mark.parametrize("eos", ["?", "?!", "?.", "?~"])
def test_remap_keeps_an_eos_the_stored_phonemes_lack(eos):
    # The multilingual preprocess strips the EOS marker from the stored
    # phonemes and only passes it to the encoder as its EOS.
    phonemes = ["ə", " ", "b", ","]
    pros = [PI, None, QI, None]
    old_ids, old_pros = _encode_row(phonemes, pros, ID_MAP, eos)
    out = remap_row(_row(phonemes, old_ids, old_pros), ID_MAP, _alias_map())
    new_ids, new_pros = _encode_row(phonemes, pros, _alias_map(), eos)
    assert out["phoneme_ids"] == new_ids
    # Only '?' is a key of the id map: the encoder looks the EOS up before
    # the PUA mapping, so '?!', '?.' and '?~' rows end with '$' (#1147).
    assert out["phoneme_ids"][-1] == ID_MAP["?" if eos == "?" else "$"][0]
    assert out["prosody_features"] == new_pros


@pytest.mark.filterwarnings("ignore:Unknown multi-character token")
@pytest.mark.parametrize("eos", ["$", "?"])
def test_remap_encodes_a_token_without_pua_letter_by_letter(eos):
    # ja 'fy' has no PUA symbol: the encoder gives one id per letter, each
    # with the prosody of the token.
    phonemes = ["fy", "ə", " ", "b"]
    pros = [PI, QI, None, PI]
    old_ids, old_pros = _encode_row(phonemes, pros, ID_MAP, eos)
    f, y = _ids("f", "y")
    assert old_ids[2:5] == [f, ID_MAP["_"][0], y]
    out = remap_row(_row(phonemes, old_ids, old_pros, 0), ID_MAP, _alias_map())
    new_ids, new_pros = _encode_row(phonemes, pros, _alias_map(), eos)
    assert out["phoneme_ids"] == new_ids
    assert out["prosody_features"] == new_pros


def test_remap_row_without_prosody_key_does_not_add_it():
    row = _old_row()
    del row["prosody_features"]
    out = remap_row(row, ID_MAP, _alias_map())
    assert "prosody_features" not in out


def test_japanese_row_without_phonemes_is_untouched():
    row = _row([], [1, 0, 20, 0, 2], [None, None, P, None, None], language_id=0)
    assert remap_row(copy.deepcopy(row), ID_MAP, _alias_map()) == row


def test_remap_rejects_rows_that_do_not_match_the_original_map():
    row = _old_row()
    row["phoneme_ids"] = row["phoneme_ids"][:-2] + row["phoneme_ids"][-1:]
    with pytest.raises(ValueError):
        remap_row(row, ID_MAP, _alias_map())


# ---------------------------------------------------------------------------
# remap CLI
# ---------------------------------------------------------------------------


def _write_dataset(tmp_path, config):
    jsonl = tmp_path / "dataset.jsonl"
    cfg = tmp_path / "config.json"
    rows = [_old_row(), _row([], [1, 0, 20, 0, 2], [None] * 5, language_id=0)]
    jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    cfg.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return jsonl, cfg, rows


def test_remap_cli_writes_dataset_config_and_report(tmp_path, capsys):
    config = {"phoneme_id_map": copy.deepcopy(ID_MAP), "num_symbols": len(ID_MAP)}
    jsonl, cfg, rows = _write_dataset(tmp_path, config)
    out_jsonl = tmp_path / "out" / "dataset.jsonl"
    out_jsonl.parent.mkdir()
    out_cfg = tmp_path / "out" / "config.json"
    report = tmp_path / "out" / "report.json"
    rc = main(
        [
            "remap",
            "--jsonl",
            str(jsonl),
            "--config",
            str(cfg),
            "--out-jsonl",
            str(out_jsonl),
            "--out-config",
            str(out_cfg),
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    out_rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert out_rows[0] == remap_row(rows[0], ID_MAP, _alias_map())
    assert out_rows[1] == rows[1]
    new_config = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert new_config["num_symbols"] == len(ID_MAP)
    assert new_config[CONFIG_KEY] == alias_table(ID_MAP)
    assert new_config["phoneme_id_map"] == _alias_map()
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["rows"] == {"1": 1, "0": 1}
    assert rep["changed"] == {"1": 1}
    assert rep["num_symbols"] == len(ID_MAP)
    assert rep["distinct_ids"] == len(_distinct_ids(ID_MAP))
    assert rep["aliases"] == alias_table(ID_MAP)
    assert json.loads(capsys.readouterr().out) == rep


def test_remap_cli_refuses_config_that_already_has_aliases(tmp_path, capsys):
    config = {"phoneme_id_map": copy.deepcopy(ID_MAP), "num_symbols": len(ID_MAP)}
    apply_to_config(config)
    jsonl, cfg, _ = _write_dataset(tmp_path, config)
    out_jsonl = tmp_path / "out.jsonl"
    out_cfg = tmp_path / "out.json"
    rc = main(
        [
            "remap",
            "--jsonl",
            str(jsonl),
            "--config",
            str(cfg),
            "--out-jsonl",
            str(out_jsonl),
            "--out-config",
            str(out_cfg),
        ]
    )
    assert rc == 2
    assert CONFIG_KEY in capsys.readouterr().err
    assert not out_jsonl.exists()
    assert not out_cfg.exists()


# ---------------------------------------------------------------------------
# Selecting a subset of the aliases (keys=...)
# ---------------------------------------------------------------------------
#
# A fine-tune of the public zs-v1 base that adds Portuguese wants ``ã`` -> ``ɐ̃``
# only: the space and punctuation aliases would change the ids of the other
# five languages' rows. keys=None keeps the whole table (the default above).


def test_select_aliases_returns_the_chosen_raw_keys_in_table_order():
    assert select_aliases(["ɥ", "ã"]) == {"ã": NASAL_A, "ɥ": "y"}
    assert select_aliases([" "]) == {" ": "#"}
    assert select_aliases(None) == ALIASES


def test_select_aliases_accepts_the_decomposed_spelling():
    # macOS terminals and some editors hand over 'a' + combining tilde.
    assert select_aliases(["a\u0303"]) == {"ã": NASAL_A}


def test_select_aliases_accepts_the_mapped_key():
    assert select_aliases([map_token("ã")]) == {"ã": NASAL_A}


@pytest.mark.parametrize("keys", [["x"], ["ã", "?"], [NASAL_A]])
def test_select_aliases_refuses_an_unknown_key_and_lists_the_known_ones(keys):
    with pytest.raises(AliasSelectionError) as exc:
        select_aliases(keys)
    message = str(exc.value)
    for raw in ALIASES:
        assert repr(raw) in message


def test_select_aliases_refuses_an_empty_selection():
    with pytest.raises(AliasSelectionError):
        select_aliases([])


def test_alias_table_with_keys_has_only_the_chosen_aliases():
    assert alias_table(ID_MAP, keys=["ã"]) == {"ã": map_token(NASAL_A)}
    ext, table = extend_id_map(ID_MAP, keys=["ã", ","])
    assert table == {",": "_", "ã": map_token(NASAL_A)}
    assert set(ext) == set(ID_MAP) | {",", "ã"}
    assert ext["ã"] == ID_MAP[map_token(NASAL_A)]
    assert _distinct_ids(ext) == _distinct_ids(ID_MAP)


def test_alias_table_with_keys_refuses_a_key_the_table_already_has():
    # The legacy 173-key table gives ' ' its own id: the default skips it,
    # an explicit choice must not be dropped silently.
    id_map = _load(LEGACY_CONFIG)["phoneme_id_map"]
    with pytest.raises(AliasSelectionError, match="already"):
        alias_table(id_map, keys=[" "])


def test_alias_table_with_keys_refuses_a_missing_canonical_key():
    # The Japanese table has no ɐ̃.
    with pytest.raises(AliasSelectionError, match="ɐ̃"):
        alias_table(get_phoneme_id_map("ja"), keys=["ã"])
    # The default still skips it, as before.
    assert "ã" not in alias_table(get_phoneme_id_map("ja"))


def test_apply_to_config_with_keys_on_zs_v1_adds_nasal_a_only():
    config = _load(ZS_V1_CONFIG)
    before = copy.deepcopy(config)
    table = apply_to_config(config, keys=["ã"])
    assert table == {"ã": NASAL_A}
    assert config[CONFIG_KEY] == {"ã": NASAL_A}
    assert config["num_symbols"] == before["num_symbols"]
    assert config["phoneme_id_map"] == {
        **before["phoneme_id_map"],
        "ã": before["phoneme_id_map"][NASAL_A],
    }
    # Applying the same selection again is a no-op.
    once = copy.deepcopy(config)
    assert apply_to_config(config, keys=["ã"]) == table
    assert config == once


def _check_contract_config(config):
    """The [config] rules of docs/spec/phoneme-alias-contract.toml."""
    id_map, aliases = config["phoneme_id_map"], config[CONFIG_KEY]
    for key, canonical in aliases.items():
        assert isinstance(key, str) and isinstance(canonical, str)
        assert key in id_map and canonical in id_map
        assert id_map[key] == id_map[canonical]
        assert canonical not in aliases


@pytest.mark.parametrize("keys", [["ã"], [" ", "ɥ"], None])
def test_selected_config_meets_the_contract(keys):
    config = {"phoneme_id_map": copy.deepcopy(ID_MAP), "num_symbols": len(ID_MAP)}
    apply_to_config(config, keys=keys)
    _check_contract_config(config)


def test_remap_cli_keys_adds_only_the_chosen_aliases(tmp_path, capsys):
    config = {"phoneme_id_map": copy.deepcopy(ID_MAP), "num_symbols": len(ID_MAP)}
    jsonl, cfg, rows = _write_dataset(tmp_path, config)
    out_jsonl = tmp_path / "out.jsonl"
    out_cfg = tmp_path / "out.json"
    rc = main(
        [
            "remap",
            "--jsonl",
            str(jsonl),
            "--config",
            str(cfg),
            "--out-jsonl",
            str(out_jsonl),
            "--out-config",
            str(out_cfg),
            "--keys",
            ",",
        ]
    )
    assert rc == 0
    new_config = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert new_config[CONFIG_KEY] == {",": "_"}
    _check_contract_config(new_config)
    out_rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line
    ]
    # ' ' stays dropped, ',' becomes the pause: ... b PAD PAD(,) EOS
    bos, pad, eos = _ids("^", "_", "$")
    a, b = _ids("ə", "b")
    assert out_rows[0]["phoneme_ids"] == [bos, pad, a, pad, b, pad, pad, eos]
    assert out_rows[1] == rows[1]
    assert json.loads(capsys.readouterr().out)["aliases"] == {",": "_"}


@pytest.mark.parametrize(
    ("keys", "fragment"),
    [(["x"], "'x'"), (["ã"], "ɐ̃")],
    ids=["unknown", "no-canonical"],
)
def test_remap_cli_keys_refuses_bad_keys_without_writing(
    tmp_path, capsys, keys, fragment
):
    config = {
        "phoneme_id_map": get_phoneme_id_map("ja"),
        "num_symbols": len(get_phoneme_id_map("ja")),
    }
    jsonl, cfg, _ = _write_dataset(tmp_path, config)
    out_jsonl = tmp_path / "out.jsonl"
    out_cfg = tmp_path / "out.json"
    rc = main(
        [
            "remap",
            "--jsonl",
            str(jsonl),
            "--config",
            str(cfg),
            "--out-jsonl",
            str(out_jsonl),
            "--out-config",
            str(out_cfg),
            "--keys",
            *keys,
        ]
    )
    assert rc == 2
    assert fragment in capsys.readouterr().err
    assert not out_jsonl.exists()
    assert not out_cfg.exists()
