"""``prepare_multilingual_dataset --phoneme-aliases`` (docs/spec/phoneme-alias-contract.toml).

Runs the production entry point (``prepare_multilingual_dataset.main``) on a
tiny JA+EN dataset and a tiny CML-TTS Spanish corpus. With the flag, the
Spanish word boundaries and pauses (dropped before) get the ids of ``#`` and
``_``, ``ʝ`` the id of ``j``, and the config carries the alias keys and
``phoneme_id_aliases`` with ``num_symbols`` unchanged. The expected ids come
from tests/fixtures/phoneme_aliases/cases.json (generated from the training
side), not from this tool.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from piper_plus_g2p.encode.id_maps import get_phoneme_id_map
from piper_train.tools import prepare_multilingual_dataset as pmd


pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (ROOT / "tests/fixtures/phoneme_aliases/cases.json").read_text(encoding="utf-8")
)
ES_CASE = next(c for c in FIXTURE["text_cases"] if c["language"] == "es")
ALL_MAP = get_phoneme_id_map("-".join(sorted(pmd.ALL_LANGUAGES)))
SAMPLE_RATE = 22050


def _write_wav(path: Path) -> None:
    t = np.arange(int(0.3 * SAMPLE_RATE)) / SAMPLE_RATE
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SAMPLE_RATE)


def build_inputs(root: Path, *, ja_en_config: dict | None = None, es: bool = True):
    """A JA+EN dataset (jsonl + optional config) and a CML-TTS ES corpus."""
    ja_en = root / "ja_en"
    ja_en.mkdir()
    rows = []
    for i, (lid, ids) in enumerate(((0, [1, 0, 10, 0, 2]), (1, [1, 0, 54, 0, 2]))):
        norm = ja_en / f"{i}.pt"
        spec = ja_en / f"{i}.spec.pt"
        norm.write_bytes(b"x")
        spec.write_bytes(b"x")
        rows.append(
            {
                "text": "x",
                "speaker": f"spk{i}",
                "speaker_id": i,
                "language_id": lid,
                "phoneme_ids": ids,
                "audio_norm_path": str(norm),
                "audio_spec_path": str(spec),
            }
        )
    (ja_en / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    if ja_en_config is not None:
        (ja_en / "config.json").write_text(json.dumps(ja_en_config), encoding="utf-8")
    inputs = {"ja_en": ja_en / "dataset.jsonl"}
    if es:
        cml = root / "cml_es"
        (cml / "wavs").mkdir(parents=True)
        _write_wav(cml / "wavs" / "a.wav")
        header = (
            "wav_filename|wav_filesize|transcript|transcript_wav2vec|"
            "levenshtein|duration|num_words|client_id\n"
        )
        line = f"wavs/a.wav|1|{ES_CASE['text']}|x|0|0.3|3|client1\n"
        (cml / "train.csv").write_text(header + line, encoding="utf-8")
        inputs["es"] = cml
    return inputs


def run_main(inputs: dict, out: Path, extra=()) -> Path:
    argv = [
        "prepare_multilingual_dataset",
        "--ja-en-dataset",
        str(inputs["ja_en"]),
        "--output-dir",
        str(out),
        "--sample-rate",
        str(SAMPLE_RATE),
        "--workers",
        "1",
        *(["--es-cml-tts", str(inputs["es"])] if "es" in inputs else []),
        *extra,
    ]
    old = sys.argv
    sys.argv = argv
    try:
        pmd.main()
    finally:
        sys.argv = old
    return out


def _read(out: Path):
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return config, rows


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    plain_root = tmp_path_factory.mktemp("plain")
    plain = run_main(build_inputs(plain_root), plain_root / "out")
    alias_root = tmp_path_factory.mktemp("alias")
    aliased = run_main(
        build_inputs(alias_root), alias_root / "out", extra=["--phoneme-aliases"]
    )
    return _read(plain), _read(aliased)


def _es_row(rows):
    return next(r for r in rows if r["language_id"] == pmd.LANGUAGE_ID_MAP["es"])


def test_phoneme_aliases_encode_spanish_boundaries_and_pauses(runs):
    _, (_config, rows) = runs
    row = _es_row(rows)
    assert row["phoneme_ids"] == ES_CASE["phoneme_ids"]
    ids = FIXTURE["phoneme_id_map"]
    # word boundary -> '#', ',' and '.' -> '_' (no extra pad after a pad)
    assert ids["#"][0] in row["phoneme_ids"]
    assert row["phoneme_ids"][-3:] == [ids["_"][0], ids["_"][0], ids["$"][0]]
    assert len(row["prosody_features"]) == len(row["phoneme_ids"])


def test_phoneme_aliases_written_to_config_without_changing_num_symbols(runs):
    (plain_config, _), (config, _) = runs
    aliases = config["phoneme_id_aliases"]
    assert sorted(aliases) == sorted(FIXTURE["phoneme_id_aliases"])
    for key in aliases:
        assert config["phoneme_id_map"][key] == FIXTURE["phoneme_id_map"][key]
        assert config["phoneme_id_map"][key] == config["phoneme_id_map"][aliases[key]]
    assert config["num_symbols"] == plain_config["num_symbols"] == len(ALL_MAP)
    canonical = {k: v for k, v in config["phoneme_id_map"].items() if k not in aliases}
    assert canonical == ALL_MAP


def test_without_flag_config_and_ids_are_unchanged(runs):
    (config, rows), _ = runs
    assert "phoneme_id_aliases" not in config
    assert config["phoneme_id_map"] == ALL_MAP
    assert config["num_symbols"] == len(ALL_MAP)
    # the old behaviour: space and punctuation dropped
    assert FIXTURE["phoneme_id_map"]["#"][0] not in _es_row(rows)["phoneme_ids"]


def _warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "phoneme_id_aliases" in r.getMessage()
    ]


@pytest.mark.parametrize("ja_en_config", [None, {"phoneme_id_map": ALL_MAP}])
def test_warns_when_ja_en_dataset_was_prepared_without_aliases(
    tmp_path, caplog, ja_en_config
):
    inputs = build_inputs(tmp_path, ja_en_config=ja_en_config, es=False)
    with caplog.at_level(logging.WARNING, logger="prepare_multilingual"):
        run_main(inputs, tmp_path / "out", extra=["--phoneme-aliases"])
    messages = _warnings(caplog)
    assert len(messages) == 1
    assert "phoneme_aliases remap" in messages[0]
    assert "--phoneme-aliases" in messages[0]


def test_no_warning_when_ja_en_dataset_has_aliases(tmp_path, caplog):
    config = {"phoneme_id_map": ALL_MAP, "phoneme_id_aliases": {" ": "#"}}
    inputs = build_inputs(tmp_path, ja_en_config=config, es=False)
    with caplog.at_level(logging.WARNING, logger="prepare_multilingual"):
        run_main(inputs, tmp_path / "out", extra=["--phoneme-aliases"])
    assert _warnings(caplog) == []


def test_no_warning_without_flag(tmp_path, caplog):
    inputs = build_inputs(tmp_path, es=False)
    with caplog.at_level(logging.WARNING, logger="prepare_multilingual"):
        run_main(inputs, tmp_path / "out")
    assert _warnings(caplog) == []


def test_add_prosody_features_drops_stale_aliases(tmp_path, monkeypatch):
    """add_prosody_features re-encodes every row with a fresh ``ja`` map.

    The rows no longer use the alias keys and the map no longer has them, so
    ``phoneme_id_aliases`` must not survive: a runtime refuses a config whose
    alias keys are missing from ``phoneme_id_map``.
    """
    from piper_train.tools import add_prosody_features as apf
    from piper_train.tools.phoneme_aliases import apply_to_config

    source = tmp_path / "in"
    source.mkdir()
    config = {"phoneme_id_map": get_phoneme_id_map("ja"), "num_symbols": 65}
    apply_to_config(config)
    assert config["phoneme_id_aliases"]
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (source / "dataset.jsonl").write_text(
        json.dumps({"text": "こんにちは", "phoneme_ids": [1, 2]}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "add_prosody_features",
            "--input-dataset",
            str(source / "dataset.jsonl"),
            "--output-dir",
            str(out),
            "--workers",
            "1",
        ],
    )
    apf.main()
    written = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "phoneme_id_aliases" not in written
    assert written["phoneme_id_map"] == get_phoneme_id_map("ja")
    assert written["num_symbols"] == 65


# ---------------------------------------------------------------------------
# --phoneme-alias-keys: a subset of the aliases
# ---------------------------------------------------------------------------


def _without_boundaries_and_pauses(ids, hash_id, pad_id):
    """*ids* (every alias) less the space ('#' + PAD) and punctuation (PAD PAD)."""
    out = []
    skip_pad = False
    for i in ids:
        if i == hash_id:
            skip_pad = True
            continue
        if i == pad_id and (skip_pad or (out and out[-1] == pad_id)):
            skip_pad = False
            continue
        skip_pad = False
        out.append(i)
    return out


def test_phoneme_alias_keys_encode_only_the_chosen_alias(tmp_path):
    out = run_main(
        build_inputs(tmp_path), tmp_path / "out", extra=["--phoneme-alias-keys", "ʝ"]
    )
    config, rows = _read(out)
    assert config["phoneme_id_aliases"] == {"ʝ": "j"}
    assert config["phoneme_id_map"] == {**ALL_MAP, "ʝ": ALL_MAP["j"]}
    assert config["num_symbols"] == len(ALL_MAP)
    ids = FIXTURE["phoneme_id_map"]
    row = _es_row(rows)
    assert ALL_MAP["j"][0] in row["phoneme_ids"]
    assert ids["#"][0] not in row["phoneme_ids"]
    assert row["phoneme_ids"] == _without_boundaries_and_pauses(
        ES_CASE["phoneme_ids"], ids["#"][0], ids["_"][0]
    )


@pytest.mark.parametrize("keys", [["x"], ["?"]])
def test_phoneme_alias_keys_unknown_key_is_refused(tmp_path, capsys, keys):
    inputs = build_inputs(tmp_path, es=False)
    with pytest.raises(SystemExit) as exc:
        run_main(inputs, tmp_path / "out", extra=["--phoneme-alias-keys", *keys])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert repr(keys[0]) in err
    assert "'ã'" in err
    assert not (tmp_path / "out" / "config.json").exists()


def test_no_warning_when_the_chosen_aliases_do_not_touch_ja_en(tmp_path, caplog):
    # ʝ / ã / ɥ never occur in JA+EN rows: a JA+EN dataset without aliases is fine.
    inputs = build_inputs(tmp_path, es=False)
    with caplog.at_level(logging.WARNING, logger="prepare_multilingual"):
        run_main(inputs, tmp_path / "out", extra=["--phoneme-alias-keys", "ʝ", "ã"])
    assert _warnings(caplog) == []


def test_warns_when_ja_en_dataset_has_aliases_that_were_not_chosen(tmp_path, caplog):
    # The JA+EN rows were encoded with ' ' -> '#', but the output config will
    # not list ' ': a runtime would drop the spaces the model was trained on.
    config = {"phoneme_id_map": ALL_MAP, "phoneme_id_aliases": {" ": "#"}}
    inputs = build_inputs(tmp_path, ja_en_config=config, es=False)
    with caplog.at_level(logging.WARNING, logger="prepare_multilingual"):
        run_main(inputs, tmp_path / "out", extra=["--phoneme-alias-keys", "ã"])
    messages = _warnings(caplog)
    assert len(messages) == 1
    assert "' '" in messages[0]
