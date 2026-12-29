import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/prepare_single_speaker_finetune.py"
)
spec = importlib.util.spec_from_file_location("prepare_ft", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


# ``^ _ a _ $``: preprocess puts a pad between phonemes for a multilingual
# (or bilingual) dataset; the base is trained and synthesized that way.
PADDED_IDS = (1, 0, 3, 0, 2)
SIX_LANGUAGES = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}


def inputs(tmp_path, ids=PADDED_IDS, language_id=0):
    source = tmp_path / "prepared"
    source.mkdir()
    source_config = {
        "num_speakers": 1,
        "language_id_map": {"ja": 0, "en": 1},
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3], "b": [4]},
    }
    base = {
        **source_config,
        "num_speakers": 571,
        "num_symbols": 5,
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [4], "b": [3]},
        "language_id_map": {"en": 0, "ja": 1},
        "speaker_id_map": {},
    }
    (source / "config.json").write_text(json.dumps(source_config), encoding="utf-8")
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    entry = {
        "phoneme_ids": list(ids),
        "prosody_features": [None] * len(ids),
        "language_id": language_id,
        "audio_norm_path": "audio.pt",
        "audio_spec_path": "audio.spec.pt",
    }
    (source / "dataset.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    for name in ["audio.pt", "audio.spec.pt"]:
        (source / name).write_bytes(b"cached audio")
    return source, tmp_path / "base.json", tmp_path / "result"


def test_preserves_phoneme_and_language_identity_despite_equal_vocab_size(tmp_path):
    source, base, output = inputs(tmp_path)
    module.prepare(source, base, output)
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    assert result["phoneme_ids"] == [1, 0, 4, 0, 2]
    assert result["language_id"] == 1
    assert result["prosody_features"] == [None] * 5
    assert Path(result["audio_norm_path"]) == source / "audio.pt"
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["num_speakers"] == 1
    assert config["phoneme_id_map"]["a"] == [4]


def test_rejects_untrained_token_without_creating_output(tmp_path):
    source, base, output = inputs(tmp_path, ids=(4,))
    config = json.loads(base.read_text(encoding="utf-8"))
    config["phoneme_id_map"].pop("b")
    base.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="b"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_rejects_missing_audio_before_writing_dataset(tmp_path):
    source, base, output = inputs(tmp_path)
    (source / "audio.spec.pt").unlink()
    with pytest.raises(ValueError, match=r"audio\.spec\.pt"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_does_not_overwrite_existing_prepared_dataset(tmp_path):
    source, base, output = inputs(tmp_path)
    output.mkdir()
    with pytest.raises(FileExistsError):
        module.prepare(source, base, output)


def test_accepts_preprocessor_cache_paths_relative_to_working_directory(
    tmp_path, monkeypatch
):
    source, base, output = inputs(tmp_path)
    entry = json.loads((source / "dataset.jsonl").read_text(encoding="utf-8"))
    entry["audio_norm_path"] = "prepared/audio.pt"
    entry["audio_spec_path"] = "prepared/audio.spec.pt"
    (source / "dataset.jsonl").write_text(json.dumps(entry), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    module.prepare(source, base, output)
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    assert Path(result["audio_norm_path"]) == source / "audio.pt"
    assert Path(result["audio_spec_path"]) == source / "audio.spec.pt"


def test_rejects_ambiguous_cache_locations(tmp_path, monkeypatch):
    source, base, output = inputs(tmp_path)
    entry = json.loads((source / "dataset.jsonl").read_text(encoding="utf-8"))
    entry["audio_norm_path"] = "prepared/audio.pt"
    (source / "dataset.jsonl").write_text(json.dumps(entry), encoding="utf-8")
    duplicate = source / "prepared"
    duplicate.mkdir()
    (duplicate / "audio.pt").write_bytes(b"different audio")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="ambiguous cache"):
        module.prepare(source, base, output)
    assert not output.exists()


@pytest.mark.parametrize("side", ["source", "base"])
@pytest.mark.parametrize("legacy", ["espeak", "text"])
def test_rejects_legacy_phoneme_sets_without_creating_output(tmp_path, side, legacy):
    """eSpeak/codepoint tokens must not be remapped onto native IDs (#995).

    Both sides use the same token strings here, so the remap would otherwise
    succeed silently.
    """
    source, base, output = inputs(tmp_path)
    path = source / "config.json" if side == "source" else base
    config = json.loads(path.read_text(encoding="utf-8"))
    config["phoneme_type"] = legacy
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=legacy):
        module.prepare(source, base, output)
    assert not output.exists()


def _edit(path, **changes):
    config = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    path.write_text(json.dumps(config), encoding="utf-8")


def _openjtalk_dataset(tmp_path):
    """What ``preprocess --language ja`` writes: no pad, no language map."""
    source, base, output = inputs(tmp_path, ids=(1, 3, 4, 2), language_id=None)
    _edit(source / "config.json", phoneme_type="openjtalk", language_id_map=None)
    _edit(base, phoneme_type="multilingual", language_id_map=SIX_LANGUAGES)
    return source, base, output


def test_rejects_openjtalk_dataset_for_a_multilingual_base(tmp_path):
    """``--language ja`` data has no pad; the multilingual base expects one.

    Training it would teach the model ID sequences the runtime never sends
    (the runtime pads multilingual input), so the result is silently broken.
    """
    source, base, output = _openjtalk_dataset(tmp_path)
    with pytest.raises(ValueError, match="openjtalk") as error:
        module.prepare(source, base, output)
    assert "--language ja-en-zh-es-fr-pt" in str(error.value)
    assert not output.exists()


def test_rejects_padded_dataset_for_an_openjtalk_base(tmp_path):
    source, base, output = inputs(tmp_path)
    _edit(source / "config.json", phoneme_type="multilingual")
    _edit(base, phoneme_type="openjtalk")
    with pytest.raises(ValueError, match="openjtalk"):
        module.prepare(source, base, output)
    assert not output.exists()


@pytest.mark.parametrize("phoneme_type", ["multilingual", None])
def test_rejects_unpadded_ids_for_a_padded_base(tmp_path, phoneme_type):
    """The IDs themselves must have the base's pad layout.

    A config without ``phoneme_type`` is read as multilingual, as the runtime
    reads it.
    """
    source, base, output = inputs(tmp_path, ids=(1, 3, 4, 2))
    _edit(source / "config.json", phoneme_type=phoneme_type)
    with pytest.raises(ValueError, match="Line 1: .*pad"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_null_language_id_is_the_first_language(tmp_path):
    """Training reads a null ``language_id`` as 0; so does the alignment."""
    source, base, output = inputs(tmp_path, language_id=None)
    module.prepare(source, base, output)
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    assert result["language_id"] == 1  # "ja" (0 in the dataset) in the base


def test_main_reports_the_mismatch_without_a_traceback(tmp_path):
    source, base, output = _openjtalk_dataset(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input-dir",
            str(source),
            "--base-config",
            str(base),
            "--output-dir",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "openjtalk" in proc.stderr
    assert "--language ja-en-zh-es-fr-pt" in proc.stderr
    assert not output.exists()


def test_aligns_openjtalk_dataset_to_an_openjtalk_base(tmp_path):
    """Both sides without pad and without a language map (``--language ja``).

    preprocess writes a null ``language_id`` there; it is the one language.
    """
    source, base, output = inputs(tmp_path, ids=(1, 3, 4, 2), language_id=None)
    _edit(source / "config.json", phoneme_type="openjtalk", language_id_map=None)
    _edit(base, phoneme_type="openjtalk", language_id_map=None)
    module.prepare(source, base, output)
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    assert result["phoneme_ids"] == [1, 4, 3, 2]
    assert result["language_id"] == 0


def _as_japanese_preprocess_output(source, *, language_id_value):
    """Make *source* look like ``piper_train.preprocess --language ja``.

    The ``ja`` plan writes no ``language_id_map`` (only ``language.code``) and
    every row carries ``"language_id": null`` (#987). ``language_id_value`` is
    ``None`` for that null, or ``"missing"`` to drop the key from the row.
    """
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config.pop("language_id_map")
    config["language"] = {"code": "ja"}
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    entry = json.loads((source / "dataset.jsonl").read_text(encoding="utf-8"))
    if language_id_value == "missing":
        entry.pop("language_id")
    else:
        entry["language_id"] = language_id_value
    (source / "dataset.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")


@pytest.mark.parametrize("language_id_value", [None, "missing"])
def test_japanese_preprocess_output_without_language_map_maps_to_base_ja(
    tmp_path, monkeypatch, capsys, language_id_value
):
    """A null or absent ``language_id`` is language 0, as the training loader
    reads it, and a dataset with no ``language_id_map`` is the single language
    of its ``language.code`` (#987). Runs the CLI as the guide does."""
    source, base, output = inputs(tmp_path)
    _as_japanese_preprocess_output(source, language_id_value=language_id_value)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_single_speaker_finetune.py",
            "--input-dir",
            str(source),
            "--base-config",
            str(base),
            "--output-dir",
            str(output),
        ],
    )
    module.main()
    assert json.loads(capsys.readouterr().out) == {"utterances": 1}
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    # base language_id_map is {"en": 0, "ja": 1}
    assert result["language_id"] == 1
    # The fixture's IDs have the pad layout the multilingual base expects.
    assert result["phoneme_ids"] == [1, 0, 4, 0, 2]


# ---------------------------------------------------------------------------
# Phoneme aliases (docs/spec/phoneme-alias-contract.toml) and the PUA spelling
# of multi-codepoint keys.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
ZS_V1_CONFIG = ROOT / "huggingface-space/zs-v1/base.onnx.json"
ALIAS_FIXTURE = ROOT / "tests/fixtures/phoneme_aliases/cases.json"
PUA_JSON = ROOT / "src/python/g2p/piper_plus_g2p/data/pua.json"


def _pua():
    data = json.loads(PUA_JSON.read_text(encoding="utf-8"))
    return {e["token"]: chr(int(e["codepoint"], 16)) for e in data["entries"]}


def _preprocess_spelling(id_map):
    """The keys as preprocess's built-in tables write them (PUA code points)."""
    pua = _pua()
    return {pua.get(key, key): ids for key, ids in id_map.items()}


def _fixture():
    return json.loads(ALIAS_FIXTURE.read_text(encoding="utf-8"))


def _write_dataset(source, config, rows):
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    lines = []
    for ids, phonemes in rows:
        lines.append(
            json.dumps(
                {
                    "phoneme_ids": list(ids),
                    "phonemes": phonemes,
                    "prosody_features": [None] * len(ids),
                    "language_id": 0,
                    "audio_norm_path": "audio.pt",
                    "audio_spec_path": "audio.spec.pt",
                }
            )
        )
    (source / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ["audio.pt", "audio.spec.pt"]:
        (source / name).write_bytes(b"cached audio")


def _zs_v1_source_config(*, aliases):
    """A single-speaker pt dataset config as preprocess writes it for zs-v1."""
    fixture = _fixture()
    zs = json.loads(ZS_V1_CONFIG.read_text(encoding="utf-8"))
    pua = _pua()
    if aliases:
        id_map = _preprocess_spelling(fixture["phoneme_id_map"])
        table = {k: pua.get(v, v) for k, v in fixture["phoneme_id_aliases"].items()}
    else:
        id_map = _preprocess_spelling(zs["phoneme_id_map"])
        table = None
    config = {
        "num_speakers": 1,
        "phoneme_type": "multilingual",
        "language_id_map": {"pt": 0},
        "phoneme_id_map": id_map,
        "num_symbols": 173,
    }
    if table is not None:
        config["phoneme_id_aliases"] = table
    return config


def test_pua_keys_find_the_multi_codepoint_keys_of_the_zs_v1_config(tmp_path):
    """preprocess spells ``ɐ̃`` / ``ɔɪ`` as PUA; the zs-v1 config as 2 code points.

    The ids are the same, so the alignment must find them (it reported the
    token absent from the base vocabulary).
    """
    zs = json.loads(ZS_V1_CONFIG.read_text(encoding="utf-8"))["phoneme_id_map"]
    nasal, diphthong = zs["\u0250\u0303"][0], zs["\u0254\u026a"][0]
    ids = (1, 0, nasal, 0, diphthong, 0, 2)
    source = tmp_path / "prepared"
    _write_dataset(source, _zs_v1_source_config(aliases=False), [(ids, None)])
    module.prepare(source, ZS_V1_CONFIG, tmp_path / "result")
    result = json.loads((tmp_path / "result/dataset.jsonl").read_text(encoding="utf-8"))
    assert result["phoneme_ids"] == list(ids)


def test_aliased_dataset_on_the_zs_v1_base_gets_the_fixture_aliases(tmp_path):
    """The base has no aliases: the output config gets them, written as the
    base spells its keys, exactly as the canonical ``apply_to_config`` does
    (the fixture is zs-v1 with the aliases applied)."""
    fixture = _fixture()
    id_map = fixture["phoneme_id_map"]
    token = fixture["token_cases"]
    case = next(c for c in token if c["name"] == "pause_after_pause")
    source = tmp_path / "prepared"
    _write_dataset(
        source,
        _zs_v1_source_config(aliases=True),
        [(case["phoneme_ids"], case["tokens"])],
    )
    module.prepare(source, ZS_V1_CONFIG, tmp_path / "result")
    config = json.loads((tmp_path / "result/config.json").read_text(encoding="utf-8"))
    assert config["phoneme_id_map"] == id_map
    assert config["phoneme_id_aliases"] == fixture["phoneme_id_aliases"]
    assert config["num_symbols"] == fixture["num_symbols"]
    result = json.loads((tmp_path / "result/dataset.jsonl").read_text(encoding="utf-8"))
    assert result["phoneme_ids"] == case["phoneme_ids"]


def _aliased_inputs(tmp_path, *, base_aliases):
    """Source and base disagree on every id but the pad; the source has aliases."""
    source_map = {"_": [0], "^": [1], "$": [2], "#": [3], "a": [4]}
    source_map.update({" ": [3], ",": [0]})
    source = tmp_path / "prepared"
    # ^ _ a _ ␠ _ a _ , $   (`,` is the pad: no extra pad after it)
    _write_dataset(
        source,
        {
            "num_speakers": 1,
            "language_id_map": {"en": 0},
            "phoneme_id_map": source_map,
            "phoneme_id_aliases": {" ": "#", ",": "_"},
        },
        [((1, 0, 4, 0, 3, 0, 4, 0, 0, 2), ["a", " ", "a", ","])],
    )
    base_map = {"_": [0], "^": [4], "$": [3], "#": [2], "a": [1]}
    base = {
        "num_speakers": 3,
        "num_symbols": 5,
        "language_id_map": {"en": 0},
        "phoneme_id_map": base_map,
        "speaker_id_map": {},
    }
    if base_aliases:
        base["phoneme_id_map"] = {**base_map, " ": [2], ",": [0]}
        base["phoneme_id_aliases"] = base_aliases
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    return source, tmp_path / "base.json", tmp_path / "result"


def test_aliased_dataset_maps_alias_ids_onto_the_base(tmp_path):
    source, base, output = _aliased_inputs(tmp_path, base_aliases=None)
    module.prepare(source, base, output)
    result = json.loads((output / "dataset.jsonl").read_text(encoding="utf-8"))
    # the boundary is the base's `#` (2); the comma stays two pads in a row
    assert result["phoneme_ids"] == [4, 0, 1, 0, 2, 0, 1, 0, 0, 3]
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["phoneme_id_aliases"] == {" ": "#", ",": "_"}
    assert config["phoneme_id_map"][" "] == [2]
    assert config["phoneme_id_map"][","] == [0]
    assert config["num_symbols"] == 5


def test_aliased_base_keeps_its_aliases(tmp_path):
    source, base, output = _aliased_inputs(tmp_path, base_aliases={" ": "#", ",": "_"})
    module.prepare(source, base, output)
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["phoneme_id_aliases"] == {" ": "#", ",": "_"}
    assert config["phoneme_id_map"][" "] == [2]


def test_rejects_an_alias_the_base_reads_otherwise(tmp_path):
    source, base, output = _aliased_inputs(tmp_path, base_aliases={" ": "_", ",": "_"})
    _edit(
        base,
        phoneme_id_map={
            "_": [0],
            "^": [4],
            "$": [3],
            "#": [2],
            "a": [1],
            " ": [0],
            ",": [0],
        },
    )
    with pytest.raises(ValueError, match="alias"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_rejects_an_alias_whose_canonical_key_the_base_lacks(tmp_path):
    source, base, output = _aliased_inputs(tmp_path, base_aliases=None)
    _edit(base, phoneme_id_map={"_": [0], "^": [4], "$": [3], "a": [1], "x": [2]})
    with pytest.raises(ValueError, match="#"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_rejects_a_dataset_without_aliases_for_an_aliased_base(tmp_path):
    """The base was trained with word boundaries; rows whose ``phonemes`` have
    a space the dataset's table dropped would teach the opposite."""
    source, base, output = _aliased_inputs(tmp_path, base_aliases={" ": "#", ",": "_"})
    _edit(
        source / "config.json",
        phoneme_id_aliases=None,
        phoneme_id_map={"_": [0], "^": [1], "$": [2], "#": [3], "a": [4]},
    )
    entry = json.loads((source / "dataset.jsonl").read_text(encoding="utf-8"))
    entry["phoneme_ids"] = [1, 0, 4, 0, 4, 0, 2]  # the space and comma dropped
    entry["prosody_features"] = [None] * 7
    (source / "dataset.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Line 1: .*--phoneme-aliases"):
        module.prepare(source, base, output)
    assert not output.exists()


def test_dataset_without_alias_tokens_is_accepted_for_an_aliased_base(tmp_path):
    source, base, output = _aliased_inputs(tmp_path, base_aliases={" ": "#", ",": "_"})
    _edit(
        source / "config.json",
        phoneme_id_aliases=None,
        phoneme_id_map={"_": [0], "^": [1], "$": [2], "#": [3], "a": [4]},
    )
    entry = json.loads((source / "dataset.jsonl").read_text(encoding="utf-8"))
    entry.update(
        phoneme_ids=[1, 0, 4, 0, 2], phonemes=["a"], prosody_features=[None] * 5
    )
    (source / "dataset.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    module.prepare(source, base, output)
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["phoneme_id_aliases"] == {" ": "#", ",": "_"}
