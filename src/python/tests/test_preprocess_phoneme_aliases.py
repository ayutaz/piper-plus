"""``python -m piper_train.preprocess --phoneme-aliases`` (Issue #1440).

With the flag, tokens the phoneme table lacks (the word-boundary space, the
punctuation ``, . ! ; : —``, pt ``ã``, es ``ʝ``, fr ``ɥ``) are encoded as
symbols the table already has, and the config gets the alias keys plus
``phoneme_id_aliases``; ``num_symbols`` does not change. Without the flag the
output is what it was. The expected ids come from the shared fixture
(``tests/fixtures/phoneme_aliases/cases.json``, generated from the training
side through ``piper_train.infer_onnx``); contract:
``docs/spec/phoneme-alias-contract.toml``.

The runs go through ``python -m piper_train.preprocess`` in a subprocess, as a
user would, so the worker processes are real.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for preprocess")
# preprocess imports f0_extraction, which needs torch.
pytest.importorskip("torch", reason="torch required to import preprocess")

from piper_plus_g2p.encode.id_maps import get_phoneme_id_map  # noqa: E402
from piper_plus_g2p.encode.pua import map_token  # noqa: E402


pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (REPO_ROOT / "tests/fixtures/phoneme_aliases/cases.json").read_text(
        encoding="utf-8"
    )
)
TEXT_CASES = {case["language"]: case for case in FIXTURE["text_cases"]}


def _run(
    in_dir: Path, out_dir: Path, language: str, *extra: str, check: bool = True
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        "-m",
        "piper_train.preprocess",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        language,
        "--sample-rate",
        "22050",
        "--dataset-format",
        "ljspeech",
        "--max-workers",
        "1",
        "--single-speaker",
        "--skip-audio",
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"preprocess failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return proc


def _write_metadata(in_dir: Path, texts: list[str]) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "metadata.csv").write_text(
        "".join(f"utt{i:02d}|{t}\n" for i, t in enumerate(texts)), encoding="utf-8"
    )


def _read(out_dir: Path) -> tuple[dict, list[dict]]:
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (out_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows.sort(key=lambda r: Path(r["audio_path"]).name)
    return config, rows


def _preprocess(tmp_path: Path, language: str, texts: list[str], *extra: str):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, texts)
    _run(in_dir, out_dir, language, *extra)
    return _read(out_dir)


def _id(config: dict, token: str) -> int:
    (i,) = config["phoneme_id_map"][map_token(token)]
    return i


def _assert_alias_config(config: dict, language_map: str) -> None:
    table = get_phoneme_id_map(language_map)
    aliases = config["phoneme_id_aliases"]
    assert aliases[" "] == "#"
    assert aliases[","] == "_"
    # Same ids, same count as without aliases (185 for the built-in table).
    assert config["num_symbols"] == len(table) == 185
    assert {i for ids in config["phoneme_id_map"].values() for i in ids} == {
        i for ids in table.values() for i in ids
    }
    for key, canonical in aliases.items():
        assert key not in table
        assert config["phoneme_id_map"][key] == table[canonical]
    for key, ids in table.items():
        assert config["phoneme_id_map"][key] == ids


def test_english_encodes_word_boundaries_and_pauses(tmp_path):
    case = TEXT_CASES["en"]
    config, rows = _preprocess(tmp_path, "en", [case["text"]], "--phoneme-aliases")
    _assert_alias_config(config, "multilingual")
    ids = rows[0]["phoneme_ids"]
    assert ids == case["phoneme_ids"]
    hash_id, pad_id = _id(config, "#"), _id(config, "_")
    assert hash_id in ids
    # ", " -> pad after the vowel, the pause (no extra pad), then '#'.
    assert [pad_id, pad_id, hash_id] == ids[13:16]
    assert len(rows[0]["prosody_features"]) == len(ids)


@pytest.mark.parametrize("language", ["en", "zh"])
def test_six_language_dataset_uses_the_aliases(tmp_path, language):
    case = TEXT_CASES[language]
    config, rows = _preprocess(
        tmp_path, "ja-en-zh-es-fr-pt", [case["text"]], "--phoneme-aliases"
    )
    _assert_alias_config(config, "ja-en-zh-es-fr-pt")
    assert rows[0]["phoneme_ids"] == case["phoneme_ids"]


def test_japanese_table_takes_no_alias_without_a_canonical_key(tmp_path):
    config, rows = _preprocess(tmp_path, "ja", ["こんにちは。"], "--phoneme-aliases")
    table = get_phoneme_id_map("ja")
    aliases = config["phoneme_id_aliases"]
    # The Japanese table has no ɐ̃: ã gets no alias; the others do.
    assert "ã" not in aliases
    assert "ã" not in config["phoneme_id_map"]
    assert aliases[" "] == "#"
    assert config["num_symbols"] == len(table)
    assert rows[0]["phoneme_ids"]


def test_without_the_flag_the_config_is_unchanged(tmp_path):
    config, rows = _preprocess(tmp_path, "en", [TEXT_CASES["en"]["text"]])
    table = get_phoneme_id_map("multilingual")
    assert "phoneme_id_aliases" not in config
    assert list(config["phoneme_id_map"].items()) == list(table.items())
    assert config["num_symbols"] == len(table) == 185
    # No word boundary: the space and the punctuation are dropped, as before.
    assert _id(config, "#") not in rows[0]["phoneme_ids"]


def test_rerun_with_aliases_appends_to_the_same_dataset(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, [TEXT_CASES["en"]["text"]])
    _run(in_dir, out_dir, "en", "--phoneme-aliases")
    _run(in_dir, out_dir, "en", "--phoneme-aliases")
    config, rows = _read(out_dir)
    assert len(rows) == 2
    assert "phoneme_id_aliases" in config


def test_aliases_are_refused_on_a_dataset_made_without_them(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, [TEXT_CASES["en"]["text"]])
    _run(in_dir, out_dir, "en")
    before = (out_dir / "dataset.jsonl").read_bytes()
    proc = _run(in_dir, out_dir, "en", "--phoneme-aliases", check=False)
    assert proc.returncode == 2
    assert "another phoneme set" in proc.stderr
    # The count is of symbols (ids), not of alias keys.
    assert "185 symbols" in proc.stderr
    assert (out_dir / "dataset.jsonl").read_bytes() == before
