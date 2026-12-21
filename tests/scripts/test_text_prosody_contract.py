"""Text-path ``prosody_features`` contract gate.

``docs/spec/inference-input-contract.toml`` ``[prosody_features.text]``
names the shared fixture of the rows a runtime builds from text and the
runtime tests that load it. This gate keeps the fixture self-consistent and
fails when a listed consumer stops naming it, so a runtime cannot drop the
parity check silently. Whether the values are the training side's is
checked by ``scripts/regenerate_text_prosody_fixture.py --check`` (golden job
of ``g2p-python-ci.yml``), which needs the G2P extras.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = REPO_ROOT / "docs/spec/inference-input-contract.toml"
G2P_LANGUAGES = {"ja", "en", "zh", "es", "fr", "pt", "ko", "sv"}


def _section() -> dict:
    with CONTRACT.open("rb") as f:
        return tomllib.load(f)["prosody_features"]["text"]


def _fixture() -> dict:
    return json.loads((REPO_ROOT / _section()["fixture"]).read_text("utf-8"))


def test_generator_writes_the_fixture() -> None:
    generator = REPO_ROOT / _section()["generator"]
    assert generator.is_file()
    assert Path(_section()["fixture"]).name in generator.read_text("utf-8")


def test_every_g2p_language_has_a_case() -> None:
    assert {case["language"] for case in _fixture()["cases"]} == G2P_LANGUAGES


def test_cases_are_one_row_per_id() -> None:
    fixture = _fixture()
    for case in fixture["cases"]:
        label = f"{case['language']} {case['text']!r}"
        config = fixture["configs"][case["config"]]
        assert case["language"] in config["language_id_map"], label
        ids, rows = case["phoneme_ids"], case["prosody_features"]
        assert len(rows) == len(ids), label
        assert all(len(row) == 3 for row in rows), label
        assert any(row != [0, 0, 0] for row in rows), label
        known = {i for v in config["phoneme_id_map"].values() for i in v}
        assert set(ids) <= known, label
        # BOS, the PAD after it and EOS carry no prosody.
        assert rows[0] == rows[1] == rows[-1] == [0, 0, 0], label
        assert len(case["phonemes"]) == len(case["phoneme_prosody"]), label


def test_a_phoneme_with_several_ids_is_covered() -> None:
    fixture = _fixture()
    configs = {
        name
        for name, config in fixture["configs"].items()
        if any(len(v) > 1 for v in config["phoneme_id_map"].values())
    }
    assert configs
    assert any(case["config"] in configs for case in fixture["cases"])


def test_consumers_name_the_fixture() -> None:
    name = Path(_section()["fixture"]).name
    for consumer in _section()["consumers"]:
        path = REPO_ROOT / consumer
        assert path.is_file(), consumer
        assert name in path.read_text("utf-8"), f"{consumer} does not name {name}"
