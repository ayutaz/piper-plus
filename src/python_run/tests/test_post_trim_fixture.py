"""Normalise-then-trim and the hop size against the shared fixtures (#1084).

``tests/fixtures/short_text/post_trim_cases.json`` is generated from
``audio_float_to_int16`` and ``voice._apply_post_trim`` by
``scripts/regenerate_post_trim_fixture.py``. Each case puts the peak of the
model output in the part that the post trim cuts, so the kept samples show
whether the whole output was normalised before the cut.
``trim.hop_size_cases`` of ``tests/fixtures/short_text/contract.json`` pins
how ``audio.hop_size`` of config.json becomes the hop.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from piper_plus.config import PiperConfig, resolve_hop_size
from piper_plus.util import audio_float_to_int16
from piper_plus.voice import _apply_post_trim


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "short_text" / "post_trim_cases.json"
GENERATOR_PATH = REPO_ROOT / "scripts" / "regenerate_post_trim_fixture.py"
CONTRACT = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "short_text" / "contract.json").read_text(
        encoding="utf-8"
    )
)

FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES = FIXTURE["cases"]
CASE_IDS = [case["name"] for case in CASES]
HOP_CASES = CONTRACT["trim"]["hop_size_cases"]
HOP_CASE_IDS = [case["name"] for case in HOP_CASES]


def _expand(runs: list[list], dtype) -> np.ndarray:
    return np.concatenate([np.full(count, value, dtype=dtype) for count, value in runs])


def _config_dict(case: dict) -> dict:
    audio = {"sample_rate": 22050}
    if "hop_size" in case:
        audio["hop_size"] = case["hop_size"]
    return {
        "num_symbols": 10,
        "num_speakers": 1,
        "audio": audio,
        "phoneme_id_map": {"_": [0]},
    }


@pytest.mark.unit
def test_fixture_matches_the_runtime_code():
    spec = importlib.util.spec_from_file_location(
        "regenerate_post_trim_fixture", GENERATOR_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build_fixture() == FIXTURE, (
        "tests/fixtures/short_text/post_trim_cases.json is stale; run "
        "`python scripts/regenerate_post_trim_fixture.py`"
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_whole_output_is_normalised_before_the_trim(case):
    audio = _expand(case["runs"], np.float32)
    assert len(audio) == case["length"]
    durations = (
        None
        if case["durations"] is None
        else np.asarray(case["durations"], dtype=np.float32)
    )

    out = _apply_post_trim(
        audio_float_to_int16(audio),
        durations,
        case["was_padded"],
        case["front_pad"],
        case["back_pad"],
        case["hop_size"],
    )

    assert len(out) == case["expected_length"]
    np.testing.assert_array_equal(out, _expand(case["expected_runs"], np.int16))


@pytest.mark.unit
@pytest.mark.parametrize("case", HOP_CASES, ids=HOP_CASE_IDS)
def test_hop_size_follows_the_contract(case):
    config = _config_dict(case)
    assert resolve_hop_size(config) == case["expected"]
    assert PiperConfig.from_dict(copy.deepcopy(config)).hop_size == case["expected"]


@pytest.mark.unit
def test_hop_size_cases_cover_the_fallbacks():
    default = CONTRACT["trim"]["default_hop_size"]
    fallbacks = {
        c["name"]: c["expected"] for c in HOP_CASES if c.get("hop_size", 0) <= 0
    }
    assert set(fallbacks) == {"missing", "zero", "negative"}
    assert set(fallbacks.values()) == {default}
