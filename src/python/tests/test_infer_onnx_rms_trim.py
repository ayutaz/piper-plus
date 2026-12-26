"""piper_train's RMS silence trim against the shared fixture (#1084).

The docker server and the WebUI trim through ``trim_short_text_output`` of
``piper_train.infer_onnx``; without a ``durations`` output a padded input
falls back to ``_trim_silence``. Both must keep the slice that the canonical
``voice._trim_silence`` keeps (``tests/fixtures/short_text/rms_trim_cases.json``).
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from piper_train import infer_onnx
from piper_train.infer_onnx import ShortTextPlan, _trim_silence, trim_short_text_output


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (REPO_ROOT / "tests/fixtures/short_text/rms_trim_cases.json").read_text(
        encoding="utf-8"
    )
)
CONTRACT = json.loads(
    (REPO_ROOT / "tests/fixtures/short_text/contract.json").read_text(encoding="utf-8")
)
CASES = FIXTURE["cases"]
CASE_IDS = [case["name"] for case in CASES]


def _expand(runs: list[list[int]]) -> np.ndarray:
    return np.concatenate(
        [np.full(count, value, dtype=np.int16) for count, value in runs]
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_trim_silence_keeps_the_expected_slice(case):
    audio = _expand(case["runs"])
    trimmed = _trim_silence(audio, sample_rate=22050)
    np.testing.assert_array_equal(
        trimmed, audio[case["expected_start"] : case["expected_end"]]
    )


@pytest.mark.unit
@pytest.mark.parametrize("sample_rate", [16000, 22050, 44100])
def test_min_samples_does_not_follow_the_sample_rate(sample_rate):
    # Canonical: min_samples is the constant 2205 whatever the model's rate.
    audio = np.zeros(8000, dtype=np.int16)
    assert len(_trim_silence(audio, sample_rate=sample_rate)) == FIXTURE["min_samples"]


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_trim_short_text_output_falls_back_to_the_rms_trim(case):
    audio = _expand(case["runs"])
    plan = ShortTextPlan(
        phoneme_ids=[1] + [0] * 5 + [10, 10, 10] + [0] * 5 + [2],
        prosody_features=None,
        noise_scale=0.667,
        length_scale=1.0,
        noise_scale_w=0.8,
        was_padded=True,
        front_pad=5,
        back_pad=5,
        has_bos_eos=True,
    )
    out = trim_short_text_output(audio, None, plan, hop_size=256, sample_rate=22050)
    np.testing.assert_array_equal(
        out, audio[case["expected_start"] : case["expected_end"]]
    )


@pytest.mark.unit
def test_trim_constants_match_the_contract():
    trim = tomllib.loads(
        (REPO_ROOT / "docs/spec/short-text-contract.toml").read_text(encoding="utf-8")
    )["trim"]
    assert trim == {**trim, **CONTRACT["trim"]}
    assert trim["threshold_rms"] == infer_onnx.TRIM_THRESHOLD_RMS
    assert trim["min_samples"] == infer_onnx.TRIM_MIN_SAMPLES
    assert trim["eos_max_frames"] == infer_onnx.TRIM_EOS_MAX_FRAMES
    assert trim["default_hop_size"] == infer_onnx.DEFAULT_HOP_SIZE
