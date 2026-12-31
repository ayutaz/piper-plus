"""piper_train's post trim and hop size against the shared fixtures (#1084).

The docker server, the WebUI and ``infer_onnx`` convert the whole model
output with ``audio_float_to_int16`` and then cut it with
``trim_short_text_output``, the order of the canonical ``PiperVoice``
(``tests/fixtures/short_text/post_trim_cases.json``: the peak is in the cut
part, so normalising after the cut would give louder samples). The hop comes
from ``resolve_hop_size`` (``trim.hop_size_cases`` of
``tests/fixtures/short_text/contract.json``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piper_train.infer_onnx import (
    ShortTextPlan,
    resolve_hop_size,
    trim_short_text_output,
)
from piper_train.vits.utils import audio_float_to_int16


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (REPO_ROOT / "tests/fixtures/short_text/post_trim_cases.json").read_text(
        encoding="utf-8"
    )
)
CONTRACT = json.loads(
    (REPO_ROOT / "tests/fixtures/short_text/contract.json").read_text(encoding="utf-8")
)
CASES = FIXTURE["cases"]
HOP_CASES = CONTRACT["trim"]["hop_size_cases"]


def _expand(runs: list[list], dtype) -> np.ndarray:
    return np.concatenate([np.full(count, value, dtype=dtype) for count, value in runs])


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_trim_short_text_output_cuts_the_normalised_output(case):
    audio = _expand(case["runs"], np.float32)
    durations = (
        None
        if case["durations"] is None
        else np.asarray(case["durations"], dtype=np.float32)
    )
    plan = ShortTextPlan(
        phoneme_ids=[],
        prosody_features=None,
        noise_scale=0.667,
        length_scale=1.0,
        noise_scale_w=0.8,
        was_padded=case["was_padded"],
        front_pad=case["front_pad"],
        back_pad=case["back_pad"],
        has_bos_eos=True,
    )

    out = trim_short_text_output(
        audio_float_to_int16(audio),
        durations,
        plan,
        hop_size=case["hop_size"],
        sample_rate=22050,
    )

    assert len(out) == case["expected_length"]
    np.testing.assert_array_equal(out, _expand(case["expected_runs"], np.int16))


@pytest.mark.unit
@pytest.mark.parametrize("case", HOP_CASES, ids=[c["name"] for c in HOP_CASES])
def test_resolve_hop_size_follows_the_contract(case):
    audio = {"sample_rate": 22050}
    if "hop_size" in case:
        audio["hop_size"] = case["hop_size"]
    assert resolve_hop_size({"audio": audio}) == case["expected"]


OFFSET_FIXTURE = json.loads(
    (REPO_ROOT / "tests/fixtures/phoneme_timing/post_trim_offset_cases.json").read_text(
        encoding="utf-8"
    )
)
OFFSET_CASES = OFFSET_FIXTURE["cases"]


@pytest.mark.unit
@pytest.mark.parametrize("case", OFFSET_CASES, ids=[c["name"] for c in OFFSET_CASES])
def test_trim_cuts_what_the_runtime_cuts(case):
    """The same cut as ``piper_plus.voice`` on every shared timing case (#1447).

    ``padded_front_zero`` (front_pad 0, back_pad 1) cuts the BOS region from
    the front as well, as every runtime does since #688; the training side
    kept it, so the docker server, the WebUI and ``infer_onnx`` delivered
    704 more samples than the runtimes for that input.
    """
    expected = case["expected"]
    n = expected["model_audio_samples"]
    # A ramp, so the kept slice shows where the cut was made.
    audio = (np.arange(n) % 20000).astype(np.int16)
    plan = ShortTextPlan(
        phoneme_ids=expected["phoneme_ids_fed"],
        prosody_features=None,
        noise_scale=0.667,
        length_scale=1.0,
        noise_scale_w=0.8,
        was_padded=expected["was_padded"],
        front_pad=expected["front_pad"],
        back_pad=expected["back_pad"],
        has_bos_eos=True,
    )

    out = trim_short_text_output(
        audio,
        np.asarray(case["inputs"]["durations"], dtype=np.float32),
        plan,
        hop_size=case["inputs"]["hop_length"],
        sample_rate=case["inputs"]["sample_rate"],
    )

    front = expected["front_trim_samples"]
    assert len(out) == expected["unit_audio_samples"]
    np.testing.assert_array_equal(out, audio[front : front + len(out)])
