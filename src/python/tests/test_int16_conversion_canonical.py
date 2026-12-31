"""The canonical int16 step against the shared fixture.

``piper_train.vits.utils.audio_float_to_int16`` is the canonical of
``[int16_conversion]`` in ``docs/spec/audio-parity-contract.toml``; the
runtimes are checked against ``tests/fixtures/int16_conversion/cases.json``
and ``infer_onnx``, the WebUI and the docker server call this function.
Every case, ``empty`` included: an empty model output (all durations 0)
gives an empty buffer, as in every runtime, instead of numpy's ValueError.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piper_train.vits.utils import audio_float_to_int16

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (REPO_ROOT / "tests/fixtures/int16_conversion/cases.json").read_text(
        encoding="utf-8"
    )
)
CASES = FIXTURE["cases"]


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_canonical_int16_matches_the_fixture(case):
    out = audio_float_to_int16(np.asarray(case["input"], dtype=np.float32))
    assert out.dtype == np.int16
    expected = case.get("expected", [])
    np.testing.assert_array_equal(out, np.asarray(expected, dtype=np.int16))
