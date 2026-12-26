"""config.json interpretation in the zero-shot path (Issues #1071, #1082).

Cases from the shared fixture
``tests/fixtures/config/config_interpretation_cases.json``: a scale the
caller gives wins, then the zs-v1 config's ``inference`` section, then
0.4 / 1.0 / 0.5. The zero-shot sliders start at the config values.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import zero_shot


FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/config/config_interpretation_cases.json"
    ).read_text(encoding="utf-8")
)
BUNDLED_INFERENCE = json.loads(zero_shot.CONFIG_PATH.read_text(encoding="utf-8"))[
    "inference"
]
# The cases whose config is the bundled zs-v1 one.
ZS_V1_CASES = [
    c for c in FIXTURE["scales"]["cases"] if c["config_inference"] == BUNDLED_INFERENCE
]


def _expected(case):
    e = case["expected"]
    return e["noise_scale"], e["length_scale"], e["noise_w"]


def test_bundled_config_is_a_fixture_case():
    names = {c["name"] for c in ZS_V1_CASES}
    assert "zs_v1_config_nothing_explicit" in names


def test_default_scales_are_the_bundled_inference_section():
    case = next(c for c in ZS_V1_CASES if not c["explicit"])
    assert zero_shot.default_scales() == pytest.approx(_expected(case), abs=1e-6)


class _FakeVoice:
    def __init__(self):
        self.calls = []

        class _Config:
            language_id_map = {"ja": 0, "en": 1}
            sample_rate = 22050

        self.config = _Config()

    def synthesize_ids_to_raw(self, ids, **kwargs):
        self.calls.append(kwargs)
        return np.zeros(4, dtype=np.int16).tobytes()


@pytest.mark.parametrize("case", ZS_V1_CASES, ids=lambda c: c["name"])
def test_engine_resolves_scales(monkeypatch, case):
    engine = zero_shot.ZeroShotEngine(downloader=lambda _name: None)
    engine._loaded = True
    engine.voice = _FakeVoice()
    monkeypatch.setattr(
        zero_shot, "extract_speaker_embedding", lambda *_a: np.zeros(192)
    )
    monkeypatch.setattr(
        zero_shot, "phoneme_ids_for_base", lambda *_a, **_kw: [1, 5, 2]
    )
    engine.synthesize(
        "こんにちは", "ja", (16000, np.ones(16000, dtype=np.int16)), **case["explicit"]
    )
    kwargs = engine.voice.calls[0]
    assert (kwargs["noise_scale"], kwargs["length_scale"], kwargs["noise_w"]) == (
        pytest.approx(_expected(case), abs=1e-6)
    )
