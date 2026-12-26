"""Tests for the zero-shot tab handler of the HF Space app."""

import json
from pathlib import Path
from types import SimpleNamespace

import app
import gradio as gr
import numpy as np
import pytest
import zero_shot


REFERENCE = (16000, np.ones(16000, dtype=np.int16))


class RaisingEngine:
    def __init__(self, error):
        self.error = error

    def synthesize(self, *_args, **_kwargs):
        raise self.error


class RecordingEngine:
    def __init__(self):
        self.calls = []

    def synthesize(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return 22050, np.zeros(10, dtype=np.int16)


def test_ui_requires_reference():
    with pytest.raises(gr.Error, match="reference"):
        app.synthesize_zero_shot_ui("こんにちは", "ja", None, 1.0, 0.667, 0.8)


def test_ui_rejects_empty_text():
    with pytest.raises(gr.Error):
        app.synthesize_zero_shot_ui("  ", "ja", REFERENCE, 1.0, 0.667, 0.8)


def test_ui_maps_input_errors_to_gr_error(monkeypatch):
    engine = RaisingEngine(zero_shot.ZeroShotInputError("too short"))
    monkeypatch.setattr(zero_shot, "get_engine", lambda: engine)
    with pytest.raises(gr.Error, match="too short"):
        app.synthesize_zero_shot_ui("こんにちは", "ja", REFERENCE, 1.0, 0.667, 0.8)


def test_ui_maps_download_failure_to_gr_error(monkeypatch):
    monkeypatch.setattr(zero_shot, "get_engine", lambda: RaisingEngine(OSError("hub")))
    with pytest.raises(gr.Error, match="failed"):
        app.synthesize_zero_shot_ui("こんにちは", "ja", REFERENCE, 1.0, 0.667, 0.8)


def test_ui_passes_settings_to_engine(monkeypatch):
    engine = RecordingEngine()
    monkeypatch.setattr(zero_shot, "get_engine", lambda: engine)
    result = app.synthesize_zero_shot_ui("Hello", "en", REFERENCE, 1.2, 0.5, 0.6)
    assert result[0] == 22050
    (args, kwargs) = engine.calls[0]
    assert args[:2] == ("Hello", "en")
    assert args[2] is REFERENCE
    assert kwargs == {"length_scale": 1.2, "noise_scale": 0.5, "noise_w": 0.6}


@pytest.mark.parametrize("language", zero_shot.LANGUAGES)
def test_zero_shot_tab_uses_model_verified_sample_texts(language):
    assert (
        app.on_zero_shot_language_change(language) == zero_shot.SAMPLE_TEXTS[language]
    )


def test_interface_builds_with_zero_shot_tab():
    assert len(app.MODELS) == 6
    assert app.create_interface() is not None


# ---- config.json interpretation (Issues #1071, #1082) ----
#
# Shared fixture tests/fixtures/config/config_interpretation_cases.json.
_CONFIG_FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/config/config_interpretation_cases.json"
    ).read_text(encoding="utf-8")
)
_SCALE_CASES = _CONFIG_FIXTURE["scales"]["cases"]
_PHONEME_TYPE_CASES = _CONFIG_FIXTURE["phoneme_type"]["cases"]
_MODEL = next(iter(app.MODELS))


class _FakeSession:
    def __init__(self):
        self.feed = None

    def get_inputs(self):
        return []

    def get_outputs(self):
        # app.py reads the audio by name ("output", [runtime_feed]).
        return [SimpleNamespace(name="output")]

    def run(self, _outputs, feed):
        self.feed = feed
        return [np.zeros((1, 1, 64), dtype=np.float32)]


def _use_config(monkeypatch, tmp_path, **config):
    path = tmp_path / "model.onnx.json"
    base = {"phoneme_id_map": {"_": [0], "a": [5]}, "audio": {"sample_rate": 22050}}
    base.update(config)
    path.write_text(json.dumps(base), encoding="utf-8")
    models = {
        name: {**info, "config": str(path)} for name, info in app.MODELS.items()
    }
    monkeypatch.setattr(app, "MODELS", models)
    session = _FakeSession()
    monkeypatch.setattr(app, "_get_session", lambda _path: session)
    monkeypatch.setattr(
        app,
        "text_to_phoneme_ids_and_prosody",
        lambda *_a, **_kw: ([5] * 20, [None] * 20),
    )
    return session


def _expected(case):
    e = case["expected"]
    return [e["noise_scale"], e["length_scale"], e["noise_w"]]


@pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
def test_synthesize_speech_resolves_scales(monkeypatch, tmp_path, case):
    inference = case["config_inference"]
    session = _use_config(
        monkeypatch, tmp_path, **({} if inference is None else {"inference": inference})
    )
    explicit = case["explicit"]
    app.synthesize_speech(
        "hello",
        _MODEL,
        0,
        explicit.get("length_scale"),
        explicit.get("noise_scale"),
        explicit.get("noise_w"),
    )
    assert session.feed["scales"].tolist() == pytest.approx(_expected(case), abs=1e-6)


@pytest.mark.parametrize(
    "case",
    [c for c in _SCALE_CASES if not c["explicit"]],
    ids=lambda c: c["name"],
)
def test_sliders_start_at_the_config_values(monkeypatch, tmp_path, case):
    inference = case["config_inference"]
    _use_config(
        monkeypatch, tmp_path, **({} if inference is None else {"inference": inference})
    )
    length, noise, noise_w = app.model_scales(_MODEL)
    assert [noise, length, noise_w] == pytest.approx(_expected(case), abs=1e-6)


def test_zero_shot_sliders_are_not_hardcoded():
    source = Path(app.__file__).read_text(encoding="utf-8")
    for literal in ("value=0.667", "value=0.8,", "value=0.4,", "value=0.5,"):
        assert literal not in source


@pytest.mark.parametrize("case", _PHONEME_TYPE_CASES, ids=lambda c: c["name"])
def test_phoneme_type_is_checked_on_load(monkeypatch, tmp_path, case):
    extra = {"phoneme_type": case["value"]} if case["present"] else {}
    _use_config(monkeypatch, tmp_path, **extra)
    if "expected_error" in case:
        with pytest.raises(gr.Error, match=case["expected_error"]):
            app.synthesize_speech("hello", _MODEL, 0)
    else:
        rate, _audio = app.synthesize_speech("hello", _MODEL, 0)
        assert rate == 22050
