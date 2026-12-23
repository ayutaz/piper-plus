"""Synthesis scale acceptance range (Issue #1084, item 8).

docs/spec/inference-input-contract.toml ``[scales]``: noise_scale and noise_w
are accepted in [0, 5] (0 is deterministic inference), length_scale in
(0, 5]. NaN and infinities are rejected. Every runtime reads the shared
fixture tests/fixtures/phoneme_input/scale_range_cases.json; this file covers
the Python runtime: ``piper_plus.scales.validate_scales``, the high-level
``PiperPlus`` API, the ``PiperVoice`` text entry points and the two CLIs.
``PiperVoice.synthesize_ids_to_raw`` is not checked: the SSML path passes
the caller's length_scale times the ``<prosody rate>`` through it.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from piper_plus.config import PhonemeType, PiperConfig
from piper_plus.scales import validate_scales
from piper_plus.voice import PiperVoice


_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests/fixtures/phoneme_input/scale_range_cases.json"
)
_DATA = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_DEFAULTS: dict[str, float] = _DATA["defaults"]
_CASES: list[dict] = _DATA["cases"]
_VALID = [c for c in _CASES if c["valid"]]
_INVALID = [c for c in _CASES if not c["valid"]]


def _scales(case: dict) -> dict[str, float]:
    values = dict(_DEFAULTS)
    values[case["scale"]] = case["value"]
    return values


def _ids(cases: list[dict]) -> list[str]:
    return [c["name"] for c in cases]


def _voice() -> PiperVoice:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=22050,
        noise_scale=_DEFAULTS["noise_scale"],
        length_scale=_DEFAULTS["length_scale"],
        noise_w=_DEFAULTS["noise_w"],
        phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
        phoneme_type=PhonemeType.MULTILINGUAL,
    )
    session = MagicMock()
    names = ["input", "input_lengths", "scales"]
    inputs = []
    for name in names:
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [np.zeros((1, 1, 22050), dtype=np.float32)]
    return PiperVoice(session=session, config=config)


# ---------------------------------------------------------------------------
# validate_scales
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("case", _VALID, ids=_ids(_VALID))
def test_validate_scales_accepts_valid_case(case: dict) -> None:
    validate_scales(**_scales(case))


@pytest.mark.unit
@pytest.mark.parametrize("case", _INVALID, ids=_ids(_INVALID))
def test_validate_scales_rejects_invalid_case(case: dict) -> None:
    with pytest.raises(ValueError, match=rf"piper-plus: scales: {case['error_code']}"):
        validate_scales(**_scales(case))


@pytest.mark.unit
@pytest.mark.parametrize("scale", ["noise_scale", "length_scale", "noise_w"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_validate_scales_rejects_non_finite(scale: str, value: float) -> None:
    values = dict(_DEFAULTS)
    values[scale] = value
    code = scale.replace("_", "-") + "-out-of-range"
    with pytest.raises(ValueError, match=rf"piper-plus: scales: {code}"):
        validate_scales(**values)


# ---------------------------------------------------------------------------
# PiperVoice: the values the caller passes are checked before inference
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("case", _VALID, ids=_ids(_VALID))
def test_voice_text_entry_points_accept_valid_case(case: dict) -> None:
    voice = _voice()
    voice.phonemize = MagicMock(return_value=[["^", "a", "$"]])
    assert list(voice.synthesize_stream_raw("a.", **_scales(case)))
    voice.synthesize_with_timing("a.", **_scales(case))
    assert voice.session.run.called


@pytest.mark.unit
@pytest.mark.parametrize("case", _INVALID, ids=_ids(_INVALID))
def test_voice_text_entry_points_reject_invalid_case(case: dict) -> None:
    voice = _voice()
    voice.phonemize = MagicMock(return_value=[["^", "a", "$"]])
    with pytest.raises(ValueError, match=case["error_code"]):
        list(voice.synthesize_stream_raw("a.", **_scales(case)))
    with pytest.raises(ValueError, match=case["error_code"]):
        voice.synthesize_with_timing("a.", **_scales(case))
    voice.session.run.assert_not_called()


@pytest.mark.unit
def test_voice_ssml_rate_may_push_length_scale_past_the_ceiling() -> None:
    """Only the caller's value is checked: SSML x-slow times 5.0 still runs."""
    voice = _voice()
    voice.phonemize = MagicMock(return_value=[["^", "a", "$"]])
    ssml = '<speak><prosody rate="x-slow">a</prosody></speak>'
    with patch.object(
        voice, "_synthesize_ids_core", return_value=(b"\0\0", None, [1, 10, 2])
    ) as core:
        list(voice.synthesize_stream_raw(ssml, length_scale=5.0))
    assert core.called
    assert core.call_args.kwargs["length_scale"] > 5.0


@pytest.mark.unit
def test_voice_config_defaults_are_checked() -> None:
    voice = _voice()
    voice.phonemize = MagicMock(return_value=[["^", "a", "$"]])
    voice.config.length_scale = 0.0
    with pytest.raises(ValueError, match="length-scale-out-of-range"):
        list(voice.synthesize_stream_raw("a."))


# ---------------------------------------------------------------------------
# PiperPlus high-level API
# ---------------------------------------------------------------------------


def _build_tts(tmp_path: Path):
    from piper_plus.api.api import PiperPlus

    config = {
        "audio": {"sample_rate": 22050},
        "phoneme_id_map": {"a": [1], "b": [2], "_": [0]},
    }
    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    onnx.write_bytes(b"fake-onnx-model")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    session.get_providers.return_value = ["CPUExecutionProvider"]
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [np.zeros((1, 1, 500), dtype=np.float32)]
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session", return_value=session),
        patch("piper_plus.api.api.warmup_session"),
    ):
        tts = PiperPlus(str(onnx), device="cpu")
    tts._phonemize = MagicMock(return_value=([1, 2], [None, None], None))
    return tts


def _apply(tts, case: dict) -> None:
    values = _scales(case)
    tts.noise_scale = values["noise_scale"]
    tts.length_scale = values["length_scale"]
    tts.noise_scale_w = values["noise_w"]


@pytest.mark.unit
@pytest.mark.parametrize("case", _VALID, ids=_ids(_VALID))
def test_api_synthesize_accepts_valid_case(tmp_path: Path, case: dict) -> None:
    tts = _build_tts(tmp_path)
    _apply(tts, case)
    tts.synthesize("test")
    assert list(tts.synthesize_stream("test"))
    tts.synthesize_ids([1, 2])


@pytest.mark.unit
@pytest.mark.parametrize("case", _INVALID, ids=_ids(_INVALID))
def test_api_synthesize_rejects_invalid_case(tmp_path: Path, case: dict) -> None:
    tts = _build_tts(tmp_path)
    _apply(tts, case)
    with pytest.raises(ValueError, match=case["error_code"]):
        tts.synthesize("test")
    with pytest.raises(ValueError, match=case["error_code"]):
        list(tts.synthesize_stream("test"))
    # The phoneme_ids and SSML entry points (the --streaming --json-input and
    # <speak> chunks) check the same scales before any inference.
    tts._voice.session.run.reset_mock()
    with pytest.raises(ValueError, match=case["error_code"]):
        tts.synthesize_ids([1, 2])
    with pytest.raises(ValueError, match=case["error_code"]):
        tts.synthesize_ssml("<speak>test</speak>")
    tts._voice.session.run.assert_not_called()


# ---------------------------------------------------------------------------
# CLIs: an out-of-range flag stops at argument parsing (exit code 2)
# ---------------------------------------------------------------------------

_FLAGS = {
    "noise_scale": "--noise-scale",
    "length_scale": "--length-scale",
    "noise_w": "--noise-w",
}


@pytest.mark.unit
@pytest.mark.parametrize("module", ["piper_plus.__main__", "piper_plus.http_server"])
@pytest.mark.parametrize("case", _INVALID, ids=_ids(_INVALID))
def test_cli_rejects_invalid_flag(
    module: str, case: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    main = importlib.import_module(module).main
    argv = [
        "piper-plus",
        "--model",
        "missing.onnx",
        _FLAGS[case["scale"]],
        str(case["value"]),
    ]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert case["error_code"] in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize("case", _INVALID, ids=_ids(_INVALID))
def test_cli_streaming_rejects_invalid_flag(
    case: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--streaming`` goes through the same flag check, before the model."""
    from piper_plus.__main__ import main

    argv = [
        "piper-plus",
        "--model",
        "missing.onnx",
        "--streaming",
        _FLAGS[case["scale"]],
        str(case["value"]),
    ]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert case["error_code"] in capsys.readouterr().err
