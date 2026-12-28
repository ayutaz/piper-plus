"""How the Python runtime reads config.json (Issues #1071, #1082).

The cases come from the shared fixture
``tests/fixtures/config/config_interpretation_cases.json`` (contract:
``docs/spec/inference-input-contract.toml``), which every runtime reads:

- scales: explicit value (CLI flag, API argument, HTTP field) > the config's
  ``inference`` section > 0.4 / 1.0 / 0.5. ``noise_w`` falls back to the
  legacy ``noise_scale_w`` key.
- ``phoneme_type``: absent means ``multilingual``; only the exact lowercase
  ``openjtalk`` / ``bilingual`` / ``multilingual`` load, anything else fails
  the load with ``piper-plus: config: unsupported-phoneme-type``.
- the ``speaker_embedding`` width: the graph's static second axis, checked
  against the optional top-level ``speaker_embedding_dim``; a dynamic axis
  takes the config value and fails without one (no 192 / 256 fallback).

Besides the helpers in ``piper_plus.config``, the tests go through the
entry points: the ``piper-plus`` CLI, ``PiperVoice.load``, ``PiperPlus`` and
the HTTP server, each with the test model and a real ONNX Runtime session.
"""

from __future__ import annotations

import copy
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnxruntime
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus import config as config_module  # noqa: E402
from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.voice import PiperVoice  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/config/config_interpretation_cases.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
MODEL_CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
ZS_MODEL = REPO_ROOT / "test" / "models" / "zero-shot-test.onnx"
ZS_MODEL_CONFIG = REPO_ROOT / "test" / "models" / "zero-shot-test.onnx.json"

requires_models = pytest.mark.skipif(
    not (MODEL.exists() and ZS_MODEL.exists()),
    reason="test models not available under test/models",
)

SCALE_KEYS = ("noise_scale", "length_scale", "noise_w")
# The zs-v1 base config's inference section (docs/spec/inference-input-contract.toml).
ZS_V1_INFERENCE = {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}


def _scale_cases() -> list[dict]:
    return FIXTURE["scales"]["cases"]


def _phoneme_type_cases() -> list[dict]:
    return FIXTURE["phoneme_type"]["cases"]


def _dim_cases() -> list[dict]:
    return FIXTURE["speaker_embedding_dim"]["cases"]


def _base_config(**overrides) -> dict:
    config = {
        "num_symbols": 10,
        "num_speakers": 1,
        "audio": {"sample_rate": 22050},
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2]},
    }
    config.update(overrides)
    return config


def _expected_triplet(expected: dict) -> list[float]:
    return [expected[key] for key in SCALE_KEYS]


# ---------------------------------------------------------------------------
# Fixture shape
# ---------------------------------------------------------------------------


def test_fixture_fallback_matches_runtime_constants():
    fallback = FIXTURE["scales"]["fallback"]
    assert fallback["noise_scale"] == config_module.DEFAULT_NOISE_SCALE
    assert fallback["length_scale"] == config_module.DEFAULT_LENGTH_SCALE
    assert fallback["noise_w"] == config_module.DEFAULT_NOISE_W


# ---------------------------------------------------------------------------
# scales (#1071)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", _scale_cases(), ids=lambda c: c["name"])
def test_resolve_scales(case):
    got = config_module.resolve_scales(case["config_inference"], **case["explicit"])
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(_expected_triplet(case["expected"]), dtype=np.float32),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "case",
    [c for c in _scale_cases() if not c["explicit"]],
    ids=lambda c: c["name"],
)
def test_piper_config_holds_resolved_scales(case):
    raw = _base_config()
    if case["config_inference"] is not None:
        raw["inference"] = case["config_inference"]
    config = PiperConfig.from_dict(raw)
    np.testing.assert_allclose(
        np.asarray(
            [config.noise_scale, config.length_scale, config.noise_w], np.float32
        ),
        np.asarray(_expected_triplet(case["expected"]), np.float32),
        atol=1e-6,
    )


def _mock_voice(config: PiperConfig) -> tuple[PiperVoice, MagicMock]:
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inp.shape = [1]
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [np.zeros((1, 1, 2048), dtype=np.float32)]
    return PiperVoice(session=session, config=config), session


@pytest.mark.parametrize("case", _scale_cases(), ids=lambda c: c["name"])
def test_piper_voice_feeds_resolved_scales(case):
    """``PiperVoice.synthesize_ids_to_raw`` with only the explicit values."""
    raw = _base_config()
    if case["config_inference"] is not None:
        raw["inference"] = case["config_inference"]
    voice, session = _mock_voice(PiperConfig.from_dict(raw))
    # 20 IDs: above MIN_PHONEME_IDS, so Strategy B keeps the scales as given.
    voice.synthesize_ids_to_raw([1] + [0] * 18 + [2], **case["explicit"])
    fed = session.run.call_args[0][1]["scales"]
    np.testing.assert_allclose(
        fed, np.asarray(_expected_triplet(case["expected"]), np.float32), atol=1e-6
    )


# ---------------------------------------------------------------------------
# phoneme_type (#1082)
# ---------------------------------------------------------------------------


def _phoneme_type_config(case: dict) -> dict:
    raw = _base_config()
    # Keys the case writes next to phoneme_type (num_languages,
    # language_id_map); expected_kind does not depend on them.
    raw.update(copy.deepcopy(case.get("config", {})))
    if case["present"]:
        raw["phoneme_type"] = case["value"]
    return raw


def _loadable_phoneme_type_cases() -> list[dict]:
    return [c for c in _phoneme_type_cases() if "expected_error" not in c]


def _latin_language_id(raw: dict) -> int | None:
    """The id of ``en`` in the case's language_id_map (a language hint), if any."""
    return (raw.get("language_id_map") or {}).get("en")


# What the fake Japanese G2P returns: the wrapper of phonemize_japanese.
_FAKE_JA_PHONEMES = ["^", "t", "e", "s", "u", "t", "o", "$"]
_LAYOUT_ID_MAP = {"_": [0], "^": [1], "$": [2], "?": [3], "a": [4], "k": [5]}


@pytest.mark.parametrize("case", _phoneme_type_cases(), ids=lambda c: c["name"])
def test_parse_phoneme_type(case):
    raw = _phoneme_type_config(case)
    if "expected_error" in case:
        with pytest.raises(ValueError) as excinfo:
            config_module.parse_phoneme_type(raw)
        message = str(excinfo.value)
        assert FIXTURE["phoneme_type"]["error_prefix"] in message
        assert case["expected_error"] in message
        return
    parsed = config_module.parse_phoneme_type(raw)
    assert isinstance(parsed, PhonemeType)
    kind = "multilingual" if parsed == PhonemeType.BILINGUAL else parsed.value
    assert kind == case["expected_kind"]


@pytest.mark.parametrize("case", _phoneme_type_cases(), ids=lambda c: c["name"])
def test_piper_config_from_dict_phoneme_type(case):
    raw = _phoneme_type_config(case)
    if "expected_error" in case:
        with pytest.raises(ValueError, match=case["expected_error"]):
            PiperConfig.from_dict(raw)
        return
    config = PiperConfig.from_dict(raw)
    if case["expected_kind"] == "openjtalk":
        assert config.phoneme_type == PhonemeType.OPENJTALK
    else:
        assert config.phoneme_type in (
            PhonemeType.MULTILINGUAL,
            PhonemeType.BILINGUAL,
        )


@pytest.mark.parametrize(
    "case", _loadable_phoneme_type_cases(), ids=lambda c: c["name"]
)
def test_phoneme_type_selects_the_phonemizer(case, monkeypatch):
    """openjtalk reads the whole text with the Japanese G2P, whatever the
    number of languages and the language hint; the multilingual kind sends
    Latin-script text elsewhere.

    The Latin text goes through ``PiperVoice.phonemize`` with the ``en`` id of
    the case's language_id_map, the path a multilingual voice reads as English.
    """
    from piper_plus.phonemize import japanese

    calls: list[str] = []

    def fake_phonemize_japanese(text, custom_dict=None):
        calls.append(text)
        return list(_FAKE_JA_PHONEMES)

    monkeypatch.setattr(japanese, "phonemize_japanese", fake_phonemize_japanese)
    monkeypatch.setattr(japanese, "get_default_dictionary", lambda: None)

    raw = _phoneme_type_config(case)
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(raw))  # type: ignore[arg-type]
    sentences = voice.phonemize("test", language_id=_latin_language_id(raw))
    if case["expected_kind"] == "openjtalk":
        assert calls == ["test"]
        assert [list(s) for s in sentences] == [_FAKE_JA_PHONEMES]
    else:
        assert calls == []


@pytest.mark.parametrize(
    "case", _loadable_phoneme_type_cases(), ids=lambda c: c["name"]
)
def test_phoneme_type_selects_the_id_layout(case):
    """openjtalk ids carry no PAD (``BOS, id..., EOS``; a question ends with
    its marker), whatever the number of languages; multilingual ids are
    ``BOS, PAD, (id, PAD)..., EOS``.

    The ``[[ ]]`` inline notation goes through ``PiperVoice.phonemize`` with
    the case's language hint without calling OpenJTalk.
    """
    raw = _phoneme_type_config(case)
    raw["phoneme_id_map"] = copy.deepcopy(_LAYOUT_ID_MAP)
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(raw))  # type: ignore[arg-type]
    language_id = _latin_language_id(raw)

    sentences = voice.phonemize("[[ k a ]]", language_id=language_id)
    assert len(sentences) == 1
    ids = voice.phonemes_to_ids(sentences[0])
    question = voice.phonemize("[[ k a ? ]]", language_id=language_id)
    question_ids = voice.phonemes_to_ids(question[0])
    if case["expected_kind"] == "openjtalk":
        assert ids == [1, 5, 4, 2]
        assert question_ids == [1, 5, 4, 3]
        assert voice.phonemes_to_ids(["^", "k", "a", "$"]) == [1, 5, 4, 2]
    else:
        assert ids == [1, 0, 5, 0, 4, 0, 2]
        assert voice.phonemes_to_ids(["^", "k", "a", "$"]) == [1, 0, 5, 0, 4, 0, 2]


def test_openjtalk_multi_language_reads_latin_text_with_openjtalk():
    """The fixture's openjtalk config with two languages, with the real
    OpenJTalk: Latin text and the ``en`` hint still go to the Japanese G2P,
    and the ids have no PAD."""
    pytest.importorskip("pyopenjtalk")
    from piper_plus.phonemize.japanese import (
        get_default_dictionary,
        phonemize_japanese,
    )

    case = next(
        c for c in _phoneme_type_cases() if c["name"] == "openjtalk_multi_language"
    )
    raw = _phoneme_type_config(case)
    assert raw["num_languages"] > 1
    custom_dict = get_default_dictionary()
    expected = list(
        phonemize_japanese("test", custom_dict=custom_dict)
        if custom_dict
        else phonemize_japanese("test")
    )
    body = expected[1:-1]
    assert expected[0] == "^" and expected[-1] == "$" and body
    id_map = {"_": [0], "^": [1], "$": [2]}
    for phoneme in body:
        id_map.setdefault(phoneme, [len(id_map)])
    raw["phoneme_id_map"] = id_map
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(raw))  # type: ignore[arg-type]

    sentences = voice.phonemize("test", language_id=_latin_language_id(raw))
    assert [list(s) for s in sentences] == [expected]
    ids = voice.phonemes_to_ids(sentences[0])
    assert ids == [1] + [id_map[p][0] for p in body] + [2]
    assert 0 not in ids


# ---------------------------------------------------------------------------
# speaker_embedding width (#1082)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", _dim_cases(), ids=lambda c: c["name"])
def test_resolve_speaker_embedding_dim(case):
    # "dynamic" stands for any non-integer axis (a symbolic name in ORT).
    graph_dim = case["graph_dim"]
    if "expected_error" in case:
        with pytest.raises(ValueError) as excinfo:
            config_module.resolve_speaker_embedding_dim(graph_dim, case["config_dim"])
        message = str(excinfo.value)
        assert FIXTURE["speaker_embedding_dim"]["error_prefix"] in message
        assert case["expected_error"] in message
        return
    assert (
        config_module.resolve_speaker_embedding_dim(graph_dim, case["config_dim"])
        == case["expected"]
    )


def _session_with_embedding(graph_dim) -> MagicMock:
    session = MagicMock()
    specs = [("input", [1, "phonemes"]), ("input_lengths", [1]), ("scales", [3])]
    if graph_dim is not None:
        axis = "emb_dim" if graph_dim == "dynamic" else graph_dim
        specs += [("speaker_embedding", [1, axis]), ("speaker_embedding_mask", [1, 1])]
    inputs = []
    for name, shape in specs:
        inp = MagicMock()
        inp.name = name
        inp.shape = shape
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [np.zeros((1, 1, 2048), dtype=np.float32)]
    return session


@pytest.mark.parametrize("case", _dim_cases(), ids=lambda c: c["name"])
def test_piper_voice_resolves_dim_when_built(case):
    """PiperVoice resolves the width from its session and config when built,
    and feeds that width as the zero embedding (mask=0)."""
    raw = _base_config()
    if case["config_dim"] is not None:
        raw[FIXTURE["speaker_embedding_dim"]["config_key"]] = case["config_dim"]
    session = _session_with_embedding(case["graph_dim"])
    if "expected_error" in case:
        with pytest.raises(ValueError, match=case["expected_error"]):
            PiperVoice(session=session, config=PiperConfig.from_dict(raw))
        return
    voice = PiperVoice(session=session, config=PiperConfig.from_dict(raw))
    assert voice.speaker_embedding_dim == case["expected"]
    voice.synthesize_ids_to_raw([1] + [0] * 18 + [2])
    feed = session.run.call_args[0][1]
    if case["expected"] is None:
        assert "speaker_embedding" not in feed
    else:
        assert feed["speaker_embedding"].shape == (1, case["expected"])
        assert feed["speaker_embedding_mask"][0, 0] == 0


def test_piper_voice_rejects_embedding_of_other_width():
    session = _session_with_embedding(192)
    voice = PiperVoice(session=session, config=PiperConfig.from_dict(_base_config()))
    with pytest.raises(ValueError, match="piper-plus: speaker_embedding: wrong-dim"):
        voice.synthesize_ids_to_raw(
            [1] + [0] * 18 + [2], speaker_embedding=np.zeros(256, np.float32)
        )


def test_warmup_uses_resolved_dim():
    from piper_plus.voice import _warmup_session

    session = _session_with_embedding("dynamic")
    _warmup_session(session, runs=1, phoneme_length=20, speaker_embedding_dim=256)
    feed = session.run.call_args[0][1]
    assert feed["speaker_embedding"].shape == (1, 256)


# ---------------------------------------------------------------------------
# Entry points with the test models and a real ORT session
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded_scales(monkeypatch):
    """Record the ``scales`` of every ONNX Runtime run (warmup excluded)."""
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    recorded: list[list[float]] = []
    original_run = onnxruntime.InferenceSession.run

    def run(self, output_names, input_feed, *args, **kwargs):
        if "scales" in input_feed:
            recorded.append([float(v) for v in input_feed["scales"]])
        return original_run(self, output_names, input_feed, *args, **kwargs)

    monkeypatch.setattr(onnxruntime.InferenceSession, "run", run)
    return recorded


def _write_model(tmp_path: Path, source_config: Path, **changes) -> tuple[Path, Path]:
    """Copy the test model next to a config.json with *changes* applied."""
    source_model = source_config.with_suffix("")
    model = tmp_path / source_model.name
    model.write_bytes(source_model.read_bytes())
    raw = json.loads(source_config.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    config = tmp_path / f"{model.name}.json"
    config.write_text(json.dumps(raw), encoding="utf-8")
    return model, config


# Long enough (> MIN_PHONEME_IDS) that Strategy B keeps the scales as given.
_JSONL_IDS = [1] + [10, 0] * 12 + [2]


def _fixed_phonemes(self, language_id=None):
    """Stand-in for ``PiperVoice._phonemize_one_factory``: the G2P is not
    under test, every sentence becomes the same long phoneme list."""
    return lambda sentence, language_hint=None: ["^"] + ["a", "_"] * 12 + ["$"]


@requires_models
@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], [0.667, 1.0, 0.8]),
        (["--noise-scale", "0.4", "--noise-w", "0.5"], [0.4, 1.0, 0.5]),
        (["--length-scale", "1.25"], [0.667, 1.25, 0.8]),
    ],
    ids=["config_only", "explicit_equal_to_fallback", "explicit_length"],
)
def test_cli_json_input_uses_config_scales(
    tmp_path, monkeypatch, recorded_scales, flags, expected
):
    """``piper-plus --json-input`` without scale flags uses the config's."""
    import piper_plus.__main__ as cli

    model, config = _write_model(tmp_path, MODEL_CONFIG, inference=ZS_V1_INFERENCE)
    out = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper-plus",
            "--model",
            str(model),
            "--config",
            str(config),
            "--json-input",
            "--output-file",
            str(out),
            *flags,
        ],
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"phoneme_ids": _JSONL_IDS}) + "\n")
    )
    cli.main()
    assert out.exists()
    np.testing.assert_allclose(recorded_scales[-1], expected, atol=1e-6)


@requires_models
def test_cli_text_uses_config_scales(tmp_path, monkeypatch, recorded_scales):
    """``piper-plus --text`` (the G2P path) without scale flags."""
    import piper_plus.__main__ as cli

    model, config = _write_model(tmp_path, MODEL_CONFIG, inference=ZS_V1_INFERENCE)
    # The G2P is not under test: a fixed long phoneme list.
    monkeypatch.setattr(PiperVoice, "_phonemize_one_factory", _fixed_phonemes)
    out = tmp_path / "out.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper-plus",
            "--model",
            str(model),
            "--config",
            str(config),
            "--output-file",
            str(out),
            "hello",
        ],
    )
    cli.main()
    assert out.exists()
    np.testing.assert_allclose(recorded_scales[-1], [0.667, 1.0, 0.8], atol=1e-6)


@requires_models
@pytest.mark.parametrize("value", ["espeak", "text", "Multilingual", ""])
def test_voice_load_rejects_unsupported_phoneme_type(tmp_path, value):
    model, config = _write_model(tmp_path, MODEL_CONFIG, phoneme_type=value)
    with pytest.raises(
        ValueError, match="piper-plus: config: unsupported-phoneme-type"
    ):
        PiperVoice.load(model, config_path=config)


@requires_models
def test_voice_load_rejects_config_dim_mismatch(tmp_path):
    model, config = _write_model(tmp_path, ZS_MODEL_CONFIG, speaker_embedding_dim=256)
    with pytest.raises(
        ValueError, match="piper-plus: speaker_embedding: config-dim-mismatch"
    ):
        PiperVoice.load(model, config_path=config)


@requires_models
def test_voice_load_static_dim(tmp_path):
    model, config = _write_model(tmp_path, ZS_MODEL_CONFIG, speaker_embedding_dim=192)
    voice = PiperVoice.load(model, config_path=config)
    assert voice.speaker_embedding_dim == 192
    no_input = PiperVoice.load(MODEL, config_path=MODEL_CONFIG)
    assert no_input.speaker_embedding_dim is None


def _dynamic_embedding_model(path: Path) -> Path:
    """A graph whose ``speaker_embedding`` width is symbolic.

    ``output`` = ``scales[0]`` broadcast over a fixed 512-sample waveform plus
    the sum of the embedding, so a feed of any width runs.
    """
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["speaker_embedding"], ["emb_sum"]),
            helper.make_node(
                "Slice", ["scales", "start", "end"], ["noise"], name="slice"
            ),
            helper.make_node("Add", ["emb_sum", "noise"], ["level"]),
            helper.make_node("Mul", ["wave", "level"], ["output"]),
        ],
        "dynamic_embedding",
        [
            helper.make_tensor_value_info("input", TensorProto.INT64, [1, "phonemes"]),
            helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
            helper.make_tensor_value_info(
                "speaker_embedding", TensorProto.FLOAT, [1, "emb_dim"]
            ),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 512])],
        initializer=[
            helper.make_tensor("start", TensorProto.INT64, [1], [0]),
            helper.make_tensor("end", TensorProto.INT64, [1], [1]),
            helper.make_tensor("wave", TensorProto.FLOAT, [1, 1, 512], [0.1] * 512),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize(
    ("config_dim", "expected", "error"),
    [
        (256, 256, None),
        (192, 192, None),
        (None, None, "dim-unknown"),
        (0, None, "invalid-config-dim"),
    ],
)
def test_voice_load_dynamic_graph_dim(
    tmp_path, monkeypatch, config_dim, expected, error
):
    """A symbolic width takes the config value; without one the load fails."""
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    model = _dynamic_embedding_model(tmp_path / "dynamic.onnx")
    raw = _base_config()
    if config_dim is not None:
        raw["speaker_embedding_dim"] = config_dim
    config = tmp_path / "dynamic.onnx.json"
    config.write_text(json.dumps(raw), encoding="utf-8")
    if error is not None:
        with pytest.raises(ValueError, match=f"piper-plus: speaker_embedding: {error}"):
            PiperVoice.load(model, config_path=config)
        return
    voice = PiperVoice.load(model, config_path=config)
    assert voice.speaker_embedding_dim == expected
    # Runs with the zero embedding of the resolved width.
    assert voice.synthesize_ids_to_raw([1] + [0] * 18 + [2])


@requires_models
def test_piper_plus_api_uses_config_scales(tmp_path, recorded_scales):
    """``PiperPlus`` (and Wyoming on it) without scale arguments."""
    from piper_plus.api import PiperPlus

    model, config = _write_model(tmp_path, MODEL_CONFIG, inference=ZS_V1_INFERENCE)
    tts = PiperPlus(str(model), config=str(config), device="cpu", download=False)
    assert [tts.noise_scale, tts.length_scale, tts.noise_scale_w] == pytest.approx(
        [0.667, 1.0, 0.8]
    )
    tts._phonemize = lambda text, language=None: (_JSONL_IDS, None, None)
    tts.synthesize("hello world")
    np.testing.assert_allclose(recorded_scales[-1], [0.667, 1.0, 0.8], atol=1e-6)

    explicit = PiperPlus(
        str(model),
        config=str(config),
        device="cpu",
        download=False,
        noise_scale=0.4,
        noise_scale_w=0.5,
    )
    explicit._phonemize = lambda text, language=None: (_JSONL_IDS, None, None)
    explicit.synthesize("hello world")
    np.testing.assert_allclose(recorded_scales[-1], [0.4, 1.0, 0.5], atol=1e-6)


@requires_models
def test_piper_plus_api_rejects_unsupported_phoneme_type(tmp_path):
    from piper_plus.api import PiperPlus

    model, config = _write_model(tmp_path, MODEL_CONFIG, phoneme_type="espeak")
    with pytest.raises(ValueError, match="unsupported-phoneme-type"):
        PiperPlus(str(model), config=str(config), device="cpu", download=False)


@requires_models
def test_engine_synthesize_uses_config_scales(tmp_path, recorded_scales):
    from piper_plus.api import engine

    model, config = _write_model(tmp_path, MODEL_CONFIG, inference=ZS_V1_INFERENCE)
    raw = engine.load_config(config)
    session = engine.create_ort_session(str(model), device="cpu")
    engine.synthesize(session, _JSONL_IDS, config=raw, language_id=0)
    np.testing.assert_allclose(recorded_scales[-1], [0.667, 1.0, 0.8], atol=1e-6)
    engine.synthesize_float(
        session, _JSONL_IDS, config=raw, language_id=0, length_scale=1.5
    )
    np.testing.assert_allclose(recorded_scales[-1], [0.667, 1.5, 0.8], atol=1e-6)


@requires_models
def test_http_server_uses_config_scales_and_dim(tmp_path, recorded_scales):
    """The HTTP server passes unset scales as None and checks the width."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app

    model, config = _write_model(tmp_path, ZS_MODEL_CONFIG, inference=ZS_V1_INFERENCE)
    voice = PiperVoice.load(model, config_path=config)
    voice._phonemize_one_factory = (  # type: ignore[method-assign]
        lambda language_id=None: _fixed_phonemes(voice, language_id)
    )
    synthesize_args = {
        "speaker_id": None,
        "length_scale": None,
        "noise_scale": None,
        "noise_w": None,
        "sentence_silence": 0.0,
    }
    client = TestClient(create_app(voice, synthesize_args))
    resp = client.post("/", json={"text": "hello"})
    assert resp.status_code == 200, resp.text
    np.testing.assert_allclose(recorded_scales[-1], [0.667, 1.0, 0.8], atol=1e-6)

    bad = client.post("/", json={"text": "hello", "speaker_embedding": [0.0] * 256})
    assert bad.status_code == 400
    assert "wrong-dim" in bad.json()["error"]

    good = np.zeros(192, np.float32)
    good[0] = 1.0
    ok = client.post("/", json={"text": "hello", "speaker_embedding": good.tolist()})
    assert ok.status_code == 200, ok.text


def test_inference_config_keeps_unset_scales_none():
    """The CLI's InferenceConfig passes unset scales on as None."""
    from types import SimpleNamespace

    from piper_plus.inference_config import InferenceConfig

    args = SimpleNamespace(
        model="m.onnx",
        config=None,
        speaker=None,
        noise_scale=None,
        length_scale=None,
        noise_w=None,
        volume=1.0,
        sentence_silence=0.2,
        output_raw=False,
        output_file=None,
        output_dir=None,
        auto_play=False,
        cuda=False,
        input_file=None,
        text=None,
    )
    cfg = InferenceConfig.from_args(args)
    synth = cfg.to_synthesize_args()
    assert synth["noise_scale"] is None
    assert synth["length_scale"] is None
    assert synth["noise_w"] is None
    explicit = copy.copy(args)
    explicit.noise_scale = 0.4
    assert (
        InferenceConfig.from_args(explicit).to_synthesize_args()["noise_scale"] == 0.4
    )


# ---------------------------------------------------------------------------
# default_languages (#1442): the languages of a config without a map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", FIXTURE["default_languages"]["cases"], ids=lambda c: c["name"]
)
def test_default_languages_ignore_the_language_block(case):
    """A config without a language_id_map is phonemized over the fixture's
    languages whatever its ``language`` block says (an upstream voice's
    ``en_GB``); the code ``sv`` adds Swedish on a "multilingual" config.
    Go, Rust, C#, C++ and the npm package read the same cases."""
    config = PiperConfig.from_dict(_base_config(**case["config"]))
    # Phonemization never touches the ONNX session.
    voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
    language_id, phonemizer_language = voice._select_language(
        None, case.get("language")
    )
    languages = voice._multilingual_languages(phonemizer_language)
    assert sorted(languages) == case["expected_languages"]
    if "latin_language" in case:
        assert (
            voice._latin_language(language_id, languages, phonemizer_language)
            == case["latin_language"]
        )
    swedish = FIXTURE["default_languages"]["swedish_text"]
    phonemes = voice.phonemize(swedish["text"], language=case.get("language"))
    if case.get("latin_language") == "sv":
        assert phonemes == [swedish["phonemes"]]
    else:
        assert phonemes != [swedish["phonemes"]]
    latin_texts = FIXTURE["default_languages"]["latin_texts"]
    assert latin_texts["sv"] == swedish
    latin = latin_texts.get(case.get("latin_language"))
    if latin is not None:
        assert voice.phonemize(latin["text"], language=case["language"]) == [
            latin["phonemes"]
        ]
    own = latin_texts.get(case.get("language"))
    if own is not None and case.get("latin_language") != case.get("language"):
        assert voice.phonemize(own["text"], language=case["language"]) != [
            own["phonemes"]
        ]
