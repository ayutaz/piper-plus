"""Tests for docker/webui/app.py.

The WebUI app.py depends on gradio and other heavy packages that are not
installed in the training/test virtualenv.  We extract the target
functions directly from the source via ast to avoid importing the full
module.
"""

import ast
import importlib.util
import json
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Extract target functions from app.py without importing the module
# ---------------------------------------------------------------------------
_APP_PY = Path(__file__).resolve().parent / "app.py"
_source = _APP_PY.read_text(encoding="utf-8")

# Parse the constant
_tree = ast.parse(_source)
_SHORT_TEXT_THRESHOLD: int = 10  # fallback
_SAMPLE_TEXTS_KEYS: list[str] = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Assign):
        for _target in _node.targets:
            if isinstance(_target, ast.Name) and _target.id == "_SHORT_TEXT_THRESHOLD":
                _SHORT_TEXT_THRESHOLD = ast.literal_eval(_node.value)
            elif (
                isinstance(_target, ast.Name)
                and _target.id == "SAMPLE_TEXTS"
                and isinstance(_node.value, ast.Dict)
            ):
                _SAMPLE_TEXTS_KEYS = [ast.literal_eval(k) for k in _node.value.keys]


def _extract_function(name: str) -> str:
    """Return the source of a top-level function defined in app.py."""
    for node in _tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise ValueError(f"function {name!r} not found in app.py")


# The config.json helpers app.py imports from piper_train.ort_utils, loaded from
# the file (needs numpy + onnxruntime only) without importing piper_train.
_REPO_ROOT = _APP_PY.parents[2]
_ORT_UTILS_SPEC = importlib.util.spec_from_file_location(
    "_webui_test_ort_utils", _REPO_ROOT / "src/python/piper_train/ort_utils.py"
)
ort_utils = importlib.util.module_from_spec(_ORT_UTILS_SPEC)
_ORT_UTILS_SPEC.loader.exec_module(ort_utils)

# Execute only the function definitions in a minimal namespace
_ns: dict = {
    "_SHORT_TEXT_THRESHOLD": _SHORT_TEXT_THRESHOLD,
    "np": np,
}
exec(  # noqa: S102
    textwrap.dedent(
        """
def _is_short_text(text: str, threshold: int = _SHORT_TEXT_THRESHOLD) -> bool:
    if text.lstrip().startswith(("<speak>", "<speak ")):
        return False
    return sum(1 for c in text if not c.isspace()) <= threshold
"""
    ),
    _ns,
)
_is_short_text = _ns["_is_short_text"]

exec(_extract_function("_build_session_inputs"), _ns)  # noqa: S102
_build_session_inputs = _ns["_build_session_inputs"]


# ---------------------------------------------------------------------------
# Fake ONNX session for _build_session_inputs tests
# ---------------------------------------------------------------------------
class _FakeOnnxInput:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class _FakeOnnxSession:
    def __init__(self, input_specs):
        self._inputs = [_FakeOnnxInput(n, s) for n, s in input_specs]

    def get_inputs(self):
        return self._inputs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestSupportedLanguages:
    """Pin the WebUI's exposed language list to the 6-lang multilingual
    checkpoints we actually ship (CLAUDE.md: ja=0, en=1, zh=2, es=3, fr=4,
    pt=5). G2P supports 8 languages (adds ko + sv), but the trained
    checkpoints have no language embedding for ko/sv, so selecting them
    in the UI would silently fall back to `lid=0` (Japanese) and drop
    unique phonemes. Hide them rather than ship a footgun — these tests
    will fail loudly if anyone re-adds ko/sv without also publishing a
    checkpoint that supports them."""

    EXPECTED_LANGUAGES = {"ja", "en", "zh", "es", "fr", "pt"}

    def test_sample_texts_keys_match_supported_set(self):
        assert set(_SAMPLE_TEXTS_KEYS) == self.EXPECTED_LANGUAGES, (
            f"SAMPLE_TEXTS keys {set(_SAMPLE_TEXTS_KEYS)} drifted from the "
            f"shipped-checkpoint set {self.EXPECTED_LANGUAGES}"
        )

    def test_sv_not_in_sample_texts(self):
        """Regression guard: sv was removed because the 6lang model has no
        sv language embedding (PR alignment with FastAPI server)."""
        assert "sv" not in _SAMPLE_TEXTS_KEYS

    def test_ko_not_in_sample_texts(self):
        """Regression guard: ko is also G2P-supported but checkpoint-less."""
        assert "ko" not in _SAMPLE_TEXTS_KEYS


class TestIsShortText:
    """Boundary-value tests for _is_short_text()."""

    def test_exactly_at_threshold_is_short(self):
        """10 non-whitespace chars -> short (boundary: <=10)."""
        assert _is_short_text("abcdefghij") is True

    def test_one_above_threshold_is_not_short(self):
        """11 non-whitespace chars -> not short (boundary: >10)."""
        assert _is_short_text("abcdefghijk") is False

    def test_ascii_spaces_excluded(self):
        """ASCII spaces are stripped before counting."""
        # "a b c d e f g h i j" has 10 non-space chars
        assert _is_short_text("a b c d e f g h i j") is True

    def test_fullwidth_spaces_excluded(self):
        """Full-width spaces (U+3000) are stripped before counting."""
        assert _is_short_text("\u3000abc\u3000def\u3000ghij\u3000") is True

    def test_mixed_spaces_excluded(self):
        """Both ASCII and full-width spaces are excluded."""
        text = " \u3000a b\u3000c d e f g h i j \u3000"
        assert _is_short_text(text) is True

    def test_short_japanese(self):
        """Short Japanese text (5 chars) -> short."""
        assert _is_short_text("こんにちは") is True

    def test_long_japanese(self):
        """Long Japanese text (>10 chars) -> not short."""
        assert _is_short_text("こんにちは、今日はとても良い天気ですね。") is False

    def test_empty_string(self):
        """Empty string -> short."""
        assert _is_short_text("") is True

    def test_only_spaces(self):
        """Only whitespace -> short (0 effective chars)."""
        assert _is_short_text("   \u3000  ") is True

    def test_ssml_speak_tag_not_short(self):
        """SSML text starting with <speak> is never considered short."""
        assert _is_short_text("<speak>Hi</speak>") is False

    def test_ssml_speak_tag_with_leading_whitespace(self):
        """SSML text with leading whitespace is still detected."""
        assert _is_short_text("  <speak>Hi</speak>") is False

    def test_custom_threshold(self):
        """Custom threshold parameter works correctly."""
        assert _is_short_text("abc", threshold=3) is True
        assert _is_short_text("abcd", threshold=3) is False


# ---------------------------------------------------------------------------
# Issue #426: speaker_embedding feed parity with docker/python-inference
# and src/python_run/piper_plus/voice.py.
# ---------------------------------------------------------------------------
# MB-iSTFT-VITS2 + Voice-Cloning exports declare speaker_embedding /
# speaker_embedding_mask unconditionally (PR #320). When the WebUI fed a
# subset of inputs, ORT raised "Required inputs missing" exactly as in
# issue #426's docker/python-inference report. These tests pin the
# zero-embedding + mask=0 fallback contract.
class TestBuildSessionInputs:
    """Boundary-value tests for _build_session_inputs()."""

    def _phoneme_ids(self, n: int = 5) -> list[int]:
        return list(range(n))

    def test_base_inputs_always_present(self):
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
            ]
        )
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={"ja": 0},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        assert set(inputs) == {"input", "input_lengths", "scales"}
        assert inputs["input"].dtype == np.int64
        assert inputs["input"].shape == (1, 5)
        assert inputs["scales"].dtype == np.float32

    def test_speaker_embedding_declared_feeds_zero_and_mask_zero(self):
        """Canonical contract — mirrors voice.py:200-208."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
                ("speaker_embedding", ["batch", 256]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        )
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={"ja": 0},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
            speaker_embedding_dim=256,
        )
        assert "speaker_embedding" in inputs
        assert "speaker_embedding_mask" in inputs

        emb = inputs["speaker_embedding"]
        assert emb.dtype == np.float32
        assert emb.shape == (1, 256)
        assert np.all(emb == 0.0)

        mask = inputs["speaker_embedding_mask"]
        assert mask.dtype == np.int64
        assert mask.shape == (1, 1)
        # mask=0 → emb_g(sid) fallback (vits/models.py:1015-1037).
        assert mask[0, 0] == 0

    def test_speaker_embedding_absent_no_feed(self):
        """Non-VC models must not receive these inputs (would raise)."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
            ]
        )
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={"ja": 0},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        assert "speaker_embedding" not in inputs
        assert "speaker_embedding_mask" not in inputs

    _DYNAMIC_SPECS = (
        ("input", ["batch", "seq"]),
        ("input_lengths", ["batch"]),
        ("scales", [3]),
        ("speaker_embedding", ["batch", "emb_dim"]),  # non-int axis
        ("speaker_embedding_mask", ["batch", 1]),
    )

    def _build(self, speaker_embedding_dim):
        return _build_session_inputs(
            session=_FakeOnnxSession(list(self._DYNAMIC_SPECS)),
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={"ja": 0},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
            speaker_embedding_dim=speaker_embedding_dim,
        )

    def test_dynamic_emb_dim_uses_the_resolved_width(self):
        """A symbolic axis takes the width resolved at load (Issue #1082)."""
        assert self._build(256)["speaker_embedding"].shape == (1, 256)

    def test_unresolved_emb_dim_is_an_error_not_192(self):
        """No width resolved: dim-unknown, not a guessed 192 (Issue #1082)."""
        with pytest.raises(ValueError, match="dim-unknown"):
            self._build(None)

    def test_sid_lid_prosody_added_when_declared(self):
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
                ("lid", ["batch"]),
                ("prosody_features", ["batch", "seq", 3]),
            ]
        )
        prosody_data = [
            {"a1": 1, "a2": 2, "a3": 3},
            None,
            {"a1": -1, "a2": 0, "a3": 1},
            None,
            None,
        ]
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=prosody_data,
            speaker_id=7,
            language="en",
            language_id_map={"ja": 0, "en": 1},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        assert inputs["sid"].tolist() == [7]
        assert inputs["lid"].tolist() == [1]
        assert inputs["prosody_features"].shape == (1, 5, 3)
        # First entry preserved, None becomes [0, 0, 0].
        assert inputs["prosody_features"][0, 0].tolist() == [1, 2, 3]
        assert inputs["prosody_features"][0, 1].tolist() == [0, 0, 0]

    def test_malformed_export_only_speaker_embedding_raises(self):
        """PR #320 declares speaker_embedding + speaker_embedding_mask as a
        pair. A model with only one declared is a malformed export — fail
        loud here, not with a cryptic ORT error downstream."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("speaker_embedding", ["batch", 256]),
                # speaker_embedding_mask intentionally omitted
            ]
        )
        with pytest.raises(RuntimeError, match="Malformed ONNX export"):
            _build_session_inputs(
                session=session,
                phoneme_ids=self._phoneme_ids(),
                prosody_features_data=[],
                speaker_id=0,
                language="ja",
                language_id_map={"ja": 0},
                noise_scale=0.4,
                length_scale=1.0,
                noise_scale_w=0.5,
            )

    def test_malformed_export_only_mask_raises(self):
        """Inverse — mask declared but embedding missing."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("speaker_embedding_mask", ["batch", 1]),
                # speaker_embedding intentionally omitted
            ]
        )
        with pytest.raises(RuntimeError, match="Malformed ONNX export"):
            _build_session_inputs(
                session=session,
                phoneme_ids=self._phoneme_ids(),
                prosody_features_data=[],
                speaker_id=0,
                language="ja",
                language_id_map={"ja": 0},
                noise_scale=0.4,
                length_scale=1.0,
                noise_scale_w=0.5,
            )


# ---------------------------------------------------------------------------
# Short-text mitigation in synthesize() (issue #1078)
# ---------------------------------------------------------------------------
# synthesize() must run the same short-text steps as PiperVoice
# (docs/spec/short-text-contract.toml) through the shared piper_train helpers:
# ids_have_bos_eos -> prepare_short_text_input (Strategy A + B) -> inference
# with the prepared IDs and scales -> trim_short_text_output with the model's
# durations and the config's hop_size / sample_rate. piper_train is not
# installed in the WebUI test environment, so the helpers are spies here; their
# behaviour is tested in src/python/tests/test_infer_onnx_short_text_plan.py.
class _SynthSession:
    def __init__(self):
        self.last_feed: dict | None = None
        self.durations = np.ones((1, 15), dtype=np.float32)

    def get_inputs(self):
        return [
            _FakeOnnxInput("input", ["batch", "seq"]),
            _FakeOnnxInput("input_lengths", ["batch"]),
            _FakeOnnxInput("scales", [3]),
        ]

    def get_outputs(self):
        return [_FakeOnnxInput("output", None), _FakeOnnxInput("durations", None)]

    def run(self, _output_names, feed):
        self.last_feed = feed
        seq = feed["input"].shape[1]
        return [np.full((1, 1, seq * 512), 0.5, dtype=np.float32), self.durations]


_PLAN_IDS = [9] + [0] * 6 + [5, 6, 7] + [0] * 4 + [10]


def _load_synthesize(phoneme_ids, config, session, calls):
    ns: dict = {
        "np": np,
        "_build_session_inputs": _build_session_inputs,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=RuntimeError),
        "_get_config": lambda _path: config,
        "_get_session": lambda _path: session,
        "_get_speaker_embedding_dim": lambda _path: None,
        "parse_phoneme_type": ort_utils.parse_phoneme_type,
        "resolve_scales": ort_utils.resolve_scales,
        "text_to_phoneme_ids_and_prosody": lambda *_a, **_kw: (
            list(phoneme_ids),
            [None] * len(phoneme_ids),
        ),
    }

    def ids_have_bos_eos(ids, id_map):
        calls.append(("ids_have_bos_eos", list(ids), id_map))
        return True

    def prepare_short_text_input(
        ids, prosody, *, noise_scale, length_scale, noise_scale_w, has_bos_eos=True
    ):
        calls.append(
            (
                "prepare",
                list(ids),
                noise_scale,
                length_scale,
                noise_scale_w,
                has_bos_eos,
            )
        )
        return SimpleNamespace(
            phoneme_ids=list(_PLAN_IDS),
            prosody_features=[None] * len(_PLAN_IDS),
            noise_scale=0.2,
            length_scale=length_scale,
            noise_scale_w=0.2,
        )

    def trim_short_text_output(audio, durations, plan, *, hop_size, sample_rate):
        calls.append(("trim", len(audio), durations, plan, hop_size, sample_rate))
        return audio[:100]

    ns["ids_have_bos_eos"] = ids_have_bos_eos
    ns["prepare_short_text_input"] = prepare_short_text_input
    ns["trim_short_text_output"] = trim_short_text_output
    exec(_extract_function("audio_float_to_int16"), ns)  # noqa: S102
    exec(_extract_function("synthesize"), ns)  # noqa: S102
    return ns["synthesize"]


class TestSynthesizeShortText:
    CONFIG = {
        "audio": {"sample_rate": 44100, "hop_size": 512},
        "phoneme_id_map": {"^": [9], "$": [10], "a": [5]},
        "language_id_map": {},
    }

    def _run(self):
        calls: list = []
        session = _SynthSession()
        synthesize = _load_synthesize([9, 5, 6, 7, 10], self.CONFIG, session, calls)
        result = synthesize("はい。", "model.onnx", 0, "ja", 0.4, 1.0, 0.5)
        return result, session, calls

    def test_runs_the_model_on_the_prepared_ids_and_scales(self):
        _, session, calls = self._run()
        assert ("prepare", [9, 5, 6, 7, 10], 0.4, 1.0, 0.5, True) in calls
        assert session.last_feed["input"][0].tolist() == _PLAN_IDS
        assert session.last_feed["scales"].tolist() == pytest.approx([0.2, 1.0, 0.2])

    def test_checks_bos_eos_with_the_model_id_map(self):
        _, _, calls = self._run()
        assert (
            "ids_have_bos_eos",
            [9, 5, 6, 7, 10],
            self.CONFIG["phoneme_id_map"],
        ) in calls

    def test_trims_with_durations_and_config_audio_settings(self):
        result, session, calls = self._run()
        trims = [c for c in calls if c[0] == "trim"]
        assert len(trims) == 1
        _, n_samples, durations, _plan, hop_size, sample_rate = trims[0]
        assert n_samples == len(_PLAN_IDS) * 512
        assert durations is session.durations
        assert (hop_size, sample_rate) == (512, 44100)
        assert result[0] == 44100
        assert len(result[1]) == 100


# ---------------------------------------------------------------------------
# config.json interpretation (Issues #1071, #1082)
# ---------------------------------------------------------------------------
# Shared fixture tests/fixtures/config/config_interpretation_cases.json:
# scales = slider / caller value > config.json ``inference`` > 0.4 / 1.0 /
# 0.5; only openjtalk / bilingual / multilingual are accepted as
# ``phoneme_type``; the speaker_embedding width is resolved when the model
# loads. The sliders start at the model's ``inference`` values.
_CONFIG_FIXTURE = json.loads(
    (_REPO_ROOT / "tests/fixtures/config/config_interpretation_cases.json").read_text(
        encoding="utf-8"
    )
)
_SCALE_CASES = _CONFIG_FIXTURE["scales"]["cases"]
_PHONEME_TYPE_CASES = _CONFIG_FIXTURE["phoneme_type"]["cases"]
_DIM_CASES = _CONFIG_FIXTURE["speaker_embedding_dim"]["cases"]


def _expected_scales(case):
    e = case["expected"]
    return [e["noise_scale"], e["length_scale"], e["noise_w"]]


def _write_model(tmp_path, **config):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"\x00")
    base = {"phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [5]}}
    base.update(config)
    (tmp_path / "model.onnx.json").write_text(json.dumps(base), encoding="utf-8")
    return str(model)


def _load_app_functions(*names, **extra):
    ns: dict = {
        # ``_get_session`` is annotated ``-> onnxruntime.InferenceSession``.
        # Python < 3.14 evaluates that annotation when ``exec`` defines the
        # function, so the name must exist even though the tests never open
        # a real session.
        "onnxruntime": SimpleNamespace(InferenceSession=object),
        "json": json,
        "Path": Path,
        "np": np,
        "threading": threading,
        "_cache_lock": threading.Lock(),
        "_config_cache": {},
        "_session_cache": {},
        "_speaker_embedding_dim_cache": {},
        "parse_phoneme_type": ort_utils.parse_phoneme_type,
        "resolve_scales": ort_utils.resolve_scales,
        "resolve_session_speaker_embedding_dim": (
            ort_utils.resolve_session_speaker_embedding_dim
        ),
        "print_model_notice": lambda *_a, **_kw: None,
        **extra,
    }
    for name in ("load_config", *names):
        exec(_extract_function(name), ns)  # noqa: S102
    return ns


class TestModelScales:
    @pytest.mark.parametrize(
        "case",
        [c for c in _SCALE_CASES if not c["explicit"]],
        ids=lambda c: c["name"],
    )
    def test_sliders_start_at_the_config_values(self, tmp_path, case):
        inference = case["config_inference"]
        model = _write_model(
            tmp_path, **({} if inference is None else {"inference": inference})
        )
        ns = _load_app_functions("model_scales")
        assert list(ns["model_scales"](model)) == pytest.approx(
            _expected_scales(case), abs=1e-6
        )

    def test_no_model_takes_the_fallback(self):
        ns = _load_app_functions("model_scales")
        fallback = _CONFIG_FIXTURE["scales"]["fallback"]
        assert list(ns["model_scales"](None)) == pytest.approx(
            [fallback["noise_scale"], fallback["length_scale"], fallback["noise_w"]]
        )

    def test_sliders_have_no_hardcoded_initial_value(self):
        for label in ("Noise Scale", "Length Scale", "Noise Scale W"):
            for value in ("0.4", "1.0", "0.5"):
                assert f'value={value}, label="{label}"' not in _source


class TestSynthesizeScales:
    """synthesize() is what the button calls: caller value > config > fallback."""

    @pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, case):
        config = dict(TestSynthesizeShortText.CONFIG)
        if case["config_inference"] is not None:
            config["inference"] = case["config_inference"]
        calls: list = []
        synthesize = _load_synthesize(
            [9] + [5] * 20 + [10], config, _SynthSession(), calls
        )
        explicit = case["explicit"]
        synthesize(
            "こんにちは",
            "model.onnx",
            0,
            "ja",
            explicit.get("noise_scale"),
            explicit.get("length_scale"),
            explicit.get("noise_w"),
        )
        prepares = [c for c in calls if c[0] == "prepare"]
        assert list(prepares[0][2:5]) == pytest.approx(_expected_scales(case), abs=1e-6)


class TestConfigPhonemeType:
    @pytest.mark.parametrize("case", _PHONEME_TYPE_CASES, ids=lambda c: c["name"])
    def test_config_load(self, tmp_path, case):
        extra = {"phoneme_type": case["value"]} if case["present"] else {}
        model = _write_model(tmp_path, **extra)
        ns = _load_app_functions("_get_config")
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                ns["_get_config"](model)
            message = str(excinfo.value)
            assert message.startswith(_CONFIG_FIXTURE["phoneme_type"]["error_prefix"])
            assert case["expected_error"] in message
        else:
            config = ns["_get_config"](model)
            assert ort_utils.parse_phoneme_type(config) == case["expected_kind"]

    @pytest.mark.parametrize("language", ["ja", "en"])
    @pytest.mark.parametrize(
        "case",
        [c for c in _PHONEME_TYPE_CASES if "expected_error" not in c],
        ids=lambda c: c["name"],
    )
    def test_synthesize_passes_the_phoneme_type(self, case, language):
        """synthesize() hands the parsed phoneme_type to
        ``piper_train.infer_onnx.text_to_phoneme_ids_and_prosody``, which picks
        the phonemizer and the ID layout from it alone (openjtalk: Japanese G2P,
        no PAD, whatever num_languages / language_id_map hold; tested in
        src/python/tests/test_config_interpretation.py)."""
        config = {
            "audio": {"sample_rate": 22050, "hop_size": 256},
            "phoneme_id_map": {"_": [0], "^": [9], "$": [10], "a": [5]},
        }
        config.update(json.loads(json.dumps(case.get("config", {}))))
        if case["present"]:
            config["phoneme_type"] = case["value"]
        calls: list = []
        synthesize = _load_synthesize([9, 5, 10], config, _SynthSession(), calls)
        seen: list[dict] = []

        def spy(text, phoneme_id_map, **kwargs):
            seen.append({"text": text, "phoneme_id_map": phoneme_id_map, **kwargs})
            return [9, 5, 10], [None, None, None]

        synthesize.__globals__["text_to_phoneme_ids_and_prosody"] = spy
        synthesize("test", "model.onnx", 0, language, 0.4, 1.0, 0.5)
        assert len(seen) == 1
        assert seen[0]["phoneme_type"] == case["expected_kind"]
        assert seen[0]["language"] == language
        assert seen[0]["language_id_map"] == config.get("language_id_map", {})


class TestConfigSpeakerEmbeddingDim:
    @pytest.mark.parametrize("case", _DIM_CASES, ids=lambda c: c["name"])
    def test_model_load(self, tmp_path, case):
        specs = [
            ("input", ["batch", "seq"]),
            ("input_lengths", ["batch"]),
            ("scales", [3]),
        ]
        if case["graph_dim"] is not None:
            axis = "emb_dim" if case["graph_dim"] == "dynamic" else case["graph_dim"]
            specs += [
                ("speaker_embedding", ["batch", axis]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        extra = (
            {}
            if case["config_dim"] is None
            else {"speaker_embedding_dim": case["config_dim"]}
        )
        model = _write_model(tmp_path, **extra)
        warmups: list = []
        ns = _load_app_functions(
            "_get_config",
            "_get_session",
            "_get_speaker_embedding_dim",
            create_session_with_cache=lambda *_a, **_kw: _FakeOnnxSession(specs),
            warmup_onnx_session=lambda _s, **kw: warmups.append(kw),
        )
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                ns["_get_session"](model)
            message = str(excinfo.value)
            assert message.startswith(
                _CONFIG_FIXTURE["speaker_embedding_dim"]["error_prefix"]
            )
            assert case["expected_error"] in message
            assert warmups == []
            return
        assert ns["_get_speaker_embedding_dim"](model) == case["expected"]
        assert warmups == [{"speaker_embedding_dim": case["expected"]}]
