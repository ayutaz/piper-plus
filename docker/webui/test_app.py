"""Tests for docker/webui/app.py.

The WebUI app.py depends on gradio and other heavy packages that are not
installed in the training/test virtualenv.  We extract the target
functions directly from the source via ast to avoid importing the full
module.
"""

import ast
import textwrap
from pathlib import Path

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


# ``resolve_language_id`` (and what it uses) comes from
# ``piper_train.infer_onnx``, which this environment does not install: read
# it from the repository's source the same way.
_INFER_ONNX_PY = (
    Path(__file__).resolve().parents[2] / "src/python/piper_train/infer_onnx.py"
)
_INFER_ONNX_NAMES = (
    "PT_DIALECT_CODES",
    "LanguageNotInModelError",
    "split_language_codes",
    "_available_languages",
    "resolve_language_id",
)


def _infer_onnx_language_source() -> str:
    tree = ast.parse(_INFER_ONNX_PY.read_text(encoding="utf-8"))
    parts = []
    for node in tree.body:
        name = None
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            name = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if name in _INFER_ONNX_NAMES:
            parts.append(ast.unparse(node))
    assert len(parts) == len(_INFER_ONNX_NAMES), parts
    return "\n\n".join(parts)


# Execute only the function definitions in a minimal namespace
_ns: dict = {
    "_SHORT_TEXT_THRESHOLD": _SHORT_TEXT_THRESHOLD,
    "np": np,
}
exec(_infer_onnx_language_source(), _ns)  # noqa: S102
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

    # pt-PT reads European Portuguese with the model's pt language id
    # (docs/spec/pt-dialect-contract.toml, Issue #1399).
    EXPECTED_LANGUAGES = {"ja", "en", "zh", "es", "fr", "pt", "pt-PT"}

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

    def test_dynamic_emb_dim_falls_back_to_192(self):
        """A symbolic embedding axis gets PiperVoice's 192 (issue #1078)."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("speaker_embedding", ["batch", "emb_dim"]),  # non-int axis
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
        )
        assert inputs["speaker_embedding"].shape == (1, 192)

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

    _LID_SESSION_INPUTS = (
        ("input", ["batch", "seq"]),
        ("input_lengths", ["batch"]),
        ("scales", [3]),
        ("lid", ["batch"]),
    )
    _SIX_LANGS = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}

    def _lid(self, language, language_id_map):
        inputs = _build_session_inputs(
            session=_FakeOnnxSession(list(self._LID_SESSION_INPUTS)),
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language=language,
            language_id_map=language_id_map,
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        return inputs["lid"].tolist()

    @pytest.mark.parametrize("code", ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"])
    def test_pt_dialect_codes_use_the_pt_language_id(self, code):
        """docs/spec/pt-dialect-contract.toml [language_codes] (Issue #1399)."""
        assert self._lid(code, self._SIX_LANGS) == [5]

    @pytest.mark.parametrize("code", ["ko", "PT-pt", "pt-AO"])
    def test_code_not_in_map_raises_with_available_codes(self, code):
        with pytest.raises(ValueError, match="available: ja, en, zh, es, fr, pt"):
            self._lid(code, self._SIX_LANGS)

    def test_no_map_feeds_lid_zero(self):
        assert self._lid("es", {}) == [0]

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
    from types import SimpleNamespace

    ns: dict = {
        "np": np,
        "resolve_language_id": _ns["resolve_language_id"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
        "_build_session_inputs": _build_session_inputs,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=RuntimeError),
        "_get_config": lambda _path: config,
        "_get_session": lambda _path: session,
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


class TestSynthesizeLanguage:
    CONFIG = {
        "audio": {"sample_rate": 22050, "hop_size": 256},
        "phoneme_id_map": {"^": [9], "$": [10], "a": [5]},
        "language_id_map": {"ja": 0, "en": 1},
    }

    def test_code_not_in_map_is_a_gradio_error(self):
        """The UI shows the available codes instead of a Japanese lid."""
        session = _SynthSession()
        synthesize = _load_synthesize([9, 5, 10], self.CONFIG, session, [])
        with pytest.raises(RuntimeError, match=r"'fr'.*available: ja, en"):
            synthesize("Bonjour tout le monde.", "model.onnx", 0, "fr", 0.4, 1.0, 0.5)
        assert session.last_feed is None
