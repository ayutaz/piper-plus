"""Tests for docker/webui/app.py.

The WebUI app.py depends on gradio and other heavy packages that are not
installed in the training/test virtualenv.  We extract the target
functions directly from the source via ast to avoid importing the full
module.
"""

import ast
import importlib.util
import json
import sys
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
# ``resolve_language_id`` and ``resolve_hop_size`` (and what they use) come
# from ``piper_train.infer_onnx``, which this environment does not install:
# read them from the repository's source the same way.
_INFER_ONNX_PY = (
    Path(__file__).resolve().parents[2] / "src/python/piper_train/infer_onnx.py"
)
_INFER_ONNX_NAMES = (
    "PT_DIALECT_CODES",
    "LanguageNotInModelError",
    "split_language_codes",
    "_available_languages",
    "resolve_language_id",
    "DEFAULT_HOP_SIZE",
    "resolve_hop_size",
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
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
        if name in _INFER_ONNX_NAMES:
            parts.append(ast.unparse(node))
    assert len(parts) == len(_INFER_ONNX_NAMES), parts
    return "\n\n".join(parts)


# piper_plus_g2p is not installed in the WebUI test environment
# (environments/webui holds the piper-plus runtime; the Docker image installs
# piper_plus_g2p with piper_train), so app.py's SSMLParser and Phonemizer come
# from the source tree's ssml.py and base.py (stdlib only), loaded under
# private module names so other tests in the same run keep their own imports.
def _load_g2p_module(name: str):
    path = None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "src" / "python" / "g2p" / "piper_plus_g2p" / f"{name}.py"
        if candidate.exists():
            path = candidate
            break
    if path is None:
        raise FileNotFoundError(f"src/python/g2p/piper_plus_g2p/{name}.py")
    module_name = f"_webui_test_piper_plus_g2p_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_G2P_SSML = _load_g2p_module("ssml")
_G2P_BASE = _load_g2p_module("base")


# Execute only the function definitions in a minimal namespace
_ns: dict = {
    "_SHORT_TEXT_THRESHOLD": _SHORT_TEXT_THRESHOLD,
    "np": np,
    "SSMLParser": _G2P_SSML.SSMLParser,
}
exec(_infer_onnx_language_source(), _ns)  # noqa: S102
exec(_extract_function("_is_short_text"), _ns)  # noqa: S102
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


def _find_fixture(relative: str) -> Path:
    """``relative`` is the path from the repository root, written in full so
    scripts/check_helper_fixture_triggers.py sees which fixture is opened."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(relative)


_SSML_FIXTURE = json.loads(
    _find_fixture("tests/fixtures/ssml/contract.json").read_text(encoding="utf-8")
)
_SHORT_TEXT_CASES = json.loads(
    _find_fixture("tests/fixtures/short_text/contract.json").read_text(encoding="utf-8")
)["is_short_cases"]


class TestSsmlDetection:
    """Strategy C skips detected SSML (#1092 / #1080), as the other runtimes."""

    def test_detection_regex_matches_fixture(self):
        """app.py detects SSML with piper_plus_g2p's SSMLParser.is_ssml."""
        assert "SSMLParser.is_ssml(" in _extract_function("_is_short_text")
        assert (
            _G2P_SSML.SSMLParser._RE_SSML.pattern == _SSML_FIXTURE["detection"]["regex"]
        )

    @pytest.mark.parametrize(
        "case", _SHORT_TEXT_CASES, ids=[c["name"] for c in _SHORT_TEXT_CASES]
    )
    def test_is_short_text_matches_shared_cases(self, case):
        assert _is_short_text(case["text"]) is case["is_short"]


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
    ns: dict = {
        "np": np,
        "resolve_language_id": _ns["resolve_language_id"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
        "_build_session_inputs": _build_session_inputs,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=RuntimeError),
        "SSMLParser": _G2P_SSML.SSMLParser,
        "Phonemizer": _G2P_BASE.Phonemizer,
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
    ns["resolve_hop_size"] = _ns["resolve_hop_size"]
    ns["prepare_short_text_input"] = prepare_short_text_input
    ns["trim_short_text_output"] = trim_short_text_output
    for name in (
        "audio_float_to_int16",
        "_strip_control_chars",
        "_synthesize_utterance",
        "_synthesize_ssml",
        "synthesize",
    ):
        exec(_extract_function(name), ns)  # noqa: S102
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

    @pytest.mark.parametrize("hop", ["512", True, 0, -256, 512.5, None])
    def test_trim_hop_falls_back_to_the_default_like_infer_onnx(self, hop):
        """synthesize() reads the hop with piper_train's resolve_hop_size
        (issue #1084): a value that is not a positive whole number trims
        with the default 256, as every runtime does
        (tests/fixtures/short_text/contract.json trim.hop_size_cases)."""
        calls: list = []
        config = {**self.CONFIG, "audio": {"sample_rate": 44100, "hop_size": hop}}
        synthesize = _load_synthesize([9, 5, 6, 7, 10], config, _SynthSession(), calls)
        synthesize("はい。", "model.onnx", 0, "ja", 0.4, 1.0, 0.5)
        trims = [c for c in calls if c[0] == "trim"]
        assert [t[4] for t in trims] == [256]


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

    @pytest.mark.parametrize("code", ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"])
    def test_ssml_segments_read_the_code_with_the_pt_id(self, code):
        """SSML (#1080) passes the code to the G2P of every segment and feeds
        the id of ``pt``, as plain text does (Issue #1399)."""

        class _LidSession(_SynthSession):
            def __init__(self):
                super().__init__()
                self.feeds: list[dict] = []

            def get_inputs(self):
                return [*super().get_inputs(), _FakeOnnxInput("lid", [1])]

            def run(self, output_names, feed):
                self.feeds.append(feed)
                return super().run(output_names, feed)

        config = {**self.CONFIG, "language_id_map": {"ja": 0, "en": 1, "pt": 5}}
        session = _LidSession()
        synthesize = _load_synthesize([9, 5, 10], config, session, [])
        languages: list[str] = []

        def text_to_phoneme_ids_and_prosody(_text, _id_map, *, language, **_kw):
            languages.append(language)
            return [9, 5, 10], [None] * 3

        synthesize.__globals__["text_to_phoneme_ids_and_prosody"] = (
            text_to_phoneme_ids_and_prosody
        )
        synthesize.__globals__["_SSML_SENTENCE_SILENCE"] = 0.0
        synthesize(
            '<speak>noite<break time="10ms"/>leite</speak>',
            "model.onnx",
            0,
            code,
            0.4,
            1.0,
            0.5,
        )
        assert languages == [code, code]
        assert [feed["lid"].tolist() for feed in session.feeds] == [[5], [5]]

    def test_ssml_code_not_in_map_is_a_gradio_error(self):
        session = _SynthSession()
        synthesize = _load_synthesize([9, 5, 10], self.CONFIG, session, [])
        with pytest.raises(RuntimeError, match=r"'fr'.*available: ja, en"):
            synthesize(
                '<speak><break time="10ms"/></speak>',
                "model.onnx",
                0,
                "fr",
                0.4,
                1.0,
                0.5,
            )
        assert session.last_feed is None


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


# SSML synthesis in synthesize() (#1080)
# ---------------------------------------------------------------------------
# synthesize() renders SSML by the rules of the Python runtime
# (PiperVoice._render_ssml, docs/spec/ssml-contract.toml [synthesis]): the
# document is parsed by piper_plus_g2p.ssml (the image installs it with
# piper_train); each segment's text is synthesized at length_scale x rate; a
# <break> adds round(sample_rate * break_ms / 1000) zero samples; when anything
# was output, round(sentence_silence * sample_rate) zero samples end the
# document. The expected steps come from the shared fixture
# tests/fixtures/ssml/contract.json ``synthesis_cases``.
_SYNTHESIS_CASES = _SSML_FIXTURE["synthesis_cases"]
_MARK_SAMPLES = 40
_MARK_VALUE = 32767  # a constant 0.5 marker after audio_float_to_int16


class _GrError(Exception):
    pass


class _MarkerSession:
    """A fake model: each run returns a constant marker of non-zero samples.

    ``samples_per_length_scale`` makes the marker length follow the
    length_scale fed to the model (for the prosody-rate test).
    """

    def __init__(self, samples_per_length_scale: int | None = None):
        self.samples_per_length_scale = samples_per_length_scale
        self.feeds: list[dict] = []

    def get_inputs(self):
        return [
            _FakeOnnxInput("input", ["batch", "seq"]),
            _FakeOnnxInput("input_lengths", ["batch"]),
            _FakeOnnxInput("scales", [3]),
        ]

    def get_outputs(self):
        return [_FakeOnnxInput("output", None)]

    def run(self, _output_names, feed):
        self.feeds.append(feed)
        if self.samples_per_length_scale is None:
            n = _MARK_SAMPLES
        else:
            n = round(self.samples_per_length_scale * float(feed["scales"][1]))
        return [np.full((1, 1, n), 0.5, dtype=np.float32)]


def _load_app_synthesize(
    sample_rate: int,
    session,
    calls: list,
    *,
    sentence_silence: float | None = None,
):
    """synthesize() of app.py with the model, G2P and Gradio replaced.

    Every top-level function of app.py is defined in one namespace (so the
    helpers synthesize() calls are the real ones), then the I/O pieces are
    replaced: the config and session caches, the phonemizer (records the text
    it gets) and the short-text helpers (record the length_scale, pass the
    IDs and audio through).
    """
    ns: dict = {
        "np": np,
        "re": __import__("re"),
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=_GrError),
        "SSMLParser": _G2P_SSML.SSMLParser,
        "Phonemizer": _G2P_BASE.Phonemizer,
        # app.py imports these from piper_train.infer_onnx (Issue #1399).
        "resolve_language_id": _ns["resolve_language_id"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
    }
    for node in _tree.body:
        if isinstance(node, ast.Assign):
            try:
                exec(ast.unparse(node), ns)  # noqa: S102
            except NameError:
                pass  # needs a module app.py imports (threading, ...)
    for node in _tree.body:
        if isinstance(node, ast.FunctionDef):
            try:
                exec(ast.unparse(node), ns)  # noqa: S102
            except NameError:
                pass  # an annotation names onnxruntime; replaced below

    config = {
        "audio": {"sample_rate": sample_rate, "hop_size": 256},
        "phoneme_id_map": {"^": [1], "$": [3], "a": [2]},
        "language_id_map": {},
    }

    def text_to_phoneme_ids_and_prosody(text, _id_map, **_kw):
        calls.append(("g2p", text))
        ids = [1] + [2] * max(1, len(text)) + [3]
        return ids, [None] * len(ids)

    def prepare_short_text_input(
        ids, prosody, *, noise_scale, length_scale, noise_scale_w, has_bos_eos=True
    ):
        calls.append(("length_scale", length_scale))
        return SimpleNamespace(
            phoneme_ids=list(ids),
            prosody_features=list(prosody),
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
        )

    ns.update(
        {
            "_get_config": lambda _path: config,
            "_get_session": lambda _path: session,
            "_get_speaker_embedding_dim": lambda _path: None,
            "parse_phoneme_type": ort_utils.parse_phoneme_type,
            "resolve_scales": ort_utils.resolve_scales,
            "text_to_phoneme_ids_and_prosody": text_to_phoneme_ids_and_prosody,
            "ids_have_bos_eos": lambda _ids, _map: True,
            # piper_train.infer_onnx.resolve_hop_size, read from the source
            # tree like resolve_language_id.
            "resolve_hop_size": _ns["resolve_hop_size"],
            "prepare_short_text_input": prepare_short_text_input,
            "trim_short_text_output": lambda audio, *_a, **_kw: audio,
        }
    )
    if sentence_silence is not None:
        ns["_SSML_SENTENCE_SILENCE"] = sentence_silence
    return ns["synthesize"]


def _speech_steps(calls: list) -> list[tuple[str, float]]:
    texts = [c[1] for c in calls if c[0] == "g2p"]
    scales = [c[1] for c in calls if c[0] == "length_scale"]
    assert len(texts) == len(scales), calls
    return list(zip(texts, scales, strict=True))


class TestSynthesizeSsmlContract:
    """contract.json ``synthesis_cases`` through synthesize() (#1080)."""

    BASE_LENGTH_SCALE = 1.1

    @pytest.mark.parametrize(
        "case", _SYNTHESIS_CASES, ids=[c["id"] for c in _SYNTHESIS_CASES]
    )
    def test_synthesis_case(self, case):
        calls: list = []
        session = _MarkerSession()
        synthesize = _load_app_synthesize(
            case["sample_rate"],
            session,
            calls,
            sentence_silence=case["sentence_silence"],
        )
        result = synthesize(
            case["ssml"], "model.onnx", 0, "en", 0.4, self.BASE_LENGTH_SCALE, 0.5
        )

        expected_speech = [
            (step["speech"], self.BASE_LENGTH_SCALE * step["rate"])
            for step in case["expected"]
            if "speech" in step
        ]
        steps = _speech_steps(calls)
        assert [t for t, _ in steps] == [t for t, _ in expected_speech]
        assert [s for _, s in steps] == pytest.approx([s for _, s in expected_speech])

        layout = [
            np.full(_MARK_SAMPLES, _MARK_VALUE, dtype=np.int16)
            if "speech" in step
            else np.zeros(step["silence"], dtype=np.int16)
            for step in case["expected"]
        ]
        expected_audio = (
            np.concatenate(layout) if layout else np.zeros(0, dtype=np.int16)
        )
        assert result is not None
        sample_rate, audio = result
        assert sample_rate == case["sample_rate"]
        assert np.asarray(audio).tolist() == expected_audio.tolist()


class TestSynthesizeSsml:
    def test_break_inserts_silence_between_segments(self):
        calls: list = []
        synthesize = _load_app_synthesize(
            22050, _MarkerSession(), calls, sentence_silence=0.0
        )
        _, audio = synthesize(
            '<speak>こんにちは<break time="500ms"/>さようなら</speak>',
            "model.onnx",
            0,
            "ja",
            0.4,
            1.0,
            0.5,
        )
        assert [t for t, _ in _speech_steps(calls)] == ["こんにちは", "さようなら"]
        audio = np.asarray(audio)
        assert len(audio) == 2 * _MARK_SAMPLES + 11025
        assert np.all(audio[_MARK_SAMPLES : _MARK_SAMPLES + 11025] == 0)
        assert np.all(audio[:_MARK_SAMPLES] != 0)
        assert np.all(audio[-_MARK_SAMPLES:] != 0)

    @pytest.mark.parametrize(
        ("rate", "expected_samples"),
        [("x-slow", 1500), ("medium", 1000), ("fast", 800), ("50%", 2000)],
    )
    def test_prosody_rate_changes_length(self, rate, expected_samples):
        calls: list = []
        synthesize = _load_app_synthesize(
            22050,
            _MarkerSession(samples_per_length_scale=1000),
            calls,
            sentence_silence=0.0,
        )
        _, audio = synthesize(
            f'<speak><prosody rate="{rate}">こんにちは、元気ですか</prosody></speak>',
            "model.onnx",
            0,
            "ja",
            0.4,
            1.0,
            0.5,
        )
        assert [t for t, _ in _speech_steps(calls)] == ["こんにちは、元気ですか"]
        assert len(audio) == expected_samples

    def test_prosody_rate_multiplies_the_config_length_scale(self):
        """#1071 x #1080: a scale left None takes config.json's ``inference``
        value first, and the segment's rate multiplies that value."""
        calls: list = []
        synthesize = _load_app_synthesize(
            22050, _MarkerSession(), calls, sentence_silence=0.0
        )
        config = synthesize.__globals__["_get_config"]("model.onnx")
        config["inference"] = {
            "noise_scale": 0.667,
            "length_scale": 0.8,
            "noise_w": 0.8,
        }
        synthesize(
            '<speak><prosody rate="x-slow">こんにちは</prosody></speak>',
            "model.onnx",
            0,
            "ja",
            None,
            None,
            None,
        )
        assert _speech_steps(calls) == [("こんにちは", pytest.approx(0.8 * 1.5))]

    def test_default_sentence_silence_is_piper_voice_default(self):
        """Without an override the document ends with 0.2 s (PiperVoice's
        DEFAULT_SENTENCE_SILENCE): 4410 samples at 22050 Hz."""
        calls: list = []
        synthesize = _load_app_synthesize(22050, _MarkerSession(), calls)
        _, audio = synthesize(
            "<speak>こんにちは</speak>", "model.onnx", 0, "ja", 0.4, 1.0, 0.5
        )
        assert len(audio) == _MARK_SAMPLES + 4410
        assert np.all(np.asarray(audio)[_MARK_SAMPLES:] == 0)

    def test_control_characters_are_stripped_before_detection(self):
        """input-sanitize-contract: U+001C is removed first, so the input is
        SSML (``leading_info_separator``)."""
        calls: list = []
        synthesize = _load_app_synthesize(
            22050, _MarkerSession(), calls, sentence_silence=0.0
        )
        _, audio = synthesize(
            '\u001c<speak>A<break time="10ms"/>B</speak>',
            "model.onnx",
            0,
            "en",
            0.4,
            1.0,
            0.5,
        )
        assert [t for t, _ in _speech_steps(calls)] == ["A", "B"]
        assert len(audio) == 2 * _MARK_SAMPLES + 220

    def test_ssml_over_the_size_limit_is_a_gradio_error(self):
        limit = _SSML_FIXTURE["size_limit"]["max_code_points"]
        calls: list = []
        synthesize = _load_app_synthesize(22050, _MarkerSession(), calls)
        with pytest.raises(_GrError, match="too large"):
            synthesize(
                "<speak>" + "a" * limit + "</speak>",
                "model.onnx",
                0,
                "en",
                0.4,
                1.0,
                0.5,
            )
        assert calls == []

    @pytest.mark.parametrize(
        ("ssml", "speech", "break_ms"),
        [
            ('<speak>Hello<break time="1s"/>.</speak>', "Hello", 1000),
            ('<speak>こんにちは<break time="500ms"/>。</speak>', "こんにちは", 500),
        ],
    )
    def test_punctuation_only_segment_is_not_an_error(self, ssml, speech, break_ms):
        """PiperVoice._render_ssml synthesizes a punctuation-only segment by
        its IDs and never fails on it. When no ID can be made for the
        segment, its audio is skipped and the break and the document silence
        stay. The fake model rejects an empty input, as ORT does."""
        calls: list = []

        class _RejectsEmpty(_MarkerSession):
            def run(self, output_names, feed):
                if feed["input"].shape[1] == 0:
                    raise ValueError("empty input")
                return super().run(output_names, feed)

        synthesize = _load_app_synthesize(22050, _RejectsEmpty(), calls)
        speak_ids = synthesize.__globals__["text_to_phoneme_ids_and_prosody"]

        def text_to_phoneme_ids_and_prosody(text, id_map, **kw):
            if text == speech:
                return speak_ids(text, id_map, **kw)
            calls.append(("g2p", text))
            return [], []

        synthesize.__globals__["text_to_phoneme_ids_and_prosody"] = (
            text_to_phoneme_ids_and_prosody
        )
        _, audio = synthesize(ssml, "model.onnx", 0, "en", 0.4, 1.0, 0.5)
        audio = np.asarray(audio)
        punctuation = ssml[ssml.index("/>") + 2 : ssml.index("</speak>")]
        assert [c[1] for c in calls if c[0] == "g2p"] == [speech, punctuation]
        assert len(audio) == _MARK_SAMPLES + round(22050 * break_ms / 1000) + 4410
        assert np.all(audio[:_MARK_SAMPLES] != 0)
        assert np.all(audio[_MARK_SAMPLES:] == 0)

    def test_plain_text_is_one_utterance(self):
        """Plain text keeps the one-call path (no SSML parsing, no silence)."""
        calls: list = []
        synthesize = _load_app_synthesize(
            22050, _MarkerSession(), calls, sentence_silence=0.2
        )
        text = 'Hello <break time="500ms"/> world, how are you?'
        _, audio = synthesize(text, "model.onnx", 0, "en", 0.4, 1.0, 0.5)
        assert _speech_steps(calls) == [(text, 1.0)]
        assert len(audio) == _MARK_SAMPLES
