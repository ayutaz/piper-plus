"""Tests for docker/webui/app.py.

The WebUI app.py depends on gradio and other heavy packages that are not
installed in the training/test virtualenv.  We extract the target
functions directly from the source via ast to avoid importing the full
module.
"""

import ast
import importlib.util
import json
import logging
import shutil
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pytest


# ---------------------------------------------------------------------------
# Extract target functions from app.py without importing the module
# ---------------------------------------------------------------------------
_APP_PY = Path(__file__).resolve().parent / "app.py"
_REPO_ROOT = _APP_PY.parents[2]
_source = _APP_PY.read_text(encoding="utf-8")


def _load_ort_utils():
    """piper_train/ort_utils.py, which app.py imports its feed helpers from.

    piper_train is not installed in the WebUI test environment; the module
    needs only numpy, onnxruntime and its sibling ort_import, so it is loaded
    from its file, under a stand-in parent package (piper_train/__init__.py
    would import torch) that resolves ``from .ort_import import ...``.
    """
    package_dir = _REPO_ROOT / "src" / "python" / "piper_train"
    package = types.ModuleType("webui_test_piper_train")
    package.__path__ = [str(package_dir)]
    sys.modules.setdefault("webui_test_piper_train", package)
    spec = importlib.util.spec_from_file_location(
        "webui_test_piper_train.ort_utils", package_dir / "ort_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_ort_utils = _load_ort_utils()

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


# The config.json helpers (parse_phoneme_type, resolve_scales, ...) come from
# the same piper_train.ort_utils module loaded above.
ort_utils = _ort_utils
# The checks of the request that synthesize() makes before the model runs
# (B-2: docs/spec/inference-input-contract.toml [speaker_id], [scales]).
_REQUEST_CHECKS = {
    "check_speaker_id": _ort_utils.check_speaker_id,
    "check_scales": _ort_utils.check_scales,
    "config_num_speakers": _ort_utils.config_num_speakers,
}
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
    "LANGUAGE_ID_ERROR_PREFIX",
    "UNKNOWN_LANGUAGE_CODE_ERROR",
    "check_text_language_without_map",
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


def _load_text_splitter():
    """The runtime's text_splitter.py, which the WebUI image copies beside
    app.py as ``piper_plus_text_splitter`` (stdlib only). Loaded from the
    source tree under a private name, as the image runs that file."""
    path = _REPO_ROOT / "src" / "python_run" / "piper_plus" / "text_splitter.py"
    module_name = "_webui_test_piper_plus_text_splitter"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_TEXT_SPLITTER = _load_text_splitter()


# Execute only the function definitions in a minimal namespace
_ns: dict = {
    "_SHORT_TEXT_THRESHOLD": _SHORT_TEXT_THRESHOLD,
    "np": np,
    "build_conditioning_feed": _ort_utils.build_conditioning_feed,
    "run_and_read_outputs": _ort_utils.run_and_read_outputs,
    "SSMLParser": _G2P_SSML.SSMLParser,
}
# check_text_language_without_map asks piper_plus_g2p (not installed here)
# for the G2P languages through g2p_language_codes: the registry's languages
# (ko with its extra) and the five Portuguese codes stand in for it.
_ns["g2p_language_codes"] = lambda: sorted(
    {"ja", "en", "zh", "ko", "es", "fr", "pt", "pt-PT", "sv"}
    | {"pt-BR", "pt-br", "pt-pt"}
)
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

    _DYNAMIC_EMB_SESSION = [
        ("input", ["batch", "seq"]),
        ("input_lengths", ["batch"]),
        ("scales", [3]),
        ("speaker_embedding", ["batch", "emb_dim"]),  # non-int axis
        ("speaker_embedding_mask", ["batch", 1]),
    ]

    def _dynamic_inputs(self, **extra):
        return _build_session_inputs(
            session=_FakeOnnxSession(self._DYNAMIC_EMB_SESSION),
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={"ja": 0},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
            **extra,
        )

    def test_dynamic_emb_dim_takes_the_resolved_width(self):
        """A symbolic embedding axis gets the width resolved at load
        (config.json speaker_embedding_dim, inference-input-contract.toml
        [speaker_embedding.resolution])."""
        inputs = self._dynamic_inputs(speaker_embedding_dim=192)
        assert inputs["speaker_embedding"].shape == (1, 192)
        assert inputs["speaker_embedding_mask"].tolist() == [[0]]

    def test_dynamic_emb_dim_without_a_width_is_dim_unknown(self):
        """No 192 / 256 is assumed for a symbolic axis."""
        with pytest.raises(
            ValueError, match=r"^piper-plus: speaker_embedding: dim-unknown"
        ):
            self._dynamic_inputs()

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

    def test_zero_shot_export_without_mask_gets_no_mask(self):
        """The current zero-shot exports declare speaker_embedding without
        speaker_embedding_mask. They used to be refused as a "malformed
        export" (PR #320 pairing), so none of them could run here.
        docs/spec/onnx-io-signature.toml [runtime_feed]: the mask is fed only
        when declared and its absence is never refused."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("speaker_embedding", ["batch", 192]),
                ("lid", ["batch"]),
            ]
        )
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="en",
            language_id_map={"ja": 0, "en": 1},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        assert set(inputs) == {
            "input",
            "input_lengths",
            "scales",
            "speaker_embedding",
            "lid",
        }
        assert inputs["speaker_embedding"].shape == (1, 192)
        assert inputs["lid"].tolist() == [1]

    def test_mask_without_embedding_is_fed_zero(self):
        """Every declared input is fed: the mask alone gets 0."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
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
        assert "speaker_embedding" not in inputs
        assert inputs["speaker_embedding_mask"].tolist() == [[0]]

    def test_prosody_declared_without_data_is_fed_zeros(self):
        """A declared prosody_features input is always fed (zeros when the
        text gave no prosody), or ORT refuses the call."""
        session = _FakeOnnxSession(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("prosody_features", ["batch", "seq", 3]),
            ]
        )
        inputs = _build_session_inputs(
            session=session,
            phoneme_ids=self._phoneme_ids(),
            prosody_features_data=[],
            speaker_id=0,
            language="ja",
            language_id_map={},
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )
        assert inputs["prosody_features"].shape == (1, 5, 3)
        assert not inputs["prosody_features"].any()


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
        "run_and_read_outputs": _ort_utils.run_and_read_outputs,
        "resolve_language_id": _ns["resolve_language_id"],
        "check_text_language_without_map": _ns["check_text_language_without_map"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
        "_build_session_inputs": _build_session_inputs,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=RuntimeError),
        "SSMLParser": _G2P_SSML.SSMLParser,
        "Phonemizer": _G2P_BASE.Phonemizer,
        "_get_config": lambda _path: config,
        "_get_session": lambda _path: session,
        # The fake model declares no speaker_embedding: no width.
        "_get_speaker_embedding_dim": lambda _path: None,
        "parse_phoneme_type": ort_utils.parse_phoneme_type,
        "resolve_scales": ort_utils.resolve_scales,
        "text_to_phoneme_ids_and_prosody": lambda *_a, **_kw: (
            list(phoneme_ids),
            [None] * len(phoneme_ids),
        ),
        # Plain text is split and each sentence gets the silence (#1503).
        "split_sentences": _TEXT_SPLITTER.split_sentences,
        "_SENTENCE_SILENCE": 0.2,
        **_REQUEST_CHECKS,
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
        # The trimmed sentence, then the sentence silence
        # (trunc(0.2 * 44100), [non_streaming] of streaming-api-contract).
        assert len(result[1]) == 100 + int(0.2 * 44100)
        assert not result[1][100:].any()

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

    @pytest.mark.parametrize("language_id_map", [{}, None, "absent"])
    @pytest.mark.parametrize("code", ["xx", "ja-xx"])
    def test_code_no_g2p_reads_without_map_is_a_gradio_error(
        self, code, language_id_map
    ):
        """[language_resolution] no_map_unknown_text_code: a model without a
        map ({} is no map) still needs a G2P for the code."""
        config = {**self.CONFIG, "language_id_map": language_id_map}
        if language_id_map == "absent":
            del config["language_id_map"]
        session = _SynthSession()
        synthesize = _load_synthesize([9, 5, 10], config, session, [])
        with pytest.raises(
            RuntimeError,
            match=r"^piper-plus: language_id: unknown-language-code .*'xx'",
        ):
            synthesize("Hello there friend.", "model.onnx", 0, code, 0.4, 1.0, 0.5)
        assert session.last_feed is None

    @pytest.mark.parametrize("code", ["en", "ja-en", "pt-PT"])
    def test_code_g2p_reads_without_map_synthesizes(self, code):
        config = {**self.CONFIG, "language_id_map": {}}
        session = _SynthSession()
        synthesize = _load_synthesize([9, 5, 10], config, session, [])
        synthesize("Hello there friend.", "model.onnx", 0, code, 0.4, 1.0, 0.5)
        assert session.last_feed is not None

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
# synthesize() on every ONNX kind (docs/spec/onnx-io-signature.toml
# [runtime_feed], shared fixture tests/fixtures/onnx_io_kinds/cases.json)
# ---------------------------------------------------------------------------
# The real onnxruntime session runs each fixture model through synthesize();
# only text -> IDs and the short-text helpers (piper_train, not installed
# here) are pass-through stand-ins.
_KINDS_DIR = _REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
_KINDS = json.loads((_KINDS_DIR / "cases.json").read_text(encoding="utf-8"))
_KIND_IDS: list[int] = _KINDS["phoneme_ids"]
# Error / warning codes of the fixture -> the message prefixes
# (docs/spec/onnx-io-signature.toml [runtime_feed]).
_KIND_ERRORS: dict[str, str] = _KINDS["errors"]
_KIND_WARNINGS: dict[str, str] = _KINDS["warnings"]
_AUDIO_KINDS = [c for c in _KINDS["cases"] if c["expect"] == "audio"]
_ERROR_KINDS = [c for c in _KINDS["cases"] if c["expect"] == "error"]
# Models whose voice does not load (symbolic-embedding-width-no-config-dim):
# never synthesized, refused when the session is made.
_LOAD_ERROR_KINDS = [c for c in _KINDS["cases"] if c["expect"] == "load-error"]
_SPEAKER_ID_1_KINDS = [
    c for c in _AUDIO_KINDS if "with_speaker_id_1" in c["expected_feed"]
]
_KINDS_BY_NAME = {c["name"]: c for c in _KINDS["cases"]}
_CONDITIONING_INPUTS = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")
_DIM_ERROR = "piper-plus: speaker_embedding: "


class _RecordingSession:
    def __init__(self, session):
        self._session = session
        self.feeds: list[dict] = []

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, feed, *args, **kwargs):
        self.feeds.append(dict(feed))
        return self._session.run(output_names, feed, *args, **kwargs)


def _synthesize_for_kind(
    case: dict, tmp_path: Path, config: dict | None = None, *, no_config: bool = False
):
    """synthesize() of app.py on the fixture model, through the real load.

    ``_get_session`` / ``_get_speaker_embedding_dim`` are app.py's: the
    session (a real onnxruntime one that records its feeds) is made, the
    speaker_embedding width resolved from the graph and the config, and the
    real warmup run with that width. Only the file reads (model path, the
    config) and text -> IDs / the short-text helpers (piper_train, not
    installed here) are stand-ins. ``config`` replaces the fixture config;
    ``no_config`` makes the model one without a config.json.

    Returns ``(synthesize, sessions, config, trims)``; ``sessions`` gets the
    session once app.py makes it.
    """
    model = tmp_path / Path(case["model"]).name
    shutil.copyfile(_REPO_ROOT / case["model"], model)
    if config is None:
        config = json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
    sessions: list[_RecordingSession] = []
    trims: list = []

    def create_session_with_cache(_model_path, **_kw):
        session = _RecordingSession(onnxruntime.InferenceSession(str(model)))
        sessions.append(session)
        return session

    def trim_short_text_output(audio, durations, *_a, **_kw):
        trims.append(durations)
        return audio

    ns: dict = {
        "np": np,
        "onnxruntime": onnxruntime,
        "threading": threading,
        "_cache_lock": threading.Lock(),
        "_session_cache": {},
        "_speaker_embedding_dim_cache": {},
        "create_session_with_cache": create_session_with_cache,
        "load_onnx_session": _ort_utils.load_onnx_session,
        **_REQUEST_CHECKS,
        "warmup_onnx_session": _ort_utils.warmup_onnx_session,
        "resolve_session_speaker_embedding_dim": (
            _ort_utils.resolve_session_speaker_embedding_dim
        ),
        "build_conditioning_feed": _ort_utils.build_conditioning_feed,
        "run_and_read_outputs": _ort_utils.run_and_read_outputs,
        "parse_phoneme_type": _ort_utils.parse_phoneme_type,
        "resolve_scales": _ort_utils.resolve_scales,
        # app.py imports these from piper_train.infer_onnx (Issues #1084,
        # #1399), read from the source tree.
        "resolve_hop_size": _ns["resolve_hop_size"],
        "resolve_language_id": _ns["resolve_language_id"],
        "check_text_language_without_map": _ns["check_text_language_without_map"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
        "print_model_notice": lambda *_a, **_kw: None,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=_GrError),
        "_get_config": lambda _path: None if no_config else config,
        "text_to_phoneme_ids_and_prosody": lambda *_a, **_kw: (
            list(_KIND_IDS),
            [None] * len(_KIND_IDS),
        ),
        "ids_have_bos_eos": lambda *_a, **_kw: True,
        "prepare_short_text_input": lambda ids, prosody, **kw: SimpleNamespace(
            phoneme_ids=list(ids),
            prosody_features=prosody,
            noise_scale=kw["noise_scale"],
            length_scale=kw["length_scale"],
            noise_scale_w=kw["noise_scale_w"],
        ),
        "trim_short_text_output": trim_short_text_output,
        "SSMLParser": _G2P_SSML.SSMLParser,
        "Phonemizer": _G2P_BASE.Phonemizer,
        "_SSML_SENTENCE_SILENCE": 0.2,
        "split_sentences": _TEXT_SPLITTER.split_sentences,
        "_SENTENCE_SILENCE": 0.2,
    }
    for name in (
        "_get_session",
        "_get_speaker_embedding_dim",
        "_build_session_inputs",
        "audio_float_to_int16",
        "_strip_control_chars",
        "_synthesize_utterance",
        "_synthesize_ssml",
        "synthesize",
    ):
        try:
            exec(_extract_function(name), ns)  # noqa: S102
        except ValueError:
            pass  # not in this app.py (a test then fails on what it checks)
    return ns["synthesize"], sessions, config, trims


def _kind_config(name: str, **changes) -> dict:
    """The fixture config of ``name`` with top-level keys changed (a copy)."""
    case = _KINDS_BY_NAME[name]
    config = json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
    config.update(changes)
    return config


def _assert_feed_matches_expected(case: dict, feed: dict, scenario: str) -> None:
    """Exactly the declared inputs, and the sid / lid / speaker_embedding /
    mask values of ``expected_feed[scenario]`` (computed by build_fixtures.py
    with the training-side reference, not copied from a runtime)."""
    declared = case["inputs"]
    assert set(feed) == set(declared)
    for name, spec in declared.items():
        assert feed[name].dtype == np.dtype(spec["dtype"]), name
    expected = case["expected_feed"][scenario]
    for name in _CONDITIONING_INPUTS:
        if name not in expected:
            assert name not in feed, name
            continue
        want = expected[name]
        got = np.asarray(feed[name])
        assert got.dtype == np.dtype(want["dtype"]), name
        assert list(got.shape) == want["shape"], name
        if "values" in want:
            values = np.asarray(want["values"]).reshape(want["shape"])
        else:
            values = np.full(want["shape"], want["fill"])
        np.testing.assert_allclose(
            got.astype(np.float64), values, rtol=0, atol=1e-7, err_msg=name
        )


def _language(case: dict) -> str:
    # A case without a language gets a code its (absent) language_id_map
    # does not hold: lid falls back to 0, as expected_feed says.
    return case["language"] or "ja"


def _durations_hits(caplog) -> list[str]:
    warning = _KIND_WARNINGS["durations-dtype"]
    return [
        r.getMessage() for r in caplog.records if r.getMessage().startswith(warning)
    ]


@pytest.fixture
def _warmup_enabled(monkeypatch):
    """The real warmup runs (with the width resolved at load)."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)


@pytest.mark.usefixtures("_warmup_enabled")
class TestSynthesizeEveryOnnxKind:
    @pytest.mark.parametrize(
        "case", _AUDIO_KINDS, ids=[c["name"] for c in _AUDIO_KINDS]
    )
    def test_audio_and_expected_feed(self, case, tmp_path, caplog):
        synthesize, sessions, config, trims = _synthesize_for_kind(case, tmp_path)
        with caplog.at_level(logging.WARNING):
            sample_rate, audio = synthesize(
                "a longer sentence", "model.onnx", 0, _language(case), 0.667, 1.0, 0.8
            )
        assert sample_rate == config["audio"]["sample_rate"]
        assert audio.dtype == np.int16
        assert audio.ndim == 1
        assert audio.size > 0
        (session,) = sessions
        # The warmup's runs (lid 0, the zero embedding of the resolved width,
        # no warning), then the utterance.
        assert len(session.feeds) == _ort_utils.DEFAULT_WARMUP_RUNS + 1
        assert not [m for m in caplog.messages if m.startswith("Warmup failed")]
        for feed in session.feeds[:-1]:
            assert set(feed) == set(case["inputs"])
            if "speaker_embedding" in feed:
                assert feed["speaker_embedding"].shape == (
                    1,
                    case["speaker_embedding_width"],
                )
        _assert_feed_matches_expected(case, session.feeds[-1], "default")

        # A non-float32 durations output is treated as absent (the trim gets
        # none) with a "piper-plus: durations: wrong-dtype" warning.
        durations_usable = (
            "durations" in case["outputs"] and case.get("durations") != "absent"
        )
        assert (trims[-1] is not None) == durations_usable
        hits = _durations_hits(caplog)
        if case.get("warning") == "durations-dtype":
            assert len(hits) == 1, caplog.messages
        else:
            assert not hits, hits

    @pytest.mark.parametrize(
        "case", _SPEAKER_ID_1_KINDS, ids=[c["name"] for c in _SPEAKER_ID_1_KINDS]
    )
    def test_speaker_id_1_is_fed_as_sid(self, case, tmp_path):
        synthesize, sessions, _config, _trims = _synthesize_for_kind(case, tmp_path)
        synthesize(
            "a longer sentence", "model.onnx", 1, _language(case), 0.667, 1.0, 0.8
        )
        _assert_feed_matches_expected(case, sessions[0].feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize(
        "case", _ERROR_KINDS, ids=[c["name"] for c in _ERROR_KINDS]
    )
    @pytest.mark.parametrize("ssml", [False, True], ids=["plain", "ssml"])
    def test_output_error(self, case, ssml, tmp_path):
        """fp16-output: piper-plus: output: wrong-dtype; missing-output:
        piper-plus: output: missing (no other output is read as the audio),
        for plain text and for an SSML segment. The line is the Gradio
        error (B-2: one line, as the CLIs print it), not a ValueError that
        Gradio would show as a generic error."""
        synthesize, sessions, _config, _trims = _synthesize_for_kind(case, tmp_path)
        prefix = _KIND_ERRORS[case["error"]]
        text = _TWO_SEGMENT_SSML if ssml else "a longer sentence"
        with pytest.raises(_GrError, match=f"^{prefix}") as excinfo:
            synthesize(text, "model.onnx", 0, _language(case), 0.667, 1.0, 0.8)
        assert "\n" not in str(excinfo.value)
        if case["error"] == "output-missing":
            # Refused before any run, the warmup's included.
            assert not sessions[0].feeds

    @pytest.mark.parametrize(
        "case", _AUDIO_KINDS, ids=[c["name"] for c in _AUDIO_KINDS]
    )
    def test_ssml_segments_feed_the_expected_values(self, case, tmp_path, caplog):
        """Each SSML segment is one run with the same feed as plain text
        (the resolved width included), and a non-float32 durations output
        warns once per segment."""
        synthesize, sessions, config, trims = _synthesize_for_kind(case, tmp_path)
        with caplog.at_level(logging.WARNING):
            sample_rate, audio = synthesize(
                _TWO_SEGMENT_SSML, "model.onnx", 0, _language(case), 0.667, 1.0, 0.8
            )
        assert sample_rate == config["audio"]["sample_rate"]
        assert audio.dtype == np.int16
        assert audio.size > round(sample_rate * 10 / 1000)
        (session,) = sessions
        assert len(session.feeds) == _ort_utils.DEFAULT_WARMUP_RUNS + 2
        for feed in session.feeds[-2:]:
            _assert_feed_matches_expected(case, feed, "default")
        assert len(trims) == 2
        hits = _durations_hits(caplog)
        if case.get("warning") == "durations-dtype":
            assert len(hits) == 2, caplog.messages
            assert all(t is None for t in trims)
        else:
            assert not hits, hits


_TWO_SEGMENT_SSML = '<speak>abc<break time="10ms"/>def</speak>'


@pytest.mark.usefixtures("_warmup_enabled")
class TestSpeakerEmbeddingWidthAtLoad:
    """The speaker_embedding width is resolved when the session is made
    (inference-input-contract.toml [speaker_embedding.resolution], the rule
    of PR #1418): the graph's static width, which config.json's
    speaker_embedding_dim must agree with; a dynamic axis takes the config
    value and fails to load without it. synthesize() shows the error as a
    Gradio error before anything runs."""

    @pytest.mark.parametrize(
        "case", _LOAD_ERROR_KINDS, ids=[c["name"] for c in _LOAD_ERROR_KINDS]
    )
    def test_fixture_load_error(self, case, tmp_path):
        synthesize, sessions, _config, _trims = _synthesize_for_kind(case, tmp_path)
        prefix = _KIND_ERRORS[case["error"]]
        with pytest.raises(_GrError, match=f"^{prefix}"):
            synthesize(
                "a longer sentence", "model.onnx", 0, _language(case), 0.667, 1.0, 0.8
            )
        assert len(sessions) == 1
        assert not sessions[0].feeds, "the session ran"

    @pytest.mark.parametrize(
        ("name", "changes", "code"),
        [
            (
                "zero-shot-multilingual-prosody",
                {"speaker_embedding_dim": 256},
                "config-dim-mismatch",
            ),
            ("symbolic-embedding-width", {"speaker_embedding_dim": "192"}, None),
            ("symbolic-embedding-width", {"speaker_embedding_dim": True}, None),
            ("symbolic-embedding-width", {"speaker_embedding_dim": 0}, None),
        ],
        ids=["mismatch-256", "string-192", "true", "zero"],
    )
    def test_config_dim_errors(self, name, changes, code, tmp_path):
        code = code or "invalid-config-dim"
        case = _KINDS_BY_NAME[name]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            case, tmp_path, _kind_config(name, **changes)
        )
        for _attempt in range(2):  # not cached: a second call fails the same
            with pytest.raises(_GrError, match=f"^{_DIM_ERROR}{code}"):
                synthesize(
                    "a longer sentence",
                    "model.onnx",
                    0,
                    _language(case),
                    0.667,
                    1.0,
                    0.8,
                )
        assert sessions and not any(s.feeds for s in sessions)

    def test_matching_config_dim_loads(self, tmp_path):
        name = "zero-shot-multilingual-prosody"
        case = _KINDS_BY_NAME[name]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            case, tmp_path, _kind_config(name, speaker_embedding_dim=192)
        )
        synthesize("a longer sentence", "model.onnx", 0, "en", 0.667, 1.0, 0.8)
        _assert_feed_matches_expected(case, sessions[0].feeds[-1], "default")

    def test_config_dim_is_ignored_without_a_speaker_embedding_input(self, tmp_path):
        name = "multilingual-prosody"
        case = _KINDS_BY_NAME[name]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            case, tmp_path, _kind_config(name, speaker_embedding_dim="abc")
        )
        synthesize("a longer sentence", "model.onnx", 0, "en", 0.667, 1.0, 0.8)
        _assert_feed_matches_expected(case, sessions[0].feeds[-1], "default")


# ---------------------------------------------------------------------------
# Invalid input, refused before the model runs (B-2)
# ---------------------------------------------------------------------------
# The shared cases tests/fixtures/onnx_io_kinds/invalid_input_cases.json
# (generated from the training-side canonical infer_onnx). The WebUI is the
# docker image's UI: the docker CLI cases whose input it has too (the speaker
# id field, the language radio, the model's config.json and ONNX file) are
# run through synthesize() and must be the same one line, as a Gradio error,
# before the session runs.
_INVALID_FIXTURE = json.loads(
    (_REPO_ROOT / "tests/fixtures/onnx_io_kinds/invalid_input_cases.json").read_text(
        encoding="utf-8"
    )
)
_INVALID_BY_ID = {c["id"]: c for c in _INVALID_FIXTURE["cases"]}
_WEBUI_REQUEST_CASES = [
    c
    for c in _INVALID_FIXTURE["cases"]
    if "docker" in c["applies_to"]
    and c["entry"] == "text"
    and not {"config", "config_drop", "config_text", "model_file"} & set(c)
]
_NOT_ONNX = b"this file is not an ONNX model\n"


def _assert_line(excinfo, case: dict) -> None:
    line = str(excinfo.value)
    assert line.startswith(case["expect"]["line_prefix"]), line
    assert "\n" not in line, line


@pytest.mark.usefixtures("_warmup_enabled")
class TestInvalidInputCases:
    def test_fixture_has_webui_cases(self):
        ids = {c["id"] for c in _WEBUI_REQUEST_CASES}
        assert {"sid-flag-negative-text", "sid-flag-at-num-speakers-text"} <= ids

    @pytest.mark.parametrize(
        "case", _WEBUI_REQUEST_CASES, ids=[c["id"] for c in _WEBUI_REQUEST_CASES]
    )
    def test_request_case(self, case, tmp_path):
        """The speaker id field (negative, or >= num_speakers of a
        two-speaker model) and the language: one line, before the model
        loads (onnxruntime would read a negative id from the end of the
        speaker table: the last speaker's voice with no error)."""
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            _KINDS_BY_NAME[case["model"]], tmp_path
        )
        speaker = case.get("flags", {}).get("speaker", 0)
        with pytest.raises(_GrError) as excinfo:
            synthesize(
                case["text"], "model.onnx", speaker, case["language"], 0.667, 1.0, 0.8
            )
        _assert_line(excinfo, case)
        assert not any(s.feeds for s in sessions), "the session ran"

    def test_empty_speaker_field_is_speaker_0(self, tmp_path):
        """A cleared Speaker ID field (None) is speaker 0, as before."""
        case = _KINDS_BY_NAME["legacy-upstream-multispeaker"]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(case, tmp_path)
        synthesize("a longer sentence", "model.onnx", None, "en", 0.667, 1.0, 0.8)
        assert sessions[0].feeds[-1]["sid"].tolist() == [0]

    def test_config_missing_field(self, tmp_path):
        case = _INVALID_BY_ID["config-missing-field"]
        config = _kind_config(case["model"])
        for key in case["config_drop"]:
            config.pop(key)
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            _KINDS_BY_NAME[case["model"]], tmp_path, config
        )
        with pytest.raises(_GrError) as excinfo:
            synthesize(case["text"], "model.onnx", 0, case["language"], 0.667, 1.0, 0.8)
        _assert_line(excinfo, case)
        assert not sessions

    def test_config_missing(self, tmp_path):
        case = _INVALID_BY_ID["config-missing-text"]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            _KINDS_BY_NAME[case["model"]], tmp_path, no_config=True
        )
        with pytest.raises(_GrError) as excinfo:
            synthesize(case["text"], "model.onnx", 0, case["language"], 0.667, 1.0, 0.8)
        _assert_line(excinfo, case)
        assert not sessions

    @pytest.mark.parametrize("case_id", ["config-invalid-json", "config-unreadable"])
    def test_config_file(self, case_id, tmp_path):
        """A config.json that is not JSON or cannot be read is the line
        (synthesize() shows what _get_config raises as a Gradio error); the
        sliders keep their fallback values instead of failing the UI."""
        case = _INVALID_BY_ID[case_id]
        model = tmp_path / "model.onnx"
        model.write_bytes(b"\x00")
        config_path = tmp_path / "model.onnx.json"
        if case.get("config") == "directory":
            config_path.mkdir()
        else:
            config_path.write_text(case["config_text"], encoding="utf-8")
        ns = _load_app_functions("_get_config", "model_scales")
        with pytest.raises(ValueError) as excinfo:
            ns["_get_config"](str(model))
        _assert_line(excinfo, case)
        assert ns["model_scales"](str(model)) == ort_utils.resolve_scales(None)

    def test_model_invalid_onnx(self, tmp_path):
        case = _INVALID_BY_ID["model-invalid-onnx"]
        kind = _KINDS_BY_NAME[case["model"]]
        synthesize, _sessions, _config, _trims = _synthesize_for_kind(kind, tmp_path)
        (tmp_path / Path(kind["model"]).name).write_bytes(_NOT_ONNX)
        with pytest.raises(_GrError) as excinfo:
            synthesize("a longer sentence", "model.onnx", 0, "en", 0.667, 1.0, 0.8)
        _assert_line(excinfo, case)

    @pytest.mark.parametrize(
        ("case_id", "scales"),
        [
            ("noise-scale-nan", (float("nan"), 1.0, 0.8)),
            ("length-scale-inf", (0.667, float("inf"), 0.8)),
            ("noise-scale-w-minus-inf", (0.667, 1.0, float("-inf"))),
        ],
    )
    def test_scale_out_of_range(self, case_id, scales, tmp_path):
        """The canonical's scale cases ([scales] ranges; the sliders cannot
        give them, a direct call can)."""
        case = _INVALID_BY_ID[case_id]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(
            _KINDS_BY_NAME[case["model"]], tmp_path
        )
        with pytest.raises(_GrError) as excinfo:
            synthesize("a longer sentence", "model.onnx", 0, "en", *scales)
        _assert_line(excinfo, case)
        assert not sessions


# ---------------------------------------------------------------------------
# config.json values of the wrong type (B-7)
# ---------------------------------------------------------------------------
# Every case of the shared fixture with a ``config_text`` whose applies_to
# names docker (rule D-B7 and the invalid-json cases), with that text as the
# model's config.json, read by app.py's own load_config / _get_config
# (piper_train.ort_utils.load_config_json,
# docs/spec/inference-input-contract.toml [config_file.wrong_dtype]): an
# error is the case's one line as a Gradio error, with `` [<config path>]``
# after a type error's ``)``, before a session is made, and the sliders keep
# their fallback values; a neighbour synthesizes at the config's sample rate
# (22050 when ``audio`` or ``audio.sample_rate`` is absent or null) with the
# case's ``feed``.
_CONFIG_TEXT_CASES = [
    c
    for c in _INVALID_FIXTURE["cases"]
    if "docker" in c["applies_to"] and "config_text" in c
]
_TEXT_ENTRY_CASE = next(c for c in _INVALID_FIXTURE["cases"] if c["entry"] == "text")


def _expected_sample_rate(config_text: str) -> int:
    audio = json.loads(config_text).get("audio") or {}
    rate = audio.get("sample_rate")
    return 22050 if rate is None else rate


@pytest.mark.usefixtures("_warmup_enabled")
class TestConfigDtypeCases:
    def test_fixture_has_the_b7_cases(self):
        ids = {c["id"] for c in _CONFIG_TEXT_CASES}
        b7 = {
            c["id"]
            for c in _INVALID_FIXTURE["cases"]
            if c["rule"] == "D-B7" and "docker" in c["applies_to"]
        }
        assert b7
        assert b7 <= ids
        assert any(c["expect"]["exit"] == 0 for c in _CONFIG_TEXT_CASES)

    @pytest.mark.parametrize(
        "case", _CONFIG_TEXT_CASES, ids=[c["id"] for c in _CONFIG_TEXT_CASES]
    )
    def test_case(self, case, tmp_path):
        kind = _KINDS_BY_NAME[case["model"]]
        synthesize, sessions, _config, _trims = _synthesize_for_kind(kind, tmp_path)
        model = tmp_path / Path(kind["model"]).name
        config_path = model.with_suffix(".onnx.json")
        config_path.write_text(case["config_text"], encoding="utf-8")
        # app.py's config reading, in place of the stand-in.
        ns = synthesize.__globals__
        ns.update(
            {
                "json": json,
                "Path": Path,
                "_config_cache": {},
                "load_config_json": _ort_utils.load_config_json,
            }
        )
        for name in ("load_config", "_get_config", "model_scales"):
            exec(_extract_function(name), ns)  # noqa: S102
        if case["entry"] == "text":
            text, language = case["text"], case["language"]
        else:
            text, language = _TEXT_ENTRY_CASE["text"], _TEXT_ENTRY_CASE["language"]
        expect = case["expect"]
        # No slider values: the scales come from the config's inference.
        if expect["exit"] == 1:
            with pytest.raises(_GrError) as excinfo:
                synthesize(text, str(model), 0, language, None, None, None)
            _assert_line(excinfo, case)
            if "keypath" in expect:
                assert str(excinfo.value) == (
                    f"{expect['line_prefix']} [{config_path}]"
                )
            assert not sessions, "a session was made"
            if expect["code"] != "missing-field":
                # The file itself did not load: the sliders' fallback.
                assert ns["model_scales"](str(model)) == ort_utils.resolve_scales(None)
            return
        sample_rate, audio = synthesize(text, str(model), 0, language, None, None, None)
        assert sample_rate == _expected_sample_rate(case["config_text"])
        assert len(audio) > 0
        sid = expect["feed"]["sid"]
        fed = np.asarray(sessions[0].feeds[-1]["sid"])
        assert fed.dtype == np.dtype(sid["dtype"])
        assert list(fed.shape) == sid["shape"]
        assert fed.tolist() == [sid["fill"]] * int(np.prod(sid["shape"]))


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
        "load_config_json": ort_utils.load_config_json,
        "load_onnx_session": ort_utils.load_onnx_session,
        **_REQUEST_CHECKS,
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


# ---------------------------------------------------------------------------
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
        "build_conditioning_feed": _ort_utils.build_conditioning_feed,
        "run_and_read_outputs": _ort_utils.run_and_read_outputs,
        # app.py imports these from piper_train.infer_onnx (Issue #1399).
        "resolve_language_id": _ns["resolve_language_id"],
        "check_text_language_without_map": _ns["check_text_language_without_map"],
        "LanguageNotInModelError": _ns["LanguageNotInModelError"],
        # app.py imports it from piper_plus.text_splitter, or the image's
        # copy piper_plus_text_splitter (#1503).
        "split_sentences": _TEXT_SPLITTER.split_sentences,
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
            **_REQUEST_CHECKS,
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
        """Plain text is not parsed as SSML: one sentence is one run (no
        break silence), followed by the sentence silence (#1503)."""
        calls: list = []
        synthesize = _load_app_synthesize(
            22050, _MarkerSession(), calls, sentence_silence=0.2
        )
        text = 'Hello <break time="500ms"/> world, how are you?'
        _, audio = synthesize(text, "model.onnx", 0, "en", 0.4, 1.0, 0.5)
        assert _speech_steps(calls) == [(text, 1.0)]
        assert len(audio) == _MARK_SAMPLES + int(0.2 * 22050)
        assert np.all(audio[:_MARK_SAMPLES] != 0)
        assert not audio[_MARK_SAMPLES:].any()


# ---------------------------------------------------------------------------
# Plain text sentence by sentence (#1503)
# ---------------------------------------------------------------------------
# docs/spec/streaming-api-contract.toml [non_streaming]: plain text is split by
# the text-splitter contract, each sentence is phonemized and run once, in
# order, and every sentence (the last one included) is followed by
# trunc(sentence_silence * sample_rate) zero samples, sentence_silence being
# the default 0.2 s (the UI has no setting). The cases are the shared
# tests/fixtures/text_splitter/contract.json ``split_cases``.
_SPLIT_CASES = json.loads(
    _find_fixture("tests/fixtures/text_splitter/contract.json").read_text(
        encoding="utf-8"
    )
)["split_cases"]
_NON_STREAMING_SENTENCE_SILENCE = 0.2


class _IdLengthMarkerSession(_MarkerSession):
    """Each run returns one marker sample per input ID, so a sentence's audio
    has its own length and the order of the sentences shows in the output."""

    def run(self, _output_names, feed):
        self.feeds.append(feed)
        return [np.full((1, 1, feed["input"].shape[1]), 0.5, dtype=np.float32)]


class TestSynthesizeSentenceBySentence:
    @pytest.mark.parametrize("sample_rate", [22050, 44100])
    @pytest.mark.parametrize(
        "case", _SPLIT_CASES, ids=[repr(c["input"]) for c in _SPLIT_CASES]
    )
    def test_one_run_per_sentence_and_silence_after_each(self, case, sample_rate):
        calls: list = []
        session = _IdLengthMarkerSession()
        synthesize = _load_app_synthesize(sample_rate, session, calls)
        result = synthesize(case["input"], "model.onnx", 0, "en", 0.4, 1.0, 0.5)

        expected = case["expected"]
        # One G2P call and one run per sentence, in order.
        assert [text for text, _scale in _speech_steps(calls)] == expected
        assert len(session.feeds) == len(expected)
        if not expected:
            assert result is None
            return
        returned_rate, audio = result
        assert returned_rate == sample_rate
        silence = int(_NON_STREAMING_SENTENCE_SILENCE * sample_rate)
        parts = []
        for sentence in expected:
            # The fake G2P gives BOS + one ID per character + EOS.
            parts.append(
                np.full(max(1, len(sentence)) + 2, _MARK_VALUE, dtype=np.int16)
            )
            parts.append(np.zeros(silence, dtype=np.int16))
        np.testing.assert_array_equal(audio, np.concatenate(parts))

    def test_sentence_silence_is_the_default(self):
        """The plain-text silence is the contract's default_sentence_silence."""
        ns: dict = {}
        for node in _tree.body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_SENTENCE_SILENCE"
            ):
                exec(ast.unparse(node), ns)  # noqa: S102
        assert ns.get("_SENTENCE_SILENCE") == _NON_STREAMING_SENTENCE_SILENCE
