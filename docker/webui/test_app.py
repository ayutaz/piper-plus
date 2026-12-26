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
import textwrap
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
    needs only numpy and onnxruntime, so it is loaded from its file.
    """
    path = _REPO_ROOT / "src" / "python" / "piper_train" / "ort_utils.py"
    spec = importlib.util.spec_from_file_location("webui_test_ort_utils", path)
    module = importlib.util.module_from_spec(spec)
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


# Execute only the function definitions in a minimal namespace
_ns: dict = {
    "_SHORT_TEXT_THRESHOLD": _SHORT_TEXT_THRESHOLD,
    "np": np,
    "build_conditioning_feed": _ort_utils.build_conditioning_feed,
    "run_and_read_outputs": _ort_utils.run_and_read_outputs,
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
_SPEAKER_ID_1_KINDS = [
    c for c in _AUDIO_KINDS if "with_speaker_id_1" in c["expected_feed"]
]
_CONDITIONING_INPUTS = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")


class _RecordingSession:
    def __init__(self, session):
        self._session = session
        self.feeds: list[dict] = []

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, feed, *args, **kwargs):
        self.feeds.append(dict(feed))
        return self._session.run(output_names, feed, *args, **kwargs)


def _synthesize_for_kind(case: dict, tmp_path: Path):
    model = tmp_path / Path(case["model"]).name
    shutil.copyfile(_REPO_ROOT / case["model"], model)
    config = json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
    session = _RecordingSession(onnxruntime.InferenceSession(str(model)))
    trims: list = []

    def trim_short_text_output(audio, durations, *_a, **_kw):
        trims.append(durations)
        return audio

    ns: dict = {
        "np": np,
        "run_and_read_outputs": _ort_utils.run_and_read_outputs,
        "_build_session_inputs": _build_session_inputs,
        "_is_short_text": _is_short_text,
        "gr": SimpleNamespace(Warning=lambda *_a, **_kw: None, Error=RuntimeError),
        "_get_config": lambda _path: config,
        "_get_session": lambda _path: session,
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
    }
    exec(_extract_function("audio_float_to_int16"), ns)  # noqa: S102
    exec(_extract_function("synthesize"), ns)  # noqa: S102
    return ns["synthesize"], session, config, trims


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


class TestSynthesizeEveryOnnxKind:
    @pytest.mark.parametrize(
        "case", _AUDIO_KINDS, ids=[c["name"] for c in _AUDIO_KINDS]
    )
    def test_audio_and_expected_feed(self, case, tmp_path, caplog):
        synthesize, session, config, trims = _synthesize_for_kind(case, tmp_path)
        with caplog.at_level(logging.WARNING):
            sample_rate, audio = synthesize(
                "a longer sentence", "model.onnx", 0, _language(case), 0.667, 1.0, 0.8
            )
        assert sample_rate == config["audio"]["sample_rate"]
        assert audio.dtype == np.int16
        assert audio.ndim == 1
        assert audio.size > 0
        _assert_feed_matches_expected(case, session.feeds[-1], "default")

        # A non-float32 durations output is treated as absent (the trim gets
        # none) with a "piper-plus: durations: wrong-dtype" warning.
        durations_usable = (
            "durations" in case["outputs"] and case.get("durations") != "absent"
        )
        assert (trims[-1] is not None) == durations_usable
        warning = _KIND_WARNINGS["durations-dtype"]
        logged = [r.getMessage() for r in caplog.records]
        hits = [m for m in logged if m.startswith(warning)]
        if case.get("warning") == "durations-dtype":
            assert hits, logged
        else:
            assert not hits, hits

    @pytest.mark.parametrize(
        "case", _SPEAKER_ID_1_KINDS, ids=[c["name"] for c in _SPEAKER_ID_1_KINDS]
    )
    def test_speaker_id_1_is_fed_as_sid(self, case, tmp_path):
        synthesize, session, _config, _trims = _synthesize_for_kind(case, tmp_path)
        synthesize(
            "a longer sentence", "model.onnx", 1, _language(case), 0.667, 1.0, 0.8
        )
        _assert_feed_matches_expected(case, session.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize(
        "case", _ERROR_KINDS, ids=[c["name"] for c in _ERROR_KINDS]
    )
    def test_output_error(self, case, tmp_path):
        """fp16-output: piper-plus: output: wrong-dtype; missing-output:
        piper-plus: output: missing (no other output is read as the audio)."""
        synthesize, session, _config, _trims = _synthesize_for_kind(case, tmp_path)
        prefix = _KIND_ERRORS[case["error"]]
        with pytest.raises(ValueError, match=f"^{prefix}"):
            synthesize(
                "a longer sentence",
                "model.onnx",
                0,
                _language(case),
                0.667,
                1.0,
                0.8,
            )
        if case["error"] == "output-missing":
            assert not session.feeds
