"""How the training-side inference reads config.json (Issues #1071, #1082).

Every case comes from the shared fixture
``tests/fixtures/config/config_interpretation_cases.json``: the scales
precedence (explicit > config ``inference`` > 0.4 / 1.0 / 0.5), the accepted
``phoneme_type`` values and the ``speaker_embedding`` width. The helpers live
in ``piper_train.ort_utils`` and are used by ``piper_train.infer_onnx``, the
docker inference server, the docker WebUI and the Hugging Face Space. The
``infer_onnx.main()`` tests drive the real CLI entry point.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

from piper_train import infer_onnx, infer_onnx_streaming, ort_utils  # noqa: E402


pytestmark = pytest.mark.unit

FIXTURE_PATH = _REPO_ROOT / "tests/fixtures/config/config_interpretation_cases.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
SCALE_CASES = FIXTURE["scales"]["cases"]
PHONEME_TYPE_CASES = FIXTURE["phoneme_type"]["cases"]
DIM_CASES = FIXTURE["speaker_embedding_dim"]["cases"]
ZERO_SHOT_MODEL = _REPO_ROOT / "test/models/zero-shot-test.onnx"
# infer_onnx flag for each fixture key.
SCALE_FLAGS = {
    "noise_scale": "--noise-scale",
    "length_scale": "--length-scale",
    "noise_w": "--noise-scale-w",
}
# Long enough that Strategy B leaves the scales alone.
LONG_IDS = [1] + [5] * 38 + [2]


def _expected_triple(expected: dict) -> list[float]:
    return [expected["noise_scale"], expected["length_scale"], expected["noise_w"]]


def _phoneme_type_config(case: dict) -> dict:
    config: dict = {"phoneme_id_map": {"_": [0]}}
    # Keys the case writes next to phoneme_type (num_languages,
    # language_id_map); expected_kind does not depend on them.
    config.update(json.loads(json.dumps(case.get("config", {}))))
    if case["present"]:
        config["phoneme_type"] = case["value"]
    return config


LOADABLE_PHONEME_TYPE_CASES = [
    c for c in PHONEME_TYPE_CASES if "expected_error" not in c
]
_LAYOUT_ID_MAP = {"_": [0], "^": [1], "$": [2], "?": [3], "a": [4], "k": [5]}


class _FakePhonemizer:
    """Returns the G2P wrapper ``^ k a $`` (or ``^ k a ?``) for any text."""

    def __init__(self, end: str = "$"):
        self.end = end

    def phonemize_with_prosody(self, text):
        tokens = ["^", "k", "a", self.end]
        return tokens, [None] * len(tokens)


def _graph_dim(case: dict):
    return case["graph_dim"]


# ---------------------------------------------------------------------------
# The shared helpers
# ---------------------------------------------------------------------------


class TestFallbackConstants:
    def test_match_the_fixture(self):
        fallback = FIXTURE["scales"]["fallback"]
        assert fallback["noise_scale"] == ort_utils.DEFAULT_NOISE_SCALE
        assert fallback["length_scale"] == ort_utils.DEFAULT_LENGTH_SCALE
        assert fallback["noise_w"] == ort_utils.DEFAULT_NOISE_W


class TestResolveScales:
    @pytest.mark.parametrize("case", SCALE_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, case):
        resolved = ort_utils.resolve_scales(
            case["config_inference"], **case["explicit"]
        )
        assert np.asarray(resolved, dtype=np.float32).tolist() == pytest.approx(
            _expected_triple(case["expected"]), abs=1e-6
        )

    def test_returns_floats(self):
        resolved = ort_utils.resolve_scales({"length_scale": 1})
        assert all(isinstance(v, float) for v in resolved)


class TestParsePhonemeType:
    @pytest.mark.parametrize("case", PHONEME_TYPE_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, case):
        config = _phoneme_type_config(case)
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                ort_utils.parse_phoneme_type(config)
            message = str(excinfo.value)
            assert message.startswith(FIXTURE["phoneme_type"]["error_prefix"])
            assert case["expected_error"] in message
        else:
            assert ort_utils.parse_phoneme_type(config) == case["expected_kind"]


class TestPhonemeTypeEncoding:
    """The phonemizer and the id layout ``text_to_phoneme_ids_and_prosody``
    (infer_onnx CLI, docker WebUI) and ``inference._encode`` use follow
    ``phoneme_type`` alone: openjtalk reads every text with the Japanese G2P
    and writes no PAD, whatever ``num_languages`` / ``language_id_map`` and
    the requested language are (the Python runtime's ``PiperVoice``)."""

    @pytest.mark.parametrize("language", ["ja", "en"])
    @pytest.mark.parametrize(
        "case", LOADABLE_PHONEME_TYPE_CASES, ids=lambda c: c["name"]
    )
    def test_fixture_case(self, monkeypatch, case, language):
        import piper_plus_g2p

        config = _phoneme_type_config(case)
        config["phoneme_id_map"] = dict(_LAYOUT_ID_MAP)
        requested: list[str] = []

        def fake_get_phonemizer(code, *_a, **_kw):
            requested.append(code)
            return _FakePhonemizer()

        monkeypatch.setattr(piper_plus_g2p, "get_phonemizer", fake_get_phonemizer)
        ids, _prosody = infer_onnx.text_to_phoneme_ids_and_prosody(
            "test",
            config["phoneme_id_map"],
            language=language,
            language_id_map=config.get("language_id_map", {}),
            phoneme_type=ort_utils.parse_phoneme_type(config),
        )
        if case["expected_kind"] == "openjtalk":
            assert requested == ["ja"]
            assert ids == [1, 5, 4, 2]
        else:
            assert ids == [1, 0, 5, 0, 4, 0, 2]

    @pytest.mark.parametrize("language", ["ja", "en", "ja-en"])
    @pytest.mark.parametrize(
        "case", LOADABLE_PHONEME_TYPE_CASES, ids=lambda c: c["name"]
    )
    def test_phonemizer_language(self, case, language):
        config = _phoneme_type_config(case)
        kind = ort_utils.parse_phoneme_type(config)
        language_id_map = config.get("language_id_map", {})
        code = infer_onnx.phonemizer_language(
            language, language_id_map, phoneme_type=kind
        )
        if case["expected_kind"] == "openjtalk":
            assert code == "ja"
        else:
            assert code == infer_onnx.phonemizer_language(language, language_id_map)

    @pytest.mark.parametrize(
        "case",
        [c for c in LOADABLE_PHONEME_TYPE_CASES if c["expected_kind"] == "openjtalk"],
        ids=lambda c: c["name"],
    )
    def test_question_marker_ends_openjtalk_ids(self, case):
        config = _phoneme_type_config(case)
        encoded = infer_onnx.encode_text(
            "test",
            _LAYOUT_ID_MAP,
            _FakePhonemizer(end="?"),
            language="en",
            language_id_map=config.get("language_id_map", {}),
            phoneme_type=ort_utils.parse_phoneme_type(config),
        )
        assert encoded.phoneme_ids == [1, 5, 4, 3]


class TestResolveSpeakerEmbeddingDim:
    @pytest.mark.parametrize("case", DIM_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, case):
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                ort_utils.resolve_speaker_embedding_dim(
                    _graph_dim(case), case["config_dim"]
                )
            message = str(excinfo.value)
            assert message.startswith(FIXTURE["speaker_embedding_dim"]["error_prefix"])
            assert case["expected_error"] in message
        else:
            assert (
                ort_utils.resolve_speaker_embedding_dim(
                    _graph_dim(case), case["config_dim"]
                )
                == case["expected"]
            )

    @pytest.mark.parametrize("axis", ["emb_dim", -1, 0, None])
    def test_unknown_axis_values_are_dynamic(self, axis):
        session = _fake_session([("speaker_embedding", ["batch", axis])])
        graph_dim = ort_utils.graph_speaker_embedding_dim(session)
        with pytest.raises(ValueError, match="dim-unknown"):
            ort_utils.resolve_speaker_embedding_dim(graph_dim, None)
        assert ort_utils.resolve_speaker_embedding_dim(graph_dim, 256) == 256

    def test_graph_dim_of_a_real_model(self):
        session = onnxruntime.InferenceSession(
            str(ZERO_SHOT_MODEL), providers=["CPUExecutionProvider"]
        )
        assert ort_utils.graph_speaker_embedding_dim(session) == 192

    def test_graph_dim_without_the_input(self):
        session = _fake_session([("sid", ["batch"])])
        assert ort_utils.graph_speaker_embedding_dim(session) is None

    def test_bool_config_dim_is_invalid(self):
        with pytest.raises(ValueError, match="invalid-config-dim"):
            ort_utils.resolve_speaker_embedding_dim(192, True)


class TestWarmupUsesTheResolvedDim:
    def test_symbolic_axis_takes_the_given_dim(self):
        session = _fake_session([("speaker_embedding", ["batch", "emb_dim"])])
        ort_utils.warmup_onnx_session(session, speaker_embedding_dim=256)
        assert session.run.call_args[0][1]["speaker_embedding"].shape == (1, 256)

    def test_symbolic_axis_without_a_dim_fails(self):
        session = _fake_session([("speaker_embedding", ["batch", "emb_dim"])])
        with pytest.raises(ValueError, match="dim-unknown"):
            ort_utils.warmup_onnx_session(session)
        session.run.assert_not_called()


# ---------------------------------------------------------------------------
# infer_onnx.main(): the CLI entry point
# ---------------------------------------------------------------------------


def _fake_session(specs, *, outputs=None) -> MagicMock:
    session = MagicMock(spec=onnxruntime.InferenceSession)
    session.get_providers.return_value = ["CPUExecutionProvider"]
    inputs = []
    for name, shape in [
        ("input", ["batch", "phonemes"]),
        ("input_lengths", ["batch"]),
        ("scales", [3]),
        *specs,
    ]:
        inp = MagicMock()
        inp.name = name
        inp.shape = shape
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = outputs or [np.zeros((1, 1, 4096), dtype=np.float32)]
    return session


def _write_config(path: Path, **overrides) -> Path:
    config = {
        "audio": {"sample_rate": 22050, "hop_size": 256},
        "phoneme_type": "multilingual",
        "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [5]},
        "num_symbols": 10,
        "num_speakers": 1,
    }
    for key, value in overrides.items():
        if value is _ABSENT:
            config.pop(key, None)
        else:
            config[key] = value
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


_ABSENT = object()


def _run_main(tmp_path, session, extra_args=(), *, jsonl=None, **config):
    """Run ``infer_onnx.main()`` on JSONL stdin; return the feeds of each run."""
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"\x00")
    _write_config(tmp_path / "model.onnx.json", **config)
    out_dir = tmp_path / "out"
    lines = jsonl if jsonl is not None else [{"phoneme_ids": LONG_IDS}]
    # A text stream without .buffer (a MagicMock would hand the CLI an empty
    # mock .buffer, which it reads in preference to the text stream).
    stdin = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
    argv = [
        "piper_train.infer_onnx",
        "--model",
        str(model_path),
        "--output-dir",
        str(out_dir),
        *extra_args,
    ]
    with (
        patch.object(infer_onnx, "create_session_with_cache", return_value=session),
        patch.object(sys, "argv", argv),
        patch.object(sys, "stdin", stdin),
    ):
        infer_onnx.main()
    return [call[0][1] for call in session.run.call_args_list]


class TestInferOnnxCliScales:
    @pytest.mark.parametrize("case", SCALE_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, tmp_path, case):
        session = _fake_session([])
        args = []
        for key, value in case["explicit"].items():
            args += [SCALE_FLAGS[key], str(value)]
        inference = case["config_inference"]
        feeds = _run_main(
            tmp_path,
            session,
            args,
            inference=_ABSENT if inference is None else inference,
        )
        # The last run is the utterance (the warmup runs come first).
        assert feeds[-1]["scales"].tolist() == pytest.approx(
            _expected_triple(case["expected"]), abs=1e-6
        )

    def test_flags_have_no_hardcoded_default(self):
        source = Path(infer_onnx.__file__).read_text(encoding="utf-8")
        for flag in SCALE_FLAGS.values():
            assert f'"{flag}", type=float, default=0' not in source


class TestInferOnnxCliPhonemeType:
    @pytest.mark.parametrize("case", PHONEME_TYPE_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, tmp_path, case):
        session = _fake_session([])
        phoneme_type = case["value"] if case["present"] else _ABSENT
        if "expected_error" in case:
            with pytest.raises(SystemExit) as excinfo:
                _run_main(tmp_path, session, phoneme_type=phoneme_type)
            assert case["expected_error"] in str(excinfo.value.code)
            assert str(excinfo.value.code).startswith(
                FIXTURE["phoneme_type"]["error_prefix"]
            )
            session.run.assert_not_called()
        else:
            feeds = _run_main(tmp_path, session, phoneme_type=phoneme_type)
            assert len(feeds) >= 1


class TestInferOnnxCliSpeakerEmbeddingDim:
    @pytest.mark.parametrize("case", DIM_CASES, ids=lambda c: c["name"])
    def test_fixture_case(self, tmp_path, case):
        graph = case["graph_dim"]
        specs = []
        if graph is not None:
            axis = "emb_dim" if graph == "dynamic" else graph
            specs = [("speaker_embedding", ["batch", axis])]
        session = _fake_session(specs)
        config_dim = case["config_dim"]
        kwargs = {
            "speaker_embedding_dim": _ABSENT if config_dim is None else config_dim
        }
        if "expected_error" in case:
            with pytest.raises(SystemExit) as excinfo:
                _run_main(tmp_path, session, **kwargs)
            message = str(excinfo.value.code)
            assert message.startswith(FIXTURE["speaker_embedding_dim"]["error_prefix"])
            assert case["expected_error"] in message
            session.run.assert_not_called()
            return
        feeds = _run_main(tmp_path, session, **kwargs)
        for feed in feeds:  # warmup and the utterance
            if case["expected"] is None:
                assert "speaker_embedding" not in feed
            else:
                assert feed["speaker_embedding"].shape == (1, case["expected"])

    def test_wrong_dim_embedding_file_is_rejected(self, tmp_path):
        emb_path = tmp_path / "spk.npy"
        np.save(emb_path, np.ones(192, dtype=np.float32))
        session = _fake_session([("speaker_embedding", ["batch", 256])])
        with pytest.raises(SystemExit) as excinfo:
            _run_main(tmp_path, session, ["--speaker-embedding", str(emb_path)])
        assert "wrong-dim" in str(excinfo.value.code)

    def test_wrong_dim_jsonl_embedding_is_rejected(self, tmp_path):
        session = _fake_session([("speaker_embedding", ["batch", 192])])
        line = {"phoneme_ids": LONG_IDS, "speaker_embedding": [0.0] * 256}
        with pytest.raises(SystemExit) as excinfo:
            _run_main(tmp_path, session, jsonl=[line])
        assert "wrong-dim" in str(excinfo.value.code)


class TestInferOnnxCliRealModel:
    """The zero-shot test model (static 192 axis) through the CLI, ORT real."""

    def test_zs_v1_inference_section_reaches_the_model(self, tmp_path):
        model_path = tmp_path / "model.onnx"
        shutil.copy(ZERO_SHOT_MODEL, model_path)
        config = json.loads(
            ZERO_SHOT_MODEL.with_suffix(".onnx.json").read_text(encoding="utf-8")
        )
        zs_v1 = SCALE_CASES[0]
        assert zs_v1["name"] == "zs_v1_config_nothing_explicit"
        config["inference"] = zs_v1["config_inference"]
        (tmp_path / "model.onnx.json").write_text(json.dumps(config))
        real = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        feeds: list[dict] = []

        class _Spy:
            def __getattr__(self, name):
                return getattr(real, name)

            def run(self, output_names, feed):
                feeds.append(feed)
                return real.run(output_names, feed)

        stdin = io.StringIO(json.dumps({"phoneme_ids": [1] + [5] * 30 + [2]}) + "\n")
        argv = [
            "piper_train.infer_onnx",
            "--model",
            str(model_path),
            "--output-dir",
            str(tmp_path / "out"),
        ]
        with (
            patch.object(infer_onnx, "create_session_with_cache", return_value=_Spy()),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdin", stdin),
        ):
            infer_onnx.main()
        assert feeds[-1]["scales"].tolist() == pytest.approx(
            _expected_triple(zs_v1["expected"]), abs=1e-6
        )
        assert feeds[-1]["speaker_embedding"].shape == (1, 192)
        assert (tmp_path / "out" / "0.wav").exists()


class TestStreamingCliScales:
    def test_flags_resolve_through_resolve_scales(self, tmp_path):
        config_path = _write_config(
            tmp_path / "config.json",
            inference=SCALE_CASES[0]["config_inference"],
        )
        captured = {}

        class _Encoder:
            @staticmethod
            def get_inputs():
                return [
                    SimpleNamespace(name=name)
                    for name in ("input", "input_lengths", "scales")
                ]

        class _Streamer:
            def __init__(self, **_kwargs):
                self.encoder = _Encoder()
                # Resolved at load; this encoder has no speaker_embedding.
                self.speaker_embedding_dim = None

            def stream(self, inputs):
                captured["scales"] = inputs["scales"].tolist()
                return iter(())

        stdin = io.StringIO(json.dumps({"phoneme_ids": LONG_IDS}))
        argv = [
            "piper_train.infer_onnx_streaming",
            "--encoder",
            "enc.onnx",
            "--decoder",
            "dec.onnx",
            "--config",
            str(config_path),
        ]
        with (
            patch.object(infer_onnx_streaming, "SpeechStreamer", _Streamer),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdin", stdin),
        ):
            infer_onnx_streaming.main()
        assert captured["scales"] == pytest.approx(
            _expected_triple(SCALE_CASES[0]["expected"]), abs=1e-6
        )
