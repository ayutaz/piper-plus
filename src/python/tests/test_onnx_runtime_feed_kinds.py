"""Every training-side / Docker / demo inference entry point on every ONNX kind.

docs/spec/onnx-io-signature.toml ``[runtime_feed]``: feed exactly the inputs
the graph declares, with the declared dtype and width (``sid`` / ``lid``
whenever declared, ``speaker_embedding`` of the graph width, the mask only
when declared: 1 with a caller embedding, 0 for the zero fallback), read the
outputs by name and refuse an audio output that is not float32 with an error
that starts with ``piper-plus: output: wrong-dtype``.

The models and their expectations come from the shared fixture
``tests/fixtures/onnx_io_kinds/cases.json`` (written from
``piper_train.export_onnx`` by ``build_fixtures.py``). Each entry point is run
for real on each model:

* ``python -m piper_train.infer_onnx`` (``main()``) in JSONL and ``--text``
  mode;
* ``docker/python-inference/inference.py`` ``PiperInferenceEngine.synthesize``
  and ``synthesize_with_timing`` (the HTTP ``/v1/audio/speech`` and
  ``/api/phoneme-timing`` handlers and the CLI mode call these);
* ``huggingface-space/app.py`` ``synthesize_speech`` (the Gradio tab);
* ``tools/benchmark/generate_samples.py`` ``_synthesize_piper_plus``;
* ``piper_train.ort_utils.warmup_onnx_session``.

The WebUI (``docker/webui/app.py``) imports gradio, which this environment
does not hold; its ``synthesize`` is run on the same models in
``docker/webui/test_app.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import logging
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

import onnxruntime  # noqa: E402

from piper_train import infer_onnx, ort_utils  # noqa: E402


pytestmark = pytest.mark.unit

_FIXTURE_DIR = _REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
_CASES_DOC = json.loads((_FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))
_CASES = _CASES_DOC["cases"]
_PHONEME_IDS: list[int] = _CASES_DOC["phoneme_ids"]
_SPEC = tomllib.loads(
    (_REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml").read_text(
        encoding="utf-8"
    )
)
_WRONG_DTYPE = _SPEC["runtime_feed"]["audio_dtype_error"]
_SYMBOLIC_WIDTH = 192

_AUDIO_CASES = [c for c in _CASES if c["expect"] == "audio"]
_ERROR_CASES = [c for c in _CASES if c["expect"] == "error"]
_ALL_IDS = [c["name"] for c in _CASES]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_case(case: dict, tmp_path: Path) -> tuple[Path, Path]:
    """Copy the model and its config so the ORT cache never lands in the repo."""
    model = tmp_path / Path(case["model"]).name
    config = tmp_path / Path(case["config"]).name
    shutil.copyfile(_REPO_ROOT / case["model"], model)
    shutil.copyfile(_REPO_ROOT / case["config"], config)
    return model, config


class _SpySession:
    """A real onnxruntime session that records every feed passed to run()."""

    def __init__(self, session):
        self._session = session
        self.feeds: list[dict[str, np.ndarray]] = []

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, output_names, feed, *args, **kwargs):
        self.feeds.append(dict(feed))
        return self._session.run(output_names, feed, *args, **kwargs)


def _expected_width(case: dict) -> int | None:
    spec = case["inputs"].get("speaker_embedding")
    if spec is None:
        return None
    width = spec["shape"][1]
    return width if isinstance(width, int) else _SYMBOLIC_WIDTH


def _assert_feed_follows_rule(
    case: dict,
    feed: dict[str, np.ndarray],
    *,
    speaker_id: int = 0,
    language_id: int | None = None,
    embedding_given: bool = False,
) -> None:
    declared = case["inputs"]
    assert set(feed) == set(declared), (
        f"{case['name']}: fed {sorted(feed)} but the graph declares {sorted(declared)}"
    )
    for name, spec in declared.items():
        assert feed[name].dtype == np.dtype(spec["dtype"]), (
            f"{case['name']}: {name} fed as {feed[name].dtype}, declared {spec['dtype']}"
        )
    if "sid" in declared:
        assert feed["sid"].reshape(-1).tolist() == [speaker_id]
    if "lid" in declared:
        expected_lid = case["language_id"] if language_id is None else language_id
        assert feed["lid"].reshape(-1).tolist() == [expected_lid]
    if "speaker_embedding" in declared:
        assert feed["speaker_embedding"].shape == (1, _expected_width(case))
        if not embedding_given:
            assert not feed["speaker_embedding"].any()
    if "speaker_embedding_mask" in declared:
        assert feed["speaker_embedding_mask"].reshape(-1).tolist() == [
            1 if embedding_given else 0
        ]


def _assert_audio(audio: np.ndarray) -> None:
    assert audio.dtype == np.int16
    assert audio.ndim == 1
    assert audio.size > 0


# ---------------------------------------------------------------------------
# python -m piper_train.infer_onnx
# ---------------------------------------------------------------------------
def _run_infer_onnx(
    model: Path,
    out_dir: Path,
    *,
    stdin_text: str | None = None,
    extra_argv: list[str] | None = None,
    real_warmup: bool = False,
) -> _SpySession:
    spies: list[_SpySession] = []
    real_create = infer_onnx.create_session_with_cache

    def create(path, *args, **kwargs):
        spy = _SpySession(real_create(path, *args, **kwargs))
        spies.append(spy)
        return spy

    argv = [
        "piper_train.infer_onnx",
        "--model",
        str(model),
        "--output-dir",
        str(out_dir),
        *(extra_argv or []),
    ]
    real = infer_onnx.warmup_onnx_session
    warmup = real if real_warmup else (lambda *_a, **_kw: None)
    with (
        patch.object(infer_onnx, "create_session_with_cache", side_effect=create),
        patch.object(infer_onnx, "warmup_onnx_session", side_effect=warmup),
        patch.object(sys, "argv", argv),
        patch.object(sys, "stdin", io.StringIO(stdin_text or "")),
    ):
        infer_onnx.main()
    assert len(spies) == 1
    return spies[0]


def _jsonl(case: dict, **extra) -> str:
    row: dict = {"phoneme_ids": _PHONEME_IDS}
    if case["language_id"] is not None:
        row["language_id"] = case["language_id"]
    row.update(extra)
    return json.dumps(row) + "\n"


class TestInferOnnxCli:
    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_jsonl_writes_audio_and_feeds_the_declared_inputs(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        spy = _run_infer_onnx(model, out_dir, stdin_text=_jsonl(case))
        assert (out_dir / "0.wav").stat().st_size > 44
        _assert_feed_follows_rule(case, spy.feeds[-1])

    @pytest.mark.parametrize(
        "case",
        [c for c in _AUDIO_CASES if "speaker_embedding" in c["inputs"]],
        ids=[c["name"] for c in _AUDIO_CASES if "speaker_embedding" in c["inputs"]],
    )
    def test_jsonl_embedding_of_the_graph_width_feeds_mask_1(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        width = _expected_width(case)
        embedding = np.linspace(-1.0, 1.0, width).astype(np.float32)
        spy = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case, speaker_embedding=embedding.tolist()),
        )
        feed = spy.feeds[-1]
        _assert_feed_follows_rule(case, feed, embedding_given=True)
        np.testing.assert_allclose(feed["speaker_embedding"][0], embedding)

    @pytest.mark.parametrize(
        "case",
        [c for c in _AUDIO_CASES if "speaker_embedding" in c["inputs"]],
        ids=[c["name"] for c in _AUDIO_CASES if "speaker_embedding" in c["inputs"]],
    )
    def test_cli_speaker_embedding_npy_of_the_graph_width(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        width = _expected_width(case)
        npy = tmp_path / "speaker.npy"
        np.save(npy, np.full(width, 0.1, dtype=np.float32))
        spy = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case),
            extra_argv=["--speaker-embedding", str(npy)],
        )
        _assert_feed_follows_rule(case, spy.feeds[-1], embedding_given=True)

    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_text_mode_writes_audio(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        spy = _run_infer_onnx(
            model,
            out_dir,
            extra_argv=["--text", "abc def", "--language", "en"],
        )
        assert (out_dir / "output.wav").stat().st_size > 44
        _assert_feed_follows_rule(case, spy.feeds[-1])

    def test_speaker_id_is_fed_as_sid_with_the_zero_embedding(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "fixture-426-sid-mask")
        model, _ = _copy_case(case, tmp_path)
        spy = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=_jsonl(case, speaker_id=1)
        )
        _assert_feed_follows_rule(case, spy.feeds[-1], speaker_id=1)

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    @pytest.mark.parametrize("real_warmup", [True, False], ids=["warmup", "no-warmup"])
    def test_non_float32_audio_output_is_an_error(
        self, case, real_warmup, tmp_path, monkeypatch, caplog
    ):
        """The warmup only logs the error and the load goes on; the synthesis
        refuses the output and the CLI exits with the error as its message,
        writing no WAV."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        with (
            caplog.at_level(logging.WARNING, logger=ort_utils.__name__),
            pytest.raises(SystemExit) as excinfo,
        ):
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=_jsonl(case),
                real_warmup=real_warmup,
            )
        assert str(excinfo.value.code).startswith(_WRONG_DTYPE)
        assert not (tmp_path / "out" / "0.wav").exists()
        if real_warmup:
            assert f"Warmup failed (non-fatal): {_WRONG_DTYPE}" in caplog.text
        else:
            assert "Warmup failed" not in caplog.text

    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_jsonl_with_the_real_warmup(self, case, tmp_path, monkeypatch):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        spy = _run_infer_onnx(model, out_dir, stdin_text=_jsonl(case), real_warmup=True)
        assert (out_dir / "0.wav").stat().st_size > 44
        # The warmup runs, then the utterance, each with the declared inputs.
        assert len(spy.feeds) == ort_utils.DEFAULT_WARMUP_RUNS + 1
        for feed in spy.feeds[:-1]:
            _assert_feed_follows_rule(case, feed, language_id=0)
        _assert_feed_follows_rule(case, spy.feeds[-1])


# ---------------------------------------------------------------------------
# docker/python-inference (HTTP /v1/audio/speech, /api/phoneme-timing, CLI)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def docker_inference():
    return _load_module(
        "piper_docker_inference",
        _REPO_ROOT / "docker" / "python-inference" / "inference.py",
    )


def _docker_engine(module, case: dict, tmp_path: Path, monkeypatch):
    """The engine as the server builds it, warmup included."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    model, config = _copy_case(case, tmp_path)
    # Text -> IDs is not under test; the fixture's IDs reach the model.
    monkeypatch.setattr(
        module,
        "text_to_phoneme_ids_and_prosody",
        lambda *_a, **_kw: (list(_PHONEME_IDS), [None] * len(_PHONEME_IDS)),
    )
    monkeypatch.setattr(
        module,
        "_encode",
        lambda *_a, **_kw: SimpleNamespace(
            phoneme_ids=list(_PHONEME_IDS),
            prosody_features=[None] * len(_PHONEME_IDS),
            id_tokens=[str(i) for i in _PHONEME_IDS],
        ),
    )
    engine = module.PiperInferenceEngine(str(model), str(config), device="cpu")
    engine.model = _SpySession(engine.model)
    return engine


class TestDockerPythonInference:
    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_synthesize(self, case, tmp_path, monkeypatch, docker_inference):
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        audio = engine.synthesize("abc", language=case["language"] or "ja")
        _assert_audio(audio)
        _assert_feed_follows_rule(
            case,
            engine.model.feeds[-1],
            language_id=case["language_id"] if case["language_id"] is not None else 0,
        )

    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_synthesize_with_timing(
        self, case, tmp_path, monkeypatch, docker_inference
    ):
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        result = engine.synthesize_with_timing("abc", language=case["language"] or "ja")
        if "durations" in case["outputs"]:
            assert result is not None
            assert result["phonemes"]
            _assert_feed_follows_rule(case, engine.model.feeds[-1])
        else:
            assert result is None

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    def test_non_float32_audio_output_is_refused_at_synthesis(
        self, case, tmp_path, monkeypatch, docker_inference, caplog
    ):
        """The warmup in the constructor logs the error and the load
        succeeds; synthesis refuses the output."""
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        assert f"Warmup failed (non-fatal): {_WRONG_DTYPE}" in caplog.text
        with pytest.raises(ValueError, match=f"^{_WRONG_DTYPE}"):
            engine.synthesize("abc", language=case["language"])
        _assert_feed_follows_rule(
            case,
            engine.model.feeds[-1],
            language_id=case["language_id"] if case["language_id"] is not None else 0,
        )

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    def test_non_float32_audio_output_is_an_error_without_warmup(
        self, case, tmp_path, monkeypatch, docker_inference
    ):
        monkeypatch.setattr(
            docker_inference, "warmup_onnx_session", lambda *_a, **_kw: None
        )
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        with pytest.raises(ValueError, match=f"^{_WRONG_DTYPE}"):
            engine.synthesize("abc", language=case["language"])


# ---------------------------------------------------------------------------
# huggingface-space/app.py synthesize_speech (Gradio tab)
# ---------------------------------------------------------------------------
_HF_APP = _REPO_ROOT / "huggingface-space" / "app.py"


def _hf_synthesize_speech(case: dict, session, config: dict):
    """app.py's synthesize_speech, run with the Space-only modules faked.

    Importing app.py downloads models and needs gradio, so the function is
    taken from the source; the ONNX session and the helpers it imports from
    ``piper_train`` are the real ones.
    """
    tree = ast.parse(_HF_APP.read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "synthesize_speech"
    )
    imported: dict = {}
    for n in tree.body:
        if (
            isinstance(n, ast.ImportFrom)
            and n.module
            and n.module.startswith("piper_train")
        ):
            mod = importlib.import_module(n.module)
            for alias in n.names:
                imported[alias.asname or alias.name] = getattr(mod, alias.name)
    ns: dict = {
        **imported,
        "np": np,
        "gr": SimpleNamespace(Error=RuntimeError, Warning=lambda *_a, **_k: None),
        "logger": logging.getLogger("hf-space-test"),
        "MODELS": {
            "case": {
                "path": "model.onnx",
                "config": "config.json",
                "language": case["language"] or "ja",
            }
        },
        "load_model_config": lambda _path: config,
        "_get_session": lambda _path: session,
        "text_to_phoneme_ids_and_prosody": lambda *_a, **_kw: (
            list(_PHONEME_IDS),
            [None] * len(_PHONEME_IDS),
        ),
    }
    exec(compile(ast.Module([node], []), str(_HF_APP), "exec"), ns)  # noqa: S102
    return ns["synthesize_speech"]


class TestHuggingFaceSpace:
    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_synthesize_speech(self, case, tmp_path):
        model, config_path = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        synthesize_speech = _hf_synthesize_speech(case, session, config)
        sample_rate, audio = synthesize_speech("abc", "case")
        assert sample_rate == config["audio"]["sample_rate"]
        _assert_audio(audio)
        _assert_feed_follows_rule(
            case,
            session.feeds[-1],
            language_id=case["language_id"] if case["language_id"] is not None else 0,
        )

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    def test_non_float32_audio_output_is_an_error(self, case, tmp_path):
        model, config_path = _copy_case(case, tmp_path)
        session = onnxruntime.InferenceSession(str(model))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        synthesize_speech = _hf_synthesize_speech(case, session, config)
        with pytest.raises(Exception, match=_WRONG_DTYPE):
            synthesize_speech("abc", "case")


# ---------------------------------------------------------------------------
# tools/benchmark/generate_samples.py
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def generate_samples():
    return _load_module(
        "piper_benchmark_generate_samples",
        _REPO_ROOT / "tools" / "benchmark" / "generate_samples.py",
    )


class TestBenchmarkGenerateSamples:
    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_synthesize_piper_plus(self, case, tmp_path, generate_samples):
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        audio, _elapsed = generate_samples._synthesize_piper_plus(
            session,
            generate_samples._get_session_info(session),
            list(_PHONEME_IDS),
            [None] * len(_PHONEME_IDS),
            speaker_id=0,
            language_id=case["language_id"] or 0,
        )
        _assert_audio(audio)
        _assert_feed_follows_rule(
            case,
            session.feeds[-1],
            language_id=case["language_id"] if case["language_id"] is not None else 0,
        )

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    def test_non_float32_audio_output_is_an_error(
        self, case, tmp_path, generate_samples
    ):
        model, _ = _copy_case(case, tmp_path)
        session = onnxruntime.InferenceSession(str(model))
        with pytest.raises(Exception, match=f"^{_WRONG_DTYPE}"):
            generate_samples._synthesize_piper_plus(
                session,
                generate_samples._get_session_info(session),
                list(_PHONEME_IDS),
                [None] * len(_PHONEME_IDS),
                speaker_id=0,
                language_id=case["language_id"] or 0,
            )


# ---------------------------------------------------------------------------
# piper_train.ort_utils.warmup_onnx_session
# ---------------------------------------------------------------------------
class TestWarmup:
    @pytest.mark.parametrize(
        "case", _AUDIO_CASES, ids=[c["name"] for c in _AUDIO_CASES]
    )
    def test_warmup_feeds_the_declared_inputs(
        self, case, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            ort_utils.warmup_onnx_session(session, runs=1)
        assert "Warmup failed" not in caplog.text
        assert len(session.feeds) == 1
        _assert_feed_follows_rule(case, session.feeds[0], language_id=0)

    @pytest.mark.parametrize(
        "case", _ERROR_CASES, ids=[c["name"] for c in _ERROR_CASES]
    )
    def test_warmup_warns_on_a_non_float32_audio_output(
        self, case, tmp_path, monkeypatch, caplog
    ):
        """Logged as a non-fatal warmup failure with the error synthesis
        raises, after one run with the declared inputs; the load goes on
        (as in the C# / Go / WASM warmups) and synthesis refuses the
        output."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            ort_utils.warmup_onnx_session(session, runs=2)
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert warnings[0].startswith(f"Warmup failed (non-fatal): {_WRONG_DTYPE}")
        assert len(session.feeds) == 1
        _assert_feed_follows_rule(case, session.feeds[0], language_id=0)
