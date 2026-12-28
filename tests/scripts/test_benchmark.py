"""Unit tests for the text-aware benchmark path."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "benchmark.py"


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("piper_plus_benchmark", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark()


class _FakeConfig:
    sample_rate = 16_000


class _FakeVoice:
    config = _FakeConfig()

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.options: list[dict] = []

    def synthesize_stream_raw(self, text: str, **kwargs):
        self.calls.append(text)
        self.options.append(kwargs)
        yield b"\x01\x00\x02\x00"
        yield b"\x03\x00\x04\x00"


def test_synthesize_text_once_reports_first_and_full_latency(monkeypatch):
    """The first chunk and complete stream have separate measurements."""
    clock = iter([0.0, 0.25, 0.75])
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(clock))
    voice = _FakeVoice()

    result = benchmark._synthesize_text_once(voice, "hello")

    assert result["first_audio_ms"] == 250.0
    assert result["latency_ms"] == 750.0
    assert result["audio_samples"] == 4
    assert result["sample_rate"] == 16_000
    assert voice.calls == ["hello"]


def test_benchmark_text_uses_piper_voice_and_preserves_pcm(monkeypatch):
    """Text mode must call the normal PiperVoice streaming entry point."""
    voice = _FakeVoice()
    monkeypatch.setattr(benchmark, "_load_text_voice", lambda *args, **kwargs: voice)
    monkeypatch.setattr(benchmark.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(
        benchmark, "_load_config", lambda _path: {"language_id_map": {"en": 1}}
    )
    monkeypatch.setattr(benchmark, "_get_model_size_mb", lambda _path: 1.0)
    monkeypatch.setattr(benchmark, "_count_parameters_millions", lambda _path: None)
    monkeypatch.setattr(
        benchmark.time,
        "perf_counter",
        iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).__next__,
    )

    result = benchmark.benchmark_model(
        "model.onnx",
        "model.onnx.json",
        language="en",
        text="hello",
        n_warmup=0,
        n_runs=1,
    )

    assert result["input_mode"] == "text"
    assert result["test_text"] == "hello"
    assert result["sample_rate"] == 16_000
    assert result["audio_duration_s"] == 0.00025
    assert result["first_audio_ms"] == 100.0
    assert result["latency_p50_ms"] == 200.0
    assert voice.calls == ["hello", "hello"]


def test_benchmark_text_routes_language_speaker_and_threads(monkeypatch):
    voice = _FakeVoice()
    loaded: dict = {}

    def load_voice(*_args, **kwargs):
        loaded.update(kwargs)
        return voice

    monkeypatch.setattr(benchmark, "_load_text_voice", load_voice)
    monkeypatch.setattr(benchmark.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(
        benchmark, "_load_config", lambda _path: {"language_id_map": {"en": 1}}
    )
    monkeypatch.setattr(benchmark, "_get_model_size_mb", lambda _path: 1.0)
    monkeypatch.setattr(benchmark, "_count_parameters_millions", lambda _path: None)
    monkeypatch.setattr(benchmark.time, "perf_counter", iter(range(9)).__next__)

    benchmark.benchmark_model(
        "model.onnx",
        "model.onnx.json",
        language="en",
        text="hello",
        speaker_id=3,
        threads=8,
        n_warmup=0,
        n_runs=1,
    )

    assert loaded["threads"] == 8
    assert voice.options == [
        {"language_id": 1, "speaker_id": 3},
        {"language_id": 1, "speaker_id": 3},
    ]


def test_benchmark_without_text_keeps_dummy_input_mode(monkeypatch):
    """The CI-compatible ONNX-only path remains the default."""
    monkeypatch.setattr(benchmark, "_get_model_size_mb", lambda _path: 1.0)
    monkeypatch.setattr(benchmark, "_count_parameters_millions", lambda _path: None)
    monkeypatch.setattr(benchmark.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(benchmark, "_load_config", lambda _path: {})
    monkeypatch.setattr(benchmark, "_build_inputs", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        benchmark, "_run_inference", lambda *_args, **_kwargs: [0, 0, 0, 0]
    )

    class FakeSession:
        def get_inputs(self):
            return []

        def run(self, _outputs, _feeds):
            return [[[0.0, 0.0, 0.0, 0.0]]]

    class FakeOrt:
        __version__ = "test"

        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = object()

        class ExecutionMode:
            ORT_SEQUENTIAL = object()

        class SessionOptions:
            def __init__(self):
                self.graph_optimization_level = None
                self.execution_mode = None
                self.inter_op_num_threads = None
                self.intra_op_num_threads = None
                self.enable_cpu_mem_arena = None
                self.enable_mem_pattern = None

        def InferenceSession(self, *_args, **_kwargs):
            return FakeSession()

    monkeypatch.setattr(benchmark, "ort", FakeOrt())
    result = benchmark.benchmark_model(
        "model.onnx", "model.onnx.json", n_warmup=0, n_runs=1
    )

    assert result["input_mode"] == "phoneme_ids"
    assert result["phoneme_ids_length"] == len(benchmark.DUMMY_PHONEME_IDS)
    assert "first_audio_ms" not in result


# ---------------------------------------------------------------------------
# The ONNX feed / output rule (docs/spec/onnx-io-signature.toml [runtime_feed])
# ---------------------------------------------------------------------------


class _Arg:
    def __init__(self, name: str, shape: list) -> None:
        self.name = name
        self.shape = shape


class _FeedSession:
    """A session double that records the feed and returns fixed outputs."""

    def __init__(self, inputs, outputs: dict) -> None:
        self._inputs = [_Arg(name, shape) for name, shape in inputs]
        self._outputs = outputs
        self.requested: list | None = None

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return [_Arg(name, []) for name in self._outputs]

    def run(self, output_names, _feeds):
        self.requested = output_names
        return [self._outputs[name] for name in output_names]


_BASE_INPUTS = [("input", [1, "t"]), ("input_lengths", [1]), ("scales", [3])]


def test_build_inputs_symbolic_embedding_width_takes_the_resolved_width():
    """A symbolic axis takes the width resolved at load (config.json
    speaker_embedding_dim); no mask unless declared."""
    import numpy as np

    session = _FeedSession(
        [*_BASE_INPUTS, ("speaker_embedding", ["batch", "dim"]), ("lid", ["batch"])],
        {"output": np.zeros((1, 1, 8), dtype=np.float32)},
    )
    dim = benchmark._resolve_speaker_embedding_dim(
        session, {"speaker_embedding_dim": 192}
    )
    feeds = benchmark._build_inputs(session, [1, 8, 2], speaker_embedding_dim=dim)
    assert feeds["speaker_embedding"].shape == (1, 192)
    assert not feeds["speaker_embedding"].any()
    assert "speaker_embedding_mask" not in feeds
    assert feeds["lid"].tolist() == [0]


def test_build_inputs_symbolic_embedding_width_without_a_width_is_dim_unknown():
    """No 192 is guessed (docs/spec/inference-input-contract.toml
    [speaker_embedding.resolution])."""
    import numpy as np
    import pytest

    session = _FeedSession(
        [*_BASE_INPUTS, ("speaker_embedding", ["batch", "dim"])],
        {"output": np.zeros((1, 1, 8), dtype=np.float32)},
    )
    with pytest.raises(
        ValueError, match=r"^piper-plus: speaker_embedding: dim-unknown"
    ):
        benchmark._build_inputs(session, [1, 8, 2])


def _parametrize(names: str, params: list):
    import pytest

    return pytest.mark.parametrize(names, params)


def _param(*values, id: str):  # noqa: A002 - pytest.param's keyword
    import pytest

    return pytest.param(*values, id=id)


_RESOLVE_PARAMS = [
    _param(["b", 256], None, 256, id="static"),
    _param(["b", 256], 256, 256, id="static-agrees"),
    _param(["b", "dim"], 192, 192, id="dynamic-config"),
    _param(["b", -1], 7, 7, id="minus-one-config"),
    _param(None, "abc", None, id="no-input-ignores-config"),
]
_RESOLVE_ERROR_PARAMS = [
    _param(["b", "dim"], None, "dim-unknown", id="dim-unknown"),
    _param(["b", 256], 192, "config-dim-mismatch", id="mismatch"),
    _param(["b", "dim"], "192", "invalid-config-dim", id="string"),
    _param(["b", "dim"], True, "invalid-config-dim", id="bool"),
    _param(["b", "dim"], 0, "invalid-config-dim", id="zero"),
    _param(["b", 256], 1.5, "invalid-config-dim", id="float"),
]


def _resolve_session(shape):
    inputs = list(_BASE_INPUTS)
    if shape is not None:
        inputs.append(("speaker_embedding", shape))
    return _FeedSession(inputs, {})


@_parametrize("shape,config_dim,expected", _RESOLVE_PARAMS)
def test_resolve_speaker_embedding_dim(shape, config_dim, expected):
    """The rule of piper_train.ort_utils.resolve_session_speaker_embedding_dim."""
    config = {} if config_dim is None else {"speaker_embedding_dim": config_dim}
    session = _resolve_session(shape)
    assert benchmark._resolve_speaker_embedding_dim(session, config) == expected


@_parametrize("shape,config_dim,code", _RESOLVE_ERROR_PARAMS)
def test_resolve_speaker_embedding_dim_error(shape, config_dim, code):
    import pytest

    config = {} if config_dim is None else {"speaker_embedding_dim": config_dim}
    session = _resolve_session(shape)
    with pytest.raises(ValueError) as excinfo:
        benchmark._resolve_speaker_embedding_dim(session, config)
    assert str(excinfo.value).startswith(f"piper-plus: speaker_embedding: {code} (")


def test_build_inputs_fixed_width_and_mask_zero_when_declared():
    import numpy as np

    session = _FeedSession(
        [
            *_BASE_INPUTS,
            ("sid", ["batch"]),
            ("speaker_embedding", ["batch", 256]),
            ("speaker_embedding_mask", ["batch", 1]),
        ],
        {"output": np.zeros((1, 1, 8), dtype=np.float32)},
    )
    feeds = benchmark._build_inputs(session, [1, 8, 2], speaker_id=3)
    assert feeds["speaker_embedding"].shape == (1, 256)
    assert feeds["speaker_embedding_mask"].tolist() == [[0]]
    assert feeds["sid"].tolist() == [3]


def test_run_inference_reads_the_audio_by_name():
    import numpy as np

    audio = np.full((1, 1, 8), 0.5, dtype=np.float32)
    session = _FeedSession(
        _BASE_INPUTS,
        {"durations": np.ones((1, 3), dtype=np.float32), "output": audio},
    )
    result = benchmark._run_inference(session, {})
    assert session.requested == ["durations", "output"]
    assert result.tolist() == audio.squeeze().tolist()


def test_run_inference_refuses_a_non_float32_audio_output():
    import numpy as np
    import pytest

    session = _FeedSession(
        _BASE_INPUTS, {"output": np.zeros((1, 1, 8), dtype=np.float16)}
    )
    with pytest.raises(ValueError, match=r"^piper-plus: output: wrong-dtype"):
        benchmark._run_inference(session, {})


def test_run_inference_refuses_a_graph_without_output():
    """[runtime_feed] audio_missing_error: no other output is read as the
    audio, and the session does not run."""
    import numpy as np
    import pytest

    session = _FeedSession(
        _BASE_INPUTS,
        {
            "audio": np.zeros((1, 1, 8), dtype=np.float32),
            "durations": np.ones((1, 3), dtype=np.float32),
        },
    )
    with pytest.raises(ValueError, match=r"^piper-plus: output: missing"):
        benchmark._run_inference(session, {})
    assert session.requested is None


# ---------------------------------------------------------------------------
# The shared fixture (docs/spec/onnx-io-signature.toml [runtime_feed]): the
# benchmark's own feed on every model, compared with expected_feed
# (computed by build_fixtures.py with piper_train.ort_utils, not copied from
# this script).
# ---------------------------------------------------------------------------
_KINDS_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"


def _kinds() -> dict:
    import json

    return json.loads((_KINDS_DIR / "cases.json").read_text(encoding="utf-8"))


_KINDS = _kinds()
_CONDITIONING = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")


def _real_session(case: dict, tmp_path: Path):
    import shutil

    import onnxruntime

    model = tmp_path / Path(case["model"]).name
    shutil.copyfile(REPO_ROOT / case["model"], model)
    return onnxruntime.InferenceSession(str(model))


def _case_config(case: dict) -> dict:
    import json

    return json.loads((REPO_ROOT / case["config"]).read_text(encoding="utf-8"))


def _case_inputs(case: dict, tmp_path: Path, speaker_id: int):
    """The session and the feed benchmark_model builds: the width resolved
    from the graph and the case's config.json, then _build_inputs."""
    session = _real_session(case, tmp_path)
    dim = benchmark._resolve_speaker_embedding_dim(session, _case_config(case))
    feeds = benchmark._build_inputs(
        session,
        _KINDS["phoneme_ids"],
        speaker_id=speaker_id,
        language_id=case["language_id"] or 0,
        speaker_embedding_dim=dim,
    )
    return session, feeds


def _assert_matches_expected(case: dict, feeds: dict, scenario: str) -> None:
    import numpy as np

    declared = case["inputs"]
    assert set(feeds) == set(declared)
    for name, spec in declared.items():
        assert feeds[name].dtype == np.dtype(spec["dtype"]), name
    expected = case["expected_feed"][scenario]
    for name in _CONDITIONING:
        if name not in expected:
            assert name not in feeds, name
            continue
        want = expected[name]
        got = np.asarray(feeds[name])
        assert got.dtype == np.dtype(want["dtype"]), name
        assert list(got.shape) == want["shape"], name
        if "values" in want:
            values = np.asarray(want["values"]).reshape(want["shape"])
        else:
            values = np.full(want["shape"], want["fill"])
        np.testing.assert_allclose(
            got.astype(np.float64), values, rtol=0, atol=1e-7, err_msg=name
        )


def _kind_params(predicate):
    import pytest

    return [pytest.param(c, id=c["name"]) for c in _KINDS["cases"] if predicate(c)]


def _parametrize_kinds(predicate):
    import pytest

    return pytest.mark.parametrize("case", _kind_params(predicate))


@_parametrize_kinds(lambda c: c["expect"] == "audio")
def test_fixture_kind_feed_and_audio(case, tmp_path):
    session, feeds = _case_inputs(case, tmp_path, speaker_id=0)
    _assert_matches_expected(case, feeds, "default")
    audio = benchmark._run_inference(session, feeds)
    assert audio.dtype.name == "float32"
    assert audio.ndim == 1
    assert audio.size > 0


@_parametrize_kinds(
    lambda c: c["expect"] == "audio" and "with_speaker_id_1" in c["expected_feed"]
)
def test_fixture_kind_speaker_id_1(case, tmp_path):
    _session, feeds = _case_inputs(case, tmp_path, speaker_id=1)
    _assert_matches_expected(case, feeds, "with_speaker_id_1")


@_parametrize_kinds(lambda c: c["expect"] == "error")
def test_fixture_kind_output_error(case, tmp_path):
    import pytest

    session, feeds = _case_inputs(case, tmp_path, speaker_id=0)
    prefix = _KINDS["errors"][case["error"]]
    with pytest.raises(ValueError, match=f"^{prefix}"):
        benchmark._run_inference(session, feeds)


def _run_benchmark_cli(model: Path, config: Path):
    import os
    import subprocess

    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "--model",
            str(model),
            "--config",
            str(config),
            "--n-warmup",
            "0",
            "--n-runs",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PIPER_PLUS_DISABLE_CACHE": "1"},
    )


def _assert_one_error_line(proc, prefix: str) -> None:
    assert proc.returncode == 1, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("piper-plus: ")]
    assert len(errors) == 1, proc.stderr
    assert errors[0].startswith(prefix), errors[0]
    assert lines[-1] == errors[0], proc.stderr
    assert proc.stdout == "", proc.stdout


@_parametrize_kinds(lambda c: c["expect"] == "load-error")
def test_fixture_kind_load_error_cli(case, tmp_path):
    """symbolic-embedding-width-no-config-dim: ``benchmark.py --model
    --config`` stops at load with one line and exit 1 (no 192 is guessed)."""
    import shutil

    model = tmp_path / Path(case["model"]).name
    config = tmp_path / Path(case["config"]).name
    shutil.copyfile(REPO_ROOT / case["model"], model)
    shutil.copyfile(REPO_ROOT / case["config"], config)
    proc = _run_benchmark_cli(model, config)
    _assert_one_error_line(proc, _KINDS["errors"][case["error"]])


def test_config_dim_errors_cli(tmp_path):
    """config-dim-mismatch / invalid-config-dim at load, through the CLI."""
    import json
    import shutil

    for name, value, code in [
        ("zero-shot-multilingual-prosody", 256, "config-dim-mismatch"),
        ("symbolic-embedding-width", "192", "invalid-config-dim"),
    ]:
        case = next(c for c in _KINDS["cases"] if c["name"] == name)
        work = tmp_path / name
        work.mkdir()
        model = work / Path(case["model"]).name
        shutil.copyfile(REPO_ROOT / case["model"], model)
        config_data = _case_config(case)
        config_data["speaker_embedding_dim"] = value
        config = work / "config.json"
        config.write_text(json.dumps(config_data), encoding="utf-8")
        proc = _run_benchmark_cli(model, config)
        _assert_one_error_line(proc, f"piper-plus: speaker_embedding: {code} (")


def test_symbolic_embedding_width_with_config_dim_runs_through_the_cli(tmp_path):
    """symbolic-embedding-width (config 192): the CLI loads and benchmarks."""
    import json
    import shutil

    case = next(c for c in _KINDS["cases"] if c["name"] == "symbolic-embedding-width")
    model = tmp_path / Path(case["model"]).name
    config = tmp_path / Path(case["config"]).name
    shutil.copyfile(REPO_ROOT / case["model"], model)
    shutil.copyfile(REPO_ROOT / case["config"], config)
    proc = _run_benchmark_cli(model, config)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)


@_parametrize_kinds(lambda c: c["expect"] == "error")
def test_fixture_kind_output_error_cli(case, tmp_path):
    """missing-output / fp16-output: ``benchmark.py --model --config`` stops
    with the one ``piper-plus: output: ...`` line and exit 1, not the
    ValueError's stack trace."""
    import shutil

    model = tmp_path / Path(case["model"]).name
    config = tmp_path / Path(case["config"]).name
    shutil.copyfile(REPO_ROOT / case["model"], model)
    shutil.copyfile(REPO_ROOT / case["config"], config)
    proc = _run_benchmark_cli(model, config)
    _assert_one_error_line(proc, _KINDS["errors"][case["error"]])
