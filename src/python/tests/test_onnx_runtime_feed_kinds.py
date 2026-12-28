"""Every training-side / Docker / demo inference entry point on every ONNX kind.

docs/spec/onnx-io-signature.toml ``[runtime_feed]``: feed exactly the inputs
the graph declares, with the declared dtype and width (``sid`` / ``lid``
whenever declared, ``speaker_embedding`` of the graph width, the mask only
when declared: 1 with a caller embedding, 0 for the zero fallback), read the
outputs by name, refuse an audio output that is not float32
(``piper-plus: output: wrong-dtype``) or a graph without one
(``piper-plus: output: missing``), treat a non-float32 ``durations`` output
as absent with a ``piper-plus: durations: wrong-dtype`` warning, and refuse
an embedding of another width (``piper-plus: speaker_embedding: wrong-dim``)
before the session runs.

The width of ``speaker_embedding`` is resolved when the model loads
(docs/spec/inference-input-contract.toml ``[speaker_embedding.resolution]``,
the rule of PR #1418): the graph's static width, which config.json's
``speaker_embedding_dim`` must equal when given (``config-dim-mismatch``),
else the config value; a dynamic axis without it fails the load with
``piper-plus: speaker_embedding: dim-unknown`` (the fixture's ``load-error``
case), a config value that is not a positive JSON integer with
``invalid-config-dim``. Every entry point is checked to stop at load.

The values fed (``sid`` / ``lid`` / ``speaker_embedding`` / mask) are
compared with ``expected_feed`` of the fixture, which ``build_fixtures.py``
computed with the training-side reference
(``piper_train.ort_utils.build_conditioning_feed``), never with what an
entry point fed.

The models and their expectations come from the shared fixture
``tests/fixtures/onnx_io_kinds/cases.json`` (written from
``piper_train.export_onnx`` by ``build_fixtures.py``). Each entry point is run
for real on each model:

* ``python -m piper_train.infer_onnx`` (``main()``) in JSONL and ``--text``
  mode, and as a subprocess for the one-line CLI errors
  (``[runtime_feed.cli]``) and the JSONL ID types
  (``[runtime_feed.jsonl_ids]``);
* ``docker/python-inference/inference.py`` ``PiperInferenceEngine.synthesize``
  and ``synthesize_with_timing`` (the HTTP ``/v1/audio/speech`` and
  ``/api/phoneme-timing`` handlers call these) and its CLI mode (``main()``);
* ``huggingface-space/app.py`` ``synthesize_speech`` (the Gradio tab);
* ``tools/benchmark/generate_samples.py`` ``_synthesize_piper_plus``;
* ``piper_train.ort_utils.warmup_onnx_session``.

The WebUI (``docker/webui/app.py``) imports gradio, which this environment
does not hold; its ``synthesize`` is run on the same models in
``docker/webui/test_app.py``. ``scripts/benchmark.py`` has its own feed and
is run on the same models in ``tests/scripts/test_benchmark.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import logging
import os
import shutil
import subprocess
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
_RUNTIME_FEED = _SPEC["runtime_feed"]
_WRONG_DTYPE = _RUNTIME_FEED["audio_dtype_error"]
_MISSING = _RUNTIME_FEED["audio_missing_error"]
_WRONG_DIM = _RUNTIME_FEED["speaker_embedding_width_error"]
_DURATIONS_WARNING = _RUNTIME_FEED["durations_dtype_warning"]
_CLI_PREFIX = _RUNTIME_FEED["cli"]["error_line_prefix"]
# The fixture's error / warning codes -> message prefixes; they must be the
# spec's.
_ERRORS: dict[str, str] = _CASES_DOC["errors"]
_WARNINGS: dict[str, str] = _CASES_DOC["warnings"]
assert _ERRORS["output-dtype"] == _WRONG_DTYPE
assert _ERRORS["output-missing"] == _MISSING
assert _ERRORS["speaker-embedding-wrong-dim"] == _WRONG_DIM
assert _WARNINGS["durations-dtype"] == _DURATIONS_WARNING

_AUDIO_CASES = [c for c in _CASES if c["expect"] == "audio"]
_ERROR_CASES = [c for c in _CASES if c["expect"] == "error"]
# Cases the voice refuses when it loads (no expected_feed).
_LOAD_ERROR_CASES = [c for c in _CASES if c["expect"] == "load-error"]
assert {c["expect"] for c in _CASES} == {"audio", "error", "load-error"}
_EMBEDDING_CASES = [c for c in _AUDIO_CASES if "speaker_embedding" in c["inputs"]]
_SPEAKER_ID_1_CASES = [
    c for c in _AUDIO_CASES if "with_speaker_id_1" in c["expected_feed"]
]
_ALL_IDS = [c["name"] for c in _CASES]
_CONDITIONING_INPUTS = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")

# The 13 cases: the six added with schema 2 and the load-error one among them.
assert len(_CASES) == 13
assert {
    "reversed-output-order",
    "sid-single-speaker-config",
    "lid-without-language-map",
    "symbolic-embedding-width",
    "symbolic-embedding-width-no-config-dim",
    "int64-durations",
    "missing-output",
} <= set(_ALL_IDS)
assert _ERRORS["speaker-embedding-dim-unknown"] == (
    "piper-plus: speaker_embedding: dim-unknown"
)

# The load-time width errors on every entry point: the fixture's load-error
# case (dim-unknown) and fixture models given a config.json value that does
# not agree with the graph or is not a positive JSON integer. A copy of the
# config is changed; the fixture is not.
_SPK_PREFIX = "piper-plus: speaker_embedding: "
_LOAD_ERROR_VARIANTS = [
    pytest.param(c["name"], None, _ERRORS[c["error"]], id=c["name"])
    for c in _LOAD_ERROR_CASES
] + [
    pytest.param(
        "zero-shot-multilingual-prosody",
        256,
        f"{_SPK_PREFIX}config-dim-mismatch (",
        id="config-dim-mismatch",
    ),
    pytest.param(
        "symbolic-embedding-width",
        "192",
        f"{_SPK_PREFIX}invalid-config-dim (",
        id="invalid-config-dim-string",
    ),
    pytest.param(
        "v1.12-voice-cloning-multilingual-prosody",
        0,
        f"{_SPK_PREFIX}invalid-config-dim (",
        id="invalid-config-dim-zero",
    ),
]
_KEEP = object()


def _ids(cases: list[dict]) -> list[str]:
    return [c["name"] for c in cases]


def _error_prefix(case: dict) -> str:
    return _ERRORS[case["error"]]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_case(case: dict, tmp_path: Path, *, config_dim=_KEEP) -> tuple[Path, Path]:
    """Copy the model and its config so the ORT cache never lands in the repo.

    ``config_dim`` (when given) is written as the copy's
    ``speaker_embedding_dim``.
    """
    model = tmp_path / Path(case["model"]).name
    config = tmp_path / Path(case["config"]).name
    shutil.copyfile(_REPO_ROOT / case["model"], model)
    shutil.copyfile(_REPO_ROOT / case["config"], config)
    if config_dim is not _KEEP:
        data = json.loads(config.read_text(encoding="utf-8"))
        data["speaker_embedding_dim"] = config_dim
        config.write_text(json.dumps(data), encoding="utf-8")
    return model, config


def _variant(name: str, config_dim) -> tuple[dict, object]:
    """A _LOAD_ERROR_VARIANTS entry: the case and the config_dim to write."""
    case = next(c for c in _CASES if c["name"] == name)
    return case, (_KEEP if config_dim is None else config_dim)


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
    return case["speaker_embedding_width"]


def _caller_embedding(case: dict) -> np.ndarray:
    """The fixture's caller embedding: 1/sqrt(width) in every element."""
    width = _expected_width(case)
    return np.full(width, 1.0 / np.sqrt(width), dtype=np.float32)


def _assert_feed_matches_expected(
    case: dict,
    feed: dict[str, np.ndarray],
    scenario: str = "default",
    *,
    lid: int | None = None,
) -> None:
    """``feed`` holds exactly the declared inputs with the declared dtypes,
    and the ``expected_feed[scenario]`` values for sid / lid /
    speaker_embedding / mask (dtype, shape and every value).

    ``lid`` overrides the expected lid for an entry point that passes no
    language (the warmup feeds lid 0).
    """
    declared = case["inputs"]
    assert set(feed) == set(declared), (
        f"{case['name']}: fed {sorted(feed)} but the graph declares {sorted(declared)}"
    )
    for name, spec in declared.items():
        assert feed[name].dtype == np.dtype(spec["dtype"]), (
            f"{case['name']}: {name} fed as {feed[name].dtype}, declared {spec['dtype']}"
        )
    expected = case["expected_feed"][scenario]
    for name in _CONDITIONING_INPUTS:
        if name not in expected:
            assert name not in feed, f"{case['name']}: {name} fed but not expected"
            continue
        want = expected[name]
        got = np.asarray(feed[name])
        where = f"{case['name']} [{scenario}] {name}"
        assert got.dtype == np.dtype(want["dtype"]), where
        assert list(got.shape) == want["shape"], (
            f"{where}: shape {list(got.shape)}, expected {want['shape']}"
        )
        if name == "lid" and lid is not None:
            values = np.full(want["shape"], lid)
        elif "values" in want:
            values = np.asarray(want["values"]).reshape(want["shape"])
        else:
            values = np.full(want["shape"], want["fill"])
        np.testing.assert_allclose(
            got.astype(np.float64), values, rtol=0, atol=1e-7, err_msg=where
        )


def _assert_durations_warning(case: dict, caplog) -> None:
    """The int64-durations case logs the durations warning; no other does."""
    logged = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    hits = [m for m in logged if m.startswith(_DURATIONS_WARNING)]
    if case.get("warning") == "durations-dtype":
        assert hits, f"{case['name']}: no {_DURATIONS_WARNING!r} warning in {logged}"
    else:
        assert not hits, f"{case['name']}: unexpected {hits}"


def _durations_expected(case: dict) -> bool:
    """Whether an entry point gets usable durations for ``case``."""
    return "durations" in case["outputs"] and case.get("durations") != "absent"


def _assert_audio(audio: np.ndarray) -> None:
    assert audio.dtype == np.int16
    assert audio.ndim == 1
    assert audio.size > 0


# ---------------------------------------------------------------------------
# python -m piper_train.infer_onnx
# ---------------------------------------------------------------------------
class _InferRun(SimpleNamespace):
    """What one ``infer_onnx.main()`` run saw: the session spy and the
    durations each utterance's trim got."""


def _run_infer_onnx(
    model: Path,
    out_dir: Path,
    *,
    stdin_text: str | None = None,
    extra_argv: list[str] | None = None,
    real_warmup: bool = False,
    sink: list | None = None,
) -> _InferRun:
    """``sink`` gets the run before ``main()`` starts, so a test that expects
    ``SystemExit`` can still look at what the session was fed."""
    spies: list[_SpySession] = []
    trims: list = []
    real_create = infer_onnx.create_session_with_cache
    real_trim = infer_onnx.trim_short_text_output

    def create(path, *args, **kwargs):
        spy = _SpySession(real_create(path, *args, **kwargs))
        spies.append(spy)
        return spy

    def trim(audio, durations, *args, **kwargs):
        trims.append(durations)
        return real_trim(audio, durations, *args, **kwargs)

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
    run = _InferRun(spy=None, trims=trims)
    if sink is not None:
        sink.append(run)
    with (
        patch.object(infer_onnx, "create_session_with_cache", side_effect=create),
        patch.object(infer_onnx, "warmup_onnx_session", side_effect=warmup),
        patch.object(infer_onnx, "trim_short_text_output", side_effect=trim),
        patch.object(sys, "argv", argv),
        patch.object(sys, "stdin", io.StringIO(stdin_text or "")),
    ):
        try:
            infer_onnx.main()
        finally:
            assert len(spies) == 1
            run.spy = spies[0]
    return run


def _jsonl(case: dict, **extra) -> str:
    row: dict = {"phoneme_ids": _PHONEME_IDS}
    if case["language_id"] is not None:
        row["language_id"] = case["language_id"]
    row.update(extra)
    return json.dumps(row) + "\n"


def _assert_no_new_output(out_file: Path, before: bytes | None) -> None:
    """[runtime_feed.cli] leave_output_on_failure = false: no file is
    created, an existing one is not truncated."""
    if before is None:
        assert not out_file.exists(), f"{out_file} was created by a failed run"
    else:
        assert out_file.read_bytes() == before, f"{out_file} was overwritten"


class TestInferOnnxCli:
    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_jsonl_writes_audio_and_feeds_the_expected_values(
        self, case, tmp_path, caplog
    ):
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        with caplog.at_level(logging.WARNING):
            run = _run_infer_onnx(model, out_dir, stdin_text=_jsonl(case))
        assert (out_dir / "0.wav").stat().st_size > 44
        _assert_feed_matches_expected(case, run.spy.feeds[-1])
        _assert_durations_warning(case, caplog)
        # A non-float32 durations output is treated as absent: the trim gets
        # no durations, as for a graph without them.
        assert len(run.trims) == 1
        assert (run.trims[0] is not None) == _durations_expected(case)

    @pytest.mark.parametrize("case", _EMBEDDING_CASES, ids=_ids(_EMBEDDING_CASES))
    def test_jsonl_embedding_of_the_graph_width_feeds_mask_1(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        embedding = _caller_embedding(case)
        run = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case, speaker_embedding=embedding.tolist()),
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_embedding")

    @pytest.mark.parametrize("case", _EMBEDDING_CASES, ids=_ids(_EMBEDDING_CASES))
    def test_cli_speaker_embedding_npy_of_the_graph_width(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        npy = tmp_path / "speaker.npy"
        np.save(npy, _caller_embedding(case))
        run = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case),
            extra_argv=["--speaker-embedding", str(npy)],
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_embedding")

    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_text_mode_writes_audio(self, case, tmp_path, caplog):
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        with caplog.at_level(logging.WARNING):
            run = _run_infer_onnx(
                model,
                out_dir,
                extra_argv=["--text", "abc def", "--language", "en"],
            )
        assert (out_dir / "output.wav").stat().st_size > 44
        _assert_feed_matches_expected(case, run.spy.feeds[-1])
        _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _SPEAKER_ID_1_CASES, ids=_ids(_SPEAKER_ID_1_CASES))
    def test_jsonl_speaker_id_1_is_fed_as_sid(self, case, tmp_path):
        """sid is fed whenever declared, with the zero embedding and mask 0,
        also when the config says num_speakers 1."""
        model, _ = _copy_case(case, tmp_path)
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=_jsonl(case, speaker_id=1)
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize("case", _SPEAKER_ID_1_CASES, ids=_ids(_SPEAKER_ID_1_CASES))
    def test_cli_speaker_id_1_in_text_mode(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        run = _run_infer_onnx(
            model,
            tmp_path / "out",
            extra_argv=["--text", "abc def", "--language", "en", "--speaker-id", "1"],
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    @pytest.mark.parametrize("real_warmup", [True, False], ids=["warmup", "no-warmup"])
    def test_output_error_exits_and_writes_nothing(
        self, case, real_warmup, tmp_path, monkeypatch, caplog
    ):
        """The warmup only logs the error and the load goes on; the synthesis
        refuses the output and the CLI exits with the error as its message,
        writing no WAV."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        prefix = _error_prefix(case)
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
        assert str(excinfo.value.code).startswith(prefix)
        assert "\n" not in str(excinfo.value.code)
        assert not (tmp_path / "out" / "0.wav").exists()
        if real_warmup:
            assert f"Warmup failed (non-fatal): {prefix}" in caplog.text
        else:
            assert "Warmup failed" not in caplog.text

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    @pytest.mark.parametrize("mode", ["jsonl", "text"])
    def test_output_error_leaves_an_existing_file_alone(self, case, mode, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        out_file = out_dir / ("0.wav" if mode == "jsonl" else "output.wav")
        out_file.write_bytes(b"previous run")
        argv = ["--text", "abc def", "--language", "en"] if mode == "text" else []
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                out_dir,
                stdin_text=_jsonl(case) if mode == "jsonl" else None,
                extra_argv=argv,
            )
        assert str(excinfo.value.code).startswith(_error_prefix(case))
        _assert_no_new_output(out_file, b"previous run")

    @pytest.mark.parametrize("case", _EMBEDDING_CASES, ids=_ids(_EMBEDDING_CASES))
    def test_jsonl_embedding_of_another_width_is_wrong_dim(self, case, tmp_path):
        """Refused before the session runs, whether or not the graph declares
        a mask, never fitted to the model."""
        model, _ = _copy_case(case, tmp_path)
        bad = np.full(case["wrong_dim_width"], 0.05, dtype=np.float32)
        runs: list = []
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=_jsonl(case, speaker_embedding=bad.tolist()),
                sink=runs,
            )
        message = str(excinfo.value.code)
        assert message.startswith(_WRONG_DIM), message
        assert str(_expected_width(case)) in message
        assert not runs[0].spy.feeds, "the session ran"
        assert not (tmp_path / "out" / "0.wav").exists()

    @pytest.mark.parametrize("case", _EMBEDDING_CASES, ids=_ids(_EMBEDDING_CASES))
    def test_cli_speaker_embedding_of_another_width_is_wrong_dim(self, case, tmp_path):
        model, _ = _copy_case(case, tmp_path)
        npy = tmp_path / "speaker.npy"
        np.save(npy, np.full(case["wrong_dim_width"], 0.05, dtype=np.float32))
        spies: list = []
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
            str(tmp_path / "out"),
            "--speaker-embedding",
            str(npy),
        ]
        with (
            patch.object(infer_onnx, "create_session_with_cache", side_effect=create),
            patch.object(infer_onnx, "warmup_onnx_session"),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdin", io.StringIO(_jsonl(case))),
            pytest.raises(SystemExit) as excinfo,
        ):
            infer_onnx.main()
        assert str(excinfo.value.code).startswith(_WRONG_DIM)
        assert spies and not spies[0].feeds, "the session ran"
        assert not (tmp_path / "out" / "0.wav").exists()

    @pytest.mark.parametrize(
        "value", ["abc", {"x": 1}, ["a"] * 192], ids=["string", "object", "strings"]
    )
    def test_jsonl_embedding_that_is_not_numbers_is_wrong_dtype(self, value, tmp_path):
        case = next(c for c in _CASES if c["name"] == "zero-shot-multilingual-prosody")
        model, _ = _copy_case(case, tmp_path)
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=_jsonl(case, speaker_embedding=value),
            )
        assert str(excinfo.value.code).startswith(
            "piper-plus: speaker_embedding: wrong-dtype"
        )

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    @pytest.mark.parametrize("mode", ["jsonl", "text", "speaker-embedding"])
    def test_load_error_stops_before_any_run(
        self, name, config_dim, prefix, mode, tmp_path, monkeypatch
    ):
        """The width is resolved when the model loads: the CLI exits with
        the error as its one-line message before the warmup or any
        synthesis runs, and writes no WAV."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        case, dim = _variant(name, config_dim)
        model, _ = _copy_case(case, tmp_path, config_dim=dim)
        argv: list[str] = []
        if mode == "text":
            argv = ["--text", "abc def", "--language", "en"]
        elif mode == "speaker-embedding":
            npy = tmp_path / "speaker.npy"
            np.save(npy, np.full(192, 0.05, dtype=np.float32))
            argv = ["--speaker-embedding", str(npy)]
        runs: list = []
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=None if mode == "text" else _jsonl(case),
                extra_argv=argv,
                real_warmup=True,
                sink=runs,
            )
        message = str(excinfo.value.code)
        assert message.startswith(prefix), message
        assert "\n" not in message
        assert not runs[0].spy.feeds, "the warmup or a synthesis ran"
        assert not list((tmp_path / "out").glob("*.wav"))

    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_jsonl_with_the_real_warmup(self, case, tmp_path, monkeypatch):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        out_dir = tmp_path / "out"
        run = _run_infer_onnx(model, out_dir, stdin_text=_jsonl(case), real_warmup=True)
        assert (out_dir / "0.wav").stat().st_size > 44
        # The warmup runs, then the utterance, each with the declared inputs.
        assert len(run.spy.feeds) == ort_utils.DEFAULT_WARMUP_RUNS + 1
        for feed in run.spy.feeds[:-1]:
            _assert_feed_matches_expected(case, feed, lid=0)
        _assert_feed_matches_expected(case, run.spy.feeds[-1])


# [runtime_feed.jsonl_ids]: a JSON integer >= 0; null / absent = not given.
_BAD_JSONL_IDS = [
    ("1", "wrong-dtype"),
    (1.0, "wrong-dtype"),
    (1.5, "wrong-dtype"),
    (True, "wrong-dtype"),
    ([1], "wrong-dtype"),
    ({"id": 1}, "wrong-dtype"),
    (-1, "out-of-range"),
]


class TestInferOnnxJsonlIds:
    @pytest.mark.parametrize(
        ("key", "case_name"),
        [
            ("speaker_id", "fixture-426-sid-mask"),
            ("speaker_id", "legacy-upstream-multispeaker"),
            ("language_id", "multilingual-prosody"),
            ("language_id", "zero-shot-multilingual-prosody"),
        ],
    )
    @pytest.mark.parametrize(
        ("value", "code"), _BAD_JSONL_IDS, ids=[repr(v) for v, _ in _BAD_JSONL_IDS]
    )
    def test_bad_id_is_one_error_line_and_no_run(
        self, key, case_name, value, code, tmp_path
    ):
        case = next(c for c in _CASES if c["name"] == case_name)
        model, _ = _copy_case(case, tmp_path)
        row = {"phoneme_ids": _PHONEME_IDS, key: value}
        runs: list = []
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=json.dumps(row) + "\n",
                sink=runs,
            )
        message = str(excinfo.value.code)
        assert message.startswith(f"piper-plus: {key}: {code}"), message
        assert "[JSONL line 1]" in message
        assert "\n" not in message
        assert not runs[0].spy.feeds, "the session ran"
        assert not (tmp_path / "out" / "0.wav").exists()

    def test_bad_id_on_a_later_line_stops_before_any_synthesis(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "fixture-426-sid-mask")
        model, _ = _copy_case(case, tmp_path)
        stdin = _jsonl(case, speaker_id=1) + _jsonl(case, speaker_id="1")
        spies: list = []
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
            str(tmp_path / "out"),
        ]
        with (
            patch.object(infer_onnx, "create_session_with_cache", side_effect=create),
            patch.object(infer_onnx, "warmup_onnx_session"),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdin", io.StringIO(stdin)),
            pytest.raises(SystemExit) as excinfo,
        ):
            infer_onnx.main()
        assert str(excinfo.value.code).startswith("piper-plus: speaker_id: wrong-dtype")
        assert "[JSONL line 2]" in str(excinfo.value.code)
        assert not spies[0].feeds

    @pytest.mark.parametrize(
        ("key", "case_name", "scenario_lid"),
        [
            ("speaker_id", "fixture-426-sid-mask", None),
            ("language_id", "multilingual-prosody", 0),
        ],
    )
    @pytest.mark.parametrize("form", ["null", "absent"])
    def test_null_or_absent_id_means_not_given(
        self, key, case_name, scenario_lid, form, tmp_path
    ):
        case = next(c for c in _CASES if c["name"] == case_name)
        model, _ = _copy_case(case, tmp_path)
        row: dict = {"phoneme_ids": _PHONEME_IDS}
        if form == "null":
            row[key] = None
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=json.dumps(row) + "\n"
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], lid=scenario_lid)

    @pytest.mark.parametrize(
        ("key", "case_name"),
        [
            ("speaker_id", "fixture-426-sid-mask"),
            ("language_id", "multilingual-prosody"),
        ],
    )
    def test_integer_id_is_fed(self, key, case_name, tmp_path):
        case = next(c for c in _CASES if c["name"] == case_name)
        model, _ = _copy_case(case, tmp_path)
        row = {"phoneme_ids": _PHONEME_IDS, key: 1}
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=json.dumps(row) + "\n"
        )
        feed = run.spy.feeds[-1]
        short = "sid" if key == "speaker_id" else "lid"
        assert feed[short].reshape(-1).tolist() == [1]


# ---------------------------------------------------------------------------
# The CLI as a process: one "piper-plus: " line on stderr, no stack trace,
# non-zero exit, no output file ([runtime_feed.cli]).
# ---------------------------------------------------------------------------
def _run_cli_process(
    case: dict,
    tmp_path: Path,
    *,
    stdin_text: str,
    extra_argv: list[str] | None = None,
    config_dim=_KEEP,
    config_text: str | None = None,
    config_kind: str = "file",
    stdin_bytes: bytes | None = None,
    model_bytes: bytes | None = None,
    remove_model: bool = False,
) -> tuple[subprocess.CompletedProcess, Path]:
    """``config_text`` (when given) replaces the copied config.json;
    ``config_kind`` ``"absent"`` removes it, ``"directory"`` puts a
    directory in its place. ``stdin_bytes`` is fed instead of
    ``stdin_text`` (bytes that are not UTF-8); ``model_bytes`` replaces the
    copied model file; ``remove_model`` deletes it (the config stays)."""
    model, config = _copy_case(case, tmp_path, config_dim=config_dim)
    if model_bytes is not None:
        model.write_bytes(model_bytes)
    if remove_model:
        model.unlink()
    if config_text is not None:
        config.write_text(config_text, encoding="utf-8")
    if config_kind in ("absent", "directory"):
        config.unlink()
    if config_kind == "directory":
        config.mkdir()
    out_dir = tmp_path / "out"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(_REPO_ROOT / "src" / "python"), os.environ.get("PYTHONPATH", "")]
        ),
        "PIPER_PLUS_DISABLE_CACHE": "1",
    }
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "piper_train.infer_onnx",
            "--model",
            str(model),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            *(extra_argv or []),
        ],
        input=stdin_text.encode("utf-8") if stdin_bytes is None else stdin_bytes,
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
        check=False,
    )
    proc.stdout = proc.stdout.decode("utf-8", "replace")
    proc.stderr = proc.stderr.decode("utf-8", "replace")
    return proc, out_dir


def _assert_one_error_line(proc: subprocess.CompletedProcess, prefix: str) -> None:
    assert proc.returncode != 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith(_CLI_PREFIX)]
    assert len(errors) == 1, proc.stderr
    assert errors[0].startswith(prefix), errors[0]
    # The error is the last thing the process says.
    assert lines[-1] == errors[0], proc.stderr


class TestInferOnnxProcess:
    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_output_error(self, case, tmp_path):
        out_file = tmp_path / "out" / "0.wav"
        proc, _ = _run_cli_process(case, tmp_path, stdin_text=_jsonl(case))
        _assert_one_error_line(proc, _error_prefix(case))
        _assert_no_new_output(out_file, None)

    @pytest.mark.parametrize(
        "case_name",
        ["fixture-426-sid-mask", "v1.12-voice-cloning-multilingual-prosody"],
    )
    @pytest.mark.parametrize("source", ["jsonl", "npy"])
    def test_wrong_dim(self, case_name, source, tmp_path):
        """Models with a mask too: the embedding is never fitted to the model."""
        case = next(c for c in _CASES if c["name"] == case_name)
        bad = np.full(case["wrong_dim_width"], 0.05, dtype=np.float32)
        if source == "jsonl":
            proc, out_dir = _run_cli_process(
                case, tmp_path, stdin_text=_jsonl(case, speaker_embedding=bad.tolist())
            )
        else:
            npy = tmp_path / "speaker.npy"
            np.save(npy, bad)
            proc, out_dir = _run_cli_process(
                case,
                tmp_path,
                stdin_text=_jsonl(case),
                extra_argv=["--speaker-embedding", str(npy)],
            )
        _assert_one_error_line(proc, _WRONG_DIM)
        assert not (out_dir / "0.wav").exists()

    def test_speaker_embedding_file_not_found(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "zero-shot-multilingual-prosody")
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_jsonl(case),
            extra_argv=["--speaker-embedding", str(tmp_path / "missing.npy")],
        )
        _assert_one_error_line(proc, "piper-plus: speaker_embedding: file-not-found")
        assert not (out_dir / "0.wav").exists()

    @pytest.mark.parametrize(
        "kind", ["not-npy", "no-values", "empty-file", "directory", "npz", "pickle"]
    )
    def test_speaker_embedding_file_unreadable(self, kind, tmp_path):
        """docs/spec/inference-input-contract.toml [speaker_embedding]: a file
        that is not a .npy array, one that holds no values (shape (0,)), a
        0-byte file and a directory are ``unreadable`` (not ``wrong-dim`` /
        ``file-not-found``): one line, exit 1, no output."""
        case = next(c for c in _CASES if c["name"] == "zero-shot-multilingual-prosody")
        target = tmp_path / "speaker.npy"
        if kind == "not-npy":
            target.write_bytes(b"not an npy file")
        elif kind == "no-values":
            np.save(target, np.zeros((0,), dtype=np.float32))
        elif kind == "empty-file":
            target.write_bytes(b"")
        elif kind == "directory":
            target.mkdir()
        elif kind == "npz":
            target = tmp_path / "speaker.npz"
            np.savez(target, emb=np.zeros(192, dtype=np.float32))
        else:
            np.save(target, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_jsonl(case),
            extra_argv=["--speaker-embedding", str(target)],
        )
        _assert_one_error_line(proc, "piper-plus: speaker_embedding: unreadable (")
        assert proc.returncode == 1
        assert str(target) in proc.stderr
        assert not (out_dir / "0.wav").exists()

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    def test_load_error(self, name, config_dim, prefix, tmp_path):
        """[speaker_embedding.resolution]: one line, exit 1, no output."""
        case, dim = _variant(name, config_dim)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), config_dim=dim
        )
        _assert_one_error_line(proc, prefix)
        assert proc.returncode == 1
        assert not (out_dir / "0.wav").exists()

    @pytest.mark.parametrize("case", _LOAD_ERROR_CASES, ids=_ids(_LOAD_ERROR_CASES))
    def test_load_error_in_text_mode(self, case, tmp_path):
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text="",
            extra_argv=["--text", "abc def", "--language", "en"],
        )
        _assert_one_error_line(proc, _ERRORS[case["error"]])
        assert proc.returncode == 1
        assert not (out_dir / "output.wav").exists()

    def test_config_dim_is_ignored_without_a_speaker_embedding_input(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "multilingual-prosody")
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), config_dim="abc"
        )
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "0.wav").stat().st_size > 44

    @pytest.mark.parametrize(
        ("value", "code"), [("1", "wrong-dtype"), (-1, "out-of-range")]
    )
    def test_jsonl_speaker_id(self, value, code, tmp_path):
        case = next(c for c in _CASES if c["name"] == "fixture-426-sid-mask")
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case, speaker_id=value)
        )
        _assert_one_error_line(proc, f"piper-plus: speaker_id: {code}")
        assert not (out_dir / "0.wav").exists()

    def test_jsonl_language_id_string(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "multilingual-prosody")
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case, language_id="1")
        )
        _assert_one_error_line(proc, "piper-plus: language_id: wrong-dtype")
        assert not (out_dir / "0.wav").exists()

    @pytest.mark.parametrize(
        "case_name", ["sid-single-speaker-config", "lid-without-language-map"]
    )
    def test_configs_that_used_to_gate_the_feed_synthesize(self, case_name, tmp_path):
        case = next(c for c in _CASES if c["name"] == case_name)
        proc, out_dir = _run_cli_process(case, tmp_path, stdin_text=_jsonl(case))
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "0.wav").stat().st_size > 44

    def test_int64_durations_warns_and_writes_audio(self, tmp_path):
        case = next(c for c in _CASES if c["name"] == "int64-durations")
        proc, out_dir = _run_cli_process(case, tmp_path, stdin_text=_jsonl(case))
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "0.wav").stat().st_size > 44
        assert _DURATIONS_WARNING in proc.stderr


# ---------------------------------------------------------------------------
# infer_onnx: a JSONL line's language_id
# (docs/spec/cli-flag-contract.toml [language_resolution], as the runtime
# CLIs read it)
#
# A config with a language_id_map: an id the map lacks stops the run with one
# line before any inference. A config without a map and num_languages <= 1
# (lid-without-language-map): the id warns once and lid gets 0. Without a
# map but num_languages N > 1: an id in [0, N) is fed, one outside stops the
# run like an id the map lacks. The shared case table is
# tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json (generated from
# this entry point by build_jsonl_language_id_cases.py).
# ---------------------------------------------------------------------------
_NO_MAP_WARNING = "has no language_id_map"
_JSONL_LANGUAGE_ID_CASES = json.loads(
    (_FIXTURE_DIR / "jsonl_language_id_cases.json").read_text(encoding="utf-8")
)["cases"]


def _copy_patched_case(case: dict, tmp_path: Path) -> Path:
    """The case's model and its config with ``config_patch`` applied (a null
    value removes the key), copied to ``tmp_path``."""
    model = tmp_path / f"{case['model']}.onnx"
    shutil.copyfile(_FIXTURE_DIR / model.name, model)
    config = json.loads(
        (_FIXTURE_DIR / f"{case['model']}.onnx.json").read_text(encoding="utf-8")
    )
    for key, value in case["config_patch"].items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    (tmp_path / f"{model.name}.json").write_text(json.dumps(config), encoding="utf-8")
    return model


def _case(name: str) -> dict:
    return next(c for c in _CASES if c["name"] == name)


def _jsonl_lines(*rows: dict) -> str:
    return "".join(json.dumps({"phoneme_ids": _PHONEME_IDS, **r}) + "\n" for r in rows)


def _no_map_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and _NO_MAP_WARNING in r.getMessage()
    ]


def _named_value(line: dict) -> str:
    """What an error line names: ``language_id N``, else the code's repr."""
    if line.get("language_id") is not None:
        return f"language_id {line['language_id']}"
    return repr(line["language"])


def test_jsonl_language_id_cases_are_generated_from_infer_onnx():
    """jsonl_language_id_cases.json is what its generator writes today."""
    generator = _load_module(
        "build_jsonl_language_id_cases",
        _FIXTURE_DIR / "build_jsonl_language_id_cases.py",
    )
    written = json.loads(
        (_FIXTURE_DIR / "jsonl_language_id_cases.json").read_text(encoding="utf-8")
    )
    assert generator.build() == written, (
        "rerun tests/fixtures/onnx_io_kinds/build_jsonl_language_id_cases.py"
    )


class TestInferOnnxJsonlLanguageId:
    @pytest.mark.parametrize("value", [1, 4])
    def test_without_map_warns_once_and_feeds_lid_0(self, value, tmp_path, caplog):
        """Row A: lid 1 (or 4, past the graph's emb_lang) on a config with
        neither language_id_map nor num_languages."""
        model, _ = _copy_case(_case("lid-without-language-map"), tmp_path)
        out_dir = tmp_path / "out"
        with caplog.at_level(logging.WARNING):
            run = _run_infer_onnx(
                model,
                out_dir,
                stdin_text=_jsonl_lines({"language_id": value}, {"language_id": 1}),
            )
        assert [f["lid"].tolist() for f in run.spy.feeds] == [[0], [0]]
        warnings = _no_map_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert f"language_id {value}" in warnings[0]
        assert (out_dir / "0.wav").stat().st_size > 44
        assert (out_dir / "1.wav").stat().st_size > 44

    def test_without_map_process_is_one_warning_line(self, tmp_path):
        """Row A through ``python -m``: exit 0, one warning line, audio."""
        proc, out_dir = _run_cli_process(
            _case("lid-without-language-map"),
            tmp_path,
            stdin_text=_jsonl_lines({"language_id": 4}),
        )
        assert proc.returncode == 0, proc.stderr
        assert "Traceback" not in proc.stderr
        lines = [x for x in proc.stderr.splitlines() if _NO_MAP_WARNING in x]
        assert len(lines) == 1, proc.stderr
        assert (out_dir / "0.wav").stat().st_size > 44

    def test_without_map_and_many_languages_feeds_the_id(self, tmp_path, caplog):
        """No map but ``num_languages: 2``: an id in [0, 2) is fed."""
        model, config = _copy_case(_case("lid-without-language-map"), tmp_path)
        data = json.loads(config.read_text(encoding="utf-8"))
        data["num_languages"] = 2
        config.write_text(json.dumps(data), encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            run = _run_infer_onnx(
                model, tmp_path / "out", stdin_text=_jsonl_lines({"language_id": 1})
            )
        assert [f["lid"].tolist() for f in run.spy.feeds] == [[1]]
        assert _no_map_warnings(caplog) == []

    def test_in_the_map_is_fed(self, tmp_path):
        """Row D: multilingual-prosody ({ja: 0, en: 1}) with lid 1."""
        model, _ = _copy_case(_case("multilingual-prosody"), tmp_path)
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=_jsonl_lines({"language_id": 1})
        )
        assert [f["lid"].tolist() for f in run.spy.feeds] == [[1]]

    @pytest.mark.parametrize(
        "case",
        _JSONL_LANGUAGE_ID_CASES,
        ids=[c["id"] for c in _JSONL_LANGUAGE_ID_CASES],
    )
    def test_jsonl_language_id_cases(self, case, tmp_path, caplog):
        """Every case of jsonl_language_id_cases.json through ``main()``."""
        model = _copy_patched_case(case, tmp_path)
        out_dir = tmp_path / "out"
        expect = case["expect"]
        stdin_text = json.dumps(case["jsonl"]) + "\n"
        if expect["result"] == "error":
            sink: list = []
            with pytest.raises(SystemExit) as excinfo:
                _run_infer_onnx(model, out_dir, stdin_text=stdin_text, sink=sink)
            message = str(excinfo.value.code)
            assert "\n" not in message
            assert message.startswith(expect["line_prefix"]), message
            assert message.endswith("[JSONL line 1]"), message
            assert _named_value(case["jsonl"]) in message, message
            assert sink[0].spy.feeds == [], "the session ran"
            assert not out_dir.exists() or not list(out_dir.glob("*.wav"))
            return
        with caplog.at_level(logging.WARNING):
            run = _run_infer_onnx(model, out_dir, stdin_text=stdin_text)
        assert [f["lid"].tolist() for f in run.spy.feeds] == [[expect["lid"]]]
        warnings = _no_map_warnings(caplog)
        assert len(warnings) == (1 if expect["result"] == "warn" else 0), warnings
        assert (out_dir / "0.wav").stat().st_size > 44

    def test_outside_the_map_runs_nothing(self, tmp_path):
        """Row C in process: SystemExit before the session runs."""
        model, _ = _copy_case(_case("multilingual-prosody"), tmp_path)
        out_dir = tmp_path / "out"
        sink: list = []
        with pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                out_dir,
                stdin_text=_jsonl_lines({"language_id": 0}, {"language_id": 4}),
                sink=sink,
            )
        message = str(excinfo.value.code)
        assert "language_id 4 is not in this model's language_id_map" in message
        assert "available: ja, en" in message
        assert "\n" not in message
        assert sink[0].spy.feeds == []
        assert not list(out_dir.glob("*.wav")) if out_dir.exists() else True

    def test_outside_the_map_process_is_one_error_line(self, tmp_path):
        """Row C through ``python -m``: one line, exit 1, no output."""
        proc, out_dir = _run_cli_process(
            _case("multilingual-prosody"),
            tmp_path,
            stdin_text=_jsonl_lines({"language_id": 4}),
        )
        assert proc.returncode == 1, proc.stderr
        assert "Traceback" not in proc.stderr
        lines = [x for x in proc.stderr.splitlines() if x.strip()]
        errors = [x for x in lines if "language_id 4 is not in this model's" in x]
        assert len(errors) == 1, proc.stderr
        assert lines[-1] == errors[0], proc.stderr
        assert not (out_dir / "0.wav").exists()

    @pytest.mark.parametrize(
        "name", ["lid-without-language-map", "multilingual-prosody"]
    )
    @pytest.mark.parametrize(
        ("value", "code"),
        [
            ("1", "wrong-dtype"),
            (1.0, "wrong-dtype"),
            (True, "wrong-dtype"),
            ([1], "wrong-dtype"),
            (-1, "out-of-range"),
        ],
        ids=["str", "float", "bool", "list", "negative"],
    )
    def test_types_come_first(self, name, value, code, tmp_path, caplog):
        """Row E: the [runtime_feed.jsonl_ids] code, before the map check
        and the map-less warning; nothing runs."""
        model, _ = _copy_case(_case(name), tmp_path)
        sink: list = []
        with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as excinfo:
            _run_infer_onnx(
                model,
                tmp_path / "out",
                stdin_text=_jsonl_lines({"language_id": value}),
                sink=sink,
            )
        message = str(excinfo.value.code)
        assert message.startswith(f"piper-plus: language_id: {code}"), message
        assert "\n" not in message
        assert _no_map_warnings(caplog) == []
        assert sink[0].spy.feeds == []


# ---------------------------------------------------------------------------
# infer_onnx: invalid input is refused before any inference with one
# "piper-plus: <field>: <code>" line and exit 1 (B-2):
#
# * speaker_embedding (JSONL): a flat array of finite JSON numbers (not
#   bool). Any other value is wrong-dtype, checked before the width (an
#   empty array is wrong-dim) and whether or not the model declares the
#   input. null / absent is "not given". The line wins over the flags.
# * speaker_id: negative, past int64, or >= num_speakers when the config's
#   num_speakers is > 1 is out-of-range, from a JSONL line or --speaker-id.
# * language_id: a code the map lacks is unknown-language-code (exit 1, also
#   --language), an id the model does not have is out-of-range.
# * phoneme_ids: an array of JSON integers (not bool), else wrong-dtype.
# * config.json that is not JSON: piper-plus: config: invalid-json.
# ---------------------------------------------------------------------------
_Z = "zero-shot-multilingual-prosody"  # speaker_embedding 192, lid, num_speakers 2
_L = "legacy-upstream-multispeaker"  # sid only, num_speakers 2
_M = "fixture-426-sid-mask"  # sid + speaker_embedding 192 + mask, num_speakers 2
_ML = "multilingual-prosody"  # lid, map {ja: 0, en: 1}
_S1 = "sid-single-speaker-config"  # sid declared, num_speakers 1
_W = 192


def _raw_line(case: dict, **raw: str) -> str:
    """A JSONL line of ``case`` with each ``raw`` value written as JSON text
    as given (``1e400``, ``NaN``, integers past 2^63)."""
    row: dict = {"phoneme_ids": _PHONEME_IDS}
    if case["language_id"] is not None:
        row["language_id"] = case["language_id"]
    for key in raw:
        row.pop(key, None)
    body = json.dumps(row)[:-1]
    extra = ", ".join(f'"{key}": {text}' for key, text in raw.items())
    sep = ", " if row and extra else ""
    return body + sep + extra + "}\n"


def _floats(value: str, n: int = _W) -> str:
    return "[" + ", ".join([value] * n) + "]"


_EMB_WRONG_DTYPE = [
    pytest.param('"abc"', id="string"),
    pytest.param("123", id="number"),
    pytest.param("{}", id="object"),
    pytest.param("true", id="bool"),
    pytest.param(_floats('"0.5"'), id="string-elements"),
    pytest.param(_floats("true"), id="bool-elements"),
    pytest.param(_floats("null"), id="null-elements"),
    pytest.param("[" + _floats("0.05") + "]", id="nested"),
    pytest.param("[1e400, " + _floats("0.05", _W - 1)[1:], id="non-finite"),
    pytest.param("[NaN, " + _floats("0.05", _W - 1)[1:], id="nan"),
    pytest.param('["0.5"]', id="type-before-width"),
]

_SPEAKER_ID_OUT_OF_RANGE = [
    pytest.param(_L, "2", id="legacy-at-num-speakers"),
    pytest.param(_M, "2", id="mask-at-num-speakers"),
    pytest.param(_Z, "2", id="zero-shot-at-num-speakers"),
    pytest.param(_L, "2147483648", id="2p31"),
    pytest.param(_L, "9223372036854775808", id="2p63"),
    pytest.param(_L, "18446744073709551616", id="2p64"),
]

_PHONEME_IDS_WRONG_DTYPE = [
    pytest.param('[1, "a", 2]', id="string-element"),
    pytest.param("[1, 4.5, 2]", id="float-element"),
    pytest.param("[1, null, 2]", id="null-element"),
    pytest.param("[1, true, 2]", id="bool-element"),
    pytest.param('"abc"', id="string"),
    pytest.param("{}", id="object"),
    pytest.param("5", id="number"),
]


class TestInvalidInputProcess:
    """``python -m piper_train.infer_onnx``: exit 1, one line, no output."""

    @staticmethod
    def _refused(proc, out_dir: Path, prefix: str) -> None:
        _assert_one_error_line(proc, prefix)
        assert proc.returncode == 1, proc.stderr
        if out_dir.exists():
            assert not list(out_dir.glob("*.wav"))

    @pytest.mark.parametrize("raw", _EMB_WRONG_DTYPE)
    def test_jsonl_speaker_embedding_wrong_dtype(self, raw, tmp_path):
        case = _case(_Z)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, speaker_embedding=raw)
        )
        self._refused(proc, out_dir, "piper-plus: speaker_embedding: wrong-dtype (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize(
        "raw",
        ['"abc"', _floats("true"), "[" + _floats("0.05") + "]"],
        ids=["string", "bool-elements", "nested"],
    )
    def test_jsonl_speaker_embedding_type_on_a_model_without_the_input(
        self, raw, tmp_path
    ):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, speaker_embedding=raw)
        )
        self._refused(proc, out_dir, "piper-plus: speaker_embedding: wrong-dtype (")

    def test_jsonl_speaker_embedding_on_a_model_without_the_input_is_ignored(
        self, tmp_path
    ):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_raw_line(case, speaker_embedding=_floats("0.05")),
        )
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "0.wav").stat().st_size > 44

    @pytest.mark.parametrize("name", [_Z, _M])
    def test_jsonl_empty_embedding_is_wrong_dim_even_with_the_flag(
        self, name, tmp_path
    ):
        case = _case(name)
        npy = tmp_path / "speaker.npy"
        np.save(npy, _caller_embedding(case))
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_raw_line(case, speaker_embedding="[]"),
            extra_argv=["--speaker-embedding", str(npy)],
        )
        self._refused(proc, out_dir, _WRONG_DIM)

    @pytest.mark.parametrize(("name", "raw"), _SPEAKER_ID_OUT_OF_RANGE)
    def test_jsonl_speaker_id_out_of_range(self, name, raw, tmp_path):
        case = _case(name)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, speaker_id=raw)
        )
        self._refused(proc, out_dir, "piper-plus: speaker_id: out-of-range (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize("value", ["-1", "2", "9223372036854775808"])
    @pytest.mark.parametrize("mode", ["jsonl", "text"])
    def test_speaker_id_flag_out_of_range(self, value, mode, tmp_path):
        case = _case(_L)
        if mode == "jsonl":
            stdin_text = _jsonl(case)
            argv = [f"--speaker-id={value}"]
        else:
            stdin_text = ""
            argv = [f"--speaker-id={value}", "--text", "abc def", "--language", "en"]
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=stdin_text, extra_argv=argv
        )
        self._refused(proc, out_dir, "piper-plus: speaker_id: out-of-range (")

    @pytest.mark.parametrize("raw", _PHONEME_IDS_WRONG_DTYPE)
    def test_jsonl_phoneme_ids_wrong_dtype(self, raw, tmp_path):
        case = _case(_L)
        line = '{"phoneme_ids": ' + raw + "}\n"
        proc, out_dir = _run_cli_process(case, tmp_path, stdin_text=line)
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: wrong-dtype (")
        assert "[JSONL line 1]" in proc.stderr

    def test_unknown_language_flag_is_exit_1(self, tmp_path):
        proc, out_dir = _run_cli_process(
            _case(_ML),
            tmp_path,
            stdin_text="",
            extra_argv=["--text", "abc def", "--language", "de"],
        )
        self._refused(proc, out_dir, "piper-plus: language_id: unknown-language-code (")
        assert "'de'" in proc.stderr and "available: ja, en" in proc.stderr

    # docs/spec/cli-flag-contract.toml [language_resolution]
    # no_map_unknown_text_code: without a map, a --language no G2P reads
    # stops text input with one line before the G2P (a traceback from the
    # G2P registry before B-3), whatever the phoneme_type.
    @pytest.mark.parametrize("language", ["xx", "ja-xx"])
    @pytest.mark.parametrize("phoneme_type", ["multilingual", "openjtalk"])
    def test_unknown_language_flag_without_a_map_is_exit_1(
        self, language, phoneme_type, tmp_path
    ):
        case = _case("lid-without-language-map")
        config = json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
        config["phoneme_type"] = phoneme_type
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text="",
            extra_argv=["--text", "abc def", "--language", language],
            config_text=json.dumps(config),
        )
        self._refused(proc, out_dir, "piper-plus: language_id: unknown-language-code (")
        assert "'xx'" in proc.stderr and "[--language]" in proc.stderr
        # No warning first: the error is the one line about the code.
        assert not [x for x in proc.stderr.splitlines() if x.startswith("WARNING")]

    def test_known_language_flag_without_a_map_warns(self, tmp_path):
        """The control: a code the G2P reads still warns once and goes on."""
        proc, out_dir = _run_cli_process(
            _case("lid-without-language-map"),
            tmp_path,
            stdin_text="",
            extra_argv=["--text", "abc def", "--language", "en"],
        )
        assert proc.returncode == 0, proc.stderr
        assert "Traceback" not in proc.stderr
        warnings = [x for x in proc.stderr.splitlines() if _NO_MAP_WARNING in x]
        assert len(warnings) == 1, proc.stderr
        assert (out_dir / "output.wav").stat().st_size > 44

    @pytest.mark.parametrize("language", ["de", "ja-de"])
    def test_jsonl_unknown_language_code(self, language, tmp_path):
        line = {"phoneme_ids": _PHONEME_IDS, "language": language}
        proc, out_dir = _run_cli_process(
            _case(_ML), tmp_path, stdin_text=json.dumps(line) + "\n"
        )
        self._refused(proc, out_dir, "piper-plus: language_id: unknown-language-code (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize("raw", ["4", "9223372036854775808"])
    def test_jsonl_language_id_out_of_range(self, raw, tmp_path):
        case = _case(_ML)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, language_id=raw)
        )
        self._refused(proc, out_dir, "piper-plus: language_id: out-of-range (")
        assert "[JSONL line 1]" in proc.stderr

    def test_jsonl_language_id_outside_num_languages_without_a_map(self, tmp_path):
        case = _case("lid-without-language-map")
        config = json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
        config["num_languages"] = 2
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_raw_line(case, language_id="5"),
            config_text=json.dumps(config),
        )
        self._refused(proc, out_dir, "piper-plus: language_id: out-of-range (")

    @pytest.mark.parametrize(
        "text", ["{not json", "", "[1, 2]"], ids=["syntax", "empty", "not-an-object"]
    )
    @pytest.mark.parametrize("mode", ["jsonl", "text", "explicit-config"])
    def test_broken_config_json(self, text, mode, tmp_path):
        case = _case(_L)
        config = tmp_path / Path(case["config"]).name
        argv: list[str] = []
        stdin_text = _jsonl(case)
        if mode == "text":
            stdin_text = ""
            argv = ["--text", "abc def", "--language", "en"]
        elif mode == "explicit-config":
            argv = ["--config", str(config)]
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=stdin_text, extra_argv=argv, config_text=text
        )
        self._refused(proc, out_dir, "piper-plus: config: invalid-json (")
        assert str(config) in proc.stderr

    @pytest.mark.parametrize(
        "line",
        ['{"speaker_id": 0}', '{"phoneme_ids": null}'],
        ids=["absent", "null"],
    )
    def test_jsonl_phoneme_ids_missing(self, line, tmp_path):
        proc, out_dir = _run_cli_process(_case(_L), tmp_path, stdin_text=line + "\n")
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: missing (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize(
        "raw", ["9223372036854775808", "-9223372036854775809"], ids=["2p63", "-2p63-1"]
    )
    def test_jsonl_phoneme_id_past_int64_is_out_of_range(self, raw, tmp_path):
        line = '{"phoneme_ids": [1, ' + raw + ", 2]}\n"
        proc, out_dir = _run_cli_process(_case(_L), tmp_path, stdin_text=line)
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: out-of-range (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize("mode", ["jsonl", "text", "explicit-config"])
    def test_config_that_is_a_directory_is_unreadable(self, mode, tmp_path):
        case = _case(_L)
        config = tmp_path / Path(case["config"]).name
        argv: list[str] = []
        stdin_text = _jsonl(case)
        if mode == "text":
            stdin_text = ""
            argv = ["--text", "abc def", "--language", "en"]
        elif mode == "explicit-config":
            argv = ["--config", str(config)]
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=stdin_text,
            extra_argv=argv,
            config_kind="directory",
        )
        self._refused(proc, out_dir, "piper-plus: config: unreadable (")
        assert str(config) in proc.stderr

    @pytest.mark.parametrize("mode", ["jsonl-language", "text", "explicit-config"])
    def test_missing_config_is_one_line(self, mode, tmp_path):
        """A JSONL line's language code, --text and an explicit --config need
        config.json: without it, one ``piper-plus: config: missing`` line."""
        case = _case(_ML)
        argv: list[str] = []
        if mode == "jsonl-language":
            row = {"phoneme_ids": _PHONEME_IDS, "language": "en"}
            stdin_text = json.dumps(row) + "\n"
        elif mode == "text":
            stdin_text = ""
            argv = ["--text", "abc def", "--language", "en"]
        else:
            stdin_text = _jsonl(case)
            argv = ["--config", str(tmp_path / "nowhere.json")]
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=stdin_text,
            extra_argv=argv,
            config_kind="absent",
        )
        self._refused(proc, out_dir, "piper-plus: config: missing (")

    @pytest.mark.parametrize(
        "line", ["{bad", '{"phoneme_ids": [1, 2]'], ids=["syntax", "unterminated"]
    )
    def test_jsonl_line_that_is_not_json(self, line, tmp_path):
        proc, out_dir = _run_cli_process(_case(_L), tmp_path, stdin_text=line + "\n")
        self._refused(proc, out_dir, "piper-plus: jsonl: invalid-json (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize(
        ("line", "kind"),
        [("[1, 2]", "list"), ("5", "int"), ('"s"', "str"), ("null", "null")],
    )
    def test_jsonl_line_that_is_not_an_object(self, line, kind, tmp_path):
        proc, out_dir = _run_cli_process(_case(_L), tmp_path, stdin_text=line + "\n")
        self._refused(
            proc,
            out_dir,
            f"piper-plus: jsonl: wrong-dtype (the line is {kind}, expected an "
            "object) [JSONL line 1]",
        )

    def test_blank_lines_are_still_skipped(self, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text="\n   \n" + _jsonl(case) + "\n"
        )
        assert proc.returncode == 0, proc.stderr
        assert sorted(p.name for p in out_dir.glob("*.wav")) == ["0.wav"]

    # The line number is the physical stdin line: blank lines count.
    def test_jsonl_line_number_counts_blank_lines(self, tmp_path):
        case = _case(_L)
        stdin = "\n" + _jsonl(case) + "   \n" + _raw_line(case, phoneme_ids='"x"')
        proc, out_dir = _run_cli_process(case, tmp_path, stdin_text=stdin)
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: wrong-dtype (")
        assert proc.stderr.rstrip().endswith("[JSONL line 4]"), proc.stderr

    def test_jsonl_invalid_json_line_number_counts_blank_lines(self, tmp_path):
        proc, out_dir = _run_cli_process(_case(_L), tmp_path, stdin_text="\n\n{bad\n")
        self._refused(proc, out_dir, "piper-plus: jsonl: invalid-json (")
        assert proc.stderr.rstrip().endswith("[JSONL line 3]"), proc.stderr

    def test_jsonl_language_line_number_counts_blank_lines(self, tmp_path):
        case = _case(_ML)
        stdin = "\n" + _jsonl(case) + _jsonl(case, language_id=4)
        proc, out_dir = _run_cli_process(case, tmp_path, stdin_text=stdin)
        self._refused(proc, out_dir, "piper-plus: language_id: out-of-range (")
        assert proc.stderr.rstrip().endswith("[JSONL line 3]"), proc.stderr

    def test_jsonl_phoneme_ids_empty(self, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, phoneme_ids="[]")
        )
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: empty (")
        assert "[JSONL line 1]" in proc.stderr

    # The fixture configs say num_symbols 40 (phoneme_id_map up to 39).
    @pytest.mark.parametrize(
        ("raw", "config_edit"),
        [
            pytest.param("[1, -1, 2]", None, id="negative"),
            pytest.param("[1, 40, 2]", None, id="num-symbols"),
            pytest.param("[1, 999, 2]", None, id="far-past-vocab"),
            pytest.param("[1, 40, 2]", "drop-num-symbols", id="map-max-plus-1"),
        ],
    )
    def test_jsonl_phoneme_id_outside_the_vocabulary(self, raw, config_edit, tmp_path):
        case = _case(_L)
        config_text = None
        if config_edit == "drop-num-symbols":
            data = json.loads((_REPO_ROOT / case["config"]).read_text("utf-8"))
            del data["num_symbols"]
            config_text = json.dumps(data)
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_raw_line(case, phoneme_ids=raw),
            config_text=config_text,
        )
        self._refused(proc, out_dir, "piper-plus: phoneme_ids: out-of-range (")
        assert "[JSONL line 1]" in proc.stderr

    def test_jsonl_phoneme_id_below_num_symbols_is_accepted(self, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, phoneme_ids="[1, 39, 0, 2]")
        )
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "0.wav").exists()

    @pytest.mark.parametrize(
        "value",
        ["9223372036854775808", "-9223372036854775809"],
        ids=["2p63", "-2p63-1"],
    )
    def test_jsonl_prosody_value_outside_int64(self, value, tmp_path):
        case = _case(_ML)
        n = len(_PHONEME_IDS)
        rows = ", ".join(["[0, 0, 0]"] * (n - 1) + [f"[{value}, 0, 0]"])
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_raw_line(case, prosody_features=f"[{rows}]")
        )
        self._refused(proc, out_dir, "piper-plus: prosody_features: out-of-range (")
        assert "[JSONL line 1]" in proc.stderr

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (
                ["--noise-scale", "nan"],
                "piper-plus: scales: noise-scale-out-of-range "
                "(noise_scale=nan, expected [0, 5])",
            ),
            (
                ["--noise-scale", "6"],
                "piper-plus: scales: noise-scale-out-of-range "
                "(noise_scale=6.0, expected [0, 5])",
            ),
            (
                ["--length-scale", "0"],
                "piper-plus: scales: length-scale-out-of-range "
                "(length_scale=0.0, expected (0, 5])",
            ),
            (
                ["--length-scale", "inf"],
                "piper-plus: scales: length-scale-out-of-range "
                "(length_scale=inf, expected (0, 5])",
            ),
            (
                ["--noise-scale-w", "-0.1"],
                "piper-plus: scales: noise-w-out-of-range "
                "(noise_w=-0.1, expected [0, 5])",
            ),
        ],
        ids=["noise-nan", "noise-6", "length-0", "length-inf", "noise-w-neg"],
    )
    @pytest.mark.parametrize("mode", ["jsonl", "text"])
    def test_scale_flag_out_of_range(self, argv, expected, mode, tmp_path):
        case = _case(_L)
        text_argv = ["--text", "abc", "--language", "en"] if mode == "text" else []
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_jsonl(case) if mode == "jsonl" else "",
            extra_argv=[*argv, *text_argv],
        )
        self._refused(proc, out_dir, expected)

    def test_config_scale_out_of_range(self, tmp_path):
        case = _case(_L)
        data = json.loads((_REPO_ROOT / case["config"]).read_text("utf-8"))
        data["inference"] = {"length_scale": 0}
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), config_text=json.dumps(data)
        )
        self._refused(proc, out_dir, "piper-plus: scales: length-scale-out-of-range (")

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_sample_rate_out_of_range(self, value, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_jsonl(case),
            extra_argv=["--sample-rate", value],
        )
        self._refused(
            proc,
            out_dir,
            f"piper-plus: sample-rate: out-of-range (--sample-rate {value}; "
            "must be >= 1)",
        )

    def test_model_that_is_not_onnx(self, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), model_bytes=b"not an onnx model"
        )
        self._refused(proc, out_dir, "piper-plus: model: invalid-onnx (")
        assert Path(case["model"]).name in proc.stderr

    def test_model_missing(self, tmp_path):
        case = _case(_L)
        model = tmp_path / Path(case["model"]).name
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), remove_model=True
        )
        self._refused(proc, out_dir, f"piper-plus: model: missing ({model}")

    def test_jsonl_stdin_that_is_not_utf8(self, tmp_path):
        case = _case(_L)
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text="",
            stdin_bytes=_jsonl(case).encode()
            + b'{"phoneme_ids": [1, 2], "x": "\xff"}\n',
        )
        self._refused(proc, out_dir, "piper-plus: jsonl: invalid-utf8 (")
        assert proc.stderr.rstrip().endswith("[JSONL line 2]"), proc.stderr

    def test_speaker_audio_missing(self, tmp_path):
        case = _case(_Z)
        missing = tmp_path / "missing.wav"
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text=_jsonl(case),
            extra_argv=["--speaker-audio", str(missing)],
        )
        self._refused(proc, out_dir, f"piper-plus: speaker_audio: missing ({missing}")

    @pytest.mark.parametrize("given", [True, False], ids=["flag", "beside-the-model"])
    def test_speaker_encoder_missing(self, given, tmp_path):
        import wave

        case = _case(_Z)
        audio = tmp_path / "ref.wav"
        with wave.open(str(audio), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 1600)
        missing = tmp_path / "missing-encoder.onnx"
        argv = ["--speaker-audio", str(audio)]
        if given:
            argv += ["--speaker-encoder", str(missing)]
        proc, out_dir = _run_cli_process(
            case, tmp_path, stdin_text=_jsonl(case), extra_argv=argv
        )
        self._refused(proc, out_dir, "piper-plus: speaker_encoder: missing (")
        if given:
            assert str(missing) in proc.stderr

    def test_text_config_without_phoneme_id_map(self, tmp_path):
        case = _case(_L)
        data = json.loads((_REPO_ROOT / case["config"]).read_text("utf-8"))
        del data["phoneme_id_map"]
        proc, out_dir = _run_cli_process(
            case,
            tmp_path,
            stdin_text="",
            config_text=json.dumps(data),
            extra_argv=["--text", "abc", "--language", "en"],
        )
        self._refused(
            proc, out_dir, "piper-plus: config: missing-field (phoneme_id_map"
        )


# ---------------------------------------------------------------------------
# B-7: config.json values of the wrong JSON type
# (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]). The
# shared cases (rule D-B7 of invalid_input_cases.json) are run on the
# canonical CLI as a process, with config_text as the config.json beside the
# model (the generator passes it as --config), and on load_config_json /
# infer_onnx_streaming.
# ---------------------------------------------------------------------------
_INVALID_INPUT = json.loads(
    (_REPO_ROOT / "tests/fixtures/onnx_io_kinds/invalid_input_cases.json").read_text(
        encoding="utf-8"
    )
)
_CONFIG_DTYPE_CASES = [
    c
    for c in _INVALID_INPUT["cases"]
    if c["rule"] == "D-B7" and "python_train" in c["applies_to"]
]


class TestConfigDtypeCases:
    def test_the_fixture_has_the_b7_cases(self):
        codes = {c["expect"].get("code") for c in _CONFIG_DTYPE_CASES}
        assert {"wrong-dtype", "out-of-range", "invalid-json", None} <= codes

    @pytest.mark.parametrize("case", _CONFIG_DTYPE_CASES, ids=lambda c: c["id"])
    def test_canonical_cli(self, case, tmp_path):
        model_case = _case(case["model"])
        config = tmp_path / Path(model_case["config"]).name
        if case["entry"] == "text":
            stdin_text = ""
            argv = ["--text", case["text"], "--language", case["language"]]
        else:
            stdin_text = case["jsonl_text"] + "\n"
            argv = []
        proc, out_dir = _run_cli_process(
            model_case,
            tmp_path,
            stdin_text=stdin_text,
            extra_argv=argv,
            config_text=case["config_text"],
        )
        expect = case["expect"]
        if expect["exit"] == 0:
            assert proc.returncode == 0, proc.stderr
            assert list(out_dir.glob("*.wav")), proc.stderr
            assert "piper-plus: config:" not in proc.stderr, proc.stderr
            return
        TestInvalidInputProcess._refused(proc, out_dir, expect["line_prefix"])
        if "keypath" in expect:
            # The line goes on with the config path.
            line = next(
                x for x in proc.stderr.splitlines() if x.startswith(_CLI_PREFIX)
            )
            assert line.endswith(f" [{config}]"), line

    @pytest.mark.parametrize(
        "case",
        [c for c in _CONFIG_DTYPE_CASES if "keypath" in c["expect"]],
        ids=lambda c: c["id"],
    )
    def test_load_config_json(self, case, tmp_path):
        config = tmp_path / "config.json"
        config.write_text(case["config_text"], encoding="utf-8")
        with pytest.raises(ValueError) as info:
            ort_utils.load_config_json(config)
        assert str(info.value) == f"{case['expect']['line_prefix']} [{config}]"

    @pytest.mark.parametrize(
        "case",
        [c for c in _CONFIG_DTYPE_CASES if c["expect"]["exit"] == 0],
        ids=lambda c: c["id"],
    )
    def test_load_config_json_neighbours_load(self, case, tmp_path):
        config = tmp_path / "config.json"
        config.write_text(case["config_text"], encoding="utf-8")
        assert isinstance(ort_utils.load_config_json(config), dict)

    @pytest.mark.parametrize(
        "case_id", ["config-num-speakers-string", "config-sample-rate-zero"]
    )
    def test_infer_onnx_streaming(self, case_id, tmp_path):
        from piper_train import infer_onnx_streaming

        case = next(c for c in _CONFIG_DTYPE_CASES if c["id"] == case_id)
        config = tmp_path / "config.json"
        config.write_text(case["config_text"], encoding="utf-8")
        argv = [
            "piper_train.infer_onnx_streaming",
            "--encoder",
            str(tmp_path / "enc.onnx"),
            "--decoder",
            str(tmp_path / "dec.onnx"),
            "--config",
            str(config),
        ]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as info:
            infer_onnx_streaming.main()
        assert str(info.value.code) == f"{case['expect']['line_prefix']} [{config}]"

    def test_hop_size_reads_integers_only(self):
        """D3: resolve_hop_size no longer takes 256.0 (the load refuses it)."""
        assert infer_onnx.resolve_hop_size({"audio": {"hop_size": 512}}) == 512
        assert infer_onnx.resolve_hop_size({"audio": {"hop_size": 512.0}}) == 256


class TestInvalidInputFeed:
    """What reaches the session when the input is valid (in process)."""

    def test_line_speaker_id_wins_over_the_flag(self, tmp_path):
        case = _case(_L)
        model, _ = _copy_case(case, tmp_path)
        run = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case, speaker_id=1),
            extra_argv=["--speaker-id", "0"],
        )
        assert run.spy.feeds[-1]["sid"].tolist() == [1]

    def test_single_speaker_config_takes_any_speaker_id(self, tmp_path):
        """num_speakers 1: no upper bound (with_speaker_id_1 feeds sid 1)."""
        case = _case(_S1)
        model, _ = _copy_case(case, tmp_path)
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=_jsonl(case, speaker_id=1)
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_speaker_id_1")

    def test_null_line_embedding_takes_the_flag(self, tmp_path):
        case = _case(_M)
        model, _ = _copy_case(case, tmp_path)
        npy = tmp_path / "speaker.npy"
        np.save(npy, _caller_embedding(case))
        run = _run_infer_onnx(
            model,
            tmp_path / "out",
            stdin_text=_jsonl(case, speaker_embedding=None),
            extra_argv=["--speaker-embedding", str(npy)],
        )
        _assert_feed_matches_expected(case, run.spy.feeds[-1], "with_embedding")

    def test_integer_elements_are_numbers(self, tmp_path):
        """A JSON number may be written as an integer (``1``) in the array."""
        case = _case(_Z)
        model, _ = _copy_case(case, tmp_path)
        row = {"phoneme_ids": _PHONEME_IDS, "language_id": 0}
        row["speaker_embedding"] = [0] * (_W - 1) + [1]
        run = _run_infer_onnx(
            model, tmp_path / "out", stdin_text=json.dumps(row) + "\n"
        )
        fed = run.spy.feeds[-1]["speaker_embedding"]
        assert fed.dtype == np.float32
        assert fed.reshape(-1).tolist() == [0.0] * (_W - 1) + [1.0]


class TestBuildConditioningFeedValues:
    """``ort_utils.build_conditioning_feed``, the reference every caller uses."""

    @pytest.mark.parametrize(
        "value",
        [
            "abc",
            123,
            ["0.5"] * _W,
            [True] * _W,
            [None] * _W,
            [[0.05] * _W],
            [float("nan")] * _W,
            [float("inf")] * _W,
            np.array(["0.5"] * _W),
            np.array([True] * _W),
            np.full(_W, np.nan, dtype=np.float32),
        ],
        ids=[
            "str",
            "int",
            "str-elements",
            "bool-elements",
            "none-elements",
            "nested",
            "nan",
            "inf",
            "ndarray-str",
            "ndarray-bool",
            "ndarray-nan",
        ],
    )
    def test_wrong_dtype(self, value, tmp_path):
        model, _ = _copy_case(_case(_Z), tmp_path)
        session = onnxruntime.InferenceSession(str(model))
        with pytest.raises(
            ValueError, match=r"^piper-plus: speaker_embedding: wrong-dtype \("
        ):
            ort_utils.build_conditioning_feed(
                session, speaker_embedding=value, speaker_embedding_dim=_W
            )

    @pytest.mark.parametrize("value", [-1, 2**63])
    def test_speaker_id_out_of_range(self, value, tmp_path):
        model, _ = _copy_case(_case(_L), tmp_path)
        session = onnxruntime.InferenceSession(str(model))
        with pytest.raises(
            ValueError, match=r"^piper-plus: speaker_id: out-of-range \("
        ):
            ort_utils.build_conditioning_feed(session, speaker_id=value)

    @pytest.mark.parametrize(
        ("value", "num_speakers", "ok"),
        [
            (0, 2, True),
            (1, 2, True),
            (2, 2, False),
            (5, 1, True),
            (5, None, True),
            (-1, None, False),
            (2**63, None, False),
            (True, 2, False),
            ("1", 2, False),
        ],
    )
    def test_check_speaker_id(self, value, num_speakers, ok):
        if ok:
            assert ort_utils.check_speaker_id(value, num_speakers) == value
            return
        code = "wrong-dtype" if isinstance(value, bool | str) else "out-of-range"
        with pytest.raises(ValueError, match=rf"^piper-plus: speaker_id: {code} \("):
            ort_utils.check_speaker_id(value, num_speakers)

    @pytest.mark.parametrize(
        ("error", "code"),
        [
            (PermissionError(13, "Permission denied"), "unreadable"),
            (IsADirectoryError(21, "Is a directory"), "unreadable"),
            (FileNotFoundError(2, "No such file or directory"), "missing"),
        ],
        ids=["permission", "directory", "not-found"],
    )
    def test_load_config_json_that_cannot_be_opened(self, error, code, tmp_path):
        path = tmp_path / "config.json"

        def refuse(*_args, **_kwargs):
            raise error

        with (
            patch("builtins.open", side_effect=refuse),
            pytest.raises(ValueError) as excinfo,
        ):
            ort_utils.load_config_json(path)
        message = str(excinfo.value)
        assert message.startswith(f"piper-plus: config: {code} ({path}: "), message
        assert "\n" not in message


# ---------------------------------------------------------------------------
# docker/python-inference (HTTP /v1/audio/speech, /api/phoneme-timing, CLI)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def docker_inference():
    """Load inference.py as the image does: without the piper_plus runtime.

    The image installs piper_train + piper_plus_g2p only, so inference.py
    falls back to ``piper_plus_text_splitter``, the Dockerfiles' copy of the
    runtime's text_splitter.py. ``piper_plus`` is blocked while it loads, so
    this test takes that fallback whether or not this environment has the
    runtime (python-tests has not), and the copy is registered under that
    name; both are restored afterwards.
    """
    blocked = ("piper_plus", "piper_plus.text_splitter")
    copied = "piper_plus_text_splitter"
    saved = {name: sys.modules.get(name, _KEEP) for name in (*blocked, copied)}
    sys.modules.update(dict.fromkeys(blocked))
    # The Dockerfiles' COPY of src/python_run/piper_plus/text_splitter.py to
    # /app/piper_plus_text_splitter.py.
    sys.modules[copied] = _load_module(
        copied, _REPO_ROOT / "src" / "python_run" / "piper_plus" / "text_splitter.py"
    )
    try:
        return _load_module(
            "piper_docker_inference",
            _REPO_ROOT / "docker" / "python-inference" / "inference.py",
        )
    finally:
        for name, module in saved.items():
            if module is _KEEP:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _stub_docker_text(module, monkeypatch) -> None:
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


def _docker_engine(module, case: dict, tmp_path: Path, monkeypatch):
    """The engine as the server builds it, warmup included."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    model, config = _copy_case(case, tmp_path)
    _stub_docker_text(module, monkeypatch)
    engine = module.PiperInferenceEngine(str(model), str(config), device="cpu")
    engine.model = _SpySession(engine.model)
    return engine


def _docker_language(case: dict) -> str:
    # The fixture's language; a case without one gets a code its (absent)
    # language_id_map does not hold, so lid falls back to 0.
    return case["language"] or "ja"


# Two segments around a break (docs/spec/ssml-contract.toml [synthesis]).
_SSML_BREAK_MS = 100
_SSML_TEXT = f'<speak>abc<break time="{_SSML_BREAK_MS}ms"/>def</speak>'


class _RecordingSession(_SpySession):
    """A spy that also keeps every run's outputs by name."""

    def __init__(self, session):
        super().__init__(session)
        self.runs: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []

    def run(self, output_names, feed, *args, **kwargs):
        results = super().run(output_names, feed, *args, **kwargs)
        names = output_names or [o.name for o in self._session.get_outputs()]
        self.runs.append((dict(feed), dict(zip(names, results, strict=True))))
        return results


class TestDockerPythonInference:
    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_synthesize(self, case, tmp_path, monkeypatch, docker_inference, caplog):
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING):
            audio = engine.synthesize("abc", language=_docker_language(case))
        _assert_audio(audio)
        _assert_feed_matches_expected(case, engine.model.feeds[-1])
        _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _SPEAKER_ID_1_CASES, ids=_ids(_SPEAKER_ID_1_CASES))
    def test_synthesize_speaker_id_1(
        self, case, tmp_path, monkeypatch, docker_inference
    ):
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        engine.synthesize("abc", language=_docker_language(case), speaker_id=1)
        _assert_feed_matches_expected(case, engine.model.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_synthesize_with_timing(
        self, case, tmp_path, monkeypatch, docker_inference, caplog
    ):
        """A non-float32 durations output is treated like a graph without
        durations (None, which the endpoint maps to 400), with a warning."""
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING):
            result = engine.synthesize_with_timing(
                "abc", language=_docker_language(case)
            )
        if _durations_expected(case):
            assert result is not None
            assert result["phonemes"]
        else:
            assert result is None
        if "durations" in case["outputs"]:
            _assert_feed_matches_expected(case, engine.model.feeds[-1])
            _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_output_error_is_refused_at_synthesis(
        self, case, tmp_path, monkeypatch, docker_inference, caplog
    ):
        """The warmup in the constructor logs the error and the load
        succeeds; synthesis (and the timing path) refuses the output."""
        prefix = _error_prefix(case)
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        assert f"Warmup failed (non-fatal): {prefix}" in caplog.text
        with pytest.raises(ValueError, match=f"^{prefix}"):
            engine.synthesize("abc", language=_docker_language(case))
        with pytest.raises(ValueError, match=f"^{prefix}"):
            engine.synthesize_with_timing("abc", language=_docker_language(case))
        if case["error"] == "output-dtype":
            _assert_feed_matches_expected(case, engine.model.feeds[-1])
        else:
            # A graph without "output" is refused before any run.
            assert not engine.model.feeds

    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_ssml_synthesize(
        self, case, tmp_path, monkeypatch, docker_inference, caplog
    ):
        """The SSML path (``_synthesize_ssml`` -> ``_run_model``, which the
        HTTP ``/v1/audio/speech`` and ``/synthesize`` handlers reach for an
        SSML input) reads the audio by name and feeds what the plain path
        feeds: one run per segment, each the ``output`` tensor of that run,
        then the break and the document silence."""
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        engine.model = _RecordingSession(engine.model._session)
        with caplog.at_level(logging.WARNING):
            audio = engine.synthesize(_SSML_TEXT, language=_docker_language(case))
        runs = engine.model.runs
        assert len(runs) == 2, f"{case['name']}: {len(runs)} runs for 2 segments"
        for feed, _outputs in runs:
            _assert_feed_matches_expected(case, feed)
        sr = engine.sample_rate
        expected = np.concatenate(
            [
                docker_inference.audio_float_to_int16(runs[0][1]["output"].squeeze()),
                np.zeros(round(sr * _SSML_BREAK_MS / 1000), dtype=np.int16),
                docker_inference.audio_float_to_int16(runs[1][1]["output"].squeeze()),
                np.zeros(round(engine.ssml_sentence_silence * sr), dtype=np.int16),
            ]
        )
        _assert_audio(audio)
        np.testing.assert_array_equal(audio, expected, err_msg=case["name"])
        _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_ssml_output_error(self, case, tmp_path, monkeypatch, docker_inference):
        """An SSML input is refused like a plain one: no audio from a graph
        without ``output`` (nothing runs) or with a non-float32 one."""
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        with pytest.raises(ValueError, match=f"^{_error_prefix(case)}"):
            engine.synthesize(_SSML_TEXT, language=_docker_language(case))
        if case["error"] == "output-dtype":
            _assert_feed_matches_expected(case, engine.model.feeds[-1])
        else:
            assert not engine.model.feeds

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_output_error_without_warmup(
        self, case, tmp_path, monkeypatch, docker_inference
    ):
        monkeypatch.setattr(
            docker_inference, "warmup_onnx_session", lambda *_a, **_kw: None
        )
        engine = _docker_engine(docker_inference, case, tmp_path, monkeypatch)
        with pytest.raises(ValueError, match=f"^{_error_prefix(case)}"):
            engine.synthesize("abc", language=_docker_language(case))

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    @pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
    def test_cli_mode_error_is_one_line_and_writes_nothing(
        self, case, existing, tmp_path, monkeypatch, docker_inference
    ):
        """``inference.py --model ... --text ...``: [runtime_feed.cli]."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, config = _copy_case(case, tmp_path)
        _stub_docker_text(docker_inference, monkeypatch)
        out_file = tmp_path / "out.wav"
        before = None
        if existing:
            out_file.write_bytes(b"previous run")
            before = b"previous run"
        argv = [
            "inference.py",
            "--model",
            str(model),
            "--config",
            str(config),
            "--text",
            "abc",
            "--language",
            _docker_language(case),
            "--output",
            str(out_file),
            "--device",
            "cpu",
        ]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as excinfo:
            docker_inference.main()
        message = str(excinfo.value.code)
        assert message.startswith(_error_prefix(case)), message
        assert "\n" not in message
        _assert_no_new_output(out_file, before)

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    def test_engine_load_error(
        self, name, config_dim, prefix, tmp_path, monkeypatch, docker_inference
    ):
        """The engine (what the server builds at start-up) refuses the model
        when it loads, before the warmup runs."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        case, dim = _variant(name, config_dim)
        model, config = _copy_case(case, tmp_path, config_dim=dim)
        spies: list[_SpySession] = []
        real_create = docker_inference.create_session_with_cache

        def create(*args, **kwargs):
            spies.append(_SpySession(real_create(*args, **kwargs)))
            return spies[-1]

        monkeypatch.setattr(docker_inference, "create_session_with_cache", create)
        with pytest.raises(ValueError) as excinfo:
            docker_inference.PiperInferenceEngine(str(model), str(config), device="cpu")
        assert str(excinfo.value).startswith(prefix), str(excinfo.value)
        assert len(spies) == 1 and not spies[0].feeds

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    @pytest.mark.parametrize("mode", ["cli", "server"])
    def test_main_load_error_is_one_line(
        self, name, config_dim, prefix, mode, tmp_path, monkeypatch, docker_inference
    ):
        """``inference.py --model ...`` (CLI and --server alike): one
        "piper-plus: " line, exit 1, no output file, no server started."""
        case, dim = _variant(name, config_dim)
        model, config = _copy_case(case, tmp_path, config_dim=dim)
        _stub_docker_text(docker_inference, monkeypatch)

        def no_server(*_a, **_kw):
            raise AssertionError("the server started")

        monkeypatch.setattr(docker_inference, "_run_server", no_server)
        out_file = tmp_path / "out.wav"
        argv = [
            "inference.py",
            "--model",
            str(model),
            "--config",
            str(config),
            "--device",
            "cpu",
        ]
        if mode == "server":
            argv.append("--server")
        else:
            argv += ["--text", "abc", "--output", str(out_file)]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as excinfo:
            docker_inference.main()
        message = str(excinfo.value.code)
        assert message.startswith(prefix), message
        assert "\n" not in message
        assert not out_file.exists()

    @pytest.mark.parametrize(
        "case",
        [
            c
            for c in _AUDIO_CASES
            if c["name"] in ("int64-durations", "lid-without-language-map")
        ],
        ids=["int64-durations", "lid-without-language-map"],
    )
    def test_cli_mode_writes_audio(self, case, tmp_path, monkeypatch, docker_inference):
        model, config = _copy_case(case, tmp_path)
        _stub_docker_text(docker_inference, monkeypatch)
        out_file = tmp_path / "out.wav"
        argv = [
            "inference.py",
            "--model",
            str(model),
            "--config",
            str(config),
            "--text",
            "abc",
            "--language",
            _docker_language(case),
            "--output",
            str(out_file),
            "--device",
            "cpu",
        ]
        with patch.object(sys, "argv", argv):
            docker_inference.main()
        assert out_file.stat().st_size > 44


# ---------------------------------------------------------------------------
# huggingface-space/app.py synthesize_speech (Gradio tab)
# ---------------------------------------------------------------------------
_HF_APP = _REPO_ROOT / "huggingface-space" / "app.py"


def _hf_zero_shot_and_sanitize():
    """huggingface-space/zero_shot.py (its SSML helpers) and the runtime's
    strip_control_chars, which app.py imports; plain stand-ins when the
    piper_plus runtime is not installed (the texts here are plain, never
    SSML or control characters)."""
    try:
        from piper_plus.text_sanitize import strip_control_chars  # noqa: PLC0415

        zero_shot = _load_module(
            "piper_hf_space_zero_shot", _HF_APP.parent / "zero_shot.py"
        )
    except ImportError:

        class _ZeroShotInputError(ValueError):
            pass

        zero_shot = SimpleNamespace(
            parse_ssml=lambda _text: None,
            ZeroShotInputError=_ZeroShotInputError,
            render_ssml_segments=None,
        )

        def strip_control_chars(text):
            return text

    return zero_shot, strip_control_chars


def _hf_synthesize_speech(case: dict, session, config: dict):
    """app.py's synthesize_speech, run with the Space-only modules faked.

    Importing app.py downloads models and needs gradio, so the functions are
    taken from the source (``synthesize_speech`` and the
    ``_synthesize_utterance`` it calls); the ONNX session and the helpers
    they import from ``piper_train`` are the real ones.
    """
    tree = ast.parse(_HF_APP.read_text(encoding="utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("synthesize_speech", "_synthesize_utterance")
    ]
    assert len(nodes) == 2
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
    zero_shot, strip_control_chars = _hf_zero_shot_and_sanitize()
    ns: dict = {
        **imported,
        "zero_shot": zero_shot,
        "strip_control_chars": strip_control_chars,
        "onnxruntime": onnxruntime,
        "np": np,
        "gr": SimpleNamespace(Error=RuntimeError, Warning=lambda *_a, **_k: None),
        "logger": logging.getLogger("hf-space-test"),
        "MODELS": {
            "case": {
                "path": "model.onnx",
                "config": "config.json",
                "language": _docker_language(case),
            }
        },
        "load_model_config": lambda _path: config,
        "_get_session": lambda _path: session,
        "text_to_phoneme_ids_and_prosody": lambda *_a, **_kw: (
            list(_PHONEME_IDS),
            [None] * len(_PHONEME_IDS),
        ),
    }
    exec(compile(ast.Module(nodes, []), str(_HF_APP), "exec"), ns)  # noqa: S102
    return ns["synthesize_speech"]


def _hf_setup(case: dict, tmp_path: Path, *, config_dim=_KEEP):
    model, config_path = _copy_case(case, tmp_path, config_dim=config_dim)
    session = _SpySession(onnxruntime.InferenceSession(str(model)))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return _hf_synthesize_speech(case, session, config), session, config


class TestHuggingFaceSpace:
    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_synthesize_speech(self, case, tmp_path, caplog):
        synthesize_speech, session, config = _hf_setup(case, tmp_path)
        with caplog.at_level(logging.WARNING):
            sample_rate, audio = synthesize_speech("abc", "case")
        assert sample_rate == config["audio"]["sample_rate"]
        _assert_audio(audio)
        _assert_feed_matches_expected(case, session.feeds[-1])
        _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _SPEAKER_ID_1_CASES, ids=_ids(_SPEAKER_ID_1_CASES))
    def test_synthesize_speech_speaker_id_1(self, case, tmp_path):
        synthesize_speech, session, _config = _hf_setup(case, tmp_path)
        synthesize_speech("abc", "case", speaker_id=1)
        _assert_feed_matches_expected(case, session.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_output_error(self, case, tmp_path):
        synthesize_speech, _session, _config = _hf_setup(case, tmp_path)
        with pytest.raises(Exception, match=_error_prefix(case)):
            synthesize_speech("abc", "case")

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    def test_load_error(self, name, config_dim, prefix, tmp_path):
        """The Gradio error carries the load error as is; nothing runs."""
        case, dim = _variant(name, config_dim)
        synthesize_speech, session, _config = _hf_setup(case, tmp_path, config_dim=dim)
        with pytest.raises(RuntimeError) as excinfo:
            synthesize_speech("abc", "case")
        assert str(excinfo.value).startswith(prefix), str(excinfo.value)
        assert not session.feeds


# ---------------------------------------------------------------------------
# tools/benchmark/generate_samples.py
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def generate_samples():
    return _load_module(
        "piper_benchmark_generate_samples",
        _REPO_ROOT / "tools" / "benchmark" / "generate_samples.py",
    )


def _case_config(case: dict) -> dict:
    return json.loads((_REPO_ROOT / case["config"]).read_text(encoding="utf-8"))


def _generate(generate_samples, session, case: dict, *, speaker_id: int = 0):
    return generate_samples._synthesize_piper_plus(
        session,
        generate_samples._get_session_info(session, _case_config(case)),
        list(_PHONEME_IDS),
        [None] * len(_PHONEME_IDS),
        speaker_id=speaker_id,
        language_id=case["language_id"] or 0,
    )


class TestBenchmarkGenerateSamples:
    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_synthesize_piper_plus(self, case, tmp_path, generate_samples, caplog):
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        with caplog.at_level(logging.WARNING):
            audio, _elapsed = _generate(generate_samples, session, case)
        _assert_audio(audio)
        _assert_feed_matches_expected(case, session.feeds[-1])
        _assert_durations_warning(case, caplog)

    @pytest.mark.parametrize("case", _SPEAKER_ID_1_CASES, ids=_ids(_SPEAKER_ID_1_CASES))
    def test_synthesize_piper_plus_speaker_id_1(self, case, tmp_path, generate_samples):
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        _generate(generate_samples, session, case, speaker_id=1)
        _assert_feed_matches_expected(case, session.feeds[-1], "with_speaker_id_1")

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_output_error(self, case, tmp_path, generate_samples):
        model, _ = _copy_case(case, tmp_path)
        session = onnxruntime.InferenceSession(str(model))
        with pytest.raises(Exception, match=f"^{_error_prefix(case)}"):
            _generate(generate_samples, session, case)

    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_loaded_model_writes_a_sample(
        self, case, tmp_path, generate_samples, monkeypatch
    ):
        """_generate_for_piper_model loads the model with its config (the
        width resolved there, the real warmup) and writes the sample."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, config = _copy_case(case, tmp_path)
        sessions: list[_SpySession] = []
        real_create = generate_samples._create_onnx_session

        def create(*args, **kwargs):
            session = real_create(*args, **kwargs)
            sessions.append(_SpySession(session))
            return sessions[-1]

        monkeypatch.setattr(generate_samples, "_create_onnx_session", create)
        monkeypatch.setattr(
            generate_samples,
            "_text_to_phoneme_ids",
            lambda *_a, **_kw: (list(_PHONEME_IDS), [None] * len(_PHONEME_IDS)),
        )
        results = generate_samples._generate_for_piper_model(
            {"name": "case", "path": str(model), "config": str(config)},
            {"en": ["abc"]},
            tmp_path / "out",
            ["en"],
            None,
            "cpu",
        )
        assert len(results) == 1
        assert Path(results[0]["output_path"]).stat().st_size > 44
        feed = sessions[0].feeds[-1]
        assert set(feed) == set(case["inputs"])
        if "speaker_embedding" in feed:
            assert feed["speaker_embedding"].shape == (1, _expected_width(case))

    @pytest.mark.parametrize(("name", "config_dim", "prefix"), _LOAD_ERROR_VARIANTS)
    def test_load_error(
        self, name, config_dim, prefix, tmp_path, generate_samples, caplog
    ):
        """The model is not loaded (no warmup run, no sample written); the
        error is logged like a missing model and the next model goes on."""
        case, dim = _variant(name, config_dim)
        model, config = _copy_case(case, tmp_path, config_dim=dim)
        config_data = json.loads(config.read_text(encoding="utf-8"))
        with pytest.raises(ValueError) as excinfo:
            generate_samples._create_onnx_session(
                str(model), device="cpu", config=config_data
            )
        assert str(excinfo.value).startswith(prefix), str(excinfo.value)
        with caplog.at_level(logging.ERROR):
            results = generate_samples._generate_for_piper_model(
                {"name": "case", "path": str(model), "config": str(config)},
                {"en": ["abc"]},
                tmp_path / "out",
                ["en"],
                None,
                "cpu",
            )
        assert results == []
        assert not list((tmp_path / "out").rglob("*.wav"))
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert any(m.startswith(prefix) for m in errors), errors


# ---------------------------------------------------------------------------
# piper_train.ort_utils.warmup_onnx_session
# ---------------------------------------------------------------------------
class TestWarmup:
    @pytest.mark.parametrize("case", _AUDIO_CASES, ids=_ids(_AUDIO_CASES))
    def test_warmup_feeds_the_declared_inputs(
        self, case, tmp_path, monkeypatch, caplog
    ):
        """No language is passed: lid 0. A non-float32 durations output is
        not reported by the warmup (each synthesis warns)."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, config = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        dim = ort_utils.resolve_session_speaker_embedding_dim(
            session, json.loads(config.read_text(encoding="utf-8"))
        )
        assert dim == _expected_width(case)
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            ort_utils.warmup_onnx_session(session, runs=1, speaker_embedding_dim=dim)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(session.feeds) == 1
        _assert_feed_matches_expected(case, session.feeds[0], lid=0)

    @pytest.mark.parametrize("case", _ERROR_CASES, ids=_ids(_ERROR_CASES))
    def test_warmup_warns_on_an_output_error(self, case, tmp_path, monkeypatch, caplog):
        """Logged as one non-fatal warmup failure with the error synthesis
        raises; the load goes on (as in the C# / Go / WASM warmups). A
        non-float32 audio output is found after one run with the declared
        inputs, a graph without "output" before any run."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            ort_utils.warmup_onnx_session(session, runs=2)
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert warnings[0].startswith(
            f"Warmup failed (non-fatal): {_error_prefix(case)}"
        )
        if case["error"] == "output-dtype":
            assert len(session.feeds) == 1
            _assert_feed_matches_expected(case, session.feeds[0], lid=0)
        else:
            assert not session.feeds

    @pytest.mark.parametrize("case", _LOAD_ERROR_CASES, ids=_ids(_LOAD_ERROR_CASES))
    def test_warmup_without_a_resolved_width_does_not_guess(
        self, case, tmp_path, monkeypatch, caplog
    ):
        """symbolic-embedding-width-no-config-dim: the reference refuses the
        model at load, and a warmup given no width raises dim-unknown (a load
        error, as in PR #1418, not a non-fatal warmup failure) without
        running (no 192 is fed)."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        model, config = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        prefix = _ERRORS[case["error"]]
        with pytest.raises(ValueError, match=f"^{prefix}"):
            ort_utils.resolve_session_speaker_embedding_dim(
                session, json.loads(config.read_text(encoding="utf-8"))
            )
        with pytest.raises(ValueError, match=f"^{prefix}"):
            ort_utils.warmup_onnx_session(session, runs=1)
        assert not session.feeds

    def test_warmup_without_audio_check_runs_a_graph_without_output(
        self, tmp_path, monkeypatch, caplog
    ):
        """read_audio_output=False (the streaming encoder) runs the graph and
        does not look for "output"."""
        monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
        case = next(c for c in _CASES if c["name"] == "missing-output")
        model, _ = _copy_case(case, tmp_path)
        session = _SpySession(onnxruntime.InferenceSession(str(model)))
        with caplog.at_level(logging.WARNING, logger=ort_utils.__name__):
            ort_utils.warmup_onnx_session(session, runs=1, read_audio_output=False)
        assert "Warmup failed" not in caplog.text
        assert len(session.feeds) == 1
