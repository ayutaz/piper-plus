"""The docker python-inference server and CLI refuse invalid input before synthesis.

Consumer test of the shared cases
``tests/fixtures/onnx_io_kinds/invalid_input_cases.json`` (generated from the
training-side canonical ``python -m piper_train.infer_onnx``;
docs/spec/onnx-io-signature.toml ``[runtime_feed.cli]`` /
``[runtime_feed.http]``, docs/spec/inference-input-contract.toml
``[speaker_id]`` / ``[language_id.error_codes]`` / ``[config_file]``):

* every CLI case whose ``applies_to`` names ``docker`` runs
  ``python inference.py --model ... --text ...`` in a child process (the
  docker CLI reads ``--text`` only, so a ``jsonl`` case runs as ``--text``):
  exit 1, one ``piper-plus: <field>: <code>`` stderr line and nothing after
  it, no traceback, no ONNX Runtime run (the warmup included) and no output
  file; a case of exit 0 (a config.json value the type check lets through,
  docs/spec/inference-input-contract.toml ``[config_file.wrong_dtype]``)
  writes the WAV at the config's sample rate with the case's ``feed``;
* ``python inference.py --server`` with the config.json of a wrong-dtype /
  out-of-range case stops at startup with the one line and exit 1 (no
  server, no 500 later);
* every HTTP case whose ``applies_to`` names ``docker_http`` is sent to
  ``POST /v1/audio/speech`` (buffered and ``stream=true``), ``GET
  /synthesize`` and ``POST /api/phoneme-timing`` of ``create_app`` on the
  real fixture model: the status of the case (400 for the request's input,
  500 for the model) with the one line as the error text, and for an input
  error no run of the session after the warmup.

The expected lines and statuses come from the fixture, not from this server.
Text -> phoneme IDs is not under test: the fixture's IDs reach the model.

Inside the image (docker-build.yml) the fixture directory is mounted at
``tests/fixtures/onnx_io_kinds`` next to this file; in the source tree it is
found from the repository root.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


_HERE = Path(__file__).resolve().parent
_INFERENCE = _HERE / "inference.py"
_FIXTURE_REL = Path("tests/fixtures/onnx_io_kinds")


def _find_fixture_dir() -> Path:
    for parent in (_HERE, *_HERE.parents):
        candidate = parent / _FIXTURE_REL
        if (candidate / "invalid_input_cases.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"{_FIXTURE_REL}/invalid_input_cases.json not found; inside the image "
        "docker-build.yml mounts the directory next to this file"
    )


_FIXTURE_DIR = _find_fixture_dir()
FIXTURE = json.loads(
    (_FIXTURE_DIR / "invalid_input_cases.json").read_text(encoding="utf-8")
)
_PHONEME_IDS = list(FIXTURE["phoneme_ids"])
_CLI_PREFIX = "piper-plus: "
_SPEAKER_FLAG = FIXTURE["flag_names"]["speaker"]["docker"]
_LANGUAGE_FLAG = FIXTURE["flag_names"]["language"]["docker"]
_HTTP_STATUS = FIXTURE["http_status"]

CLI_CASES = [c for c in FIXTURE["cases"] if "docker" in c["applies_to"]]
CLI_ERROR_CASES = [c for c in CLI_CASES if c["expect"]["exit"] == 1]
# The neighbours of the config.json type check (rule D-B7): exit 0.
CLI_OK_CASES = [c for c in CLI_CASES if c["expect"]["exit"] == 0]
# The server reads config.json at startup like the CLI: one wrong-dtype and
# one out-of-range case stand for the rest there.
SERVER_CASES = [
    next(
        c
        for c in CLI_ERROR_CASES
        if c["expect"].get("code") == code and "config_text" in c
    )
    for code in ("wrong-dtype", "out-of-range")
]
# The docker CLI has the canonical's --sample-rate and scale flags too; the
# fixture lists those cases for python_train only, so they are picked by
# their flags (each flag below is the docker CLI's spelling).
_DOCKER_FLAGS = {
    "speaker": _SPEAKER_FLAG,
    "sample_rate": "--sample-rate",
    "noise_scale": "--noise-scale",
    "length_scale": "--length-scale",
    "noise_scale_w": "--noise-w",
}
_CANONICAL_FLAG_CASES = [
    c
    for c in FIXTURE["cases"]
    if "docker" not in c["applies_to"]
    and c["expect"]["exit"] == 1
    and c.get("flags")
    and set(c["flags"]) <= set(_DOCKER_FLAGS) - {"speaker"}
]
HTTP_CASES = [c for c in FIXTURE["http_cases"] if "docker_http" in c["applies_to"]]
# The text of the fixture's --text cases, also for the jsonl cases the docker
# CLI runs as --text.
_TEXT_CASE = next(c for c in FIXTURE["cases"] if c["entry"] == "text")
_TEXT = _TEXT_CASE["text"]
_TEXT_LANGUAGE = _TEXT_CASE["language"]


def _ids(cases):
    return [c["id"] for c in cases]


def test_fixture_names_docker_cases():
    """The fixture still has cases for both entries (a renamed runtime key
    would leave these tests with nothing to run)."""
    assert CLI_CASES
    assert CLI_OK_CASES
    assert HTTP_CASES
    assert _CANONICAL_FLAG_CASES


# ---------------------------------------------------------------------------
# CLI: python inference.py --model ... --text ...
# ---------------------------------------------------------------------------
# Runs inference.py as the image does (``python /app/inference.py``) and
# records every ONNX Runtime session run, the warmup's included, in
# PIPER_PLUS_RUN_LOG (one JSON line a run with the ``sid`` it was fed).
# onnxruntime is imported the quiet way first, as inference.py does through
# piper_train.ort_utils.
_WRAPPER = r"""
import json, os, runpy, sys
from piper_train.ort_import import import_onnxruntime
onnxruntime = import_onnxruntime()

_real_run = onnxruntime.InferenceSession.run

def _logged_run(self, *args, **kwargs):
    feed = args[1] if len(args) > 1 else kwargs.get("input_feed", {})
    sid = feed.get("sid") if isinstance(feed, dict) else None
    record = None
    if sid is not None:
        record = {
            "dtype": str(sid.dtype),
            "shape": list(sid.shape),
            "values": sid.reshape(-1).tolist(),
        }
    with open(os.environ["PIPER_PLUS_RUN_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"sid": record}) + "\n")
    return _real_run(self, *args, **kwargs)

onnxruntime.InferenceSession.run = _logged_run
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
"""

_NOT_ONNX = b"this file is not an ONNX model\n"


def _child_env(tmp_path: Path, run_log: Path) -> dict[str, str]:
    """PYTHONPATH as the image has it: piper_train and piper_plus_g2p (from
    the source tree when this file is in it) and the Dockerfiles' copy of
    the runtime's text_splitter.py as piper_plus_text_splitter."""
    paths: list[str] = []
    repo = _FIXTURE_DIR.parents[2]
    splitter = repo / "src" / "python_run" / "piper_plus" / "text_splitter.py"
    if splitter.is_file():
        image_app = tmp_path / "image-app"
        image_app.mkdir()
        shutil.copyfile(splitter, image_app / "piper_plus_text_splitter.py")
        paths += [
            str(repo / "src" / "python"),
            str(repo / "src" / "python" / "g2p"),
            str(image_app),
        ]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {
        **os.environ,
        "PIPER_PLUS_DISABLE_CACHE": "1",
        "PIPER_PLUS_RUN_LOG": str(run_log),
        "PYTHONIOENCODING": "utf-8",
    }
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _cli_paths(case: dict, tmp_path: Path) -> tuple[Path, Path | None]:
    """The --model and --config of ``case`` (``None``: no --config)."""
    name = case["model"]
    src_model = _FIXTURE_DIR / f"{name}.onnx"
    src_config = _FIXTURE_DIR / f"{name}.onnx.json"
    work = tmp_path / "work"
    work.mkdir()
    model = work / "model.onnx"
    config: Path | None = work / "model-config.json"
    model_file = case.get("model_file")
    if model_file == "not-onnx":
        model.write_bytes(_NOT_ONNX)
    elif model_file == "nonexistent":
        model = work / "none" / "model.onnx"
    else:
        shutil.copyfile(src_model, model)
    config_data = json.loads(src_config.read_text(encoding="utf-8"))
    for key in case.get("config_drop", []):
        config_data.pop(key, None)
    kind = case.get("config")
    if kind == "directory":
        config.mkdir()
    elif kind == "nonexistent":
        config = work / "none" / "config.json"
    elif kind == "absent":
        # The model alone in a directory: no <model>.json, no config.json.
        alone = tmp_path / "alone"
        alone.mkdir()
        moved = alone / model.name
        shutil.move(str(model), moved)
        model, config = moved, None
    elif "config_text" in case:
        config.write_text(case["config_text"], encoding="utf-8")
    else:
        config.write_text(json.dumps(config_data), encoding="utf-8")
    return model, config


def _run_cli(case: dict, tmp_path: Path, *, server: bool = False) -> SimpleNamespace:
    """``inference.py`` on ``case``: ``--text`` in CLI mode, or ``--server``
    (which must stop at startup: the run times out otherwise)."""
    model, config = _cli_paths(case, tmp_path)
    out_file = tmp_path / "out.wav"
    run_log = tmp_path / "runs.log"
    argv = [str(_INFERENCE), "--model", str(model)]
    if config is not None:
        argv += ["--config", str(config)]
    flags = case.get("flags", {})
    assert set(flags) <= set(_DOCKER_FLAGS), f"{case['id']}: flags {sorted(flags)}"
    for name, value in flags.items():
        argv.append(f"{_DOCKER_FLAGS[name]}={value}")
    if case["entry"] == "text":
        text, language = case["text"], case["language"]
    else:
        text, language = _TEXT, _TEXT_LANGUAGE
    if server:
        argv += ["--server", "--port", "0", "--device", "cpu"]
    else:
        argv += [
            "--text",
            text,
            _LANGUAGE_FLAG,
            language,
            "--output",
            str(out_file),
            "--device",
            "cpu",
        ]
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _WRAPPER, *argv],
        capture_output=True,
        env=_child_env(tmp_path, run_log),
        cwd=tmp_path,
        timeout=120 if server else 300,
        check=False,
    )
    feeds = (
        [
            json.loads(line)["sid"]
            for line in run_log.read_text(encoding="utf-8").splitlines()
        ]
        if run_log.is_file()
        else []
    )
    return SimpleNamespace(
        returncode=proc.returncode,
        stderr=proc.stderr.decode("utf-8", "replace"),
        runs=len(feeds),
        sid_feeds=feeds,
        output_written=out_file.exists(),
        out_file=out_file,
        config=config,
    )


def _assert_one_error_line(case: dict, result: SimpleNamespace) -> None:
    """exit 1 and the case's one ``piper-plus:`` line as the last word, with
    `` [<config path>]`` after a config.json type error's ``)``."""
    expect = case["expect"]
    where = f"{case['id']}: stderr:\n{result.stderr}"
    assert result.returncode == expect["exit"], where
    assert "Traceback" not in result.stderr, where
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith(_CLI_PREFIX)]
    assert len(errors) == expect["stderr_error_lines"], where
    assert errors[0].startswith(expect["line_prefix"]), where
    if "keypath" in expect:
        # docs/spec/inference-input-contract.toml [config_file.wrong_dtype]:
        # the path of the config.json read, after the ")".
        assert errors[0] == f"{expect['line_prefix']} [{result.config}]", where
    # The error is the last thing the process says, and nothing else on
    # stderr is an error or a warning (argparse usage, "Error:", WARNING:).
    assert lines[-1] == errors[0], where
    others = [line for line in lines if line != errors[0]]
    assert all(line.startswith("INFO:") for line in others), where
    if not expect["inference"]:
        assert result.runs == 0, f"{case['id']}: the session ran {result.runs}x"


@pytest.mark.parametrize(
    "case",
    CLI_ERROR_CASES + _CANONICAL_FLAG_CASES,
    ids=_ids(CLI_ERROR_CASES + _CANONICAL_FLAG_CASES),
)
def test_cli_case(case: dict, tmp_path: Path) -> None:
    result = _run_cli(case, tmp_path)
    _assert_one_error_line(case, result)
    where = f"{case['id']}: stderr:\n{result.stderr}"
    assert result.output_written == case["expect"]["output_written"], where


def _expected_sample_rate(config_text: str) -> int:
    """``audio.sample_rate`` of the case's config.json; 22050 when ``audio``
    or the key is absent or null (null is the same as absent,
    [config_file.wrong_dtype])."""
    audio = json.loads(config_text).get("audio") or {}
    rate = audio.get("sample_rate")
    return 22050 if rate is None else rate


@pytest.mark.parametrize("case", CLI_OK_CASES, ids=_ids(CLI_OK_CASES))
def test_cli_neighbour_case(case: dict, tmp_path: Path) -> None:
    """A config.json value the type check lets through (null as absent, an
    integer for a number, an ignored key, a key of another case): the WAV
    is written at the config's sample rate, and the model is fed the case's
    ``sid``."""
    expect = case["expect"]
    result = _run_cli(case, tmp_path)
    where = f"{case['id']}: stderr:\n{result.stderr}"
    assert result.returncode == expect["exit"] == 0, where
    assert "Traceback" not in result.stderr, where
    assert not [
        line for line in result.stderr.splitlines() if line.startswith(_CLI_PREFIX)
    ], where
    assert result.output_written == expect["output_written"], where
    with wave.open(str(result.out_file), "rb") as wav:
        assert wav.getframerate() == _expected_sample_rate(case["config_text"])
        assert wav.getnframes() > 0
    assert expect["inference"] and result.runs > 0, where
    sid = expect["feed"]["sid"]
    fed = result.sid_feeds[-1]
    assert fed is not None, where
    assert fed["dtype"] == sid["dtype"], fed
    assert fed["shape"] == sid["shape"], fed
    assert fed["values"] == [sid["fill"]] * int(np.prod(sid["shape"])), fed


@pytest.mark.parametrize("case", SERVER_CASES, ids=_ids(SERVER_CASES))
def test_server_startup_config_case(case: dict, tmp_path: Path) -> None:
    """``--server`` reads config.json before the app is made: a value of
    the wrong type or out of range stops the startup with the case's one
    line (no server that answers 500 later), and the model never runs."""
    result = _run_cli(case, tmp_path, server=True)
    _assert_one_error_line(case, result)
    assert result.runs == 0, f"{case['id']}: the session ran {result.runs}x"


# ---------------------------------------------------------------------------
# HTTP: create_app on the real fixture model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def inference_module():
    """inference.py, imported as test_openai_api.py imports it."""
    pytest.importorskip("fastapi")
    sys.path.insert(0, str(_HERE))
    import inference  # noqa: PLC0415

    return inference


class _SpySession:
    """Counts the session's runs; everything else is the real session's."""

    def __init__(self, session):
        self._session = session
        self.runs = 0

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, *args, **kwargs):
        self.runs += 1
        return self._session.run(*args, **kwargs)


def _client(inference_module, case: dict, tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient  # noqa: PLC0415

    monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
    monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    # Text -> IDs is not under test: the fixture's IDs reach the model.
    monkeypatch.setattr(
        inference_module,
        "text_to_phoneme_ids_and_prosody",
        lambda *_a, **_kw: (list(_PHONEME_IDS), [None] * len(_PHONEME_IDS)),
    )
    monkeypatch.setattr(
        inference_module,
        "_encode",
        lambda *_a, **_kw: SimpleNamespace(
            phoneme_ids=list(_PHONEME_IDS),
            prosody_features=[None] * len(_PHONEME_IDS),
            id_tokens=[str(i) for i in _PHONEME_IDS],
        ),
    )
    name = case["model"]
    model = tmp_path / f"{name}.onnx"
    config = tmp_path / f"{name}.onnx.json"
    shutil.copyfile(_FIXTURE_DIR / f"{name}.onnx", model)
    shutil.copyfile(_FIXTURE_DIR / f"{name}.onnx.json", config)
    engine = inference_module.PiperInferenceEngine(
        str(model), str(config), device="cpu"
    )
    spy = _SpySession(engine.model)
    engine.model = spy
    app = inference_module.create_app(engine, str(model))
    return TestClient(app, raise_server_exceptions=False), spy


def _query_value(value) -> str:
    """A JSON value as query text: true, 1.7, -1 (a string as it is)."""
    return value if isinstance(value, str) else json.dumps(value)


def _requests(case: dict) -> list[tuple[str, str, dict]]:
    """(label, method, request keywords) for every docker endpoint."""
    param, value = case["param"], case["value"]
    body = {} if param is None else {param: value}
    query = {} if param is None else {param: _query_value(value)}
    requests = [
        ("speech", "post", {"json": {"input": _TEXT, **body}}),
        ("speech-stream", "post", {"json": {"input": _TEXT, "stream": True, **body}}),
        ("timing", "post", {"json": {"text": _TEXT, **body}}),
    ]
    # A query value is text: "1" is the integer 1 there, not a string, so
    # the case of a JSON string id does not apply to GET /synthesize.
    if not (param == "speaker_id" and isinstance(value, str)):
        requests.append(("synthesize", "get", {"params": {"text": _TEXT, **query}}))
    return requests


_HTTP_REQUESTS = [
    (case, label, method, kwargs)
    for case in HTTP_CASES
    for label, method, kwargs in _requests(case)
]


@pytest.mark.parametrize(
    ("case", "label", "method", "kwargs"),
    _HTTP_REQUESTS,
    ids=[f"{c['id']}-{label}" for c, label, _m, _k in _HTTP_REQUESTS],
)
def test_http_case(
    case, label, method, kwargs, inference_module, tmp_path, monkeypatch
) -> None:
    expect = case["expect"]
    client, spy = _client(inference_module, case, tmp_path, monkeypatch)
    runs_after_load = spy.runs
    resp = getattr(client, method)(
        {
            "speech": "/v1/audio/speech",
            "speech-stream": "/v1/audio/speech",
            "timing": "/api/phoneme-timing",
            "synthesize": "/synthesize",
        }[label],
        **kwargs,
    )
    where = f"{case['id']} {label}: {resp.status_code} {resp.text[:300]!r}"
    assert resp.status_code == expect["status"], where
    assert expect["status"] in _HTTP_STATUS.values(), where
    detail = resp.json().get("detail")
    assert isinstance(detail, str), where
    assert detail.startswith(expect["line_prefix"]), where
    assert "\n" not in detail, where
    if expect["status"] == _HTTP_STATUS["input_error"]:
        assert spy.runs == runs_after_load, f"{where}: the session ran"


_SCALE_NAN = next(c for c in FIXTURE["cases"] if c["id"] == "noise-scale-nan")


def _nan_body(body: dict) -> dict:
    """``body`` with ``"noise_scale": NaN`` as raw JSON text (Python's json,
    which the server reads with, takes the NaN token; httpx's ``json=``
    refuses to write it)."""
    return {
        "content": json.dumps({**body, "noise_scale": float("nan")}),
        "headers": {"content-type": "application/json"},
    }


@pytest.mark.parametrize(
    ("label", "method", "kwargs"),
    [
        ("speech", "post", _nan_body({"input": _TEXT})),
        ("speech-stream", "post", _nan_body({"input": _TEXT, "stream": True})),
        ("timing", "post", _nan_body({"text": _TEXT})),
        ("synthesize", "get", {"params": {"text": _TEXT, "noise_scale": "nan"}}),
    ],
    ids=["speech", "speech-stream", "timing", "synthesize"],
)
def test_http_scale_out_of_range(
    label, method, kwargs, inference_module, tmp_path, monkeypatch
):
    """A request's scale outside the [scales] ranges (NaN here) is 400 with
    the canonical's line (case noise-scale-nan), before the model runs."""
    case = next(c for c in HTTP_CASES if c["param"] == "language")
    client, spy = _client(inference_module, case, tmp_path, monkeypatch)
    runs_after_load = spy.runs
    path = {
        "speech": "/v1/audio/speech",
        "speech-stream": "/v1/audio/speech",
        "timing": "/api/phoneme-timing",
        "synthesize": "/synthesize",
    }[label]
    resp = getattr(client, method)(path, **kwargs)
    assert resp.status_code == _HTTP_STATUS["input_error"], resp.text
    detail = resp.json()["detail"]
    assert detail.startswith(_SCALE_NAN["expect"]["line_prefix"]), detail
    assert spy.runs == runs_after_load


def test_http_other_errors_stay_generic(inference_module, tmp_path, monkeypatch):
    """An exception that is not a contract line is the generic 500 with no
    onnxruntime text ([runtime_feed.http] other_errors). The model of the
    language case has a durations output, so /api/phoneme-timing runs too."""
    case = next(c for c in HTTP_CASES if c["param"] == "language")
    client, spy = _client(inference_module, case, tmp_path, monkeypatch)

    def failing_run(*_a, **_kw):
        raise RuntimeError("[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : secret")

    spy._session = SimpleNamespace(
        run=failing_run,
        get_inputs=spy._session.get_inputs,
        get_outputs=spy._session.get_outputs,
    )
    for label, method, kwargs in _requests({"param": None, "value": None}):
        if label == "speech-stream":
            continue
        resp = getattr(client, method)(
            {
                "speech": "/v1/audio/speech",
                "timing": "/api/phoneme-timing",
                "synthesize": "/synthesize",
            }[label],
            **kwargs,
        )
        assert resp.status_code == 500, (label, resp.text)
        assert "ONNXRuntime" not in resp.text, (label, resp.text)
        assert "secret" not in resp.text, (label, resp.text)


def test_http_valid_speaker_id_synthesizes(inference_module, tmp_path, monkeypatch):
    """The neighbour of the speaker_id cases: id 1 of the two-speaker model
    is accepted on every endpoint and fed as sid."""
    case = next(c for c in HTTP_CASES if c["param"] == "speaker_id")
    client, spy = _client(inference_module, case, tmp_path, monkeypatch)
    fed: list[np.ndarray] = []
    real_run = spy._session.run

    def recording_run(output_names, feed, *args, **kwargs):
        fed.append(np.asarray(feed["sid"]))
        return real_run(output_names, feed, *args, **kwargs)

    spy._session = SimpleNamespace(
        run=recording_run,
        get_inputs=spy._session.get_inputs,
        get_outputs=spy._session.get_outputs,
    )
    for label, method, kwargs in _requests({"param": "speaker_id", "value": 1}):
        if label == "timing":
            continue  # the legacy model has no durations output (400)
        fed.clear()
        resp = getattr(client, method)(
            {
                "speech": "/v1/audio/speech",
                "speech-stream": "/v1/audio/speech",
                "synthesize": "/synthesize",
            }[label],
            **kwargs,
        )
        assert resp.status_code == 200, (label, resp.text[:300])
        assert resp.content[:4] == b"RIFF", label
        assert fed and all(f.tolist() == [1] for f in fed), (label, fed)
