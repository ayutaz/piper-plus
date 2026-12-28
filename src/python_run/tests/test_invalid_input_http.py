"""The Python runtime HTTP server refuses invalid input as the shared cases say.

docs/spec/onnx-io-signature.toml ``[runtime_feed.http]`` (B-2 D10): an error
of the request's input (speaker_id, language / language_id,
speaker_embedding) is 400 and an error of the model (``piper-plus: output:
missing`` / ``wrong-dtype``) is 500; either way the response's ``error`` is
the one contract line. Input errors are found before the session runs.

The cases are the ``http_cases`` of
``tests/fixtures/onnx_io_kinds/invalid_input_cases.json`` whose
``applies_to`` names ``python_runtime_http`` (expectations made from the
training-side canonical). Each case loads ``<model>.onnx`` with
``<model>.onnx.json`` through ``PiperVoice.load`` and drives the real
``create_app`` routes: ``POST /``, ``POST /?streaming=true`` and
``POST /api/phoneme-timing``. The G2P is replaced by symbols of the
fixture's ``phoneme_id_map`` (the feed under test starts after it); the
session runs for real and ``InferenceSession.run`` is watched.

A config.json error is not a request's: the server does not start
(``[config_file.wrong_dtype]``, one stderr line and exit 1, as
``python -m piper_plus``). ``test_http_server_refuses_a_wrong_config`` runs
the server's ``main`` with a ``config_text`` of the shared ``cases``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES_FILE = FIXTURE_DIR / "invalid_input_cases.json"
RUNTIME = "python_runtime_http"

pytestmark = pytest.mark.skipif(
    not CASES_FILE.exists(), reason=f"fixture not available at {CASES_FILE}"
)


def _load_fixture() -> dict:
    if not CASES_FILE.exists():
        return {"cases": [], "http_cases": []}
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


FIXTURE = _load_fixture()
CASES = [c for c in FIXTURE["http_cases"] if RUNTIME in c["applies_to"]]
# Shared config.json cases the server's start is run with: not JSON,
# wrong-dtype, out-of-range, and a neighbour that starts (a null audio is
# 22050 Hz).
STARTUP_CASE_IDS = (
    "config-invalid-json",
    "config-num-speakers-string",
    "config-sample-rate-zero",
    "config-audio-null",
)
STARTUP_CASES = [
    c
    for c in FIXTURE["cases"]
    if c["id"] in STARTUP_CASE_IDS and "python_runtime" in c["applies_to"]
]
ROUTES = ["root", "root-streaming", "phoneme-timing"]
TEXT = "abcd"


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    # The warmup would run the session before the request ("no inference"
    # means no synthesis of the request); the cache is not under test.
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")


@pytest.fixture
def feed_spy(monkeypatch):
    """Every feed given to ``onnxruntime.InferenceSession.run``."""
    import onnxruntime

    calls: list[dict] = []
    real_run = onnxruntime.InferenceSession.run

    def run(self, output_names, input_feed, run_options=None):
        calls.append(dict(input_feed))
        return real_run(self, output_names, input_feed, run_options)

    monkeypatch.setattr(onnxruntime.InferenceSession, "run", run)
    return calls


def _client(case: dict) -> TestClient:
    from piper_plus.http_server import create_app
    from piper_plus.voice import PiperVoice

    model = FIXTURE_DIR / f"{case['model']}.onnx"
    voice = PiperVoice.load(model, config_path=FIXTURE_DIR / f"{model.name}.json")
    # The fixture's phoneme_id_map holds ASCII symbols only.
    voice.phonemize = lambda text, language_id=None: [["a", "b", "c", "d"]]
    return TestClient(create_app(voice, synthesize_args={}))


def _request(case: dict) -> tuple[dict, dict]:
    """The case's JSON body and query parameters."""
    body: dict = {"text": TEXT}
    params: dict = {}
    param, value = case["param"], case["value"]
    if param in ("speaker_id", "speaker_embedding"):
        body[param] = value
    elif param in ("language", "language_id"):
        params[param] = str(value)
    else:
        assert param is None, param
    return body, params


def _post(client: TestClient, route: str, body: dict, params: dict):
    if route == "root":
        return client.post("/", json=body, params=params)
    if route == "root-streaming":
        return client.post("/", json=body, params={**params, "streaming": "true"})
    return client.post("/api/phoneme-timing", json=body, params=params)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_invalid_input_http(case, route, feed_spy):
    expect = case["expect"]
    client = _client(case)
    body, params = _request(case)

    resp = _post(client, route, body, params)

    assert resp.status_code == expect["status"], resp.text
    assert resp.headers["content-type"].startswith("application/json"), resp.headers
    error = resp.json()["error"]
    assert error.startswith(expect["line_prefix"]), error
    assert "\n" not in error, error
    if expect["field"] != "output":
        # An input error stops the request before the session runs. The
        # model's output errors may be found after a run (the canonical
        # reads the outputs after it) or before (PiperVoice checks that an
        # "output" output is declared before running): either is allowed.
        assert feed_spy == [], "the request was synthesized"


def test_cases_cover_the_runtime():
    """The fixture names this runtime in http_cases (a guard against a
    fixture that silently drops it)."""
    assert len(CASES) >= 9, [c["id"] for c in CASES]


@pytest.mark.parametrize(
    "embedding",
    [
        pytest.param([True] * 192, id="bool-elements"),
        pytest.param([None] * 192, id="null-elements"),
        pytest.param(["0.5"] * 192, id="string-elements"),
        pytest.param([[0.0] * 192], id="nested"),
        pytest.param(123, id="number"),
        pytest.param({}, id="object"),
        pytest.param(
            __import__("base64").b64encode(np.full(192, np.nan, np.float32)).decode(),
            id="base64-nan",
        ),
        pytest.param("AAA=", id="base64-not-float32"),
    ],
)
def test_speaker_embedding_wrong_dtype_values(embedding, feed_spy):
    """The other JSON values the D1 rule refuses (the fixture's
    http-emb-string covers a string that is not base64)."""
    case = next(c for c in CASES if c["id"] == "http-emb-string")
    client = _client(case)
    resp = client.post("/", json={"text": TEXT, "speaker_embedding": embedding})
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"].startswith(case["expect"]["line_prefix"])
    assert feed_spy == []


def test_startup_cases_are_in_the_fixture():
    assert sorted(c["id"] for c in STARTUP_CASES) == sorted(STARTUP_CASE_IDS)


@pytest.mark.parametrize(
    "case", STARTUP_CASES, ids=[c["id"] for c in STARTUP_CASES]
)
def test_http_server_refuses_a_wrong_config(
    case, feed_spy, monkeypatch, tmp_path, capsys
):
    """``python -m piper_plus.http_server --config <wrong>``: the contract
    line ending with `` [<config path>]``, exit 1, and no server; the
    neighbour that loads starts the server."""
    import sys

    import piper_plus.http_server as http_server

    config = tmp_path / "config.json"
    config.write_text(case["config_text"], encoding="utf-8")
    model = FIXTURE_DIR / f"{case['model']}.onnx"
    served: list = []
    monkeypatch.setattr(
        http_server.uvicorn, "run", lambda app, **kwargs: served.append(app)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["piper_plus.http_server", "--model", str(model), "--config", str(config)],
    )
    expect = case["expect"]

    if expect["exit"] == 0:
        http_server.main()
        assert len(served) == 1, "the server did not start"
        assert feed_spy == []
        return

    with pytest.raises(SystemExit) as excinfo:
        http_server.main()
    assert excinfo.value.code == expect["exit"]
    lines = [
        x
        for x in capsys.readouterr().err.splitlines()
        if x.strip() and not x.startswith(("INFO:", "DEBUG:"))
    ]
    assert len(lines) == 1, lines
    assert lines[0].startswith(expect["line_prefix"]), lines
    if "keypath" in expect:
        assert lines == [f"{expect['line_prefix']} [{config}]"], lines
    assert served == [], "the server started"
    assert feed_spy == []
