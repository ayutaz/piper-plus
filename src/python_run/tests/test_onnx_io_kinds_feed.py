"""The Python runtime feeds every ONNX model kind as the graph declares it.

``docs/spec/onnx-io-signature.toml`` ``[runtime_feed]``: feed exactly the
inputs the graph declares (``sid`` / ``lid`` whenever declared, with the
caller's id or 0; ``speaker_embedding`` with the caller's embedding or zeros
of the graph width; ``speaker_embedding_mask`` only when declared), read the
outputs by name and raise ``piper-plus: output: wrong-dtype`` when the audio
output is not float32.

The cases and models come from the shared fixture
``tests/fixtures/onnx_io_kinds/cases.json``. Every entry point is driven
with the real ONNX session: ``PiperVoice`` (``synthesize_ids_to_raw``,
``synthesize_with_timing`` through the stream path), ``PiperPlus``
(``synthesize_ids`` and ``synthesize``, whose inference is
``piper_plus.api.engine``), the CLI ``--json-input`` and the HTTP server.

The fixture models and configs are read in place (the optimized-graph
cache is disabled so nothing is written next to them). Only the test of a
config that says ``num_speakers: 1`` for a graph with ``sid`` writes its own
config.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES_FILE = FIXTURE_DIR / "cases.json"
WRONG_DTYPE = "piper-plus: output: wrong-dtype"

pytestmark = pytest.mark.skipif(
    not CASES_FILE.exists(), reason=f"fixture not available at {CASES_FILE}"
)


def _load_cases() -> dict:
    if not CASES_FILE.exists():
        return {"cases": [], "phoneme_ids": []}
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


FIXTURE = _load_cases()
CASES = {case["name"]: case for case in FIXTURE["cases"]}
PHONEME_IDS: list[int] = FIXTURE["phoneme_ids"]
CASE_NAMES = sorted(CASES)
EMBEDDING_CASES = sorted(
    name for name, case in CASES.items() if case["speaker_embedding_dim"]
)


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    # The optimized-graph cache would write next to the fixture model; the
    # warmup is covered by its own tests below.
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")


def _fixture_paths(name: str) -> tuple[Path, Path]:
    case = CASES[name]
    return REPO_ROOT / case["model"], REPO_ROOT / case["config"]


def _embedding(case: dict) -> np.ndarray:
    dim = case["speaker_embedding_dim"]
    rng = np.random.default_rng(1442)
    emb = rng.standard_normal(dim).astype(np.float32)
    return emb / np.linalg.norm(emb)


def _load_voice(name: str, config_path: Path | None = None):
    from piper_plus.voice import PiperVoice

    model, config = _fixture_paths(name)
    return PiperVoice.load(model, config_path=config_path or config)


def _load_piper_plus(name: str):
    from piper_plus.api import PiperPlus

    model, config = _fixture_paths(name)
    return PiperPlus(str(model), config=str(config), device="cpu", download=False)


def _expect_audio_or_dtype_error(case: dict, call) -> None:
    if case["expect"] == "error":
        with pytest.raises(ValueError, match=f"^{WRONG_DTYPE}"):
            call()
        return
    audio = call()
    assert len(audio) > 0, case["name"]


# ---------------------------------------------------------------------------
# PiperVoice (public synthesis API)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_ids_without_speaker_or_language(name):
    """No speaker id, no language, no embedding: every declared input is fed."""
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_dtype_error(
        case, lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS))
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_ids_with_fixture_language(name):
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_dtype_error(
        case,
        lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), language_id=case["language_id"]
        ),
    )


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_voice_ids_with_embedding_of_graph_width(name):
    """The caller's embedding (graph width) goes in; sid / mask as declared."""
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_dtype_error(
        case,
        lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), speaker_embedding=_embedding(case)
        ),
    )


def test_voice_feeds_sid_when_config_says_single_speaker(tmp_path):
    """``sid`` follows the graph, not ``num_speakers`` of the config."""
    _, fixture_config = _fixture_paths("fixture-426-sid-mask")
    config = json.loads(fixture_config.read_text(encoding="utf-8"))
    config.update(num_speakers=1, speaker_id_map={})
    config_path = tmp_path / "single-speaker.onnx.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    voice = _load_voice("fixture-426-sid-mask", config_path=config_path)
    assert len(voice.synthesize_ids_to_raw(list(PHONEME_IDS))) > 0
    case = CASES["fixture-426-sid-mask"]
    assert (
        len(
            voice.synthesize_ids_to_raw(
                list(PHONEME_IDS), speaker_embedding=_embedding(case)
            )
        )
        > 0
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_stream_path(name):
    """The text paths (timing and per-sentence streaming) run the same feed."""
    case = CASES[name]
    voice = _load_voice(name)
    voice.phonemize = lambda text, language_id=None: [["a", "b", "c", "d"]]

    _expect_audio_or_dtype_error(case, lambda: voice.synthesize_with_timing("abcd")[0])
    _expect_audio_or_dtype_error(
        case, lambda: b"".join(voice.synthesize_stream_raw("abcd"))
    )


def _assert_warmup_ran(caplog, case: dict) -> None:
    """Audio kinds warm up cleanly; a non-float32 audio output is logged as a
    non-fatal warmup failure with the synthesis error (the load goes on and
    the first synthesis raises it, as in the C# / Go / WASM warmups)."""
    if case["expect"] == "audio":
        assert "Warmup completed" in caplog.text, caplog.text
        assert "Warmup failed" not in caplog.text, caplog.text
    else:
        assert "Warmup completed" not in caplog.text, caplog.text
        assert f"Warmup failed (non-fatal): {WRONG_DTYPE}" in caplog.text, caplog.text


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_load_with_warmup(name, monkeypatch, caplog):
    """``PiperVoice.load`` warmup feeds every declared input, then synthesis.

    An FP16 model loads (the warmup logs ``wrong-dtype`` as a non-fatal
    failure, no misread, no crash) and the first synthesis raises it. On CPU
    with ``piper_train`` installed the load uses the shared
    ``piper_train.ort_utils`` warmup, else the inline one (next test).
    """
    import logging

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    voice = _load_voice(name)
    _assert_warmup_ran(caplog, CASES[name])
    _expect_audio_or_dtype_error(
        CASES[name], lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS))
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_inline_warmup(name, monkeypatch, caplog):
    """The inline warmup (CUDA / no ``piper_train``) on the same graphs."""
    import logging

    import piper_plus.voice as voice_module
    from piper_plus.config import PiperConfig

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    model, config = _fixture_paths(name)
    session = voice_module._load_session_inline(model, use_cuda=False)
    voice_module._warmup_session(session)
    _assert_warmup_ran(caplog, CASES[name])
    voice = voice_module.PiperVoice(
        session=session,
        config=PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8"))),
    )
    _expect_audio_or_dtype_error(
        CASES[name], lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS))
    )


# ---------------------------------------------------------------------------
# PiperPlus (piper_plus.api) — synthesize_ids and the engine path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_ids(name):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _expect_audio_or_dtype_error(
        case, lambda: tts.synthesize_ids(list(PHONEME_IDS)).audio
    )


def _patch_phonemize(tts) -> None:
    # The fixture's phoneme_id_map holds ASCII symbols only; the feed under
    # test starts after the G2P, so hand the engine the fixture's IDs.
    tts._phonemize = lambda text, language=None: (list(PHONEME_IDS), None, None)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_without_embedding(name):
    """Engine path: no embedding, no language (mask only when declared)."""
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_dtype_error(case, lambda: tts.synthesize("abcd").audio)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_with_fixture_language(name):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_dtype_error(
        case, lambda: tts.synthesize("abcd", language=case["language"]).audio
    )


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_piper_plus_synthesize_with_embedding(name):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_dtype_error(
        case,
        lambda: tts.synthesize("abcd", speaker_embedding=_embedding(case)).audio,
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_engine_synthesize_without_language_id(name):
    """``engine.synthesize`` with ``language_id=None`` still feeds ``lid``."""
    from piper_plus.api.engine import synthesize

    case = CASES[name]
    tts = _load_piper_plus(name)
    _expect_audio_or_dtype_error(
        case,
        lambda: synthesize(
            tts._session, list(PHONEME_IDS), config=tts.config, language_id=None
        ),
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_engine_synthesize_float(name):
    from piper_plus.api.engine import synthesize_float

    case = CASES[name]
    tts = _load_piper_plus(name)
    _expect_audio_or_dtype_error(
        case,
        lambda: synthesize_float(tts._session, list(PHONEME_IDS), config=tts.config),
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_load_with_warmup(name, monkeypatch, caplog):
    """``PiperPlus`` (engine warmup) loads every kind, FP16 included."""
    import logging

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    tts = _load_piper_plus(name)
    _assert_warmup_ran(caplog, CASES[name])
    _expect_audio_or_dtype_error(
        CASES[name], lambda: tts.synthesize_ids(list(PHONEME_IDS)).audio
    )


# ---------------------------------------------------------------------------
# CLI --json-input
# ---------------------------------------------------------------------------


def _run_cli(model: Path, config: Path, lines: list[dict], out: Path):
    env_args = [
        sys.executable,
        "-m",
        "piper_plus",
        "--model",
        str(model),
        "--config",
        str(config),
        "--json-input",
        "--output_file",
        str(out),
    ]
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_CACHE"] = "1"
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    return subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        env_args,
        input="".join(json.dumps(line) + "\n" for line in lines),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_cli_json_input(name, tmp_path):
    case = CASES[name]
    model, config = _fixture_paths(name)
    line: dict = {"phoneme_ids": PHONEME_IDS}
    if case["speaker_embedding_dim"]:
        line["speaker_embedding"] = _embedding(case).tolist()
    out = tmp_path / "out.wav"
    proc = _run_cli(model, config, [line], out)
    if case["expect"] == "error":
        assert proc.returncode != 0
        assert WRONG_DTYPE in proc.stderr, proc.stderr
        return
    assert proc.returncode == 0, proc.stderr
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() > 0


ERROR_CASE_NAMES = sorted(
    name for name, case in CASES.items() if case["expect"] == "error"
)


@pytest.mark.parametrize("warmup", [False, True], ids=["no-warmup", "warmup"])
@pytest.mark.parametrize(
    "mode",
    [
        "text-output-file",
        "json-input-output-file",
        "output-raw",
        "streaming",
        "output-timing",
        "output-dir-timing",
    ],
)
@pytest.mark.parametrize("name", ERROR_CASE_NAMES)
def test_cli_wrong_dtype_is_one_stderr_line(name, mode, warmup, tmp_path):
    """A non-float32 audio output ends the CLI like the other runtimes' CLIs:
    the ``piper-plus: output: wrong-dtype ...`` line on stderr, no traceback,
    exit status 1."""
    model, config = _fixture_paths(name)
    argv = [
        sys.executable,
        "-m",
        "piper_plus",
        "--model",
        str(model),
        "--config",
        str(config),
    ]
    stdin = ""
    if mode == "text-output-file":
        argv += ["--output_file", str(tmp_path / "out.wav"), "abcd"]
    elif mode == "json-input-output-file":
        argv += ["--json-input", "--output_file", str(tmp_path / "out.wav")]
        stdin = json.dumps({"phoneme_ids": PHONEME_IDS}) + "\n"
    elif mode == "output-timing":
        argv += [
            "--output_file",
            str(tmp_path / "out.wav"),
            "--output-timing",
            str(tmp_path / "out.json"),
            "abcd",
        ]
    elif mode == "output-dir-timing":
        argv += [
            "--output-dir",
            str(tmp_path / "out"),
            "--output-timing",
            str(tmp_path / "out.json"),
            "abcd",
        ]
    elif mode == "output-raw":
        argv += ["--output-raw", "abcd"]
    else:
        argv += ["--streaming", "abcd"]
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_CACHE"] = "1"
    if warmup:
        env.pop("PIPER_PLUS_DISABLE_WARMUP", None)
    else:
        env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        argv,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )
    assert proc.returncode == 1, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    error_lines = [
        line for line in proc.stderr.splitlines() if line.startswith(WRONG_DTYPE)
    ]
    assert len(error_lines) == 1, proc.stderr
    assert error_lines[0].endswith("is float16, expected float32"), proc.stderr


# ---------------------------------------------------------------------------
# HTTP server: the embedding width is the graph's
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_http_accepts_embedding_of_graph_width(name):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app

    case = CASES[name]
    voice = _load_voice(name)
    voice.phonemize = lambda text, language_id=None: [["a", "b", "c", "d"]]
    client = TestClient(create_app(voice, synthesize_args={}))
    dim = case["speaker_embedding_dim"]

    resp = client.post(
        "/", json={"text": "abcd", "speaker_embedding": _embedding(case).tolist()}
    )
    if case["expect"] == "error":
        # The embedding is accepted (not a 400); the synthesis then refuses
        # the FP16 audio output as a server error.
        assert resp.status_code == 500, resp.text
    else:
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("audio/wav")

    wrong = dim + 64
    resp = client.post("/", json={"text": "abcd", "speaker_embedding": [0.0] * wrong})
    assert resp.status_code == 400
    assert str(dim) in resp.json()["error"]
