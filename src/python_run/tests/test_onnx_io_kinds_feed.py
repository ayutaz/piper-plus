"""The Python runtime feeds every ONNX model kind as the graph declares it.

``docs/spec/onnx-io-signature.toml`` ``[runtime_feed]``: feed exactly the
inputs the graph declares (``sid`` / ``lid`` whenever declared, with the
caller's id or 0, whatever the config says; ``speaker_embedding`` with the
caller's embedding or zeros of the width resolved when the voice loads: the
graph's static width, else config.json's ``speaker_embedding_dim``, else the
load fails with ``piper-plus: speaker_embedding: dim-unknown``;
``speaker_embedding_mask`` only when declared, 1 / 0), read the outputs by
name (``piper-plus: output: missing`` without an ``output`` output,
``piper-plus: output: wrong-dtype`` for a non-float32 audio output), treat a
non-float32 ``durations`` output as absent with a ``piper-plus: durations:
wrong-dtype`` warning, and refuse a caller embedding of another width with
``piper-plus: speaker_embedding: wrong-dim`` before the session runs.

The cases, models and the values to feed (``expected_feed``, computed by the
training-side ``piper_train.ort_utils.build_conditioning_feed``) come from
the shared fixture ``tests/fixtures/onnx_io_kinds/cases.json``. Every entry
point is driven with the real ONNX session: ``PiperVoice``
(``synthesize_ids_to_raw``, ``synthesize_with_timing``,
``synthesize_stream_raw``, the warmup), ``PiperPlus`` (``synthesize_ids``,
``synthesize``, ``synthesize_stream``, whose inference is
``piper_plus.api.engine``), the CLI (``--json-input``, text, ``--streaming``)
and the HTTP server. The values fed are read by wrapping
``onnxruntime.InferenceSession.run`` (the real run still happens).

The fixture models and configs are read in place (the optimized-graph
cache is disabled so nothing is written next to them).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES_FILE = FIXTURE_DIR / "cases.json"

pytestmark = pytest.mark.skipif(
    not CASES_FILE.exists(), reason=f"fixture not available at {CASES_FILE}"
)


def _load_cases() -> dict:
    if not CASES_FILE.exists():
        return {"cases": [], "phoneme_ids": [], "errors": {}, "warnings": {}}
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


FIXTURE = _load_cases()
CASES = {case["name"]: case for case in FIXTURE["cases"]}
PHONEME_IDS: list[int] = FIXTURE["phoneme_ids"]
ERRORS: dict[str, str] = FIXTURE.get("errors", {})
WARNINGS: dict[str, str] = FIXTURE.get("warnings", {})
WRONG_DIM = ERRORS.get(
    "speaker-embedding-wrong-dim", "piper-plus: speaker_embedding: wrong-dim"
)
# Cases that load and synthesize (audio, or a synthesis error); the
# ``load-error`` cases fail when the voice loads and have their own tests.
CASE_NAMES = sorted(n for n, c in CASES.items() if c["expect"] in ("audio", "error"))
LOAD_ERROR_CASE_NAMES = sorted(
    n for n, c in CASES.items() if c["expect"] == "load-error"
)
DIM_UNKNOWN = ERRORS.get(
    "speaker-embedding-dim-unknown", "piper-plus: speaker_embedding: dim-unknown"
)
AUDIO_CASE_NAMES = sorted(n for n, c in CASES.items() if c["expect"] == "audio")
ERROR_CASE_NAMES = sorted(n for n, c in CASES.items() if c["expect"] == "error")
EMBEDDING_CASES = sorted(
    name
    for name, case in CASES.items()
    if case.get("speaker_embedding_width") and case["expect"] != "load-error"
)
WARNING_CASE_NAMES = sorted(n for n, c in CASES.items() if c.get("warning"))
# hop_size of the fixture configs: real audio of PHONEME_IDS is thousands
# of samples, the durations output a few dozen values.
MIN_AUDIO_SAMPLES = 256
# Inputs whose values [runtime_feed] decides (expected_feed lists them).
CONDITIONING_INPUTS = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")
# (case, scenario) pairs for the audio cases: default / with_embedding /
# with_speaker_id_1 as cases.json lists them.
FEED_SCENARIOS = [
    (name, scenario)
    for name in AUDIO_CASE_NAMES
    for scenario in CASES[name].get("expected_feed", {})
]


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    # The optimized-graph cache would write next to the fixture model; the
    # warmup is covered by its own tests below.
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")


@pytest.fixture
def feed_spy(monkeypatch):
    """Every feed given to ``onnxruntime.InferenceSession.run`` (copied)."""
    import onnxruntime

    calls: list[dict[str, np.ndarray]] = []
    real_run = onnxruntime.InferenceSession.run

    def run(self, output_names, input_feed, run_options=None):
        calls.append({k: np.array(v, copy=True) for k, v in input_feed.items()})
        return real_run(self, output_names, input_feed, run_options)

    monkeypatch.setattr(onnxruntime.InferenceSession, "run", run)
    return calls


def _fixture_paths(name: str) -> tuple[Path, Path]:
    case = CASES[name]
    return REPO_ROOT / case["model"], REPO_ROOT / case["config"]


def _caller_embedding(case: dict) -> np.ndarray:
    """cases.json ``caller_embedding``: 1/sqrt(width) in every element."""
    width = case["speaker_embedding_width"]
    return np.full(width, 1.0 / np.sqrt(width), dtype=np.float32)


def _wrong_dim_embedding(case: dict) -> np.ndarray:
    width = case["wrong_dim_width"]
    return np.full(width, 1.0 / np.sqrt(width), dtype=np.float32)


def _language_id(case: dict) -> int | None:
    """The language id to pass (``expected_feed`` assumes it; None if the
    case has no language)."""
    return case["language_id"] if case["language"] is not None else None


def _load_voice(name: str, config_path: Path | None = None):
    from piper_plus.voice import PiperVoice

    model, config = _fixture_paths(name)
    return PiperVoice.load(model, config_path=config_path or config)


def _load_piper_plus(name: str):
    from piper_plus.api import PiperPlus

    model, config = _fixture_paths(name)
    return PiperPlus(str(model), config=str(config), device="cpu", download=False)


def _error_pattern(case: dict) -> str:
    return "^" + re.escape(ERRORS[case["error"]])


def _expect_audio_or_error(case: dict, call, caplog=None) -> None:
    """The case's outcome: audio (and its warning, if any) or its error."""
    if case["expect"] == "error":
        with pytest.raises(ValueError, match=_error_pattern(case)):
            call()
        return
    audio = call()
    # More than one hop (256 samples): the durations output (one value per
    # phoneme id) read as the audio, as an index-based read of
    # reversed-output-order would, is far shorter.
    samples = len(audio) // 2 if isinstance(audio, bytes) else np.asarray(audio).size
    assert samples > MIN_AUDIO_SAMPLES, (case["name"], samples)
    if caplog is not None and case.get("warning"):
        assert WARNINGS[case["warning"]] in caplog.text, caplog.text


def _expected_value(spec: dict) -> np.ndarray:
    if "fill" in spec:
        return np.full(spec["shape"], spec["fill"], dtype=spec["dtype"])
    return np.array(spec["values"], dtype=spec["dtype"]).reshape(spec["shape"])


def _assert_feed(
    fed: dict[str, np.ndarray],
    case: dict,
    scenario: str,
    *,
    lid: int | None = None,
) -> None:
    """*fed* holds exactly the graph's inputs, with the ``expected_feed``
    dtype, shape and values of *scenario* (``lid`` overridden for the
    warmup, which has no language)."""
    assert set(fed) == set(case["inputs"]), (case["name"], sorted(fed))
    expected = case["expected_feed"][scenario]
    for name in CONDITIONING_INPUTS:
        if name not in expected:
            assert name not in fed, (case["name"], scenario, name)
            continue
        spec = expected[name]
        got = fed[name]
        where = (case["name"], scenario, name)
        assert got.dtype == np.dtype(spec["dtype"]), where
        assert list(got.shape) == spec["shape"], (where, got.shape)
        want = _expected_value(spec)
        if name == "lid" and lid is not None:
            want = np.full(spec["shape"], lid, dtype=spec["dtype"])
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=0, err_msg=str(where))


def _assert_all_feeds(calls, case: dict, scenario: str, **kwargs) -> None:
    assert calls, f"{case['name']}: the session never ran"
    for fed in calls:
        _assert_feed(fed, case, scenario, **kwargs)


def _scenario_args(case: dict, scenario: str) -> dict:
    """speaker_id / speaker_embedding of a scenario (language passed as the
    case gives it)."""
    if scenario == "with_embedding":
        return {"speaker_embedding": _caller_embedding(case)}
    if scenario == "with_speaker_id_1":
        return {"speaker_id": 1}
    return {}


def _fake_phonemize(voice) -> None:
    # The fixture's phoneme_id_map holds ASCII symbols only; the feed under
    # test starts after the G2P.
    voice.phonemize = lambda text, language_id=None: [["a", "b", "c", "d"]]


def _patch_phonemize(tts) -> None:
    # Hand the engine the fixture's IDs (the feed starts after the G2P).
    tts._phonemize = lambda text, language=None: (list(PHONEME_IDS), None, None)


# ---------------------------------------------------------------------------
# PiperVoice (public synthesis API)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_ids_without_speaker_or_language(name, caplog):
    """No speaker id, no language, no embedding: every declared input is fed."""
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_error(
        case, lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS)), caplog
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_ids_with_fixture_language(name, caplog):
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_error(
        case,
        lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), language_id=_language_id(case)
        ),
        caplog,
    )


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_voice_ids_with_embedding_of_graph_width(name, caplog):
    """The caller's embedding (graph width, 192 when symbolic) goes in."""
    case = CASES[name]
    voice = _load_voice(name)
    _expect_audio_or_error(
        case,
        lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), speaker_embedding=_caller_embedding(case)
        ),
        caplog,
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
                list(PHONEME_IDS), speaker_embedding=_caller_embedding(case)
            )
        )
        > 0
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_stream_path(name, caplog):
    """The text paths (timing and per-sentence streaming) run the same feed."""
    case = CASES[name]
    voice = _load_voice(name)
    _fake_phonemize(voice)

    _expect_audio_or_error(
        case, lambda: voice.synthesize_with_timing("abcd")[0], caplog
    )
    _expect_audio_or_error(
        case, lambda: b"".join(voice.synthesize_stream_raw("abcd")), caplog
    )


def _assert_warmup_ran(caplog, case: dict) -> None:
    """Audio kinds warm up cleanly; a missing or non-float32 audio output is
    logged as a non-fatal warmup failure with the synthesis error (the load
    goes on and the first synthesis raises it, as in the C# / Go / WASM
    warmups)."""
    if case["expect"] == "audio":
        assert "Warmup completed" in caplog.text, caplog.text
        assert "Warmup failed" not in caplog.text, caplog.text
    else:
        assert "Warmup completed" not in caplog.text, caplog.text
        assert f"Warmup failed (non-fatal): {ERRORS[case['error']]}" in caplog.text, (
            caplog.text
        )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_load_with_warmup(name, monkeypatch, caplog):
    """``PiperVoice.load`` warmup feeds every declared input, then synthesis.

    An FP16 model or one without an ``output`` output loads (the warmup
    logs the error as a non-fatal failure, no misread, no crash) and the
    first synthesis raises it. On CPU with ``piper_train`` installed the
    load uses the shared ``piper_train.ort_utils`` warmup, else the inline
    one (next test).
    """
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    voice = _load_voice(name)
    _assert_warmup_ran(caplog, CASES[name])
    _expect_audio_or_error(
        CASES[name], lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS))
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_voice_inline_warmup(name, monkeypatch, caplog):
    """The inline warmup (CUDA / no ``piper_train``) on the same graphs."""
    import piper_plus.voice as voice_module
    from piper_plus.config import PiperConfig

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    model, config = _fixture_paths(name)
    session = voice_module._load_session_inline(model, use_cuda=False)
    # The width PiperVoice.load resolves (graph, else config) and hands on.
    voice_module._warmup_session(
        session, speaker_embedding_dim=CASES[name].get("speaker_embedding_width")
    )
    _assert_warmup_ran(caplog, CASES[name])
    assert WARNINGS["durations-dtype"] not in caplog.text, caplog.text
    voice = voice_module.PiperVoice(
        session=session,
        config=PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8"))),
    )
    _expect_audio_or_error(
        CASES[name], lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS))
    )


# ---------------------------------------------------------------------------
# PiperPlus (piper_plus.api) — synthesize_ids and the engine path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_ids(name, caplog):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _expect_audio_or_error(
        case, lambda: tts.synthesize_ids(list(PHONEME_IDS)).audio, caplog
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_without_embedding(name, caplog):
    """Engine path: no embedding, no language (mask only when declared)."""
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_error(case, lambda: tts.synthesize("abcd").audio, caplog)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_with_fixture_language(name, caplog):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_error(
        case, lambda: tts.synthesize("abcd", language=case["language"]).audio, caplog
    )


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_piper_plus_synthesize_with_embedding(name, caplog):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_error(
        case,
        lambda: tts.synthesize("abcd", speaker_embedding=_caller_embedding(case)).audio,
        caplog,
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_synthesize_stream(name, caplog):
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _expect_audio_or_error(
        case,
        lambda: np.concatenate(
            [chunk.audio for chunk in tts.synthesize_stream("abcd")]
        ),
        caplog,
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_engine_synthesize_without_language_id(name):
    """``engine.synthesize`` with ``language_id=None`` still feeds ``lid``."""
    from piper_plus.api.engine import synthesize

    case = CASES[name]
    tts = _load_piper_plus(name)
    _expect_audio_or_error(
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
    _expect_audio_or_error(
        case,
        lambda: synthesize_float(tts._session, list(PHONEME_IDS), config=tts.config),
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_piper_plus_load_with_warmup(name, monkeypatch, caplog):
    """``PiperPlus`` (engine warmup) loads every kind, FP16 included."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    caplog.set_level(logging.INFO)
    tts = _load_piper_plus(name)
    _assert_warmup_ran(caplog, CASES[name])
    _expect_audio_or_error(
        CASES[name], lambda: tts.synthesize_ids(list(PHONEME_IDS)).audio
    )


# ---------------------------------------------------------------------------
# The values fed (expected_feed), through every entry point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_voice_ids(name, scenario, feed_spy):
    case = CASES[name]
    voice = _load_voice(name)
    voice.synthesize_ids_to_raw(
        list(PHONEME_IDS),
        language_id=_language_id(case),
        **_scenario_args(case, scenario),
    )
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_voice_text_paths(name, scenario, feed_spy):
    """synthesize_with_timing and synthesize_stream_raw (text entry points)."""
    case = CASES[name]
    voice = _load_voice(name)
    _fake_phonemize(voice)
    args = {"language_id": _language_id(case), **_scenario_args(case, scenario)}
    voice.synthesize_with_timing("abcd", **args)
    b"".join(voice.synthesize_stream_raw("abcd", **args))
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_piper_plus(name, scenario, feed_spy):
    """synthesize_ids, synthesize and synthesize_stream (engine)."""
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    args = _scenario_args(case, scenario)
    tts.synthesize_ids(list(PHONEME_IDS), language_id=_language_id(case), **args)
    tts.synthesize("abcd", language=case["language"], **args)
    list(tts.synthesize_stream("abcd", language=case["language"], **args))
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_engine(name, scenario, feed_spy):
    """``engine.synthesize`` and ``engine.synthesize_float`` take the same
    speaker_id / language_id / speaker_embedding."""
    from piper_plus.api.engine import synthesize, synthesize_float

    case = CASES[name]
    tts = _load_piper_plus(name)
    args = {"language_id": _language_id(case), **_scenario_args(case, scenario)}
    synthesize(tts._session, list(PHONEME_IDS), config=tts.config, **args)
    synthesize_float(tts._session, list(PHONEME_IDS), config=tts.config, **args)
    assert len(feed_spy) == 2, len(feed_spy)
    _assert_all_feeds(feed_spy, case, scenario)


# Two text segments around a <break>: one inference per segment.
SSML_TEXT = '<speak>abc<break time="100ms"/>def</speak>'
SSML_SEGMENTS = 2


def _patch_ssml_phonemize(voice) -> None:
    # The SSML renderer (PiperVoice._render_ssml, also under PiperPlus)
    # phonemizes each segment with _phonemize_one_factory; hand it the
    # fixture's ASCII symbols (the feed under test starts after the G2P).
    # A language code reaches it as phonemizer_language (#1417).
    voice._phonemize_one_factory = lambda language_id=None, phonemizer_language=None: (
        lambda sentence, language_hint=None: ["a", "b", "c", "d"]
    )


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_piper_plus_ssml(name, scenario, feed_spy):
    """SSML through synthesize, synthesize_stream and synthesize_ssml: every
    segment's inference gets the scenario's feed (the caller's embedding
    with mask 1, not the zero fallback)."""
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_ssml_phonemize(tts._voice)
    args = _scenario_args(case, scenario)
    tts.synthesize(SSML_TEXT, language=case["language"], **args)
    assert len(feed_spy) == SSML_SEGMENTS, len(feed_spy)
    list(tts.synthesize_stream(SSML_TEXT, language=case["language"], **args))
    assert len(feed_spy) == 2 * SSML_SEGMENTS, len(feed_spy)
    tts.synthesize_ssml(SSML_TEXT, language=case["language"], **args)
    assert len(feed_spy) == 3 * SSML_SEGMENTS, len(feed_spy)
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_piper_plus_ssml_with_embedding(name, caplog):
    """SSML with the caller's embedding: audio, or the case's synthesis
    error (``output: wrong-dtype`` / ``missing``) as plain text gives."""
    case = CASES[name]
    tts = _load_piper_plus(name)
    _patch_ssml_phonemize(tts._voice)
    emb = _caller_embedding(case)
    _expect_audio_or_error(
        case, lambda: tts.synthesize(SSML_TEXT, speaker_embedding=emb).audio, caplog
    )
    _expect_audio_or_error(
        case,
        lambda: np.concatenate(
            [
                chunk.audio
                for chunk in tts.synthesize_stream(SSML_TEXT, speaker_embedding=emb)
            ]
        ),
        caplog,
    )


def _run_cli_in_process(monkeypatch, argv: list[str], stdin: str = "") -> int:
    """``python -m piper_plus`` in this process; returns the exit status."""
    from piper_plus.__main__ import main

    monkeypatch.setattr(sys, "argv", ["piper_plus", *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    try:
        main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _jsonl_line(case: dict, scenario: str) -> dict:
    line: dict = {"phoneme_ids": PHONEME_IDS}
    if _language_id(case) is not None:
        line["language_id"] = _language_id(case)
    if scenario == "with_embedding":
        line["speaker_embedding"] = _caller_embedding(case).tolist()
    elif scenario == "with_speaker_id_1":
        line["speaker_id"] = 1
    return line


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_cli_json_input(name, scenario, feed_spy, monkeypatch, tmp_path):
    case = CASES[name]
    model, config = _fixture_paths(name)
    out = tmp_path / "out.wav"
    status = _run_cli_in_process(
        monkeypatch,
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--json-input",
            "--output_file",
            str(out),
        ],
        json.dumps(_jsonl_line(case, scenario)) + "\n",
    )
    assert status == 0
    _assert_all_feeds(feed_spy, case, scenario)
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() > 0


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_cli_text(name, scenario, feed_spy, monkeypatch, tmp_path):
    """Text input with ``--speaker-embedding`` (.npy) / ``-s`` / ``--language``."""
    case = CASES[name]
    model, config = _fixture_paths(name)
    out = tmp_path / "out.wav"
    argv = ["--model", str(model), "--config", str(config), "--output_file", str(out)]
    if case["config_has_language_id_map"] and case["language"] is not None:
        argv += ["--language", case["language"]]
    if scenario == "with_embedding":
        npy = tmp_path / "embedding.npy"
        np.save(npy, _caller_embedding(case))
        argv += ["--speaker-embedding", str(npy)]
    elif scenario == "with_speaker_id_1":
        argv += ["-s", "1"]
    status = _run_cli_in_process(monkeypatch, [*argv, "abcd"])
    assert status == 0
    # The text CLI feeds the --language id (the case's id when the config
    # maps it; lid 0 when the config has no language_id_map).
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_cli_streaming_json_input(
    name, scenario, feed_spy, monkeypatch, capsysbinary
):
    case = CASES[name]
    model, config = _fixture_paths(name)
    status = _run_cli_in_process(
        monkeypatch,
        ["--model", str(model), "--config", str(config), "--streaming", "--json-input"],
        json.dumps(_jsonl_line(case, scenario)) + "\n",
    )
    assert status == 0
    assert len(capsysbinary.readouterr().out) > 0
    _assert_all_feeds(feed_spy, case, scenario)


@pytest.mark.parametrize(("name", "scenario"), FEED_SCENARIOS)
def test_feed_http(name, scenario, feed_spy):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app

    case = CASES[name]
    voice = _load_voice(name)
    _fake_phonemize(voice)
    client = TestClient(create_app(voice, synthesize_args={}))
    body: dict = {"text": "abcd"}
    if scenario == "with_embedding":
        body["speaker_embedding"] = _caller_embedding(case).tolist()
    elif scenario == "with_speaker_id_1":
        body["speaker_id"] = 1
    params = {}
    if _language_id(case) is not None:
        params["language_id"] = str(_language_id(case))
    resp = client.post("/", json=body, params=params)
    assert resp.status_code == 200, resp.text
    _assert_all_feeds(feed_spy, case, scenario)


WARMUP_FEED_CASES = sorted(
    n for n in CASE_NAMES if CASES[n].get("error") != "output-missing"
)


@pytest.mark.parametrize("name", WARMUP_FEED_CASES)
@pytest.mark.parametrize(
    "entry", ["voice-load", "voice-load-standalone", "inline", "piper-plus"]
)
def test_feed_warmup(name, entry, feed_spy, monkeypatch):
    """The warmup feeds sid / lid 0, the zero embedding of the graph width
    and mask 0 (when declared): ``expected_feed`` ``default`` with lid 0
    (the warmup has no language)."""
    import piper_plus.voice as voice_module

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    model, _ = _fixture_paths(name)
    if entry == "voice-load":
        _load_voice(name)
    elif entry == "voice-load-standalone":
        # No piper_train: PiperVoice.load uses the inline session + warmup.
        monkeypatch.setattr(voice_module, "_HAS_SHARED_ORT_UTILS", False)
        _load_voice(name)
    elif entry == "inline":
        voice_module._warmup_session(
            voice_module._load_session_inline(model, use_cuda=False),
            speaker_embedding_dim=CASES[name].get("speaker_embedding_width"),
        )
    else:
        _load_piper_plus(name)
    _assert_all_feeds(feed_spy, CASES[name], "default", lid=0)


# ---------------------------------------------------------------------------
# speaker_embedding of the wrong width: piper-plus: speaker_embedding: wrong-dim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_wrong_dim_public_api(name, feed_spy):
    """Every public API refuses it before the session runs."""
    from piper_plus.api.engine import synthesize, synthesize_float

    case = CASES[name]
    wrong = _wrong_dim_embedding(case)
    voice = _load_voice(name)
    _fake_phonemize(voice)
    _patch_ssml_phonemize(voice)
    tts = _load_piper_plus(name)
    _patch_phonemize(tts)
    _patch_ssml_phonemize(tts._voice)
    calls = [
        lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS), speaker_embedding=wrong),
        lambda: voice.synthesize_with_timing("abcd", speaker_embedding=wrong),
        lambda: b"".join(voice.synthesize_stream_raw("abcd", speaker_embedding=wrong)),
        lambda: voice.synthesize_with_timing(SSML_TEXT, speaker_embedding=wrong),
        lambda: b"".join(
            voice.synthesize_stream_raw(SSML_TEXT, speaker_embedding=wrong)
        ),
        lambda: tts.synthesize_ids(list(PHONEME_IDS), speaker_embedding=wrong),
        lambda: tts.synthesize("abcd", speaker_embedding=wrong),
        lambda: list(tts.synthesize_stream("abcd", speaker_embedding=wrong)),
        lambda: tts.synthesize(SSML_TEXT, speaker_embedding=wrong),
        lambda: list(tts.synthesize_stream(SSML_TEXT, speaker_embedding=wrong)),
        lambda: tts.synthesize_ssml(SSML_TEXT, speaker_embedding=wrong),
        lambda: synthesize(
            tts._session, list(PHONEME_IDS), config=tts.config, speaker_embedding=wrong
        ),
        lambda: synthesize_float(
            tts._session, list(PHONEME_IDS), config=tts.config, speaker_embedding=wrong
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="^" + re.escape(WRONG_DIM)):
            call()
    assert feed_spy == [], "the session ran with a wrong-width embedding"


def _cli_subprocess(argv: list[str], stdin: str = "", *, warmup: bool = False):
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_CACHE"] = "1"
    if warmup:
        env.pop("PIPER_PLUS_DISABLE_WARMUP", None)
    else:
        env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    return subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [sys.executable, "-m", "piper_plus", *argv],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )


def _assert_one_error_line(proc, prefix: str) -> str:
    assert proc.returncode == 1, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.startswith(prefix)]
    assert len(lines) == 1, proc.stderr
    return lines[0]


@pytest.mark.parametrize(
    "mode", ["json-input", "text", "streaming-json-input", "streaming-text"]
)
@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_wrong_dim_cli(name, mode, tmp_path):
    """The CLI (which does not fit the embedding to the model) refuses it
    with one ``piper-plus: speaker_embedding: wrong-dim`` line, exit 1 and
    no output file."""
    case = CASES[name]
    model, config = _fixture_paths(name)
    wrong = _wrong_dim_embedding(case)
    npy = tmp_path / "wrong.npy"
    np.save(npy, wrong)
    out = tmp_path / "out.wav"
    argv = ["--model", str(model), "--config", str(config)]
    stdin = ""
    line = (
        json.dumps({"phoneme_ids": PHONEME_IDS, "speaker_embedding": wrong.tolist()})
        + "\n"
    )
    if mode == "json-input":
        argv += ["--json-input", "--output_file", str(out)]
        stdin = line
    elif mode == "text":
        argv += ["--speaker-embedding", str(npy), "--output_file", str(out), "abcd"]
    elif mode == "streaming-json-input":
        argv += ["--streaming", "--json-input"]
        stdin = line
    else:
        argv += ["--streaming", "--speaker-embedding", str(npy), "abcd"]
    proc = _cli_subprocess(argv, stdin)
    _assert_one_error_line(proc, WRONG_DIM)
    assert not out.exists()


@pytest.mark.parametrize("name", EMBEDDING_CASES)
def test_wrong_dim_http(name):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app

    case = CASES[name]
    voice = _load_voice(name)
    _fake_phonemize(voice)
    client = TestClient(create_app(voice, synthesize_args={}))
    wrong = _wrong_dim_embedding(case).tolist()
    for path in ("/", "/api/phoneme-timing"):
        resp = client.post(path, json={"text": "abcd", "speaker_embedding": wrong})
        assert resp.status_code == 400, resp.text
        error = resp.json()["error"]
        assert error.startswith(WRONG_DIM), error
        assert str(case["speaker_embedding_width"]) in error


# ---------------------------------------------------------------------------
# durations that are not float32: warning, treated as absent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", WARNING_CASE_NAMES)
def test_non_float32_durations_are_absent(name, monkeypatch, caplog):
    """Audio is returned, there is no timing, no duration-based trim runs and
    the ``piper-plus: durations: wrong-dtype`` warning is logged."""
    import piper_plus.api.engine as engine_module
    import piper_plus.voice as voice_module

    case = CASES[name]
    assert case["durations"] == "absent"
    warning = WARNINGS[case["warning"]]

    def no_duration_trim(*_args, **_kwargs):
        raise AssertionError("a duration-based trim ran on absent durations")

    for module in (voice_module, engine_module):
        monkeypatch.setattr(module, "_trim_padding_by_durations", no_duration_trim)
        monkeypatch.setattr(module, "_trim_eos_region", no_duration_trim)

    voice = _load_voice(name)
    _fake_phonemize(voice)
    assert voice.has_duration_output is False

    caplog.clear()
    audio, timing = voice.synthesize_with_timing("abcd")
    assert len(audio) > 0
    assert timing is None
    assert warning in caplog.text, caplog.text

    caplog.clear()
    long_ids = [1] + [4, 5, 6, 7, 8, 9, 10] * 4 + [2]  # not padded: EOS trim path
    assert len(voice.synthesize_ids_to_raw(long_ids)) > 0
    assert warning in caplog.text, caplog.text

    tts = _load_piper_plus(name)
    caplog.clear()
    assert len(tts.synthesize_ids(list(PHONEME_IDS)).audio) > 0
    assert warning in caplog.text, caplog.text
    caplog.clear()
    assert len(tts.synthesize_ids(long_ids).audio) > 0
    assert warning in caplog.text, caplog.text


@pytest.mark.parametrize("name", WARNING_CASE_NAMES)
def test_non_float32_durations_cli(name, tmp_path):
    """The CLI writes the audio and logs the warning; with ``--output-timing``
    it writes the audio, makes no timing file, prints one ``piper-plus:
    durations: wrong-dtype`` line and exits 0 (durations treated as absent)."""
    case = CASES[name]
    model, config = _fixture_paths(name)
    out = tmp_path / "out.wav"
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--json-input",
            "--output_file",
            str(out),
        ],
        json.dumps({"phoneme_ids": PHONEME_IDS}) + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert WARNINGS[case["warning"]] in proc.stderr, proc.stderr
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() > 0

    _assert_timing_skipped(model, config, tmp_path, WARNINGS[case["warning"]])


DURATIONS_UNAVAILABLE_PREFIX = "piper-plus: durations: "


def _assert_timing_skipped(model, config, tmp_path, warning_prefix: str) -> None:
    """``--output-timing`` on a model whose durations are not usable: the
    audio is written, no timing file is made, one ``piper-plus: durations:``
    line is printed on stderr and the exit status is 0 (``--output-file``
    and ``--output-dir``)."""
    for mode in ("output-file", "output-dir"):
        wav = tmp_path / f"{mode}.wav"
        timing = tmp_path / f"{mode}.json"
        out_dir = tmp_path / f"{mode}-dir"
        target = ["--output_file", str(wav)]
        if mode == "output-dir":
            target = ["--output-dir", str(out_dir)]
        proc = _cli_subprocess(
            [
                "--model",
                str(model),
                "--config",
                str(config),
                *target,
                "--output-timing",
                str(timing),
                "abcd",
            ],
        )
        assert proc.returncode == 0, proc.stderr
        assert "Traceback" not in proc.stderr, proc.stderr
        # Exactly one line mentions the durations (no logging line besides
        # the CLI's own), in the shared form, naming the timing file.
        lines = _durations_lines(proc.stderr)
        assert len(lines) == 1, proc.stderr
        assert lines[0].startswith(warning_prefix), proc.stderr
        match = DURATIONS_LINE.match(lines[0])
        assert match, lines[0]
        want = timing if mode == "output-file" else tmp_path / f"{mode}_001.json"
        assert match.group("path") == str(want), lines[0]
        wavs = [wav] if mode == "output-file" else sorted(out_dir.glob("*.wav"))
        assert len(wavs) == 1, (mode, wavs)
        with wave.open(str(wavs[0]), "rb") as wf:
            assert wf.getnframes() > 0
        assert not timing.exists()
        assert not list(tmp_path.glob(f"{mode}_*.json"))


NO_DURATIONS_CASE_NAMES = sorted(
    n
    for n, c in CASES.items()
    if c["expect"] == "audio" and "durations" not in c["outputs"]
)


@pytest.mark.parametrize("name", NO_DURATIONS_CASE_NAMES)
def test_output_timing_without_durations_output(name, tmp_path):
    """A graph without a ``durations`` output: ``--output-timing`` writes the
    audio, no timing, one ``piper-plus: durations: missing`` line, exit 0."""
    model, config = _fixture_paths(name)
    _assert_timing_skipped(
        model, config, tmp_path, f"{DURATIONS_UNAVAILABLE_PREFIX}missing"
    )


# ---------------------------------------------------------------------------
# CLI --json-input
# ---------------------------------------------------------------------------


def _run_cli(model: Path, config: Path, lines: list[dict], out: Path):
    return _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--json-input",
            "--output_file",
            str(out),
        ],
        "".join(json.dumps(line) + "\n" for line in lines),
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_cli_json_input(name, tmp_path):
    case = CASES[name]
    model, config = _fixture_paths(name)
    line: dict = {"phoneme_ids": PHONEME_IDS}
    if case.get("speaker_embedding_width"):
        line["speaker_embedding"] = _caller_embedding(case).tolist()
    out = tmp_path / "out.wav"
    proc = _run_cli(model, config, [line], out)
    if case["expect"] == "error":
        _assert_one_error_line(proc, ERRORS[case["error"]])
        assert not out.exists()
        return
    assert proc.returncode == 0, proc.stderr
    with wave.open(str(out), "rb") as wf:
        assert wf.getnframes() > 0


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
    """A non-float32 or missing audio output ends the CLI like the other
    runtimes' CLIs: one ``piper-plus: output: ...`` line on stderr, no
    traceback, exit status 1, and no output file left behind (none created;
    an existing one, made in the warmup variant, is not truncated)."""
    case = CASES[name]
    prefix = ERRORS[case["error"]]
    model, config = _fixture_paths(name)
    out_wav = tmp_path / "out.wav"
    out_json = tmp_path / "out.json"
    out_dir = tmp_path / "out"
    previous = b"previous output"
    if warmup:
        out_wav.write_bytes(previous)
    argv = ["--model", str(model), "--config", str(config)]
    stdin = ""
    if mode == "text-output-file":
        argv += ["--output_file", str(out_wav), "abcd"]
    elif mode == "json-input-output-file":
        argv += ["--json-input", "--output_file", str(out_wav)]
        stdin = json.dumps({"phoneme_ids": PHONEME_IDS}) + "\n"
    elif mode == "output-timing":
        argv += [
            "--output_file",
            str(out_wav),
            "--output-timing",
            str(out_json),
            "abcd",
        ]
    elif mode == "output-dir-timing":
        argv += ["--output-dir", str(out_dir), "--output-timing", str(out_json), "abcd"]
    elif mode == "output-raw":
        argv += ["--output-raw", "abcd"]
    else:
        argv += ["--streaming", "abcd"]
    proc = _cli_subprocess(argv, stdin, warmup=warmup)
    line = _assert_one_error_line(proc, prefix)
    if case["error"] == "output-dtype":
        assert line.endswith("is float16, expected float32"), proc.stderr
    if warmup:
        assert out_wav.read_bytes() == previous
    else:
        assert not out_wav.exists()
    assert not out_json.exists()
    assert not list(out_dir.glob("*.wav")) if out_dir.exists() else True
    leftovers = [p.name for p in tmp_path.rglob("*.tmp")]
    assert leftovers == [], leftovers


# ---------------------------------------------------------------------------
# CLI: JSONL speaker_id / language_id ([runtime_feed.jsonl_ids])
# ---------------------------------------------------------------------------

JSONL_ID_CASES = [
    ("speaker_id", "1", "wrong-dtype"),
    ("speaker_id", 1.0, "wrong-dtype"),
    ("speaker_id", True, "wrong-dtype"),
    ("speaker_id", [1], "wrong-dtype"),
    ("speaker_id", -1, "out-of-range"),
    ("language_id", "1", "wrong-dtype"),
    ("language_id", 0.5, "wrong-dtype"),
    ("language_id", False, "wrong-dtype"),
    ("language_id", {"id": 1}, "wrong-dtype"),
    ("language_id", -2, "out-of-range"),
]


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
@pytest.mark.parametrize(("key", "value", "code"), JSONL_ID_CASES)
def test_cli_jsonl_id_types(
    key, value, code, streaming, tmp_path, monkeypatch, capsysbinary
):
    name = "fixture-426-sid-mask" if key == "speaker_id" else "multilingual-prosody"
    model, config = _fixture_paths(name)
    out = tmp_path / "out.wav"
    argv = ["--model", str(model), "--config", str(config), "--json-input"]
    argv += ["--streaming"] if streaming else ["--output_file", str(out)]
    line = {"phoneme_ids": PHONEME_IDS, key: value}
    status = _run_cli_in_process(monkeypatch, argv, json.dumps(line) + "\n")
    assert status == 1
    prefix = f"piper-plus: {key}: {code}"
    err_lines = [
        line
        for line in capsysbinary.readouterr()
        .err.decode("utf-8", "replace")
        .splitlines()
        if line.startswith(prefix)
    ]
    assert len(err_lines) == 1, err_lines
    assert not out.exists()


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
def test_cli_jsonl_null_ids_mean_not_given(
    streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """``null`` speaker_id / language_id are "not given": sid / lid 0."""
    case = CASES["sid-single-speaker-config"]
    model, config = _fixture_paths(case["name"])
    out = tmp_path / "out.wav"
    argv = ["--model", str(model), "--config", str(config), "--json-input"]
    argv += ["--streaming"] if streaming else ["--output_file", str(out)]
    line = {"phoneme_ids": PHONEME_IDS, "speaker_id": None, "language_id": None}
    assert _run_cli_in_process(monkeypatch, argv, json.dumps(line) + "\n") == 0
    _assert_all_feeds(feed_spy, case, "default")


# ---------------------------------------------------------------------------
# CLI: the language a line or --language names
# (docs/spec/cli-flag-contract.toml [language_resolution])
#
# A model with a language_id_map: an id the map lacks stops the run with one
# line before any inference. A model without a map and num_languages <= 1
# (lid-without-language-map): an explicit language (code or numeric id, from
# --language or a JSONL line) warns once and the graph's lid gets 0. A model
# without a map and num_languages N > 1 takes a line's id in [0, N) and stops
# on one outside it (every case: test_jsonl_language_id_cases.py).
# ---------------------------------------------------------------------------

NO_MAP_CASE = "lid-without-language-map"
MAP_CASE = "multilingual-prosody"
NO_MAP_WARNING = "has no language_id_map"


def _stderr_lines(capsysbinary) -> list[str]:
    err = capsysbinary.readouterr().err.decode("utf-8", "replace")
    return [line for line in err.splitlines() if line.strip()]


def _lids_fed(feed_spy) -> list[list[int]]:
    assert feed_spy, "the session never ran"
    return [fed["lid"].tolist() for fed in feed_spy]


def _jsonl_argv(name: str, streaming: bool, out_dir: Path, config=None) -> list[str]:
    model, fixture_config = _fixture_paths(name)
    argv = ["--model", str(model), "--config", str(config or fixture_config)]
    argv += ["--json-input"]
    argv += ["--streaming"] if streaming else ["--output-dir", str(out_dir)]
    return argv


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
@pytest.mark.parametrize("value", [1, 4])
def test_cli_jsonl_language_id_without_map_warns_and_feeds_lid_0(
    value, streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """Row A: lid-without-language-map with ``"language_id": 1`` (or 4, past
    the graph's emb_lang) warns once for the run and feeds lid 0."""
    line = json.dumps({"phoneme_ids": PHONEME_IDS, "language_id": value})
    status = _run_cli_in_process(
        monkeypatch,
        _jsonl_argv(NO_MAP_CASE, streaming, tmp_path / "out"),
        f"{line}\n{line}\n",
    )
    lines = _stderr_lines(capsysbinary)
    assert status == 0, lines
    warnings = [x for x in lines if NO_MAP_WARNING in x]
    assert len(warnings) == 1, lines
    assert f"'{value}'" in warnings[0]
    assert not any("Traceback" in x for x in lines), lines
    assert _lids_fed(feed_spy) == [[0], [0]]


@pytest.mark.parametrize("streaming", [False, True], ids=["text", "streaming"])
@pytest.mark.parametrize("language", ["en", "1"])
def test_cli_language_without_map_warns_and_feeds_lid_0(
    language, streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """Row B: ``--language en`` / ``--language 1`` on
    lid-without-language-map warns once and feeds lid 0."""
    model, config = _fixture_paths(NO_MAP_CASE)
    argv = ["--model", str(model), "--config", str(config), "--language", language]
    argv += ["--streaming"] if streaming else ["--output_file", str(tmp_path / "o.wav")]
    status = _run_cli_in_process(monkeypatch, [*argv, "abcd"])
    lines = _stderr_lines(capsysbinary)
    assert status == 0, lines
    warnings = [x for x in lines if NO_MAP_WARNING in x]
    assert len(warnings) == 1, lines
    assert set(map(tuple, _lids_fed(feed_spy))) == {(0,)}


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
def test_cli_jsonl_language_id_outside_the_map_stops_before_inference(
    streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """Row C: multilingual-prosody (``{ja: 0, en: 1}``) with
    ``"language_id": 4`` is one error line, a non-zero exit, no output and
    no inference."""
    out_dir = tmp_path / "out"
    line = json.dumps({"phoneme_ids": PHONEME_IDS, "language_id": 4})
    status = _run_cli_in_process(
        monkeypatch, _jsonl_argv(MAP_CASE, streaming, out_dir), line + "\n"
    )
    captured = capsysbinary.readouterr()
    lines = [x for x in captured.err.decode("utf-8", "replace").splitlines() if x]
    assert status == 1, lines
    errors = [x for x in lines if "language id 4 is not in this model's" in x]
    assert len(errors) == 1, lines
    assert "available: ja, en" in errors[0]
    assert not any("Traceback" in x for x in lines), lines
    assert feed_spy == []
    assert captured.out == b""
    assert not list(out_dir.glob("*.wav")) if out_dir.exists() else True


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
def test_cli_jsonl_language_id_in_the_map_is_fed(
    streaming, feed_spy, monkeypatch, tmp_path
):
    """Row D: multilingual-prosody with ``"language_id": 1`` feeds lid 1."""
    line = json.dumps({"phoneme_ids": PHONEME_IDS, "language_id": 1})
    status = _run_cli_in_process(
        monkeypatch, _jsonl_argv(MAP_CASE, streaming, tmp_path / "out"), line + "\n"
    )
    assert status == 0
    assert _lids_fed(feed_spy) == [[1]]


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
@pytest.mark.parametrize(
    ("value", "code"),
    [(v, c) for k, v, c in JSONL_ID_CASES if k == "language_id"]
    + [(-1, "out-of-range")],
)
def test_cli_jsonl_language_id_types_without_map(
    value, code, streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """Row E on lid-without-language-map: the [runtime_feed.jsonl_ids]
    codes come before the map-less warning (test_cli_jsonl_id_types covers
    multilingual-prosody)."""
    out_dir = tmp_path / "out"
    line = json.dumps({"phoneme_ids": PHONEME_IDS, "language_id": value})
    status = _run_cli_in_process(
        monkeypatch, _jsonl_argv(NO_MAP_CASE, streaming, out_dir), line + "\n"
    )
    lines = _stderr_lines(capsysbinary)
    assert status == 1, lines
    prefix = f"piper-plus: language_id: {code}"
    assert len([x for x in lines if x.startswith(prefix)]) == 1, lines
    assert not any(NO_MAP_WARNING in x for x in lines), lines
    assert feed_spy == []
    assert not list(out_dir.glob("*.wav")) if out_dir.exists() else True


@pytest.mark.parametrize("streaming", [False, True], ids=["json-input", "streaming"])
def test_cli_jsonl_language_id_without_map_and_many_languages_is_fed_in_range(
    streaming, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """No map but ``num_languages: 2``: a line's id in [0, 2) goes to the
    model with no warning."""
    _, fixture_config = _fixture_paths(NO_MAP_CASE)
    config = json.loads(fixture_config.read_text(encoding="utf-8"))
    config["num_languages"] = 2
    config_path = tmp_path / "two-languages.onnx.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    line = json.dumps({"phoneme_ids": PHONEME_IDS, "language_id": 1})
    status = _run_cli_in_process(
        monkeypatch,
        _jsonl_argv(NO_MAP_CASE, streaming, tmp_path / "out", config_path),
        line + "\n",
    )
    lines = _stderr_lines(capsysbinary)
    assert status == 0, lines
    assert not any(NO_MAP_WARNING in x for x in lines), lines
    assert _lids_fed(feed_spy) == [[1]]


def test_library_feeds_a_numeric_language_id_as_given(feed_spy):
    """Row G: the library's numeric ``language_id`` is not narrowed by the
    config (#1471): 4 reaches the graph and ORT refuses it."""
    voice = _load_voice(MAP_CASE)
    tts = _load_piper_plus(MAP_CASE)
    for call in (
        lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS), language_id=4),
        lambda: tts.synthesize_ids(list(PHONEME_IDS), language_id=4),
    ):
        with pytest.raises(Exception, match="emb_lang"):
            call()
    assert _lids_fed(feed_spy) == [[4], [4]]


def test_cli_bad_speaker_embedding_file_is_one_line(tmp_path):
    """``--speaker-embedding`` file errors are one ``piper-plus:`` line, no
    traceback, exit 1, no output: ``file-not-found`` for a missing file,
    ``unreadable`` for one that cannot be read as an embedding."""
    model, config = _fixture_paths("zero-shot-multilingual-prosody")
    int_npy = tmp_path / "int.npy"
    np.save(int_npy, np.arange(192, dtype=np.int32))
    not_npy = tmp_path / "text.npy"
    not_npy.write_text("not an npy file", encoding="utf-8")
    truncated = tmp_path / "truncated.npy"
    np.save(truncated, np.zeros(192, dtype=np.float32))
    truncated.write_bytes(truncated.read_bytes()[:-16])
    a_directory = tmp_path / "dir.npy"
    a_directory.mkdir()
    # No values: shape (0,) and a 2-D shape with a zero axis.
    empty = tmp_path / "empty.npy"
    np.save(empty, np.zeros(0, dtype=np.float32))
    empty_2d = tmp_path / "empty_2d.npy"
    np.save(empty_2d, np.zeros((0, 192), dtype=np.float32))
    out = tmp_path / "out.wav"
    for path, code in (
        (tmp_path / "missing.npy", "file-not-found"),
        (int_npy, "unreadable"),
        (not_npy, "unreadable"),
        (truncated, "unreadable"),
        (a_directory, "unreadable"),
        (empty, "unreadable"),
        (empty_2d, "unreadable"),
    ):
        for extra in ([], ["--streaming"]):
            argv = [
                "--model",
                str(model),
                "--config",
                str(config),
                "--speaker-embedding",
                str(path),
            ]
            argv += extra or ["--output_file", str(out)]
            proc = _cli_subprocess([*argv, "abcd"])
            _assert_one_error_line(proc, f"piper-plus: speaker_embedding: {code}")
            assert proc.stdout == "", (path, extra)
            assert not out.exists()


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
    _fake_phonemize(voice)
    client = TestClient(create_app(voice, synthesize_args={}))
    dim = case["speaker_embedding_width"]

    resp = client.post(
        "/",
        json={"text": "abcd", "speaker_embedding": _caller_embedding(case).tolist()},
    )
    if case["expect"] == "error":
        # The embedding is accepted (not a 400); the synthesis then refuses
        # the model's audio output as a server error.
        assert resp.status_code == 500, resp.text
    else:
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("audio/wav")

    wrong = dim + 64
    resp = client.post("/", json={"text": "abcd", "speaker_embedding": [0.0] * wrong})
    assert resp.status_code == 400
    assert str(dim) in resp.json()["error"]
    assert resp.json()["error"].startswith(WRONG_DIM)


# ---------------------------------------------------------------------------
# The config never stops a model from loading ([runtime_feed] config_gates_load)
# ---------------------------------------------------------------------------

STRIPPED_KEYS = (
    "num_speakers",
    "speaker_id_map",
    "num_languages",
    "language_id_map",
    "language",
)


@pytest.mark.parametrize(
    "name", ["sid-single-speaker-config", "lid-without-language-map"]
)
def test_config_without_speaker_or_language_keys_loads(
    name, feed_spy, monkeypatch, tmp_path
):
    """A config with none of num_speakers / speaker_id_map / num_languages /
    language_id_map / language loads in PiperVoice, PiperPlus and the CLI,
    and sid / lid are fed 0 (``expected_feed`` ``default``)."""
    from piper_plus.api import PiperPlus
    from piper_plus.voice import PiperVoice

    case = CASES[name]
    model, fixture_config = _fixture_paths(name)
    config = json.loads(fixture_config.read_text(encoding="utf-8"))
    for key in STRIPPED_KEYS:
        config.pop(key, None)
    config_path = tmp_path / "stripped.onnx.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    voice = PiperVoice.load(model, config_path=config_path)
    assert len(voice.synthesize_ids_to_raw(list(PHONEME_IDS))) > 0
    tts = PiperPlus(str(model), config=str(config_path), device="cpu", download=False)
    assert len(tts.synthesize_ids(list(PHONEME_IDS)).audio) > 0
    out = tmp_path / "out.wav"
    status = _run_cli_in_process(
        monkeypatch,
        [
            "--model",
            str(model),
            "--config",
            str(config_path),
            "--json-input",
            "--output_file",
            str(out),
        ],
        json.dumps({"phoneme_ids": PHONEME_IDS}) + "\n",
    )
    assert status == 0
    assert out.stat().st_size > 44
    want = dict(case)
    if "lid" in want["expected_feed"]["default"]:
        _assert_all_feeds(feed_spy, want, "default", lid=0)
    else:
        _assert_all_feeds(feed_spy, want, "default")


# ---------------------------------------------------------------------------
# The speaker_embedding width is resolved when the voice loads (#1418 rule:
# docs/spec/inference-input-contract.toml [speaker_embedding.resolution])
# ---------------------------------------------------------------------------

SPEAKER_EMBEDDING_PREFIX = "piper-plus: speaker_embedding: "
# A graph whose embedding axis is symbolic (the width comes from the
# config), one with a static 192, and one without the input.
DYNAMIC_WIDTH_CASE = "symbolic-embedding-width"
STATIC_WIDTH_CASE = "zero-shot-multilingual-prosody"
NO_EMBEDDING_CASE = "multilingual-prosody"


def _config_with(name: str, tmp_path: Path, **changes) -> Path:
    """A copy of the case's config with top-level keys set (``None`` drops
    the key), written to *tmp_path*."""
    _, fixture_config = _fixture_paths(name)
    config = json.loads(fixture_config.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    path = tmp_path / f"{name}-edited.onnx.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _assert_load_fails(model: Path, config: Path, prefix: str) -> None:
    """``PiperVoice.load`` and ``PiperPlus`` both fail with *prefix*."""
    from piper_plus.api import PiperPlus
    from piper_plus.voice import PiperVoice

    pattern = "^" + re.escape(prefix)
    with pytest.raises(ValueError, match=pattern):
        PiperVoice.load(model, config_path=config)
    with pytest.raises(ValueError, match=pattern):
        PiperPlus(str(model), config=str(config), device="cpu", download=False)


def _assert_cli_load_fails(model: Path, config: Path, prefix: str, tmp_path) -> None:
    """The CLI (file, ``--json-input``, ``--streaming``, ``--output-timing``)
    stops with one *prefix* line, exit 1, no output."""
    out = tmp_path / "load-error.wav"
    timing = tmp_path / "load-error.json"
    base = ["--model", str(model), "--config", str(config)]
    line = json.dumps({"phoneme_ids": PHONEME_IDS}) + "\n"
    for argv, stdin in (
        ([*base, "--output_file", str(out), "abcd"], ""),
        ([*base, "--json-input", "--output_file", str(out)], line),
        ([*base, "--streaming", "abcd"], ""),
        ([*base, "--streaming", "--json-input"], line),
        (
            [*base, "--output_file", str(out), "--output-timing", str(timing), "abcd"],
            "",
        ),
    ):
        proc = _cli_subprocess(argv, stdin)
        _assert_one_error_line(proc, prefix)
        assert proc.stdout == "", argv
        assert not out.exists(), argv
        assert not timing.exists(), argv


@pytest.mark.parametrize("name", LOAD_ERROR_CASE_NAMES)
def test_load_error_public_api(name, feed_spy):
    """A symbolic embedding width with no ``speaker_embedding_dim`` in the
    config fails the load (no 192 is assumed) before any inference."""
    case = CASES[name]
    model, config = _fixture_paths(name)
    _assert_load_fails(model, config, ERRORS[case["error"]])
    assert feed_spy == [], "the session ran for a voice that failed to load"


@pytest.mark.parametrize("name", LOAD_ERROR_CASE_NAMES)
def test_load_error_with_warmup(name, monkeypatch, feed_spy):
    """The load fails before the warmup runs (shared and inline warmup)."""
    import piper_plus.voice as voice_module

    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)
    model, config = _fixture_paths(name)
    prefix = ERRORS[CASES[name]["error"]]
    _assert_load_fails(model, config, prefix)
    monkeypatch.setattr(voice_module, "_HAS_SHARED_ORT_UTILS", False)
    _assert_load_fails(model, config, prefix)
    assert feed_spy == []


@pytest.mark.parametrize("name", LOAD_ERROR_CASE_NAMES)
def test_load_error_cli(name, tmp_path):
    model, config = _fixture_paths(name)
    _assert_cli_load_fails(model, config, ERRORS[CASES[name]["error"]], tmp_path)


@pytest.mark.parametrize("name", LOAD_ERROR_CASE_NAMES)
def test_load_error_http_server(name):
    """``python -m piper_plus.http_server`` stops with the same one line and
    exit 1 (no server is started)."""
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    model, config = _fixture_paths(name)
    env = dict(os.environ, PIPER_PLUS_DISABLE_CACHE="1", PIPER_PLUS_DISABLE_WARMUP="1")
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [
            sys.executable,
            "-m",
            "piper_plus.http_server",
            "--model",
            str(model),
            "--config",
            str(config),
            "--port",
            "0",
        ],
        capture_output=True,
        text=True,
        # A load that wrongly succeeds starts the server: fail fast.
        timeout=60,
        check=False,
        env=env,
    )
    _assert_one_error_line(proc, ERRORS[CASES[name]["error"]])


def test_engine_on_dynamic_width_without_config_dim(feed_spy):
    """``piper_plus.api.engine`` resolves the width from the config it is
    given: none for a symbolic axis is dim-unknown before the run."""
    from piper_plus.api.engine import synthesize, warmup_session

    name = LOAD_ERROR_CASE_NAMES[0]
    model, config = _fixture_paths(name)
    import onnxruntime

    session = onnxruntime.InferenceSession(str(model))
    config_dict = json.loads(config.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="^" + re.escape(DIM_UNKNOWN)):
        synthesize(session, list(PHONEME_IDS), config=config_dict)
    with pytest.raises(ValueError, match="^" + re.escape(DIM_UNKNOWN)):
        warmup_session(session, config_dict)
    assert feed_spy == []


def test_dynamic_width_takes_the_config_dim(tmp_path, monkeypatch, feed_spy, caplog):
    """A symbolic axis takes config.json's ``speaker_embedding_dim``: the
    zero fallback, the warmup (shared, inline and PiperPlus) and the
    wrong-dim check all use it (here 256, not the 192 the graph computes
    with, so no 192 can be hiding behind it)."""
    import piper_plus.voice as voice_module
    from piper_plus.api.engine import synthesize

    model, _ = _fixture_paths(DYNAMIC_WIDTH_CASE)
    config = _config_with(DYNAMIC_WIDTH_CASE, tmp_path, speaker_embedding_dim=256)
    monkeypatch.delenv("PIPER_PLUS_DISABLE_WARMUP", raising=False)

    def warmup_widths() -> set:
        widths = {fed["speaker_embedding"].shape for fed in feed_spy}
        feed_spy.clear()
        return widths

    voice = voice_module.PiperVoice.load(model, config_path=config)
    assert voice.speaker_embedding_dim == 256
    assert warmup_widths() == {(1, 256)}
    monkeypatch.setattr(voice_module, "_HAS_SHARED_ORT_UTILS", False)
    assert (
        voice_module.PiperVoice.load(model, config_path=config).speaker_embedding_dim
        == 256
    )
    assert warmup_widths() == {(1, 256)}
    from piper_plus.api import PiperPlus

    tts = PiperPlus(str(model), config=str(config), device="cpu", download=False)
    assert warmup_widths() == {(1, 256)}
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")

    # wrong-dim against 256: a 192 embedding is refused before the run.
    emb192 = np.full(192, 0.1, dtype=np.float32)
    pattern = "^" + re.escape(WRONG_DIM)
    for call in (
        lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), speaker_embedding=emb192
        ),
        lambda: tts.synthesize_ids(list(PHONEME_IDS), speaker_embedding=emb192),
        lambda: synthesize(
            tts._session, list(PHONEME_IDS), config=tts.config, speaker_embedding=emb192
        ),
    ):
        with pytest.raises(ValueError, match=pattern) as excinfo:
            call()
        assert "256" in str(excinfo.value)
    assert feed_spy == []

    # The zero fallback is 256 wide (the graph then fails inside ORT).
    for call in (
        lambda: voice.synthesize_ids_to_raw(list(PHONEME_IDS)),
        lambda: tts.synthesize_ids(list(PHONEME_IDS)),
    ):
        with pytest.raises(Exception):  # noqa: B017 — ORT's own error
            call()
        assert {fed["speaker_embedding"].shape for fed in feed_spy} == {(1, 256)}
        feed_spy.clear()


@pytest.mark.parametrize("case_name", [STATIC_WIDTH_CASE, DYNAMIC_WIDTH_CASE])
@pytest.mark.parametrize(
    "value", [0, -1, 1.5, 192.0, "192", True, False, [192], {"dim": 192}]
)
def test_invalid_config_dim_fails_the_load(case_name, value, tmp_path, feed_spy):
    """``speaker_embedding_dim`` that is not a positive JSON integer is
    ``invalid-config-dim`` when the model declares the input (not a parser
    type error, not ignored)."""
    model, _ = _fixture_paths(case_name)
    config = _config_with(case_name, tmp_path, speaker_embedding_dim=value)
    _assert_load_fails(model, config, f"{SPEAKER_EMBEDDING_PREFIX}invalid-config-dim")
    assert feed_spy == []


def test_invalid_config_dim_cli(tmp_path):
    model, _ = _fixture_paths(STATIC_WIDTH_CASE)
    config = _config_with(STATIC_WIDTH_CASE, tmp_path, speaker_embedding_dim="192")
    _assert_cli_load_fails(
        model, config, f"{SPEAKER_EMBEDDING_PREFIX}invalid-config-dim", tmp_path
    )


def test_config_dim_mismatch_fails_the_load(tmp_path, feed_spy):
    """A static graph width wins; a config value that disagrees is
    ``config-dim-mismatch`` (one that agrees loads)."""
    from piper_plus.voice import PiperVoice

    model, _ = _fixture_paths(STATIC_WIDTH_CASE)
    bad = _config_with(STATIC_WIDTH_CASE, tmp_path, speaker_embedding_dim=256)
    prefix = f"{SPEAKER_EMBEDDING_PREFIX}config-dim-mismatch"
    _assert_load_fails(model, bad, prefix)
    _assert_cli_load_fails(model, bad, prefix, tmp_path)
    assert feed_spy == []
    good = _config_with(STATIC_WIDTH_CASE, tmp_path, speaker_embedding_dim=192)
    assert PiperVoice.load(model, config_path=good).speaker_embedding_dim == 192


@pytest.mark.parametrize("value", [0, "192", 256, True])
def test_config_dim_ignored_without_the_input(value, tmp_path):
    """A model without a ``speaker_embedding`` input needs no width: the
    config key is ignored, whatever it holds."""
    from piper_plus.api import PiperPlus
    from piper_plus.voice import PiperVoice

    model, _ = _fixture_paths(NO_EMBEDDING_CASE)
    config = _config_with(NO_EMBEDDING_CASE, tmp_path, speaker_embedding_dim=value)
    voice = PiperVoice.load(model, config_path=config)
    assert voice.speaker_embedding_dim is None
    assert len(voice.synthesize_ids_to_raw(list(PHONEME_IDS))) > 0
    tts = PiperPlus(str(model), config=str(config), device="cpu", download=False)
    assert len(tts.synthesize_ids(list(PHONEME_IDS)).audio) > 0


def test_http_without_embedding_input_ignores_the_embedding():
    """The HTTP server checks the width the voice resolved: a model without
    a ``speaker_embedding`` input does not check (the embedding is ignored,
    as before), whatever its size."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app

    voice = _load_voice(NO_EMBEDDING_CASE)
    _fake_phonemize(voice)
    client = TestClient(create_app(voice, synthesize_args={}))
    for size in (7, 192, 256):
        resp = client.post(
            "/", json={"text": "abcd", "speaker_embedding": [0.1] * size}
        )
        assert resp.status_code == 200, (size, resp.text)


def test_http_checks_the_config_width(tmp_path):
    """A symbolic axis is checked against the config's width (256 here)."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app
    from piper_plus.voice import PiperVoice

    model, _ = _fixture_paths(DYNAMIC_WIDTH_CASE)
    config = _config_with(DYNAMIC_WIDTH_CASE, tmp_path, speaker_embedding_dim=256)
    voice = PiperVoice.load(model, config_path=config)
    _fake_phonemize(voice)
    client = TestClient(create_app(voice, synthesize_args={}))
    for path in ("/", "/api/phoneme-timing"):
        resp = client.post(
            path, json={"text": "abcd", "speaker_embedding": [0.1] * 192}
        )
        assert resp.status_code == 400, resp.text
        error = resp.json()["error"]
        assert error.startswith(WRONG_DIM), error
        assert "256" in error, error


# ---------------------------------------------------------------------------
# --output-timing when the durations cannot be used: one line per timing file
# ---------------------------------------------------------------------------

DURATIONS_LINE = re.compile(
    r"^piper-plus: durations: (wrong-dtype|missing|unavailable) \(.+\); "
    r"no timing written to (?P<path>.+)$"
)


def _durations_lines(stderr: str) -> list[str]:
    """Every stderr line that mentions ``piper-plus: durations:`` (also inside
    a logging line, which must not appear next to the CLI's own line)."""
    return [line for line in stderr.splitlines() if "piper-plus: durations:" in line]


DURATIONS_FLOAT32_CASE = "multilingual-prosody"


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("int64-durations", "wrong-dtype"),
        ("legacy-upstream-multispeaker", "missing"),
    ],
)
def test_output_timing_line_per_timing_file(name, code, tmp_path):
    """``--output-dir`` with N lines and ``--output-timing``: N lines, each
    naming the timing file it did not write; no logging line besides."""
    model, config = _fixture_paths(name)
    out_dir = tmp_path / "out"
    timing = tmp_path / "timing.json"
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--output-dir",
            str(out_dir),
            "--output-timing",
            str(timing),
        ],
        "abcd\nabce\nabcf\n",
    )
    assert proc.returncode == 0, proc.stderr
    lines = _durations_lines(proc.stderr)
    assert len(lines) == 3, proc.stderr
    paths = []
    for line in lines:
        match = DURATIONS_LINE.match(line)
        assert match, line
        assert match.group(1) == code, line
        paths.append(match.group("path"))
    assert paths == [str(tmp_path / f"timing_{n:03d}.json") for n in (1, 2, 3)], (
        proc.stderr
    )
    assert len(list(out_dir.glob("*.wav"))) == 3
    assert not list(tmp_path.glob("timing*.json"))


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("int64-durations", "wrong-dtype"),
        ("legacy-upstream-multispeaker", "missing"),
    ],
)
def test_output_timing_keeps_an_existing_timing_file(name, code, tmp_path):
    """An existing timing file is left as it was; the line names it."""
    model, config = _fixture_paths(name)
    wav = tmp_path / "out.wav"
    timing = tmp_path / "timing.json"
    timing.write_text("previous timing", encoding="utf-8")
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--output_file",
            str(wav),
            "--output-timing",
            str(timing),
            "abcd",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    lines = _durations_lines(proc.stderr)
    assert len(lines) == 1, proc.stderr
    assert lines[0] == lines[0].strip()
    match = DURATIONS_LINE.match(lines[0])
    assert match and match.group(1) == code, lines
    assert match.group("path") == str(timing)
    assert timing.read_text(encoding="utf-8") == "previous timing"
    with wave.open(str(wav), "rb") as wf:
        assert wf.getnframes() > 0


def test_output_timing_ssml_is_unavailable(tmp_path):
    """SSML is rendered by the SSML rules (the markup is not read as text);
    its durations do not line up with one phoneme sequence, so with
    ``--output-timing`` the audio is written, no timing, one ``unavailable``
    line, exit 0."""
    model, config = _fixture_paths(DURATIONS_FLOAT32_CASE)
    wav = tmp_path / "out.wav"
    timing = tmp_path / "timing.json"
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--output_file",
            str(wav),
            "--output-timing",
            str(timing),
        ],
        '<speak>abcd <break time="200ms"/> abcd</speak>\n',
    )
    assert proc.returncode == 0, proc.stderr
    lines = _durations_lines(proc.stderr)
    assert len(lines) == 1, proc.stderr
    match = DURATIONS_LINE.match(lines[0])
    assert match and match.group(1) == "unavailable", lines
    assert match.group("path") == str(timing)
    assert not timing.exists()
    with wave.open(str(wav), "rb") as wf:
        # At least the 200 ms break.
        assert wf.getnframes() >= wf.getframerate() // 5


def test_synthesize_with_timing_renders_ssml(monkeypatch):
    """``PiperVoice.synthesize_with_timing`` renders SSML as ``synthesize``
    does (``_synthesize_ssml_segments``) and returns no timing."""
    voice = _load_voice(DURATIONS_FLOAT32_CASE)
    calls: list[str] = []
    real = voice._synthesize_ssml_segments

    def spy(text, **kwargs):
        calls.append(text)
        return real(text, **kwargs)

    monkeypatch.setattr(voice, "_synthesize_ssml_segments", spy)
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wav_file:
            audio, timing = voice.synthesize_with_timing(
                '<speak>abcd <break time="200ms"/></speak>', wav_file
            )
        assert len(buf.getvalue()) > 44
    assert calls == ['<speak>abcd <break time="200ms"/></speak>']
    assert timing is None
    with wave.open(io.BytesIO(audio), "rb") as wf:
        assert wf.getnframes() >= wf.getframerate() // 5


def test_output_timing_float32_durations_still_written(tmp_path):
    """A plain-text synthesis with float32 durations writes the timing and
    prints no durations line."""
    model, config = _fixture_paths(DURATIONS_FLOAT32_CASE)
    timing = tmp_path / "timing.json"
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--output_file",
            str(tmp_path / "out.wav"),
            "--output-timing",
            str(timing),
            "abcd",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert _durations_lines(proc.stderr) == [], proc.stderr
    assert json.loads(timing.read_text(encoding="utf-8"))["phonemes"]


@pytest.mark.parametrize("name", [STATIC_WIDTH_CASE, NO_EMBEDDING_CASE])
def test_cli_empty_speaker_embedding_file_is_unreadable(name, tmp_path):
    """A .npy with no values is ``unreadable`` when the file is read, before
    the model's width matters (also for a model without the input)."""
    from piper_plus.inference_config import load_speaker_embedding_file

    empty = tmp_path / "empty.npy"
    np.save(empty, np.zeros(0, dtype=np.float32))
    with pytest.raises(
        ValueError, match="^" + re.escape(f"{SPEAKER_EMBEDDING_PREFIX}unreadable")
    ):
        load_speaker_embedding_file(empty)
    model, config = _fixture_paths(name)
    out = tmp_path / "out.wav"
    proc = _cli_subprocess(
        [
            "--model",
            str(model),
            "--config",
            str(config),
            "--speaker-embedding",
            str(empty),
            "--output_file",
            str(out),
            "abcd",
        ]
    )
    line = _assert_one_error_line(proc, f"{SPEAKER_EMBEDDING_PREFIX}unreadable")
    assert str(empty) in line
    assert not out.exists()
