"""Non-streaming synthesis of plain text goes sentence by sentence (Issue #1503).

``docs/spec/streaming-api-contract.toml`` ``[non_streaming]``: an entry point
that returns the audio of the whole text at once splits plain text by the
text-splitter contract, phonemizes and infers each sentence once, in order,
and lays out, for each sentence: the sentence's audio (its own Strategy A /
B and post-trim), then ``trunc(sentence_silence * sample_rate)`` zero
samples, after the last sentence too. Strategy C (short plain text) is
decided once on the whole input and, when it applies, puts its silence
before and after every sentence's audio, before the sentence silence.

Every entry below runs with a fake ONNX session that counts its runs and
returns audio whose length follows the length of its input, and a G2P that
gives every sentence a different phoneme count, so a sentence synthesized
out of order, twice, merged with its neighbour or without its silence
changes the samples. The texts and sentences come from the shared
``tests/fixtures/text_splitter/contract.json`` ``split_cases``.

Entries: ``PiperVoice.synthesize``, ``PiperVoice.synthesize_with_timing``,
``PiperPlus.synthesize``, ``PiperPlus.tts_to_file``, the CLI's
non-streaming text input (``piper_plus.__main__.main``) and the HTTP
server's non-streaming ``GET /`` (``piper_plus.http_server.create_app``).
"""

from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

import piper_plus.__main__ as cli  # noqa: E402
from piper_plus.api.api import PiperPlus  # noqa: E402
from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.voice import (  # noqa: E402
    SILENCE_PAD_MS,
    PiperVoice,
    is_short_text,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_FIXTURE = REPO_ROOT / "tests/fixtures/text_splitter/contract.json"
SAMPLE_RATE = 16000
SAMPLES_PER_ID = 37  # the fake model's output length per input id
DEFAULT_SILENCE = int(0.2 * SAMPLE_RATE)
STRATEGY_C_PAD = int(SAMPLE_RATE * SILENCE_PAD_MS / 1000)

PHONEME_ID_MAP = {"_": [0], "^": [1], "$": [2], "a": [8], "k": [12]}


def _split_cases() -> list[dict]:
    return json.loads(SPLIT_FIXTURE.read_text(encoding="utf-8"))["split_cases"]


def _case_id(case: dict) -> str:
    return case["input"]


SPLIT_CASES = _split_cases()
# The CLI and the HTTP server do not synthesize whitespace-only input at all
# (the CLI skips it, the server strips the text and refuses an empty one).
NON_EMPTY_CASES = [case for case in SPLIT_CASES if case["expected"]]


def _phonemes(sentence: str) -> list[str]:
    """A G2P whose phoneme count tells the sentences apart."""
    return ["a"] * (1 + len(sentence) % 7) + ["k"]


def _fake_session() -> MagicMock:
    """An ORT session: ``SAMPLES_PER_ID`` samples of 0.5 per input id."""
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.get_providers.return_value = ["CPUExecutionProvider"]

    def _run(_output_names, feeds):
        n_ids = int(np.asarray(feeds["input"]).shape[-1])
        return [np.full((1, 1, n_ids * SAMPLES_PER_ID), 0.5, dtype=np.float32)]

    session.run.side_effect = _run
    return session


class _G2P:
    """``_phonemize_one_factory`` stand-in that records the sentences."""

    def __init__(self) -> None:
        self.sentences: list[str] = []

    def factory(self, *_args, **_kwargs):
        def _one(sentence: str) -> list[str]:
            self.sentences.append(sentence)
            return _phonemes(sentence)

        return _one


def _make_voice(g2p: _G2P) -> PiperVoice:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=SAMPLE_RATE,
        length_scale=1.0,
        noise_scale=0.4,
        noise_w=0.5,
        phoneme_id_map=PHONEME_ID_MAP,
        phoneme_type=PhonemeType.MULTILINGUAL,
    )
    voice = PiperVoice(session=_fake_session(), config=config)
    voice._phonemize_one_factory = g2p.factory
    return voice


def _expected_layout(sentence_audio: list[np.ndarray], text: str) -> np.ndarray:
    """``[C pad] audio [C pad] silence`` for every sentence, in order."""
    short = is_short_text(text)
    parts: list[np.ndarray] = []
    for audio in sentence_audio:
        if short and len(audio):
            parts.append(np.zeros(STRATEGY_C_PAD, dtype=np.int16))
        parts.append(audio)
        if short and len(audio):
            parts.append(np.zeros(STRATEGY_C_PAD, dtype=np.int16))
        parts.append(np.zeros(DEFAULT_SILENCE, dtype=np.int16))
    if not parts:
        return np.array([], dtype=np.int16)
    return np.concatenate(parts)


def _voice_sentence_audio(voice: PiperVoice, sentences: list[str]) -> list:
    """Each sentence synthesized alone (Strategy A / B and trim included)."""
    audio = []
    for sentence in sentences:
        ids = voice.phonemes_to_ids(_phonemes(sentence))
        pcm = voice.synthesize_ids_to_raw(ids)
        audio.append(np.frombuffer(pcm, dtype=np.int16))
    voice.session.run.reset_mock()
    return audio


def _wav_samples(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def _assert_layout(samples: np.ndarray, expected: np.ndarray, text: str) -> None:
    assert len(samples) == len(expected), text
    assert np.array_equal(samples, expected), text


@pytest.fixture(autouse=True)
def _serial_g2p(monkeypatch: pytest.MonkeyPatch) -> None:
    # Serial G2P keeps the recorded sentence order the call order.
    monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", "1")


# ---------------------------------------------------------------------------
# PiperVoice.synthesize (the canonical entry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", SPLIT_CASES, ids=_case_id)
def test_piper_voice_synthesize_goes_sentence_by_sentence(case):
    g2p = _G2P()
    voice = _make_voice(g2p)
    expected = _expected_layout(
        _voice_sentence_audio(voice, case["expected"]), case["input"]
    )
    g2p.sentences.clear()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize(case["input"], wav_file)

    assert g2p.sentences == case["expected"]
    assert voice.session.run.call_count == len(case["expected"])
    _assert_layout(_wav_samples(buffer.getvalue()), expected, case["input"])


@pytest.mark.parametrize("parallelism", ["4"])
@pytest.mark.parametrize("case", NON_EMPTY_CASES, ids=_case_id)
def test_piper_voice_synthesize_keeps_the_order_with_parallel_g2p(
    case, parallelism, monkeypatch
):
    monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", parallelism)
    voice = _make_voice(_G2P())
    expected = _expected_layout(
        _voice_sentence_audio(voice, case["expected"]), case["input"]
    )

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize(case["input"], wav_file)

    assert voice.session.run.call_count == len(case["expected"])
    _assert_layout(_wav_samples(buffer.getvalue()), expected, case["input"])


@pytest.mark.parametrize("silence", [0.0, 0.5, 0.123456])
def test_piper_voice_synthesize_sentence_silence_is_truncated(silence):
    text = "It costs 3.14 dollars. Thanks."
    sentences = ["It costs 3.14 dollars.", "Thanks."]
    voice = _make_voice(_G2P())
    sentence_audio = _voice_sentence_audio(voice, sentences)
    gap = np.zeros(int(silence * SAMPLE_RATE), dtype=np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize(text, wav_file, sentence_silence=silence)

    expected = np.concatenate([sentence_audio[0], gap, sentence_audio[1], gap])
    _assert_layout(_wav_samples(buffer.getvalue()), expected, text)


# ---------------------------------------------------------------------------
# PiperVoice.synthesize_with_timing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", SPLIT_CASES, ids=_case_id)
def test_synthesize_with_timing_goes_sentence_by_sentence(case):
    g2p = _G2P()
    voice = _make_voice(g2p)
    expected = _expected_layout(
        _voice_sentence_audio(voice, case["expected"]), case["input"]
    )
    g2p.sentences.clear()

    caller = io.BytesIO()
    with wave.open(caller, "wb") as wav_file:
        wav_bytes, _timing = voice.synthesize_with_timing(case["input"], wav_file)

    assert g2p.sentences == case["expected"]
    assert voice.session.run.call_count == len(case["expected"])
    _assert_layout(_wav_samples(wav_bytes), expected, case["input"])
    _assert_layout(_wav_samples(caller.getvalue()), expected, case["input"])


@pytest.mark.parametrize("case", SPLIT_CASES, ids=_case_id)
def test_synthesize_with_timing_matches_synthesize(case):
    # The timing entry renders the samples synthesize() renders.
    voice = _make_voice(_G2P())

    plain = io.BytesIO()
    with wave.open(plain, "wb") as wav_file:
        voice.synthesize(case["input"], wav_file)
    timed, _timing = voice.synthesize_with_timing(case["input"])

    _assert_layout(_wav_samples(timed), _wav_samples(plain.getvalue()), case["input"])


def test_synthesize_with_timing_shifts_timing_past_the_strategy_c_pad():
    # A short text's timings start after the Strategy C silence that leads
    # each sentence ([concatenation]: offsets are the emitted samples).
    voice = _make_voice(_G2P())
    voice.session.get_outputs.return_value = [
        MagicMock(name="output"),
        MagicMock(name="durations"),
    ]
    for out, name in zip(
        voice.session.get_outputs.return_value, ("output", "durations"), strict=True
    ):
        out.name = name
        out.type = "tensor(float)"

    def _run(_names, feeds):
        n_ids = int(np.asarray(feeds["input"]).shape[-1])
        audio = np.full((1, 1, n_ids * SAMPLES_PER_ID), 0.5, dtype=np.float32)
        return [audio, np.ones((1, n_ids), dtype=np.float32)]

    voice.session.run.side_effect = _run
    assert voice.has_duration_output

    wav, timing = voice.synthesize_with_timing("Hi. Ok.")

    assert timing is not None
    samples = _wav_samples(wav)
    pad_ms = STRATEGY_C_PAD / SAMPLE_RATE * 1000.0
    # The first sentence's audio starts after the pad, and the audio there
    # is not silence.
    assert samples[:STRATEGY_C_PAD].tolist() == [0] * STRATEGY_C_PAD
    assert samples[STRATEGY_C_PAD] != 0
    assert pad_ms <= timing.phonemes[0].start_ms
    assert timing.total_duration_ms == pytest.approx(
        len(samples) / SAMPLE_RATE * 1000.0
    )


# ---------------------------------------------------------------------------
# PiperPlus.synthesize / tts_to_file
# ---------------------------------------------------------------------------


def _build_tts(tmp_path: Path, g2p: _G2P) -> PiperPlus:
    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    config = {
        "audio": {"sample_rate": SAMPLE_RATE},
        "phoneme_id_map": PHONEME_ID_MAP,
        "phoneme_type": "multilingual",
    }
    onnx.write_bytes(b"fake-onnx-model")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session", return_value=_fake_session()),
        patch("piper_plus.api.api.warmup_session"),
    ):
        tts = PiperPlus(str(onnx), device="cpu")
    tts._voice._phonemize_one_factory = g2p.factory
    return tts


def _tts_sentence_audio(tts: PiperPlus, sentences: list[str]) -> list:
    """Each sentence synthesized alone by PiperPlus's own inference."""
    audio = [tts._synthesize_raw(sentence) for sentence in sentences]
    tts._session.run.reset_mock()
    return audio


@pytest.mark.parametrize("case", SPLIT_CASES, ids=_case_id)
def test_piper_plus_synthesize_goes_sentence_by_sentence(case, tmp_path):
    g2p = _G2P()
    tts = _build_tts(tmp_path, g2p)
    expected = _expected_layout(
        _tts_sentence_audio(tts, case["expected"]), case["input"]
    )
    g2p.sentences.clear()

    result = tts.synthesize(case["input"])

    assert g2p.sentences == case["expected"]
    assert tts._session.run.call_count == len(case["expected"])
    assert result.sample_rate == SAMPLE_RATE
    _assert_layout(np.asarray(result.audio), expected, case["input"])


@pytest.mark.parametrize("case", SPLIT_CASES, ids=_case_id)
def test_piper_plus_tts_to_file_goes_sentence_by_sentence(case, tmp_path):
    g2p = _G2P()
    tts = _build_tts(tmp_path, g2p)
    expected = _expected_layout(
        _tts_sentence_audio(tts, case["expected"]), case["input"]
    )
    g2p.sentences.clear()
    out = tmp_path / "out.wav"

    tts.tts_to_file(case["input"], out)

    assert g2p.sentences == case["expected"]
    assert tts._session.run.call_count == len(case["expected"])
    if case["expected"]:
        _assert_layout(_wav_samples(out.read_bytes()), expected, case["input"])


@pytest.mark.parametrize("case", NON_EMPTY_CASES, ids=_case_id)
def test_piper_plus_synthesize_is_its_stream_with_sentence_silence(case, tmp_path):
    # The non-streaming audio is the streamed chunks, each followed by the
    # sentence silence.
    tts = _build_tts(tmp_path, _G2P())
    silence = np.zeros(DEFAULT_SILENCE, dtype=np.int16)
    streamed = [chunk.audio for chunk in tts.synthesize_stream(case["input"])]
    tts._session.run.reset_mock()

    result = tts.synthesize(case["input"])

    expected = np.concatenate([part for chunk in streamed for part in (chunk, silence)])
    _assert_layout(np.asarray(result.audio), expected, case["input"])


# ---------------------------------------------------------------------------
# CLI (non-streaming text input)
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_model(tmp_path: Path) -> tuple[Path, Path]:
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"fake-onnx-model")
    config = tmp_path / "model.onnx.json"
    config.write_text(
        json.dumps(
            {
                "audio": {"sample_rate": SAMPLE_RATE},
                "phoneme_id_map": PHONEME_ID_MAP,
                "phoneme_type": "multilingual",
            }
        ),
        encoding="utf-8",
    )
    return onnx, config


@pytest.mark.parametrize("timing", [False, True], ids=["wav", "with-timing"])
@pytest.mark.parametrize("case", NON_EMPTY_CASES, ids=_case_id)
def test_cli_text_input_goes_sentence_by_sentence(
    case, timing, cli_model, tmp_path, monkeypatch
):
    onnx, config = cli_model
    g2p = _G2P()
    voice = _make_voice(g2p)
    expected = _expected_layout(
        _voice_sentence_audio(voice, case["expected"]), case["input"]
    )
    g2p.sentences.clear()
    monkeypatch.setattr(PiperVoice, "load", staticmethod(lambda *a, **k: voice))
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")
    out = tmp_path / "out.wav"
    argv = ["-m", str(onnx), "-c", str(config), "-f", str(out)]
    if timing:
        argv += ["--output-timing", str(tmp_path / "out.json")]
    monkeypatch.setattr(sys, "argv", ["piper-plus", *argv, case["input"]])

    cli.main()

    assert g2p.sentences == case["expected"]
    assert voice.session.run.call_count == len(case["expected"])
    _assert_layout(_wav_samples(out.read_bytes()), expected, case["input"])


# ---------------------------------------------------------------------------
# HTTP server (non-streaming GET /)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", NON_EMPTY_CASES, ids=_case_id)
def test_http_non_streaming_goes_sentence_by_sentence(case):
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from piper_plus.http_server import create_app  # noqa: PLC0415

    g2p = _G2P()
    voice = _make_voice(g2p)
    expected = _expected_layout(
        _voice_sentence_audio(voice, case["expected"]), case["input"]
    )
    g2p.sentences.clear()
    client = TestClient(create_app(voice, synthesize_args={}))

    response = client.get("/", params={"text": case["input"]})

    assert response.status_code == 200, response.text
    assert g2p.sentences == case["expected"]
    assert voice.session.run.call_count == len(case["expected"])
    _assert_layout(_wav_samples(response.content), expected, case["input"])
