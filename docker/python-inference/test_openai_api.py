#!/usr/bin/env python3
"""
Tests for OpenAI-compatible API endpoints in inference.py.

Uses FastAPI TestClient with a mocked PiperInferenceEngine
so no ONNX model is required.
"""

import io
import json
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient


# Ensure inference.py can be imported from this directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference import (  # noqa: E402
    SENTENCE_SILENCE,
    PiperInferenceEngine,
    _split_sentences,
    create_app,
)


@pytest.fixture()
def mock_engine():
    """Create a mocked PiperInferenceEngine."""
    engine = MagicMock()
    engine.sample_rate = 22050
    engine.language_id_map = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}

    # synthesize returns 0.5s of silence as int16
    samples = int(engine.sample_rate * 0.5)
    engine.synthesize.return_value = np.zeros(samples, dtype=np.int16)

    # synthesize_stream_pcm: yield one PCM chunk per "sentence" (raw int16
    # little-endian, matching the real engine's output). Default fixture
    # emits 3 chunks of 100 ms each so streaming tests can verify multi-chunk
    # receipt without needing a real ONNX model.
    chunk_samples = int(engine.sample_rate * 0.1)

    def _stream(*_args, **_kwargs):
        for _ in range(3):
            yield np.zeros(chunk_samples, dtype=np.int16).astype("<i2").tobytes()

    engine.synthesize_stream_pcm.side_effect = _stream

    # synthesize_with_timing: deterministic 3-phoneme timing result. Tests
    # that exercise the missing-durations path override this with None.
    engine.synthesize_with_timing.return_value = {
        "phonemes": [
            {"phoneme": "a", "start_ms": 0.0, "end_ms": 100.0, "duration_ms": 100.0},
            {
                "phoneme": "b",
                "start_ms": 100.0,
                "end_ms": 200.0,
                "duration_ms": 100.0,
            },
            {
                "phoneme": "c",
                "start_ms": 200.0,
                "end_ms": 300.0,
                "duration_ms": 100.0,
            },
        ],
        "total_duration_ms": 300.0,
        "sample_rate": engine.sample_rate,
    }
    return engine


@pytest.fixture()
def client(mock_engine, monkeypatch):
    """Create a FastAPI TestClient backed by the mocked engine.

    Rate limiting is disabled here so the existing test suite — which
    repeatedly hits /v1/audio/speech — does not start failing once
    slowapi is wired in. Dedicated rate-limit tests build their own
    app with PIPER_PLUS_RATE_LIMIT_ENABLED=true.
    """
    # Ensure no stray PIPER_PLUS_API_KEYS leaks in from the host env (would
    # require Authorization on every request and break legacy tests).
    monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
    monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
    # Use this test file as a stand-in for stat().st_mtime
    app = create_app(mock_engine, __file__)
    return TestClient(app)


# ---- /v1/audio/speech ----


class TestOpenAISpeech:
    def test_basic_synthesis(self, client, mock_engine):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "こんにちは"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        assert len(resp.content) > 0
        mock_engine.synthesize.assert_called_once()

    def test_speed_to_length_scale(self, client, mock_engine):
        """speed=2.0 should become length_scale=0.5."""
        client.post(
            "/v1/audio/speech",
            json={"input": "test", "speed": 2.0},
        )
        call_kwargs = mock_engine.synthesize.call_args
        assert call_kwargs.kwargs["length_scale"] == pytest.approx(0.5)

    def test_speed_half(self, client, mock_engine):
        """speed=0.5 should become length_scale=2.0."""
        client.post(
            "/v1/audio/speech",
            json={"input": "test", "speed": 0.5},
        )
        call_kwargs = mock_engine.synthesize.call_args
        assert call_kwargs.kwargs["length_scale"] == pytest.approx(2.0)

    def test_custom_language(self, client, mock_engine):
        client.post(
            "/v1/audio/speech",
            json={"input": "hello", "language": "en"},
        )
        call_kwargs = mock_engine.synthesize.call_args
        assert call_kwargs.kwargs["language"] == "en"

    def test_custom_speaker_id(self, client, mock_engine):
        client.post(
            "/v1/audio/speech",
            json={"input": "hello", "speaker_id": 5},
        )
        call_kwargs = mock_engine.synthesize.call_args
        assert call_kwargs.kwargs["speaker_id"] == 5

    def test_custom_noise_params(self, client, mock_engine):
        client.post(
            "/v1/audio/speech",
            json={"input": "test", "noise_scale": 0.3, "noise_w": 0.5},
        )
        call_kwargs = mock_engine.synthesize.call_args
        assert call_kwargs.kwargs["noise_scale"] == pytest.approx(0.3)
        assert call_kwargs.kwargs["noise_scale_w"] == pytest.approx(0.5)

    def test_empty_input_returns_400(self, client):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": ""},
        )
        assert resp.status_code == 400

    def test_whitespace_input_returns_400(self, client):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "   "},
        )
        assert resp.status_code == 400

    def test_unsupported_format_returns_400(self, client):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test", "response_format": "mp3"},
        )
        assert resp.status_code == 400
        assert "mp3" in resp.json()["detail"]

    def test_speed_zero_returns_422(self, client):
        """speed must be > 0."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test", "speed": 0.0},
        )
        assert resp.status_code == 422

    def test_speed_over_max_returns_422(self, client):
        """speed must be <= 4.0."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test", "speed": 5.0},
        )
        assert resp.status_code == 422

    def test_engine_error_returns_500(self, client, mock_engine):
        mock_engine.synthesize.side_effect = RuntimeError("ONNX error")
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test"},
        )
        assert resp.status_code == 500

    def test_model_and_voice_ignored(self, client, mock_engine):
        """model and voice fields are accepted but don't affect synthesis."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test", "model": "tts-1", "voice": "alloy"},
        )
        assert resp.status_code == 200

    def test_default_stream_false_uses_full_synthesize(self, client, mock_engine):
        """Without ``stream=true`` the original buffered synthesize path is
        used — keeps existing OpenAI SDK clients (which never pass ``stream``)
        on the byte-for-byte WAV they already rely on."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
        )
        assert resp.status_code == 200
        # Buffered path = full WAV (RIFF header AT byte 0). The streaming
        # path uses 0xFFFFFFFF placeholder sizes; the buffered path uses
        # the soundfile-computed real sizes, but both start with "RIFF".
        assert resp.content[:4] == b"RIFF"
        # Buffered path calls synthesize once, stream path does not.
        mock_engine.synthesize.assert_called_once()
        mock_engine.synthesize_stream_pcm.assert_not_called()


# ---- /v1/audio/speech stream=true (true chunked WAV) ----


class TestOpenAISpeechStreaming:
    """``stream=true`` (piper-plus extension): real chunked WAV.

    Default behaviour (``stream=false``) is covered by ``TestOpenAISpeech``
    above. The streaming path must:

    - Route to ``engine.synthesize_stream_pcm`` (not the full ``synthesize``)
    - Emit a streaming WAV header with ``0xFFFFFFFF`` placeholder sizes
    - Produce more than one TCP chunk so latency-sensitive consumers benefit
    - Preserve all request-body semantics (speed, speaker_id, language, ...)
    """

    def _read_chunks(self, response) -> list[bytes]:
        return list(response.iter_bytes(chunk_size=None))

    def test_stream_true_routes_to_stream_engine(self, client, mock_engine):
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "Hello. World.", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "audio/wav"
            chunks = self._read_chunks(resp)
        # synthesize() must not be touched on the streaming path.
        mock_engine.synthesize.assert_not_called()
        mock_engine.synthesize_stream_pcm.assert_called_once()
        body = b"".join(chunks)
        assert body[:4] == b"RIFF"
        assert body[8:12] == b"WAVE"

    def test_stream_true_placeholder_sizes(self, client):
        """Streaming WAV header MUST use 0xFFFFFFFF for RIFF/data sizes —
        the conventional 'unknown length' sentinel browsers and ffmpeg
        accept. A real (non-placeholder) size in a chunked response would
        misrepresent the body length and break seekable players."""
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "Hello.", "stream": True},
        ) as resp:
            body = b"".join(self._read_chunks(resp))
        # RIFF size at bytes [4:8], data size at bytes [40:44].
        assert body[4:8] == b"\xff\xff\xff\xff"
        assert body[40:44] == b"\xff\xff\xff\xff"

    def test_stream_true_multi_chunk_receipt(self, client, mock_engine):
        """The engine must surface more than one yielded chunk for the
        latency benefit to be real. ASGI / TestClient batch chunks
        opportunistically, so we assert at the engine-generator level
        rather than the wire-level: the streaming path drives
        ``synthesize_stream_pcm`` to completion (3 chunks per the mock),
        whereas the non-streaming path never calls it at all. This is the
        regression we care about — if a future refactor collapses the
        per-sentence iteration back into a single ``synthesize`` call,
        this test fails."""
        # Spy on the generator to count yielded chunks.
        chunk_count = 0

        original = mock_engine.synthesize_stream_pcm.side_effect

        def _counting_stream(*args, **kwargs):
            nonlocal chunk_count
            for piece in original(*args, **kwargs):
                chunk_count += 1
                yield piece

        mock_engine.synthesize_stream_pcm.side_effect = _counting_stream

        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "One. Two. Three.", "stream": True},
        ) as resp:
            body = b"".join(self._read_chunks(resp))

        # Mock yields 3 PCM frames (one per "sentence"). If the body had
        # been buffered into a single response (the bug), the generator
        # would still be drained — so we also assert the body starts with
        # the streaming WAV header to prove the chunked path was used.
        assert chunk_count == 3
        assert body[:4] == b"RIFF"
        assert body[4:8] == b"\xff\xff\xff\xff"

    def test_stream_true_speed_propagates(self, client, mock_engine):
        """speed=2.0 → length_scale=0.5 must propagate on the streaming
        path too (regression guard: the non-streaming path is covered by
        TestOpenAISpeech, the streaming path lives in a different branch
        of openai_speech and was bypassing it pre-PR)."""
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "test", "speed": 2.0, "stream": True},
        ) as resp:
            list(self._read_chunks(resp))
        kwargs = mock_engine.synthesize_stream_pcm.call_args.kwargs
        assert kwargs["length_scale"] == pytest.approx(0.5)

    def test_stream_true_language_and_speaker(self, client, mock_engine):
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={
                "input": "hi",
                "stream": True,
                "language": "en",
                "speaker_id": 7,
            },
        ) as resp:
            list(self._read_chunks(resp))
        kwargs = mock_engine.synthesize_stream_pcm.call_args.kwargs
        assert kwargs["language"] == "en"
        assert kwargs["speaker_id"] == 7

    def test_stream_true_short_text_warning_still_emitted(self, client):
        """The X-Piper-Plus-Warning header must be set BEFORE the body starts
        streaming — once the first chunk goes on the wire we can't amend
        headers. This regression guard ensures the short-text warning
        propagates on the streaming path too."""
        with client.stream(
            "POST",
            "/v1/audio/speech",
            json={"input": "hi", "stream": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-piper-plus-warning") == "short-text-input"
            list(self._read_chunks(resp))

    def test_stream_true_unsupported_format_returns_400(self, client):
        """response_format validation must happen before the streaming
        branch is taken — otherwise we'd send a chunked WAV header for
        an unsupported format."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "test", "stream": True, "response_format": "mp3"},
        )
        assert resp.status_code == 400


# ---- Sentence splitting (issue #1078) ----
#
# Streaming synthesizes one sentence at a time, so the splitter decides how
# numbers and abbreviations are read: "3." and "14." are read differently
# from "3.14". The server must split exactly like ``PiperVoice``
# (``piper_plus.text_splitter``), pinned by the shared contract fixture.
# docker-build.yml mounts the fixture next to this file inside the image.


def _find_text_splitter_fixture() -> Path:
    here = Path(__file__).resolve().parent
    mounted = here / "text_splitter_contract.json"
    if mounted.exists():
        return mounted
    for parent in here.parents:
        candidate = parent / "tests" / "fixtures" / "text_splitter" / "contract.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "tests/fixtures/text_splitter/contract.json not found; inside the "
        "image docker-build.yml mounts it as text_splitter_contract.json"
    )


_SPLIT_CASES = json.loads(_find_text_splitter_fixture().read_text(encoding="utf-8"))[
    "split_cases"
]


class TestSentenceSplitting:
    @pytest.mark.parametrize(
        "case", _SPLIT_CASES, ids=[c["input"] for c in _SPLIT_CASES]
    )
    def test_matches_contract_split_cases(self, case):
        import inference as inference_mod

        assert inference_mod._split_sentences(case["input"]) == case["expected"]

    @pytest.mark.parametrize(
        "text",
        [
            "<speak>One. Two.</speak>",
            "  <speak version='1.1'>One. Two.</speak>",
            "<speak\n>One. Two.</speak>",
        ],
    )
    def test_ssml_is_one_unit(self, text):
        import inference as inference_mod

        assert inference_mod._split_sentences(text) == [text.strip()]

    def test_stream_synthesizes_a_decimal_as_one_sentence(self, monkeypatch):
        import inference as inference_mod

        engine = inference_mod.PiperInferenceEngine.__new__(
            inference_mod.PiperInferenceEngine
        )
        spoken: list[str] = []

        def _synth(sentence, **_kwargs):
            spoken.append(sentence)
            return np.zeros(4, dtype=np.int16)

        monkeypatch.setattr(engine, "synthesize", _synth)
        list(engine.synthesize_stream_pcm("Pi is 3.14. Next."))
        assert spoken == ["Pi is 3.14.", "Next."]


# ---- /v1/models ----


# ---- SSML envelope (issue #1080) ----
#
# An input that starts with "<speak" (after Unicode White_Space) followed by
# White_Space, ">" or "/" is one SSML unit for the sentence splitter.
# Strategy C (the short-text warning) skips only what SSMLParser.is_ssml
# detects. Splitter cases come from
# ``envelope_cases`` in tests/fixtures/ssml/contract.json; docker-build.yml
# mounts the fixture next to this file inside the image as ssml_contract.json.


def _find_ssml_fixture() -> Path:
    here = Path(__file__).resolve().parent
    mounted = here / "ssml_contract.json"
    if mounted.exists():
        return mounted
    for parent in here.parents:
        candidate = parent / "tests" / "fixtures" / "ssml" / "contract.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "tests/fixtures/ssml/contract.json not found; inside the image "
        "docker-build.yml mounts it as ssml_contract.json"
    )


_SSML_FIXTURE = json.loads(_find_ssml_fixture().read_text(encoding="utf-8"))
_ENVELOPE_CASES = _SSML_FIXTURE["envelope_cases"]
_WHITE_SPACE = "".join(chr(cp) for cp in _SSML_FIXTURE["whitespace"]["code_points"])


class TestSsmlEnvelope:
    @pytest.mark.parametrize(
        "case", _ENVELOPE_CASES, ids=[c["id"] for c in _ENVELOPE_CASES]
    )
    def test_split_sentences_keeps_envelope_whole(self, case):
        units = _split_sentences(case["text"])
        if case["whole_unit"]:
            assert len(units) == 1, units
            assert units[0].strip(_WHITE_SPACE) == case["text"].strip(_WHITE_SPACE)
        else:
            assert len(units) >= 2, units

    def test_stream_strips_control_chars_before_envelope_check(self, monkeypatch):
        # leading_info_separator: the helper alone says "not an envelope", but
        # the entry point strips control characters first
        # (docs/spec/input-sanitize-contract.toml), so the U+001C is gone and
        # the SSML document is one unit, the same as in PiperVoice.
        case = next(c for c in _ENVELOPE_CASES if c["id"] == "leading_info_separator")
        assert case["whole_unit"] is False
        engine = PiperInferenceEngine.__new__(PiperInferenceEngine)
        spoken: list[str] = []

        def _synth(sentence, **_kwargs):
            spoken.append(sentence)
            return np.zeros(4, dtype=np.int16)

        monkeypatch.setattr(engine, "synthesize", _synth)
        list(engine.synthesize_stream_pcm(case["text"]))
        assert spoken == [case["text"].replace("\u001c", "")]

    @pytest.mark.parametrize(
        ("text", "is_ssml"),
        [
            ("<speak>", True),
            ("\u3000<speak\t>", True),
            ("<speak\u3000>", True),
            ("<speak/>", False),
            ("<speaker>", False),
            ("<speak", False),
            ("<SPEAK>", False),
            ("\ufeff<speak>", False),
        ],
    )
    def test_short_text_warning_skips_detected_ssml(self, client, text, is_ssml):
        # The short-text warning skips what SSMLParser.is_ssml detects (#1092),
        # not the looser envelope: "<speaker>" / "<speak" are short plain text.
        resp = client.get("/synthesize", params={"text": text})
        assert resp.status_code == 200
        warning = resp.headers.get("x-piper-plus-warning")
        assert (warning is None) is is_ssml, text


# ---- SSML synthesis (issue #1080) ----
#
# SSML is rendered segment by segment with the rules of the Python runtime
# (PiperVoice._render_ssml; docs/spec/ssml-contract.toml [synthesis]): each
# segment's text at length_scale x rate, a <break> as round(sr * ms / 1000)
# zero samples, and round(0.2 * sr) zero samples after the document. The
# cases are ``synthesis_cases`` in tests/fixtures/ssml/contract.json (mounted
# as ssml_contract.json in the image), run through the HTTP entry points with
# a fake model: ``_synthesize_plain`` records the text and length_scale and
# returns a one-sample marker.

_SYNTHESIS_CASES = _SSML_FIXTURE["synthesis_cases"]
_MARKER = 1


def _ssml_client(engine, monkeypatch) -> TestClient:
    monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
    monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
    return TestClient(create_app(engine, __file__))


def _fake_model(engine, monkeypatch) -> list[tuple[str, float]]:
    calls: list[tuple[str, float]] = []

    def _synthesize_plain(text, *, length_scale=1.0, **_kwargs):
        calls.append((text, length_scale))
        return np.array([_MARKER], dtype=np.int16)

    monkeypatch.setattr(engine, "_synthesize_plain", _synthesize_plain, raising=False)
    return calls


def _expected_pcm(expected: list[dict]) -> np.ndarray:
    parts = [
        np.array([_MARKER], dtype=np.int16)
        if "speech" in step
        else np.zeros(step["silence"], dtype=np.int16)
        for step in expected
    ]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


def _wav_pcm(content: bytes) -> np.ndarray:
    import soundfile as sf

    audio, _rate = sf.read(io.BytesIO(content), dtype="int16")
    return np.asarray(audio, dtype=np.int16)


def _assert_ssml_case(case, calls, pcm, length_scale):
    want = [
        (step["speech"], step["rate"] * length_scale)
        for step in case["expected"]
        if "speech" in step
    ]
    assert [text for text, _ in calls] == [text for text, _ in want], case["id"]
    for (_, got), (_, wanted) in zip(calls, want, strict=True):
        assert abs(got - wanted) <= 1e-9, (case["id"], calls)
    np.testing.assert_array_equal(pcm, _expected_pcm(case["expected"]))


class TestSsmlSynthesis:
    @pytest.mark.parametrize(
        "case", _SYNTHESIS_CASES, ids=[c["id"] for c in _SYNTHESIS_CASES]
    )
    def test_speech_endpoint_renders_synthesis_case(
        self, engine_factory, monkeypatch, case
    ):
        engine, _ = engine_factory(
            _PLAIN_INPUTS, audio={"sample_rate": case["sample_rate"]}
        )
        engine.ssml_sentence_silence = case["sentence_silence"]
        calls = _fake_model(engine, monkeypatch)
        client = _ssml_client(engine, monkeypatch)

        # speed 0.5 -> length_scale 2.0, multiplied by each segment's rate.
        resp = client.post(
            "/v1/audio/speech", json={"input": case["ssml"], "speed": 0.5}
        )

        assert resp.status_code == 200
        _assert_ssml_case(case, calls, _wav_pcm(resp.content), 2.0)

    @pytest.mark.parametrize(
        "case", _SYNTHESIS_CASES, ids=[c["id"] for c in _SYNTHESIS_CASES]
    )
    def test_streaming_speech_endpoint_renders_synthesis_case(
        self, engine_factory, monkeypatch, case
    ):
        engine, _ = engine_factory(
            _PLAIN_INPUTS, audio={"sample_rate": case["sample_rate"]}
        )
        engine.ssml_sentence_silence = case["sentence_silence"]
        calls = _fake_model(engine, monkeypatch)
        client = _ssml_client(engine, monkeypatch)

        with client.stream(
            "POST", "/v1/audio/speech", json={"input": case["ssml"], "stream": True}
        ) as resp:
            body = b"".join(resp.iter_bytes())

        assert resp.status_code == 200
        pcm = np.frombuffer(body[44:], dtype="<i2")
        _assert_ssml_case(case, calls, pcm, 1.0)

    def test_get_synthesize_renders_ssml(self, engine_factory, monkeypatch):
        case = _SYNTHESIS_CASES[0]
        engine, _ = engine_factory(
            _PLAIN_INPUTS, audio={"sample_rate": case["sample_rate"]}
        )
        engine.ssml_sentence_silence = case["sentence_silence"]
        calls = _fake_model(engine, monkeypatch)
        client = _ssml_client(engine, monkeypatch)

        resp = client.get("/synthesize", params={"text": case["ssml"]})

        assert resp.status_code == 200
        _assert_ssml_case(case, calls, _wav_pcm(resp.content), 1.0)

    def test_break_adds_silence_and_rate_scales_speech(
        self, engine_factory, monkeypatch
    ):
        engine, _ = engine_factory(_PLAIN_INPUTS, audio={"sample_rate": 22050})
        calls = _fake_model(engine, monkeypatch)
        client = _ssml_client(engine, monkeypatch)

        resp = client.post(
            "/v1/audio/speech",
            json={
                "input": '<speak>A<break time="500ms"/>'
                '<prosody rate="slow">B</prosody></speak>'
            },
        )

        assert resp.status_code == 200
        # The tags are not read; "slow" is 1.25 x the length_scale.
        assert calls == [("A", 1.0), ("B", 1.25)]
        pcm = _wav_pcm(resp.content)
        # marker, 500 ms break, marker, 0.2 s document silence (default).
        assert pcm.tolist() == (
            [_MARKER] + [0] * 11025 + [_MARKER] + [0] * round(0.2 * 22050)
        )

    def test_segments_skip_short_text_padding_and_scales(self, engine_factory):
        # [synthesis] short_text_padding_per_segment = false: a segment goes
        # to the model with its own phoneme IDs (no Strategy A padding) and
        # length_scale * rate as given (no Strategy B change), like
        # PiperVoice.synthesize_ids_to_raw.
        import inference as inference_mod

        engine, session = engine_factory(_PLAIN_INPUTS)
        ids, _prosody = inference_mod.text_to_phoneme_ids_and_prosody(
            "a",
            engine.phoneme_id_map,
            language="ja",
            language_id_map=engine.language_id_map,
            phoneme_type=engine.phoneme_type,
        )

        engine.synthesize(
            '<speak><prosody rate="slow">a</prosody></speak>',
            noise_scale=0.4,
            length_scale=1.0,
            noise_scale_w=0.5,
        )

        feed = session.last_feed
        assert feed["input"].shape[1] == len(ids)
        np.testing.assert_allclose(feed["scales"], [0.4, 1.25, 0.5], rtol=1e-6)

    @pytest.mark.parametrize(
        ("ssml", "speech", "break_ms"),
        [
            ('<speak>Hello<break time="1s"/>.</speak>', "Hello", 1000),
            ('<speak>こんにちは<break time="500ms"/>。</speak>', "こんにちは", 500),
        ],
    )
    def test_punctuation_only_segment_is_not_an_error(
        self, engine_factory, monkeypatch, ssml, speech, break_ms
    ):
        # PiperVoice._render_ssml synthesizes a punctuation-only segment by
        # its IDs and never fails on it. When no ID can be made for the
        # segment, its audio is skipped and the break and the document
        # silence stay. The fake model rejects an empty input, as ORT does.
        import inference as inference_mod

        def run_outputs(feed):
            if feed["input"].shape[1] == 0:
                raise ValueError("empty input")
            return {"output": np.full((1, 1, 64), 0.5, dtype=np.float32)}

        engine, _ = engine_factory(
            _PLAIN_INPUTS, audio={"sample_rate": 22050}, run_outputs=run_outputs
        )
        texts: list[str] = []

        def fake_ids(text, *_args, **_kwargs):
            texts.append(text)
            if text == speech:
                return [9, 1, 10], [None, None, None]
            return [], []

        monkeypatch.setattr(inference_mod, "text_to_phoneme_ids_and_prosody", fake_ids)
        client = _ssml_client(engine, monkeypatch)

        resp = client.post("/v1/audio/speech", json={"input": ssml})

        assert resp.status_code == 200
        assert texts == [speech, ssml[ssml.index("/>") + 2 : ssml.index("</speak>")]]
        pcm = _wav_pcm(resp.content)
        assert pcm.tolist() == (
            [32767] * 64 + [0] * round(22050 * break_ms / 1000) + [0] * 4410
        )

    @pytest.mark.parametrize("stream", [False, True])
    def test_ssml_over_the_size_limit_is_400(self, engine_factory, monkeypatch, stream):
        case = next(c for c in _SSML_FIXTURE["size_cases"] if c["error"])
        parts = case["ssml_parts"]
        text = parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]
        engine, _ = engine_factory(_PLAIN_INPUTS)
        calls = _fake_model(engine, monkeypatch)
        client = _ssml_client(engine, monkeypatch)

        resp = client.post("/v1/audio/speech", json={"input": text, "stream": stream})

        assert resp.status_code == 400
        assert calls == []


class TestOpenAIModels:
    def test_models_list(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        model = data["data"][0]
        assert model["id"] == "piper-plus"
        assert model["object"] == "model"
        assert model["owned_by"] == "piper-plus"
        assert isinstance(model["created"], int)


# ---- /v1/audio/speech/languages ----


class TestLanguages:
    def test_languages_list(self, client):
        resp = client.get("/v1/audio/speech/languages")
        assert resp.status_code == 200
        data = resp.json()
        # The model's codes plus the pt dialect codes (pt-dialect-contract.toml
        # [language_codes]) a client can send for a model with pt.
        assert data["languages"] == [
            "en",
            "es",
            "fr",
            "ja",
            "pt",
            "pt-BR",
            "pt-PT",
            "zh",
        ]

    def test_languages_sorted(self, client):
        resp = client.get("/v1/audio/speech/languages")
        languages = resp.json()["languages"]
        assert languages == sorted(languages)


# ---- existing endpoints still work ----


class TestExistingEndpoints:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "healthy"}

    def test_synthesize_get(self, client, mock_engine):
        resp = client.get("/synthesize", params={"text": "hello"})
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "audio/wav"
        mock_engine.synthesize.assert_called_once()


# ---- short-text warning ----


class TestShortTextWarning:
    """Strategy E: X-Piper-Plus-Warning header for short text inputs."""

    def test_short_text_has_warning_header(self, client):
        """Text with <=10 non-space chars should get the warning header."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},  # 5 chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_short_text_ja_has_warning_header(self, client):
        """Japanese short text should also trigger the warning."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "こんにちは", "language": "ja"},  # 5 chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_long_text_no_warning_header(self, client):
        """Text with >10 non-space chars should NOT get the warning header."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "This is a sufficiently long sentence for testing."},
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") is None

    def test_boundary_10_chars_has_warning(self, client):
        """Exactly 10 non-space chars should still trigger the warning."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "1234567890"},  # exactly 10 chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_boundary_11_chars_no_warning(self, client):
        """11 non-space chars should NOT trigger the warning."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "12345678901"},  # 11 chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") is None

    def test_spaces_excluded_from_count(self, client):
        """Spaces should not count toward the character threshold."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "a b c d e"},  # 5 non-space chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_fullwidth_spaces_excluded(self, client):
        """Full-width spaces (U+3000) should not count."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "あ\u3000い\u3000う"},  # 3 non-space chars
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_synthesize_get_short_text_warning(self, client):
        """GET /synthesize should also include the warning for short text."""
        resp = client.get("/synthesize", params={"text": "hi"})
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") == "short-text-input"

    def test_synthesize_get_long_text_no_warning(self, client):
        """GET /synthesize should NOT include the warning for long text."""
        resp = client.get(
            "/synthesize",
            params={"text": "This is a long enough sentence."},
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") is None

    def test_ssml_short_text_no_warning(self, client):
        """SSML text starting with <speak> should NOT trigger short-text warning."""
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "<speak>Hi</speak>"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") is None

    def test_ssml_synthesize_get_no_warning(self, client):
        """GET /synthesize with SSML should NOT trigger short-text warning."""
        resp = client.get(
            "/synthesize",
            params={"text": "<speak>Hi</speak>"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("x-piper-plus-warning") is None


# ---- PiperInferenceEngine input feed (issue #426) ----
#
# Verifies that MB-iSTFT-VITS2 + Voice Cloning models — whose ONNX graphs
# expose `speaker_embedding` / `speaker_embedding_mask` unconditionally
# (PR #320) — are fed the canonical zero-embedding + mask=0 fallback so
# ONNX Runtime does not reject the call with "Required inputs missing".
# The shape/dtype contract mirrors
# `src/python_run/piper_plus/voice.py` and `src/python/piper_train/export_onnx.py`.


class _FakeOnnxInput:
    def __init__(self, name: str, shape):
        self.name = name
        self.shape = shape


class _FakeOnnxOutput:
    def __init__(self, name: str):
        self.name = name


class _FakeOnnxSession:
    """Minimal ort.InferenceSession stand-in for input-feed assertions."""

    def __init__(self, input_specs, output_names=("output",), run_outputs=None):
        self._inputs = [_FakeOnnxInput(name, shape) for name, shape in input_specs]
        self._outputs = [_FakeOnnxOutput(name) for name in output_names]
        self.last_feed: dict | None = None
        # ``run_outputs(feed) -> {output name: array}`` lets a test return
        # ``durations`` and a waveform sized from them.
        self._run_outputs = run_outputs

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        # PiperInferenceEngine probes ``get_outputs()`` to detect whether the
        # graph exposes a ``durations`` tensor (needed for the new
        # /api/phoneme-timing endpoint). Older fakes only had get_inputs().
        return self._outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, input_feed):
        self.last_feed = input_feed
        if self._run_outputs is not None:
            produced = self._run_outputs(input_feed)
            names = output_names or [o.name for o in self._outputs]
            return [produced[name] for name in names]
        # Return a tiny 1-channel waveform: shape (1, 1, T) matches the
        # real model output, which `synthesize` squeezes to 1-D.
        return [np.zeros((1, 1, 1024), dtype=np.float32)]


@pytest.fixture()
def engine_factory(monkeypatch, tmp_path):
    """Build a PiperInferenceEngine wired to a fake ONNX session."""
    import inference as inference_mod

    def _factory(
        input_specs,
        *,
        audio=None,
        output_names=("output",),
        run_outputs=None,
        config_extra=None,
        config_update=None,
    ):
        session = _FakeOnnxSession(
            input_specs, output_names=output_names, run_outputs=run_outputs
        )
        monkeypatch.setattr(
            inference_mod, "create_session_with_cache", lambda *a, **kw: session
        )
        monkeypatch.setattr(inference_mod, "warmup_onnx_session", lambda *a, **kw: None)

        config = {
            "phoneme_id_map": {
                "_": [0],
                "a": [1],
                "k": [2],
                "o": [3],
                "n": [4],
                "i": [5],
                "ch": [6],
                "w": [7],
                "ha": [8],
                "^": [9],
                "$": [10],
            },
            "language_id_map": {"ja": 0, "en": 1},
        }
        if audio is not None:
            config["audio"] = audio
        config.update(config_extra or {})
        if config_update is not None:
            config.update(config_update)
            config = {k: v for k, v in config.items() if v is not None}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))
        engine = inference_mod.PiperInferenceEngine(
            "/nonexistent/model.onnx", str(config_path)
        )
        return engine, session

    return _factory


class TestSpeakerEmbeddingFeed:
    """Issue #426: MB-iSTFT-VITS2 ONNX models must receive
    speaker_embedding / speaker_embedding_mask or ORT raises
    "Required inputs missing"."""

    def test_detects_speaker_embedding_input(self, engine_factory):
        engine, _ = engine_factory(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
                ("prosody_features", ["batch", "seq", 3]),
                ("lid", ["batch"]),
                ("speaker_embedding", ["batch", 256]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        )
        assert engine.has_speaker_embedding is True
        assert engine.speaker_emb_dim == 256

    def test_absent_when_input_missing(self, engine_factory):
        engine, _ = engine_factory(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
            ]
        )
        assert engine.has_speaker_embedding is False
        assert engine.speaker_emb_dim is None
        # Synthesize must NOT inject speaker_embedding when the model
        # does not declare it (would raise InvalidArgument).
        engine.synthesize("a")
        feed_keys = set(engine.model.last_feed.keys())
        assert "speaker_embedding" not in feed_keys
        assert "speaker_embedding_mask" not in feed_keys

    def test_synthesize_feeds_zero_embedding_with_mask_zero(self, engine_factory):
        """Canonical contract: zero embedding + mask=0 → emb_g(sid) fallback.
        Mirrors src/python_run/piper_plus/voice.py:200-208."""
        engine, session = engine_factory(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
                ("prosody_features", ["batch", "seq", 3]),
                ("lid", ["batch"]),
                ("speaker_embedding", ["batch", 256]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        )
        engine.synthesize("a")

        assert session.last_feed is not None
        assert "speaker_embedding" in session.last_feed
        assert "speaker_embedding_mask" in session.last_feed

        spk_emb = session.last_feed["speaker_embedding"]
        assert spk_emb.shape == (1, 256)
        assert spk_emb.dtype == np.float32
        assert np.all(spk_emb == 0.0)

        mask = session.last_feed["speaker_embedding_mask"]
        assert mask.shape == (1, 1)
        assert mask.dtype == np.int64
        # mask=0 routes the model to emb_g(sid), not the zero vector.
        assert mask[0, 0] == 0

    _DYNAMIC_INPUTS = (
        ("input", ["batch", "seq"]),
        ("input_lengths", ["batch"]),
        ("scales", [3]),
        ("sid", ["batch"]),
        ("speaker_embedding", ["batch", "emb_dim"]),
        ("speaker_embedding_mask", ["batch", 1]),
    )

    def test_dynamic_dim_takes_config_speaker_embedding_dim(self, engine_factory):
        """A dynamic axis takes config.json's speaker_embedding_dim, resolved
        when the engine loads (docs/spec/inference-input-contract.toml
        [speaker_embedding.resolution], the rule of PR #1418)."""
        engine, session = engine_factory(
            list(self._DYNAMIC_INPUTS), config_extra={"speaker_embedding_dim": 7}
        )
        assert engine.speaker_emb_dim == 7
        engine.synthesize("a")
        assert session.last_feed["speaker_embedding"].shape == (1, 7)

    def test_dynamic_dim_without_config_dim_fails_to_load(self, engine_factory):
        """No 192 is guessed: the engine refuses to load (dim-unknown)."""
        with pytest.raises(
            ValueError, match=r"^piper-plus: speaker_embedding: dim-unknown"
        ):
            engine_factory(list(self._DYNAMIC_INPUTS))

    @pytest.mark.parametrize(
        ("shape", "config_dim", "code"),
        [
            (["batch", 256], 192, "config-dim-mismatch"),
            (["batch", "emb_dim"], "192", "invalid-config-dim"),
            (["batch", "emb_dim"], True, "invalid-config-dim"),
            (["batch", 256], 0, "invalid-config-dim"),
        ],
    )
    def test_bad_config_dim_fails_to_load(
        self, engine_factory, shape, config_dim, code
    ):
        with pytest.raises(
            ValueError, match=rf"^piper-plus: speaker_embedding: {code} \("
        ):
            engine_factory(
                [*self._DYNAMIC_INPUTS[:4], ("speaker_embedding", shape)],
                config_extra={"speaker_embedding_dim": config_dim},
            )

    def test_config_dim_is_ignored_without_speaker_embedding(self, engine_factory):
        engine, _ = engine_factory(
            list(self._DYNAMIC_INPUTS[:4]),
            config_extra={"speaker_embedding_dim": "abc"},
        )
        assert engine.speaker_emb_dim is None

    def test_zero_shot_export_without_mask_loads_and_gets_no_mask(self, engine_factory):
        """The current zero-shot exports declare speaker_embedding without
        speaker_embedding_mask (docs/spec/onnx-io-signature.toml). They used
        to be rejected at load time as "malformed" (PR #320 pairing), which
        made every one of them unusable here. [runtime_feed]: feed the mask
        only when the graph declares it, never refuse its absence."""
        engine, session = engine_factory(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("speaker_embedding", ["batch", 192]),
                ("lid", ["batch"]),
                ("prosody_features", ["batch", "seq", 3]),
            ]
        )
        assert engine.has_speaker_embedding is True
        assert engine.speaker_emb_dim == 192
        engine.synthesize("a", language="en")
        assert set(session.last_feed) == {
            "input",
            "input_lengths",
            "scales",
            "speaker_embedding",
            "lid",
            "prosody_features",
        }
        assert session.last_feed["speaker_embedding"].shape == (1, 192)
        assert not session.last_feed["speaker_embedding"].any()
        assert session.last_feed["lid"].tolist() == [1]

    def test_mask_without_embedding_is_fed_zero(self, engine_factory):
        """Every declared input is fed: a graph that declares only the mask
        gets mask 0 (no embedding) and no speaker_embedding."""
        engine, session = engine_factory(
            [
                ("input", ["batch", "seq"]),
                ("input_lengths", ["batch"]),
                ("scales", [3]),
                ("sid", ["batch"]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        )
        engine.synthesize("a")
        assert "speaker_embedding" not in session.last_feed
        assert session.last_feed["speaker_embedding_mask"].tolist() == [[0]]
        assert session.last_feed["sid"].tolist() == [0]

    def test_non_float32_audio_output_is_an_error(self, engine_factory):
        """[runtime_feed] audio_dtype_error: an FP16 audio output is refused
        instead of being read as float32."""
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            run_outputs=lambda _feed: {
                "output": np.zeros((1, 1, 1024), dtype=np.float16)
            },
        )
        with pytest.raises(ValueError, match=r"^piper-plus: output: wrong-dtype"):
            engine.synthesize("a")

    def test_audio_is_read_by_name_not_by_index(self, engine_factory):
        """The audio output is found by its name even when it is not the
        first output of the graph."""
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("durations", "output"),
            run_outputs=lambda feed: {
                "durations": np.ones((1, feed["input"].shape[1]), dtype=np.float32),
                "output": np.full((1, 1, 4096), 0.5, dtype=np.float32),
            },
        )
        audio = engine.synthesize("a")
        assert audio.dtype == np.int16
        # durations has one value per ID (a few dozen); read by index it
        # would come back as a handful of samples instead of the waveform.
        assert audio.size >= 256


_PLAIN_INPUTS_FOR_FEED = [
    ("input", ["batch", "seq"]),
    ("input_lengths", ["batch"]),
    ("scales", [3]),
]


# ---- [runtime_feed] cases added with the fixture's schema 2 ----
#
# tests/fixtures/onnx_io_kinds/cases.json is not in the image this file runs
# in (docker-build.yml mounts only this file), so these use fake sessions;
# src/python/tests/test_onnx_runtime_feed_kinds.py runs the engine on the
# real fixture models and compares every fed value with expected_feed.
_DURATIONS_WARNING = "piper-plus: durations: wrong-dtype"


def _outputs_with_durations(durations_dtype):
    def run_outputs(feed):
        n = feed["input"].shape[1]
        return {
            "output": np.full((1, 1, n * 256), 0.5, dtype=np.float32),
            "durations": np.ones((1, n), dtype=durations_dtype),
        }

    return run_outputs


class TestRuntimeFeedSchema2:
    def test_missing_output_is_an_error_before_the_run(self, engine_factory):
        """missing-output: no output named "output"; no other output (the
        "audio" here) is read as the audio, and the session never runs."""
        engine, session = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("audio", "durations"),
            run_outputs=lambda feed: {
                "audio": np.full((1, 1, 4096), 0.5, dtype=np.float32),
                "durations": np.ones((1, feed["input"].shape[1]), dtype=np.float32),
            },
        )
        with pytest.raises(ValueError, match=r"^piper-plus: output: missing"):
            engine.synthesize("a")
        with pytest.raises(ValueError, match=r"^piper-plus: output: missing"):
            engine.synthesize_with_timing("a")
        assert session.last_feed is None

    def test_int64_durations_returns_audio_and_warns(self, engine_factory, caplog):
        """int64-durations: the audio is returned, the durations are treated
        as absent, with a warning."""
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("output", "durations"),
            run_outputs=_outputs_with_durations(np.int64),
        )
        with caplog.at_level("WARNING"):
            audio = engine.synthesize("a")
        assert audio.dtype == np.int16
        assert audio.size > 0
        assert _DURATIONS_WARNING in caplog.text

    def test_int64_durations_gives_no_timing(self, engine_factory, caplog):
        """As for a graph without durations: None, which /api/phoneme-timing
        maps to 400."""
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("output", "durations"),
            run_outputs=_outputs_with_durations(np.int64),
        )
        with caplog.at_level("WARNING"):
            assert engine.synthesize_with_timing("a") is None
        assert _DURATIONS_WARNING in caplog.text

    def test_float32_durations_give_timing_without_warning(
        self, engine_factory, caplog
    ):
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("output", "durations"),
            run_outputs=_outputs_with_durations(np.float32),
        )
        with caplog.at_level("WARNING"):
            result = engine.synthesize_with_timing("a")
        assert result is not None
        assert result["phonemes"]
        assert _DURATIONS_WARNING not in caplog.text

    def test_reversed_output_order_gives_timing(self, engine_factory):
        """reversed-output-order: durations, output; both read by name."""
        run = _outputs_with_durations(np.float32)
        engine, _ = engine_factory(
            _PLAIN_INPUTS_FOR_FEED,
            output_names=("durations", "output"),
            run_outputs=run,
        )
        result = engine.synthesize_with_timing("a")
        assert result is not None
        assert result["phonemes"]

    def test_sid_is_fed_with_a_single_speaker_config(self, engine_factory):
        """sid-single-speaker-config: the graph declares sid; the speaker id
        (or 0) is fed whatever the config says."""
        engine, session = engine_factory(
            [*_PLAIN_INPUTS_FOR_FEED, ("sid", ["batch"])],
        )
        engine.synthesize("a", speaker_id=1)
        assert session.last_feed["sid"].dtype == np.int64
        assert session.last_feed["sid"].tolist() == [1]
        engine.synthesize("a")
        assert session.last_feed["sid"].tolist() == [0]

    def test_lid_is_fed_without_a_language_id_map(self, engine_factory):
        """lid-without-language-map: the model loads and lid 0 is fed."""
        engine, session = engine_factory([*_PLAIN_INPUTS_FOR_FEED, ("lid", ["batch"])])
        engine.language_id_map = {}
        engine.synthesize("a", language="en")
        assert session.last_feed["lid"].dtype == np.int64
        assert session.last_feed["lid"].tolist() == [0]

    def test_symbolic_embedding_width_feeds_192_zeros(self, engine_factory):
        """symbolic-embedding-width: the zero embedding is as wide as
        config.json's speaker_embedding_dim (192)."""
        engine, session = engine_factory(
            [
                *_PLAIN_INPUTS_FOR_FEED,
                ("speaker_embedding", ["batch", "embedding_dim"]),
            ],
            config_extra={"speaker_embedding_dim": 192},
        )
        engine.synthesize("a")
        emb = session.last_feed["speaker_embedding"]
        assert emb.shape == (1, 192)
        assert emb.dtype == np.float32
        assert not emb.any()
        assert "speaker_embedding_mask" not in session.last_feed


# ---- The SSML path reads the outputs as the plain path does ----
#
# An SSML input goes _synthesize_ssml -> _synthesize_plain(short_text=False)
# -> _run_model, a run of its own; it must read "output" by name and refuse
# or warn exactly like the plain path ([runtime_feed]).
_SSML_BREAK_MS = 100
_SSML_FEED_TEXT = f'<speak>a<break time="{_SSML_BREAK_MS}ms"/>a</speak>'


def _ssml_feed_engine(engine_factory, output_names, run_outputs):
    engine, session = engine_factory(
        _PLAIN_INPUTS_FOR_FEED,
        output_names=output_names,
        run_outputs=run_outputs,
    )
    return engine, session


class TestSsmlRuntimeFeed:
    def test_reversed_output_order_gives_the_audio(self, engine_factory, monkeypatch):
        """reversed-output-order: durations first, output second; the audio
        of each segment is "output", through the HTTP endpoint too."""
        engine, session = _ssml_feed_engine(
            engine_factory,
            ("durations", "output"),
            _outputs_with_durations(np.float32),
        )
        inference_mod = sys.modules[type(engine).__module__]
        audio = engine.synthesize(_SSML_FEED_TEXT)
        n = session.last_feed["input"].shape[1]
        speech = inference_mod.audio_float_to_int16(
            np.full(n * 256, 0.5, dtype=np.float32)
        )
        sr = engine.sample_rate
        expected = np.concatenate(
            [
                speech,
                np.zeros(round(sr * _SSML_BREAK_MS / 1000), dtype=np.int16),
                speech,
                np.zeros(round(engine.ssml_sentence_silence * sr), dtype=np.int16),
            ]
        )
        np.testing.assert_array_equal(audio, expected)

        client = _ssml_client(engine, monkeypatch)
        resp = client.post("/v1/audio/speech", json={"input": _SSML_FEED_TEXT})
        assert resp.status_code == 200
        np.testing.assert_array_equal(_wav_pcm(resp.content), expected)

    def test_missing_output_is_an_error_before_the_run(self, engine_factory):
        engine, session = _ssml_feed_engine(
            engine_factory,
            ("audio", "durations"),
            lambda feed: {
                "audio": np.full((1, 1, 4096), 0.5, dtype=np.float32),
                "durations": np.ones((1, feed["input"].shape[1]), dtype=np.float32),
            },
        )
        with pytest.raises(ValueError, match=r"^piper-plus: output: missing"):
            engine.synthesize(_SSML_FEED_TEXT)
        assert session.last_feed is None

    def test_float16_output_is_wrong_dtype(self, engine_factory):
        engine, session = _ssml_feed_engine(
            engine_factory,
            ("output",),
            lambda feed: {
                "output": np.full(
                    (1, 1, feed["input"].shape[1] * 256), 0.5, dtype=np.float16
                )
            },
        )
        with pytest.raises(ValueError, match=r"^piper-plus: output: wrong-dtype"):
            engine.synthesize(_SSML_FEED_TEXT)
        assert session.last_feed is not None

    def test_int64_durations_returns_audio_and_warns(self, engine_factory, caplog):
        engine, _ = _ssml_feed_engine(
            engine_factory,
            ("output", "durations"),
            _outputs_with_durations(np.int64),
        )
        with caplog.at_level("WARNING"):
            audio = engine.synthesize(_SSML_FEED_TEXT)
        assert audio.dtype == np.int16
        assert np.count_nonzero(audio) > 0
        assert _DURATIONS_WARNING in caplog.text

    def test_feed_is_the_plain_feed(self, engine_factory):
        """Each segment gets the declared inputs only, as the plain path."""
        engine, session = engine_factory(
            [
                *_PLAIN_INPUTS_FOR_FEED,
                ("sid", ["batch"]),
                ("lid", ["batch"]),
                ("speaker_embedding", ["batch", "embedding_dim"]),
            ],
            config_extra={"speaker_embedding_dim": 192},
        )
        engine.synthesize(_SSML_FEED_TEXT, language="en", speaker_id=1)
        feed = session.last_feed
        assert set(feed) == {
            "input",
            "input_lengths",
            "scales",
            "sid",
            "lid",
            "speaker_embedding",
        }
        assert feed["sid"].tolist() == [1]
        assert feed["lid"].tolist() == [1]
        assert feed["speaker_embedding"].shape == (1, 192)
        assert not feed["speaker_embedding"].any()


# ---- Audio settings from config.json (issue #1078) ----
#
# config.json names the frame hop ``audio.hop_size`` (``hop_length`` is not a
# key any exporter writes) and carries the model's sample rate. Both feed the
# phoneme timing (``hop_size / sample_rate * 1000`` ms per frame) and the WAV
# header, so a model that is not 22050 Hz / 256 must not fall back to them.

_PLAIN_INPUTS = [
    ("input", ["batch", "seq"]),
    ("input_lengths", ["batch"]),
    ("scales", [3]),
]


class TestAudioConfig:
    def test_reads_sample_rate_and_hop_size(self, engine_factory):
        engine, _ = engine_factory(
            _PLAIN_INPUTS, audio={"sample_rate": 44100, "hop_size": 512}
        )
        assert engine.sample_rate == 44100
        assert engine.hop_size == 512

    def test_defaults_without_audio_section(self, engine_factory):
        engine, _ = engine_factory(_PLAIN_INPUTS)
        assert engine.sample_rate == 22050
        assert engine.hop_size == 256

    def test_explicit_sample_rate_overrides_config(self, engine_factory, tmp_path):
        import inference as inference_mod

        engine_factory(_PLAIN_INPUTS, audio={"sample_rate": 44100})
        engine = inference_mod.PiperInferenceEngine(
            "/nonexistent/model.onnx", str(tmp_path / "config.json"), sample_rate=16000
        )
        assert engine.sample_rate == 16000

    def test_timing_uses_config_hop_size_and_sample_rate(self, engine_factory):
        def _outputs(feed):
            seq = feed["input"].shape[1]
            return {
                "output": np.zeros((1, 1, seq * 512), dtype=np.float32),
                "durations": np.full((1, seq), 2.0, dtype=np.float32),
            }

        engine, _ = engine_factory(
            _PLAIN_INPUTS,
            audio={"sample_rate": 44100, "hop_size": 512},
            output_names=("output", "durations"),
            run_outputs=_outputs,
        )
        result = engine.synthesize_with_timing("a")
        assert result["sample_rate"] == 44100
        frame_ms = 512 / 44100 * 1000.0
        assert result["phonemes"][0]["duration_ms"] == pytest.approx(2 * frame_ms)


# ---- Short-text mitigation (issue #1078) ----
#
# Same steps as PiperVoice (docs/spec/short-text-contract.toml): Strategy B
# lowers noise_scale / noise_w for fewer than 15 IDs; Strategy A pads a short
# sequence after BOS and before EOS and trims the padding from the audio by
# the model's durations; a longer sequence drops the EOS region (#499).
# Strategy A and the trims cut the audio of the first and last IDs, so they
# apply only when the IDs are bracketed by BOS (``^``) and EOS (``$``).

_BOS, _EOS = 9, 10
_HOP = 256


def _durations_outputs(feed):
    seq = feed["input"].shape[1]
    return {
        "output": np.full((1, 1, seq * _HOP), 0.5, dtype=np.float32),
        "durations": np.ones((1, seq), dtype=np.float32),
    }


@pytest.fixture()
def short_text_engine(engine_factory, monkeypatch):
    import inference as inference_mod

    def _build(phoneme_ids):
        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: (list(phoneme_ids), [None] * len(phoneme_ids)),
        )
        return engine_factory(
            _PLAIN_INPUTS,
            output_names=("output", "durations"),
            run_outputs=_durations_outputs,
        )

    return _build


def _assert_speech_then_silence(audio, speech_samples: int, engine) -> None:
    """One sentence: *speech_samples* of audio, then the sentence silence."""
    silence = int(engine.sentence_silence * engine.sample_rate)
    assert len(audio) == speech_samples + silence
    assert np.all(np.asarray(audio)[:speech_samples] != 0)
    assert np.all(np.asarray(audio)[speech_samples:] == 0)


class TestShortTextMitigation:
    def test_short_input_lowers_noise_scales(self, short_text_engine):
        engine, session = short_text_engine([5, 6, 7, 5, 6])
        engine.synthesize("x", noise_scale=0.4, length_scale=1.0, noise_scale_w=0.5)
        # 5 IDs: ratio 1/3, floors 0.5 (noise_scale) and 0.4 (noise_w).
        assert session.last_feed["scales"].tolist() == pytest.approx([0.2, 1.0, 0.2])

    def test_bracketed_short_input_is_padded_and_trimmed(self, short_text_engine):
        engine, session = short_text_engine([_BOS, 5, 6, 7, _EOS])
        audio = engine.synthesize("x")
        fed = session.last_feed["input"][0].tolist()
        assert fed == [_BOS, 0, 0, 0, 0, 0, 5, 6, 7, 0, 0, 0, 0, 0, _EOS]
        # 15 frames of audio; BOS + 5 front pads and 5 back pads + EOS go.
        # Then the sentence silence (Issue #1503).
        _assert_speech_then_silence(audio, (15 - 6 - 6) * _HOP, engine)

    def test_long_bracketed_input_drops_the_eos_region(self, short_text_engine):
        ids = [_BOS] + [5] * 18 + [_EOS]
        engine, session = short_text_engine(ids)
        audio = engine.synthesize("x")
        assert session.last_feed["input"][0].tolist() == ids
        _assert_speech_then_silence(audio, (len(ids) - 1) * _HOP, engine)

    def test_unbracketed_input_is_neither_padded_nor_trimmed(self, short_text_engine):
        engine, session = short_text_engine([5, 6, 7, 5, 6])
        audio = engine.synthesize("x")
        assert session.last_feed["input"][0].tolist() == [5, 6, 7, 5, 6]
        _assert_speech_then_silence(audio, 5 * _HOP, engine)

    def test_stream_applies_it_per_sentence(self, short_text_engine):
        engine, session = short_text_engine([_BOS, 5, 6, 7, _EOS])
        chunks = [
            np.frombuffer(chunk, dtype="<i2")
            for chunk in engine.synthesize_stream_pcm("One. Two.")
        ]
        assert session.last_feed["input"].shape[1] == 15
        # Each sentence's chunk ends with the sentence silence (Issue #1503).
        assert len(chunks) == 2
        for chunk in chunks:
            _assert_speech_then_silence(chunk, (15 - 6 - 6) * _HOP, engine)


class TestStreamInferenceCount:
    """``synthesize_stream_pcm`` runs one inference per sentence (Issue #1089).

    A fake session counts its runs. ``stream=true`` on ``/v1/audio/speech``
    writes each chunk as it is yielded, so the n-th sentence must be out
    after n inferences: a stream that synthesized the whole input first, or
    every sentence before yielding any, fails on the counts. The sentences
    are the shared ``split_cases`` of ``tests/fixtures/text_splitter``.
    """

    @pytest.mark.parametrize(
        "case", _SPLIT_CASES, ids=[c["input"] for c in _SPLIT_CASES]
    )
    def test_one_inference_per_sentence(self, short_text_engine, case):
        engine, session = short_text_engine([_BOS, 5, 6, 7, _EOS])
        runs: list[int] = []
        real_run = session.run

        def _counting_run(*args, **kwargs):
            runs.append(1)
            return real_run(*args, **kwargs)

        session.run = _counting_run

        runs_at_chunk = [len(runs) for _ in engine.synthesize_stream_pcm(case["input"])]

        expected = len(case["expected"])
        assert len(runs) == expected, case["input"]
        # The first chunk comes out after exactly one inference.
        assert runs_at_chunk == list(range(1, expected + 1)), case["input"]

    def test_close_after_first_chunk_runs_no_more_inference(self, short_text_engine):
        """Closing the stream after one chunk infers none of the sentences left.

        The [[iterator_cancel.runtimes]] entry of streaming-api-contract.toml
        (Issue #1416): the caller stops a stream by closing the generator, and
        the sentences after the one already out are never synthesized.
        """
        engine, session = short_text_engine([_BOS, 5, 6, 7, _EOS])
        runs: list[int] = []
        real_run = session.run

        def _counting_run(*args, **kwargs):
            runs.append(1)
            return real_run(*args, **kwargs)

        session.run = _counting_run

        stream = engine.synthesize_stream_pcm("One. Two. Three.")
        next(stream)
        stream.close()

        assert len(runs) == 1
        with pytest.raises(StopIteration):
            next(stream)
        assert len(runs) == 1


# ---- Non-streaming synthesis, sentence by sentence (Issue #1503) ----
#
# docs/spec/streaming-api-contract.toml [non_streaming]: an entry point that
# returns the whole text's audio at once splits plain text by the
# text-splitter contract, infers each sentence once, and lays out
# [sentence audio (its own Strategy A / B and trims)] +
# trunc(sentence_silence * sample_rate) zeros for every sentence, the last
# included (default 0.2 s). Strategy C is not applied by this server
# (short-text-contract.toml exceptions). The texts and sentences are the
# shared ``split_cases`` of tests/fixtures/text_splitter/contract.json.

_SPEECH_SAMPLE = 32767  # the fake model's constant 0.5, normalized to int16


def _per_sentence_ids(sentence: str) -> list[int]:
    # Long enough for no Strategy A padding; the length tells the sentences
    # apart in the audio.
    return [_BOS] + [5] * (20 + len(sentence)) + [_EOS]


def _per_sentence_layout(sentences, silence_samples: int) -> np.ndarray:
    parts: list[np.ndarray] = []
    for sentence in sentences:
        # A long bracketed input drops the EOS region (TestShortTextMitigation).
        unit = (len(_per_sentence_ids(sentence)) - 1) * _HOP
        parts.append(np.full(unit, _SPEECH_SAMPLE, dtype=np.int16))
        parts.append(np.zeros(silence_samples, dtype=np.int16))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


@pytest.fixture()
def per_sentence_engine(engine_factory, monkeypatch):
    """An engine whose phonemizer records each text and whose model counts runs."""
    import inference as inference_mod

    spoken: list[str] = []
    runs: list[int] = []

    def _phonemize(text, *_a, **_kw):
        spoken.append(text)
        ids = _per_sentence_ids(text)
        return ids, [None] * len(ids)

    monkeypatch.setattr(inference_mod, "text_to_phoneme_ids_and_prosody", _phonemize)
    engine, session = engine_factory(
        _PLAIN_INPUTS,
        output_names=("output", "durations"),
        run_outputs=_durations_outputs,
    )
    real_run = session.run

    def _counting_run(*args, **kwargs):
        runs.append(1)
        return real_run(*args, **kwargs)

    session.run = _counting_run
    return engine, spoken, runs


_NON_EMPTY_SPLIT_CASES = [c for c in _SPLIT_CASES if c["expected"]]


class TestNonStreamingPerSentence:
    """Every non-streaming entry point infers per sentence (Issue #1503)."""

    def test_default_sentence_silence_is_0_2(self):
        assert PiperInferenceEngine.sentence_silence == 0.2

    @pytest.mark.parametrize(
        "case", _SPLIT_CASES, ids=[c["input"] for c in _SPLIT_CASES]
    )
    def test_engine_synthesize_split_case(self, per_sentence_engine, case):
        engine, spoken, runs = per_sentence_engine

        audio = engine.synthesize(case["input"])

        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        np.testing.assert_array_equal(
            audio,
            _per_sentence_layout(case["expected"], int(0.2 * engine.sample_rate)),
        )

    @pytest.mark.parametrize(
        "case", _NON_EMPTY_SPLIT_CASES, ids=[c["input"] for c in _NON_EMPTY_SPLIT_CASES]
    )
    def test_speech_endpoint_split_case(self, per_sentence_engine, monkeypatch, case):
        engine, spoken, runs = per_sentence_engine
        client = _ssml_client(engine, monkeypatch)

        resp = client.post("/v1/audio/speech", json={"input": case["input"]})

        assert resp.status_code == 200
        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        np.testing.assert_array_equal(
            _wav_pcm(resp.content),
            _per_sentence_layout(case["expected"], int(0.2 * engine.sample_rate)),
        )

    @pytest.mark.parametrize(
        "case", _NON_EMPTY_SPLIT_CASES, ids=[c["input"] for c in _NON_EMPTY_SPLIT_CASES]
    )
    def test_get_synthesize_split_case(self, per_sentence_engine, monkeypatch, case):
        engine, spoken, runs = per_sentence_engine
        client = _ssml_client(engine, monkeypatch)

        resp = client.get("/synthesize", params={"text": case["input"]})

        assert resp.status_code == 200
        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        np.testing.assert_array_equal(
            _wav_pcm(resp.content),
            _per_sentence_layout(case["expected"], int(0.2 * engine.sample_rate)),
        )

    @pytest.mark.parametrize(
        "case", _NON_EMPTY_SPLIT_CASES, ids=[c["input"] for c in _NON_EMPTY_SPLIT_CASES]
    )
    def test_streaming_speech_endpoint_matches_non_streaming(
        self, per_sentence_engine, monkeypatch, case
    ):
        # stream=true sends the same samples, each sentence's chunk followed
        # by its silence, as PiperVoice.synthesize_stream_raw does.
        engine, spoken, runs = per_sentence_engine
        client = _ssml_client(engine, monkeypatch)

        with client.stream(
            "POST", "/v1/audio/speech", json={"input": case["input"], "stream": True}
        ) as resp:
            body = b"".join(resp.iter_bytes())

        assert resp.status_code == 200
        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        np.testing.assert_array_equal(
            np.frombuffer(body[44:], dtype="<i2"),
            _per_sentence_layout(case["expected"], int(0.2 * engine.sample_rate)),
        )

    def test_sentence_silence_is_truncated_not_rounded(self, per_sentence_engine):
        engine, _spoken, _runs = per_sentence_engine
        # 0.00007 s * 22050 Hz = 1.5435 samples: trunc 1, round 2.
        engine.sentence_silence = 0.00007

        audio = engine.synthesize("Hello. World!")

        np.testing.assert_array_equal(
            audio, _per_sentence_layout(["Hello.", "World!"], 1)
        )

    def test_zero_sentence_silence_joins_the_sentences(self, per_sentence_engine):
        engine, _spoken, runs = per_sentence_engine
        engine.sentence_silence = 0.0

        audio = engine.synthesize("Hello. World!")

        assert len(runs) == 2
        np.testing.assert_array_equal(
            audio, _per_sentence_layout(["Hello.", "World!"], 0)
        )


# ---- Phoneme timing, sentence by sentence (Issue #1503) ----
#
# synthesize_with_timing (POST /api/phoneme-timing) infers each sentence as
# synthesize does (same split, Strategy A / B and trims) and shifts each
# sentence's entries by the samples emitted before it: the earlier sentences'
# audio plus trunc(sentence_silence * sample_rate) after each
# (docs/spec/phoneme-timing-contract.toml [concatenation]).

_FRAME_MS = _HOP / 22050 * 1000
_MULTI_SENTENCE_SPLIT_CASES = [c for c in _SPLIT_CASES if len(c["expected"]) >= 2]


@pytest.fixture()
def timing_engine(engine_factory, monkeypatch):
    """An engine whose encoder records each text and whose model counts runs."""
    import inference as inference_mod

    spoken: list[str] = []
    runs: list[int] = []

    def _encode(text, *_a, **_kw):
        spoken.append(text)
        ids = _per_sentence_ids(text)
        return inference_mod.EncodedPhonemes(
            phoneme_ids=ids,
            prosody_features=[None] * len(ids),
            id_tokens=[f"t{i}" for i in range(len(ids))],
        )

    monkeypatch.setattr(inference_mod, "_encode", _encode)
    engine, session = engine_factory(
        _PLAIN_INPUTS,
        output_names=("output", "durations"),
        run_outputs=_durations_outputs,
    )
    real_run = session.run

    def _counting_run(*args, **kwargs):
        runs.append(1)
        return real_run(*args, **kwargs)

    session.run = _counting_run
    return engine, spoken, runs


def _assert_per_sentence_timing(result, sentences, sample_rate: int) -> None:
    """Each sentence's entries start at the samples emitted before it.

    ``_per_sentence_ids`` has no PAD / BOS / EOS id of the timing walk
    (0 / 1 / 2), so every id gets an entry, one frame each.
    """
    silence = int(0.2 * sample_rate)
    entries = list(result["phonemes"])
    emitted = 0
    for sentence in sentences:
        ids = _per_sentence_ids(sentence)
        group, entries = entries[: len(ids)], entries[len(ids) :]
        offset_ms = emitted / sample_rate * 1000.0
        assert [e["phoneme"] for e in group] == [f"t{i}" for i in range(len(ids))]
        for i, entry in enumerate(group):
            assert entry["start_ms"] == pytest.approx(offset_ms + i * _FRAME_MS)
            assert entry["end_ms"] == pytest.approx(offset_ms + (i + 1) * _FRAME_MS)
        # The sentence's audio (EOS region trimmed) and its silence.
        emitted += (len(ids) - 1) * _HOP + silence
    assert entries == []


class TestTimingPerSentence:
    @pytest.mark.parametrize(
        "case",
        _MULTI_SENTENCE_SPLIT_CASES,
        ids=[c["input"] for c in _MULTI_SENTENCE_SPLIT_CASES],
    )
    def test_engine_timing_split_case(self, timing_engine, case):
        engine, spoken, runs = timing_engine

        result = engine.synthesize_with_timing(case["input"])

        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        _assert_per_sentence_timing(result, case["expected"], engine.sample_rate)

    @pytest.mark.parametrize(
        "case",
        _MULTI_SENTENCE_SPLIT_CASES,
        ids=[c["input"] for c in _MULTI_SENTENCE_SPLIT_CASES],
    )
    def test_http_timing_split_case(self, timing_engine, monkeypatch, case):
        engine, spoken, runs = timing_engine
        client = _ssml_client(engine, monkeypatch)

        resp = client.post("/api/phoneme-timing", json={"text": case["input"]})

        assert resp.status_code == 200
        assert spoken == case["expected"], case["input"]
        assert len(runs) == len(case["expected"]), case["input"]
        _assert_per_sentence_timing(resp.json(), case["expected"], engine.sample_rate)

    def test_total_duration_is_the_delivered_audio(self, timing_engine):
        # [calculation.total_duration_ms]: the length of the audio
        # synthesize() sends (each sentence's trimmed audio and the silence
        # after it, the last included), not the cursor walk.
        engine, _spoken, _runs = timing_engine

        result = engine.synthesize_with_timing("Hello. World!")

        silence = int(0.2 * 22050)
        delivered = sum(
            (len(_per_sentence_ids(s)) - 1) * _HOP + silence
            for s in ("Hello.", "World!")
        )
        assert result["total_duration_ms"] == pytest.approx(
            delivered / 22050 * 1000.0
        )
        assert len(engine.synthesize("Hello. World!")) == delivered

    def test_padded_sentence_moves_back_by_its_front_trim(
        self, engine_factory, monkeypatch
    ):
        """A short sentence is padded (Strategy A) as in synthesize. As in
        PiperVoice.synthesize_with_timing, its walk runs over the IDs fed
        (PAD / BOS / EOS advance the cursor, no entry) and moves back by the
        samples the trim cut from its start (BOS + front pads,
        [calculation.post_trim_offset]); the next sentence starts at the
        samples emitted before it (the trimmed audio and the sentence
        silence)."""
        import inference as inference_mod

        id_map = {"_": [0], "^": [1], "$": [2], "a": [5], "k": [6], "o": [7]}
        short_ids = [1, 5, 0, 6, 0, 7, 2]  # 7 IDs: padded to 15 (4 + 4)

        monkeypatch.setattr(
            inference_mod,
            "_encode",
            lambda *_a, **_kw: inference_mod.EncodedPhonemes(
                phoneme_ids=list(short_ids),
                prosody_features=[None] * len(short_ids),
                id_tokens=["^", "a", "_", "k", "_", "o", "$"],
            ),
        )
        engine, session = engine_factory(
            _PLAIN_INPUTS,
            output_names=("output", "durations"),
            run_outputs=_durations_outputs,
            config_update={"phoneme_id_map": id_map},
        )

        result = engine.synthesize_with_timing("Hi. Bye.")

        assert session.last_feed["input"].shape[1] == 15
        # Fed: [BOS, PAD x 4, a, PAD, k, PAD, o, PAD x 4, EOS], one frame each:
        # a, k, o at frames 5, 7, 9 of the sentence's walk.
        # 15 frames of audio; BOS + 4 front pads (5 frames, from the start)
        # and 4 back pads + EOS are trimmed, so a, k, o sit at frames 0, 2, 4
        # of the 5 frames the sentence emits, then its silence.
        unit_samples = (15 - 5 - 5) * _HOP
        silence = int(0.2 * 22050)
        second_ms = (unit_samples + silence) / 22050 * 1000.0
        starts = [e["start_ms"] for e in result["phonemes"]]
        assert [e["phoneme"] for e in result["phonemes"]] == ["a", "k", "o"] * 2
        assert starts == pytest.approx(
            [f * _FRAME_MS for f in (0, 2, 4)]
            + [second_ms + f * _FRAME_MS for f in (0, 2, 4)]
        )
        # Both sentences and the silence after each.
        assert result["total_duration_ms"] == pytest.approx(
            2 * (unit_samples + silence) / 22050 * 1000.0
        )


# ---- Phoneme timing after the post-trims (Issue #1447) ----
#
# docs/spec/phoneme-timing-contract.toml:
#   [calculation.post_trim_offset]   a padded sentence's entries move back by
#                                    the samples its durations-based trim cut
#                                    from the start (BOS + front pads);
#   [calculation.frame_quantization] the walk counts ceil(max(d, 0)) frames;
#   [calculation.total_duration_ms]  the length of the audio the caller gets
#                                    (every sentence and the silence after
#                                    each, the last included).
# The cases come from tests/fixtures/phoneme_timing/ (post_trim_offset_cases
# .json and golden_matrix.json); inside the image docker-build.yml mounts
# them next to this file.


def _find_timing_fixture(mounted_name: str, name: str) -> Path:
    here = Path(__file__).resolve().parent
    mounted = here / mounted_name
    if mounted.exists():
        return mounted
    for parent in here.parents:
        candidate = parent / "tests" / "fixtures" / "phoneme_timing" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"tests/fixtures/phoneme_timing/{name} not found; inside the image "
        f"docker-build.yml mounts it as {mounted_name}"
    )


_POST_TRIM_DOC = json.loads(
    _find_timing_fixture(
        "post_trim_offset_cases.json", "post_trim_offset_cases.json"
    ).read_text(encoding="utf-8")
)
_POST_TRIM_CASES = _POST_TRIM_DOC["cases"]
_POST_TRIM_TOL_MS = _POST_TRIM_DOC["tolerance_ms"]
_GOLDEN_TIMING_DOC = json.loads(
    _find_timing_fixture(
        "phoneme_timing_golden_matrix.json", "golden_matrix.json"
    ).read_text(encoding="utf-8")
)
# "empty" has no ID, and the endpoint reads no text without one.
_GOLDEN_TIMING_CASES = [
    c for c in _GOLDEN_TIMING_DOC["cases"] if c["inputs"]["durations"]
]

# A sentence before the case's sentence, which moves the case by the samples
# emitted before it: unpadded (15 IDs) and an EOS duration of 0, so no trim
# cuts it and its audio is the model audio as returned.
_LEAD_IDS = [1, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 2]
_LEAD_TEXT, _CASE_TEXT = "Lead.", "Case."


def _post_trim_id_map() -> dict[str, list[int]]:
    ids = {i for c in _POST_TRIM_CASES for i in c["expected"]["phoneme_ids_fed"]} | set(
        _LEAD_IDS
    )
    id_map = {"_": [0], "^": [1], "$": [2]}
    for i in sorted(ids - {0, 1, 2}):
        id_map[f"p{i}"] = [i]
    return id_map


def _token(i: int) -> str:
    return {0: "_", 1: "^", 2: "$"}.get(i, f"p{i}")


def _queued_model(outputs: list[tuple[list[int] | None, int, list[float]]]):
    """``run_outputs`` returning ``(ids expected, audio samples, durations)``
    per run, in order; ``fed`` records the IDs each run was given."""
    queue = list(outputs)
    fed: list[list[int]] = []

    def _run(feed):
        ids = np.asarray(feed["input"]).reshape(-1).tolist()
        fed.append(ids)
        expected_ids, n, durations = queue.pop(0)
        if expected_ids is not None:
            assert ids == expected_ids
        # Distinct non-zero samples (the trims cut by durations, not RMS).
        audio = (np.arange(n, dtype=np.float32) % 997 + 1) / 997.0
        return {
            "output": audio.reshape(1, 1, -1),
            "durations": np.asarray(durations, dtype=np.float32).reshape(1, -1),
        }

    return _run, fed, queue


def _encode_by_text(monkeypatch, ids_by_text: dict[str, list[int]], tokens=None):
    import inference as inference_mod

    def _encode(text, *_a, **_kw):
        ids = list(ids_by_text[text])
        return inference_mod.EncodedPhonemes(
            phoneme_ids=ids,
            prosody_features=[None] * len(ids),
            id_tokens=list(tokens[text]) if tokens else [_token(i) for i in ids],
        )

    monkeypatch.setattr(inference_mod, "_encode", _encode)


def _timing_via(entry: str, engine, monkeypatch, text: str) -> dict:
    """``synthesize_with_timing`` directly or through POST /api/phoneme-timing."""
    if entry == "engine":
        return engine.synthesize_with_timing(text)
    resp = _ssml_client(engine, monkeypatch).post(
        "/api/phoneme-timing", json={"text": text}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestTimingPostTrimOffset:
    @pytest.mark.parametrize("entry", ["engine", "http"])
    @pytest.mark.parametrize(
        "case", _POST_TRIM_CASES, ids=[c["name"] for c in _POST_TRIM_CASES]
    )
    def test_fixture_case(self, engine_factory, monkeypatch, case, entry):
        inp, exp = case["inputs"], case["expected"]
        sample_rate = inp["sample_rate"]
        silence = int(SENTENCE_SILENCE * sample_rate)
        offset = inp["unit_offset_samples"]

        outputs = []
        ids_by_text = {_CASE_TEXT: inp["phoneme_ids"]}
        text = _CASE_TEXT
        lead_entries = 0
        if offset:
            # The lead sentence's audio and its silence come before the case.
            lead_samples = offset - silence
            assert lead_samples > 0
            outputs.append((_LEAD_IDS, lead_samples, [1.0] * 14 + [0.0]))
            ids_by_text[_LEAD_TEXT] = _LEAD_IDS
            text = f"{_LEAD_TEXT} {_CASE_TEXT}"
            lead_entries = sum(1 for i in _LEAD_IDS if i not in (0, 1, 2))
        outputs.append(
            (exp["phoneme_ids_fed"], exp["model_audio_samples"], inp["durations"])
        )
        run, _fed, queue = _queued_model(outputs)
        _encode_by_text(monkeypatch, ids_by_text)
        engine, _ = engine_factory(
            _PLAIN_INPUTS,
            audio={"sample_rate": sample_rate, "hop_size": inp["hop_length"]},
            output_names=("output", "durations"),
            run_outputs=run,
            config_update={"phoneme_id_map": _post_trim_id_map()},
        )
        assert engine.sentence_silence == SENTENCE_SILENCE

        result = _timing_via(entry, engine, monkeypatch, text)

        assert queue == []
        entries = result["phonemes"][lead_entries:]
        assert [e["phoneme"] for e in entries] == [
            _token(x["phoneme_id"]) for x in exp["entries"]
        ]
        for got, want in zip(entries, exp["entries"], strict=True):
            for key in ("start_ms", "end_ms", "duration_ms"):
                assert got[key] == pytest.approx(want[key], abs=_POST_TRIM_TOL_MS), (
                    key,
                    want["phoneme_id"],
                )
        # Every entry lies inside the unit's delivered audio.
        assert entries[0]["start_ms"] >= exp["unit_start_ms"] - _POST_TRIM_TOL_MS
        assert entries[-1]["end_ms"] <= exp["unit_end_ms"] + _POST_TRIM_TOL_MS
        # The audio the caller gets: what came before, the trimmed unit, and
        # the silence after it.
        total_samples = offset + exp["unit_audio_samples"] + silence
        assert result["total_duration_ms"] == pytest.approx(
            total_samples / sample_rate * 1000.0, abs=_POST_TRIM_TOL_MS
        )


class TestTimingFrameQuantization:
    """[calculation.frame_quantization]: the walk counts ceil(max(d, 0))
    frames; golden_matrix.json's cases through the endpoint. The IDs are not
    bracketed by BOS / EOS, so no trim cuts the audio and no entry is
    dropped."""

    @pytest.mark.parametrize("entry", ["engine", "http"])
    @pytest.mark.parametrize(
        "case", _GOLDEN_TIMING_CASES, ids=[c["name"] for c in _GOLDEN_TIMING_CASES]
    )
    def test_golden_case(self, engine_factory, monkeypatch, case, entry):
        inp, exp = case["inputs"], case["expected"]
        sample_rate, hop = inp["sample_rate"], inp["hop_length"]
        ids = [20 + i for i in range(len(inp["durations"]))]
        frames = sum(math.ceil(max(d, 0.0)) for d in inp["durations"])
        # The model audio is the ceil'd frames (one hop at least: the server
        # normalises the audio by its peak, which an empty array has not).
        audio_samples = max(frames, 1) * hop
        run, _fed, queue = _queued_model([(ids, audio_samples, inp["durations"])])
        _encode_by_text(
            monkeypatch, {_CASE_TEXT: ids}, tokens={_CASE_TEXT: inp["phoneme_tokens"]}
        )
        id_map = {"_": [0], "^": [1], "$": [2]}
        id_map.update({f"g{i}": [i] for i in ids})
        engine, _ = engine_factory(
            _PLAIN_INPUTS,
            audio={"sample_rate": sample_rate, "hop_size": hop},
            output_names=("output", "durations"),
            run_outputs=run,
            config_update={"phoneme_id_map": id_map},
        )

        result = _timing_via(entry, engine, monkeypatch, _CASE_TEXT)

        assert queue == []
        assert [e["phoneme"] for e in result["phonemes"]] == [
            p["phoneme"] for p in exp["phonemes"]
        ]
        for got, want in zip(result["phonemes"], exp["phonemes"], strict=True):
            for key in ("start_ms", "end_ms", "duration_ms"):
                assert got[key] == pytest.approx(want[key], abs=1e-6), key
        # The unit's audio (nothing trimmed) and the silence after it; the
        # golden total is the walk alone.
        silence = int(SENTENCE_SILENCE * sample_rate)
        assert result["total_duration_ms"] == pytest.approx(
            (audio_samples + silence) / sample_rate * 1000.0, abs=1e-6
        )

    def test_negative_duration_is_clamped_with_a_warning(
        self, engine_factory, monkeypatch, caplog
    ):
        """[calculation.negative_handling]: clamp to 0 and log a warning."""
        ids = [20, 21, 22]
        run, _fed, _queue = _queued_model([(ids, 8 * _HOP, [3.0, -2.0, 5.0])])
        _encode_by_text(monkeypatch, {_CASE_TEXT: ids})
        engine, _ = engine_factory(
            _PLAIN_INPUTS,
            output_names=("output", "durations"),
            run_outputs=run,
            config_update={"phoneme_id_map": {"_": [0], "^": [1], "$": [2]}},
        )

        with caplog.at_level("WARNING"):
            result = engine.synthesize_with_timing(_CASE_TEXT)

        assert [e["duration_ms"] for e in result["phonemes"]] == pytest.approx(
            [3 * _FRAME_MS, 0.0, 5 * _FRAME_MS]
        )
        assert any(
            "negative phoneme duration" in r.getMessage() for r in caplog.records
        )


# ---- Auth (Bearer token) ----
#
# PIPER_PLUS_API_KEYS unset → auth disabled (backward compatible).
# PIPER_PLUS_API_KEYS set    → Authorization: Bearer <key> required, else 401.
# /health is always exempt so load balancer probes don't get 401.
#
# Auth/rate-limit settings are resolved inside create_app(), so each test
# builds a fresh app via monkeypatched env vars. Limiter state is per-app
# so default-disabled rate-limit tests don't interact with these.


@pytest.fixture()
def make_client(mock_engine, monkeypatch):
    """Factory that builds a TestClient with env-var-driven config."""

    def _make(**env):
        for key, val in env.items():
            if val is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, val)
        # Disable rate limiting by default for non-rate-limit tests so the
        # 30/minute speech limit doesn't bleed across cases.
        if "PIPER_PLUS_RATE_LIMIT_ENABLED" not in env:
            monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        app = create_app(mock_engine, __file__)
        return TestClient(app)

    return _make


class TestAuthDisabledByDefault:
    """Backward compat: PIPER_PLUS_API_KEYS unset → no auth required."""

    def test_speech_no_auth_header_succeeds(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=None)
        resp = client.post("/v1/audio/speech", json={"input": "hello"})
        assert resp.status_code == 200

    def test_models_no_auth_header_succeeds(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=None)
        resp = client.get("/v1/models")
        assert resp.status_code == 200

    def test_empty_string_treated_as_unset(self, make_client):
        """PIPER_PLUS_API_KEYS='' (empty) must NOT enable auth."""
        client = make_client(PIPER_PLUS_API_KEYS="")
        resp = client.post("/v1/audio/speech", json={"input": "hello"})
        assert resp.status_code == 200


class TestAuthEnabled:
    """PIPER_PLUS_API_KEYS set → Bearer required on protected endpoints."""

    # Fixture token used in env vars + Authorization headers below.
    # Intentionally NOT shaped like `sk-...` to avoid generic-api-key
    # heuristics (gitleaks, GitHub secret scanning) misfiring on test data.
    KEY = "piper-unit-test-token-00"  # gitleaks:allow

    def test_speech_missing_auth_returns_401(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.post("/v1/audio/speech", json={"input": "hello"})
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"

    def test_speech_valid_bearer_returns_200(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": f"Bearer {self.KEY}"},
        )
        assert resp.status_code == 200

    def test_speech_wrong_key_returns_401(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert resp.status_code == 401

    def test_speech_malformed_header_returns_401(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        # No "Bearer " prefix
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": self.KEY},
        )
        assert resp.status_code == 401

    def test_speech_basic_scheme_rejected(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": f"Basic {self.KEY}"},
        )
        assert resp.status_code == 401

    def test_bearer_scheme_case_insensitive(self, make_client):
        """Authorization scheme matches case-insensitively (RFC 7235)."""
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": f"bearer {self.KEY}"},
        )
        assert resp.status_code == 200

    def test_multiple_keys_any_valid(self, make_client):
        """Comma-separated keys: any one of them authorizes."""
        client = make_client(PIPER_PLUS_API_KEYS=f"key-one,{self.KEY},key-three")
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello"},
            headers={"Authorization": "Bearer key-three"},
        )
        assert resp.status_code == 200

    def test_health_skips_auth(self, make_client):
        """/health must remain open for load balancer probes."""
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "healthy"}

    def test_models_requires_auth(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.get("/v1/models")
        assert resp.status_code == 401

    def test_models_with_auth_succeeds(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {self.KEY}"},
        )
        assert resp.status_code == 200

    def test_languages_requires_auth(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.get("/v1/audio/speech/languages")
        assert resp.status_code == 401

    def test_synthesize_requires_auth(self, make_client):
        client = make_client(PIPER_PLUS_API_KEYS=self.KEY)
        resp = client.get("/synthesize", params={"text": "hi"})
        assert resp.status_code == 401


# ---- Rate limiting (slowapi, per-IP) ----


class TestRateLimitDisabled:
    """PIPER_PLUS_RATE_LIMIT_ENABLED=false → no 429 regardless of request volume."""

    def test_speech_no_429_when_disabled(self, make_client):
        client = make_client(
            PIPER_PLUS_RATE_LIMIT_ENABLED="false",
            PIPER_PLUS_RATE_LIMIT_SPEECH="2/minute",
        )
        for _ in range(5):
            resp = client.post("/v1/audio/speech", json={"input": "hi"})
            assert resp.status_code == 200


class TestRateLimitEnabled:
    """PIPER_PLUS_RATE_LIMIT_ENABLED=true (default) → 429 after limit exceeded."""

    def test_speech_429_after_limit(self, make_client):
        # 2/minute keeps the test fast and deterministic without sleeping.
        client = make_client(
            PIPER_PLUS_RATE_LIMIT_ENABLED="true",
            PIPER_PLUS_RATE_LIMIT_SPEECH="2/minute",
        )
        # First two should pass, third should be 429.
        assert client.post("/v1/audio/speech", json={"input": "a"}).status_code == 200
        assert client.post("/v1/audio/speech", json={"input": "b"}).status_code == 200
        resp = client.post("/v1/audio/speech", json={"input": "c"})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") is not None
        # Retry-After should parse as a non-negative integer (seconds).
        assert int(resp.headers["retry-after"]) >= 0

    def test_health_never_rate_limited(self, make_client):
        """/health must never be rate-limited (LB probes hit it every few s)."""
        client = make_client(
            PIPER_PLUS_RATE_LIMIT_ENABLED="true",
            PIPER_PLUS_RATE_LIMIT_SPEECH="1/minute",
            PIPER_PLUS_RATE_LIMIT_LIGHT="1/minute",
        )
        # Hit /health well beyond any plausible limit.
        for _ in range(20):
            resp = client.get("/health")
            assert resp.status_code == 200

    def test_synthesize_get_shares_speech_limit(self, make_client):
        """GET /synthesize uses the same heavy limit as POST /v1/audio/speech."""
        client = make_client(
            PIPER_PLUS_RATE_LIMIT_ENABLED="true",
            PIPER_PLUS_RATE_LIMIT_SPEECH="1/minute",
        )
        assert client.get("/synthesize", params={"text": "a"}).status_code == 200
        resp = client.get("/synthesize", params={"text": "b"})
        assert resp.status_code == 429

    def test_light_endpoint_has_separate_limit(self, make_client):
        """/v1/models uses the light limit, independent of speech limit."""
        client = make_client(
            PIPER_PLUS_RATE_LIMIT_ENABLED="true",
            PIPER_PLUS_RATE_LIMIT_SPEECH="1/minute",
            PIPER_PLUS_RATE_LIMIT_LIGHT="3/minute",
        )
        # Exhaust speech limit — should not affect /v1/models.
        client.post("/v1/audio/speech", json={"input": "a"})
        client.post("/v1/audio/speech", json={"input": "b"})  # 429 expected
        # /v1/models still has its own bucket.
        for _ in range(3):
            assert client.get("/v1/models").status_code == 200
        # Fourth /v1/models hit exhausts the light limit.
        assert client.get("/v1/models").status_code == 429


# ---- /api/phoneme-timing ----
#
# Parity with the endpoint exposed by ``piper_plus.http_server`` (in
# ``src/python_run/``). Required for downstream consumers (Wyoming, Home
# Assistant, browser captions) that need phoneme-level timestamps for
# subtitle alignment and karaoke. The /v1/audio/speech path is OpenAI-shaped
# and intentionally does not emit timing; this endpoint is the canonical
# place to fetch it without re-synthesizing through OpenAI clients.


class TestPhonemeTimingEndpoint:
    """``POST /api/phoneme-timing`` — JSON timing array, voice from cache."""

    def test_basic_timing_response(self, client, mock_engine):
        resp = client.post(
            "/api/phoneme-timing",
            json={"text": "abc", "language": "ja"},
        )
        assert resp.status_code == 200
        # Cross-runtime canonical shape (matches Rust / Go / C++ / C#
        # TimingResult). Drift here = wire-format break for downstream
        # consumers that share the timing-contract spec.
        data = resp.json()
        assert "phonemes" in data
        assert "total_duration_ms" in data
        assert "sample_rate" in data
        assert isinstance(data["phonemes"], list)
        assert len(data["phonemes"]) == 3
        first = data["phonemes"][0]
        for key in ("phoneme", "start_ms", "end_ms", "duration_ms"):
            assert key in first

    def test_timing_uses_engine_cache(self, client, mock_engine):
        """The voice load must come from the cached engine — synthesize_with_timing
        is the dependency injected via create_app, never reloaded per request."""
        client.post("/api/phoneme-timing", json={"text": "hello"})
        client.post("/api/phoneme-timing", json={"text": "world"})
        # Two calls to the endpoint = two calls to the cached engine method,
        # never a fresh PiperInferenceEngine() construction.
        assert mock_engine.synthesize_with_timing.call_count == 2

    def test_timing_propagates_language(self, client, mock_engine):
        client.post(
            "/api/phoneme-timing",
            json={"text": "hello", "language": "en"},
        )
        kwargs = mock_engine.synthesize_with_timing.call_args.kwargs
        assert kwargs["language"] == "en"

    def test_timing_propagates_speaker_and_scales(self, client, mock_engine):
        client.post(
            "/api/phoneme-timing",
            json={
                "text": "a",
                "speaker_id": 3,
                "length_scale": 1.25,
                "noise_scale": 0.5,
                "noise_w": 0.6,
            },
        )
        kwargs = mock_engine.synthesize_with_timing.call_args.kwargs
        assert kwargs["speaker_id"] == 3
        assert kwargs["length_scale"] == pytest.approx(1.25)
        assert kwargs["noise_scale"] == pytest.approx(0.5)
        assert kwargs["noise_scale_w"] == pytest.approx(0.6)

    def test_timing_empty_text_returns_400(self, client):
        resp = client.post("/api/phoneme-timing", json={"text": ""})
        assert resp.status_code == 400

    def test_timing_whitespace_only_returns_400(self, client):
        resp = client.post("/api/phoneme-timing", json={"text": "   "})
        assert resp.status_code == 400

    def test_timing_missing_durations_returns_400(self, client, mock_engine):
        """Older HiFi-GAN exports lack the ``durations`` output tensor.
        The endpoint must return 400 (model-doesn't-support) rather than
        500 (server error) so callers can fall back gracefully."""
        mock_engine.synthesize_with_timing.return_value = None
        resp = client.post("/api/phoneme-timing", json={"text": "abc"})
        assert resp.status_code == 400
        assert "duration" in resp.json()["detail"].lower()

    def test_timing_engine_error_returns_500(self, client, mock_engine):
        mock_engine.synthesize_with_timing.side_effect = RuntimeError("boom")
        resp = client.post("/api/phoneme-timing", json={"text": "abc"})
        assert resp.status_code == 500

    def test_timing_returns_application_json(self, client):
        resp = client.post("/api/phoneme-timing", json={"text": "abc"})
        assert resp.headers["content-type"].startswith("application/json")


# ---- CORS ----


class TestCORS:
    def test_cors_headers(self, client):
        resp = client.options(
            "/v1/audio/speech",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.headers.get("access-control-allow-origin") is not None


# ---- Real OpenAI SDK end-to-end ----
#
# The TestClient-based tests above exercise the FastAPI app directly. They
# do not validate that the *real* `openai` Python SDK can talk to our
# OpenAI-compatible endpoints. Downstream consumers (existing OpenAI-using
# apps re-pointed at our server via `base_url`) are the actual integration
# surface, so we drive a real `openai.AsyncOpenAI` client through
# `httpx.ASGITransport` straight at our ASGI app — no uvicorn process, no
# port binding, but the request/response path goes through the SDK's
# serialisation, retry, and response-parsing code exactly as it would in
# production. AsyncOpenAI is required because httpx.ASGITransport is
# async-only; a sync openai.OpenAI client wrapped around it deadlocks.
try:
    import httpx
    from openai import AsyncOpenAI

    OPENAI_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when openai is absent
    OPENAI_SDK_AVAILABLE = False


@pytest.mark.skipif(
    not OPENAI_SDK_AVAILABLE,
    reason="openai / httpx SDK not installed in this environment",
)
@pytest.mark.asyncio
class TestOpenAISDKEndToEnd:
    """E2E tests using the real openai Python SDK against our ASGI app.

    Catches issues that mock-style tests miss: SDK version drift,
    request/response serialisation, parameter coercion (e.g. speed type),
    and rejection of unsupported response_format values.
    """

    def _make_sdk_client(self, mock_engine) -> "AsyncOpenAI":
        app = create_app(mock_engine, __file__)
        transport = httpx.ASGITransport(app=app)
        http_client = httpx.AsyncClient(
            transport=transport,
            base_url="http://piper-plus.test",
            timeout=30.0,
        )
        return AsyncOpenAI(
            api_key="sk-piper-test-not-a-real-key",
            base_url="http://piper-plus.test/v1",
            http_client=http_client,
        )

    async def test_audio_speech_create_returns_wav_bytes(self, mock_engine):
        sdk = self._make_sdk_client(mock_engine)
        try:
            response = await sdk.audio.speech.create(
                model="piper-plus",
                voice="ja",
                input="こんにちは",
            )
            data = await response.aread()
            assert len(data) > 0
            # Real WAV (RIFF header) rather than HTML/JSON error body.
            assert data[:4] == b"RIFF", f"expected RIFF header, got {data[:8]!r}"
            assert data[8:12] == b"WAVE"
            mock_engine.synthesize.assert_called_once()
        finally:
            await sdk.close()

    async def test_audio_speech_speed_propagates_through_sdk(self, mock_engine):
        sdk = self._make_sdk_client(mock_engine)
        try:
            await sdk.audio.speech.create(
                model="piper-plus",
                voice="en",
                input="hello",
                speed=2.0,
            )
            call_kwargs = mock_engine.synthesize.call_args.kwargs
            assert call_kwargs["length_scale"] == pytest.approx(0.5)
        finally:
            await sdk.close()

    async def test_audio_speech_unsupported_response_format_rejected(self, mock_engine):
        sdk = self._make_sdk_client(mock_engine)
        # APIStatusError 400 expected; catch via openai's generic exception so
        # the test does not depend on internal class paths that vary between
        # SDK majors.
        from openai import OpenAIError

        try:
            with pytest.raises(OpenAIError):
                await sdk.audio.speech.create(
                    model="piper-plus",
                    voice="ja",
                    input="hi",
                    response_format="mp3",
                )
        finally:
            await sdk.close()

    async def test_audio_speech_streaming_iter_bytes(self, mock_engine):
        sdk = self._make_sdk_client(mock_engine)
        try:
            async with sdk.audio.speech.with_streaming_response.create(
                model="piper-plus",
                voice="ja",
                input="streaming",
            ) as response:
                chunks = [chunk async for chunk in response.iter_bytes(1024)]
            assert len(chunks) > 0
            assert b"".join(chunks)[:4] == b"RIFF"
        finally:
            await sdk.close()


# ---- config.json interpretation (Issues #1071, #1082) ----
#
# The shared fixture tests/fixtures/config/config_interpretation_cases.json:
# scales = request value > config.json ``inference`` > 0.4 / 1.0 / 0.5; only
# openjtalk / bilingual / multilingual are accepted as ``phoneme_type``; the
# speaker_embedding width is the graph's static axis, else config.json's
# ``speaker_embedding_dim``. docker-build.yml mounts the fixture next to this
# file inside the image.


def _find_config_fixture() -> Path:
    here = Path(__file__).resolve().parent
    mounted = here / "config_interpretation_cases.json"
    if mounted.exists():
        return mounted
    for parent in here.parents:
        candidate = parent / "tests/fixtures/config/config_interpretation_cases.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "tests/fixtures/config/config_interpretation_cases.json not found; "
        "inside the image docker-build.yml mounts it as "
        "config_interpretation_cases.json"
    )


_CONFIG_FIXTURE = json.loads(_find_config_fixture().read_text(encoding="utf-8"))
_SCALE_CASES = _CONFIG_FIXTURE["scales"]["cases"]
_PHONEME_TYPE_CASES = _CONFIG_FIXTURE["phoneme_type"]["cases"]
_DIM_CASES = _CONFIG_FIXTURE["speaker_embedding_dim"]["cases"]
# Long enough that Strategy B leaves the scales alone; not bracketed by BOS/EOS.
_LONG_IDS = [5] * 30


def _expected_scales(case):
    e = case["expected"]
    return [e["noise_scale"], e["length_scale"], e["noise_w"]]


@pytest.fixture()
def config_engine(engine_factory, monkeypatch):
    import inference as inference_mod

    monkeypatch.setattr(
        inference_mod,
        "text_to_phoneme_ids_and_prosody",
        lambda *_a, **_kw: (list(_LONG_IDS), [None] * len(_LONG_IDS)),
    )

    def _build(inference):
        extra = {} if inference is None else {"inference": inference}
        return engine_factory(_PLAIN_INPUTS, config_extra=extra)

    return _build


# ---- Language codes (Issues #1399 / #1019) ----
#
# Every runtime reads a language code the same way: the five Portuguese codes
# of docs/spec/pt-dialect-contract.toml [language_codes] select the BR / EU
# G2P and all use the model's "pt" language id; a code the model's
# language_id_map lacks is an error (CLI exit 2, HTTP 400, with the available
# codes); a model with no language_id_map warns once and goes on.

_SIX_LANGS = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
_PT_CODES = {"pt": "br", "pt-BR": "br", "pt-br": "br", "pt-PT": "eu", "pt-pt": "eu"}
_LID_INPUTS = [*_PLAIN_INPUTS, ("lid", [1])]
# The shared fixture lives in the repository; inside the image the
# docker-build job mounts tests/fixtures/g2p at /app/tests/fixtures/g2p, next
# to this file (/app/test_openai_api.py).
_PT_FIXTURE_NAME = Path("tests/fixtures/g2p/pt_dialect_parity.json")


def _find_pt_fixture() -> Path | None:
    here = Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        if (parent / _PT_FIXTURE_NAME).exists():
            return parent / _PT_FIXTURE_NAME
    return None


def _pt_examples() -> list[dict]:
    fixture = _find_pt_fixture()
    if fixture is None:
        pytest.skip(f"shared fixture {_PT_FIXTURE_NAME} not in this checkout")
    data = json.loads(fixture.read_text(encoding="utf-8"))
    return [ex for case in data["test_cases"] for ex in case["examples"]]


def _pt_chars(tokens: list[str]) -> list[str]:
    """The phoneme_id_map characters of G2P tokens (tʃ / dʒ -> their PUA)."""
    from piper_plus_g2p.encode.pua import map_token

    return [ch for token in tokens for ch in map_token(token)]


def _pt_phoneme_id_map(examples: list[dict]) -> dict[str, list[int]]:
    chars: list[str] = []
    for ex in examples:
        for ch in _pt_chars(ex["br"]) + _pt_chars(ex["eu"]):
            if ch not in chars:
                chars.append(ch)
    id_map = {"_": [0], "^": [1], "$": [2]}
    for i, ch in enumerate(chars):
        id_map[ch] = [i + 3]
    return id_map


@pytest.fixture()
def six_lang_engine(engine_factory):
    def _build(language_id_map=_SIX_LANGS, input_specs=_LID_INPUTS, **config):
        return engine_factory(
            input_specs,
            config_update={"language_id_map": language_id_map, **config},
        )

    return _build


class TestConfigScales:
    @pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
    def test_engine_api(self, config_engine, case):
        engine, session = config_engine(case["config_inference"])
        explicit = dict(case["explicit"])
        if "noise_w" in explicit:
            explicit["noise_scale_w"] = explicit.pop("noise_w")
        engine.synthesize("x", **explicit)
        assert session.last_feed["scales"].tolist() == pytest.approx(
            _expected_scales(case), abs=1e-6
        )

    @pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
    def test_http_synthesize_query(self, config_engine, monkeypatch, case):
        """GET /synthesize: the query names match the fixture keys."""
        engine, session = config_engine(case["config_inference"])
        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        client = TestClient(create_app(engine, __file__))
        params = {"text": "hello there", **case["explicit"]}
        assert client.get("/synthesize", params=params).status_code == 200
        assert session.last_feed["scales"].tolist() == pytest.approx(
            _expected_scales(case), abs=1e-6
        )

    def test_openai_speech_without_scales_uses_config(self, config_engine, monkeypatch):
        case = _SCALE_CASES[0]
        assert case["name"] == "zs_v1_config_nothing_explicit"
        engine, session = config_engine(case["config_inference"])
        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        client = TestClient(create_app(engine, __file__))
        resp = client.post("/v1/audio/speech", json={"input": "hello there"})
        assert resp.status_code == 200
        assert session.last_feed["scales"].tolist() == pytest.approx(
            _expected_scales(case), abs=1e-6
        )

    def test_openai_speech_speed_is_explicit_length_scale(
        self, config_engine, monkeypatch
    ):
        engine, session = config_engine({"length_scale": 1.25})
        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        client = TestClient(create_app(engine, __file__))
        resp = client.post("/v1/audio/speech", json={"input": "hello", "speed": 1.0})
        assert resp.status_code == 200
        assert session.last_feed["scales"].tolist()[1] == pytest.approx(1.0)

    def test_ssml_rate_multiplies_the_config_length_scale(self, config_engine):
        """#1071 x #1080: an SSML segment's rate multiplies the length_scale
        filled from config.json's ``inference`` section."""
        case = _SCALE_CASES[0]
        assert case["name"] == "zs_v1_config_nothing_explicit"
        engine, session = config_engine(case["config_inference"])
        engine.synthesize('<speak><prosody rate="x-slow">hello</prosody></speak>')
        noise, length, noise_w = _expected_scales(case)
        assert session.last_feed["scales"].tolist() == pytest.approx(
            [noise, length * 1.5, noise_w], abs=1e-6
        )

    def test_cli_flags_have_no_default(self):
        source = (Path(__file__).resolve().parent / "inference.py").read_text(
            encoding="utf-8"
        )
        for flag in ("--noise-scale", "--length-scale", "--noise-w"):
            assert f'"{flag}", type=float, default=0' not in source
            assert f'"{flag}", type=float, default=1' not in source


class TestConfigPhonemeType:
    @pytest.mark.parametrize("case", _PHONEME_TYPE_CASES, ids=lambda c: c["name"])
    def test_engine_load(self, engine_factory, case):
        extra = {"phoneme_type": case["value"]} if case["present"] else {}
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                engine_factory(_PLAIN_INPUTS, config_extra=extra)
            message = str(excinfo.value)
            assert message.startswith(_CONFIG_FIXTURE["phoneme_type"]["error_prefix"])
            assert case["expected_error"] in message
        else:
            engine, _ = engine_factory(_PLAIN_INPUTS, config_extra=extra)
            assert engine.phoneme_type == case["expected_kind"]

    @pytest.mark.parametrize("language", ["ja", "en"])
    @pytest.mark.parametrize(
        "case",
        [c for c in _PHONEME_TYPE_CASES if "expected_error" not in c],
        ids=lambda c: c["name"],
    )
    def test_phonemizer_and_id_layout(
        self, engine_factory, monkeypatch, case, language
    ):
        """openjtalk: the Japanese G2P for any language and IDs without PAD,
        whatever num_languages / language_id_map hold (``PiperVoice``)."""
        import inference as inference_mod

        extra = dict(case.get("config", {}))
        if case["present"]:
            extra["phoneme_type"] = case["value"]
        engine, session = engine_factory(_PLAIN_INPUTS, config_extra=extra)
        requested: list[str] = []

        class _FakePhonemizer:
            def phonemize_with_prosody(self, _text):
                tokens = ["^", "k", "a", "$"]
                return tokens, [None] * len(tokens)

        def fake_get_phonemizer(code, *_a, **_kw):
            requested.append(code)
            return _FakePhonemizer()

        # inference._encode builds the G2P with get_text_phonemizer (pt
        # dialect combinations, #1399), which asks piper_plus_g2p for it.
        import piper_plus_g2p

        monkeypatch.setattr(piper_plus_g2p, "get_phonemizer", fake_get_phonemizer)
        engine.synthesize("test", language=language)
        assert session.last_feed is not None
        ids, _prosody = inference_mod.text_to_phoneme_ids_and_prosody(
            "test",
            engine.phoneme_id_map,
            language=language,
            language_id_map=engine.language_id_map,
            phoneme_type=engine.phoneme_type,
        )
        # engine_factory's map: "^" 9, "$" 10, "_" 0, "k" 2, "a" 1.
        if case["expected_kind"] == "openjtalk":
            assert requested == ["ja", "ja"]
            assert ids == [9, 2, 1, 10]
        else:
            assert ids == [9, 0, 2, 0, 1, 0, 10]


class TestConfigSpeakerEmbeddingDim:
    @pytest.mark.parametrize("case", _DIM_CASES, ids=lambda c: c["name"])
    def test_engine_load(self, engine_factory, case):
        specs = list(_PLAIN_INPUTS)
        if case["graph_dim"] is not None:
            axis = "emb_dim" if case["graph_dim"] == "dynamic" else case["graph_dim"]
            specs += [
                ("speaker_embedding", ["batch", axis]),
                ("speaker_embedding_mask", ["batch", 1]),
            ]
        extra = (
            {}
            if case["config_dim"] is None
            else {"speaker_embedding_dim": case["config_dim"]}
        )
        if "expected_error" in case:
            with pytest.raises(ValueError) as excinfo:
                engine_factory(specs, config_extra=extra)
            message = str(excinfo.value)
            assert message.startswith(
                _CONFIG_FIXTURE["speaker_embedding_dim"]["error_prefix"]
            )
            assert case["expected_error"] in message
            return
        engine, session = engine_factory(specs, config_extra=extra)
        assert engine.speaker_emb_dim == case["expected"]
        engine.synthesize("a")
        if case["expected"] is None:
            assert "speaker_embedding" not in session.last_feed
        else:
            assert session.last_feed["speaker_embedding"].shape == (1, case["expected"])


class TestLanguageCodes:
    @pytest.mark.parametrize("code", sorted(_PT_CODES))
    def test_pt_codes_read_the_fixture_dialect_with_the_pt_id(
        self, six_lang_engine, code
    ):
        examples = _pt_examples()
        id_map = _pt_phoneme_id_map(examples)
        by_id = {ids[0]: ch for ch, ids in id_map.items()}
        engine, session = six_lang_engine(
            phoneme_id_map=id_map, phoneme_type="multilingual"
        )
        for ex in examples:
            engine.synthesize(ex["word"], language=code)
            feed = session.last_feed
            assert feed["lid"].tolist() == [5], (code, ex["word"])
            fed = [
                by_id[i]
                for i in feed["input"][0].tolist()
                if by_id[i] not in ("^", "_", "$")
            ]
            assert fed == _pt_chars(ex[_PT_CODES[code]]), (code, ex["word"])

    @pytest.mark.parametrize("code", sorted(_PT_CODES))
    def test_pt_codes_read_ssml_segments_in_the_dialect_with_the_pt_id(
        self, engine_factory, code
    ):
        """SSML (#1080) reads every segment as plain text reads it: the
        code's dialect and the id of ``pt`` (Issue #1399)."""
        examples = _pt_examples()
        id_map = _pt_phoneme_id_map(examples)
        by_id = {ids[0]: ch for ch, ids in id_map.items()}
        feeds: list[dict] = []

        def _run(feed):
            feeds.append(feed)
            return {"output": np.zeros((1, 1, 64), dtype=np.float32)}

        engine, _ = engine_factory(
            _LID_INPUTS,
            run_outputs=_run,
            config_update={
                "language_id_map": _SIX_LANGS,
                "phoneme_id_map": id_map,
                "phoneme_type": "multilingual",
            },
        )
        ex = examples[0]
        engine.synthesize(
            f'<speak>{ex["word"]}<break time="10ms"/>{ex["word"]}</speak>',
            language=code,
        )
        want = _pt_chars(ex[_PT_CODES[code]])
        assert len(feeds) == 2
        for feed in feeds:
            assert feed["lid"].tolist() == [5], code
            fed = [
                by_id[i]
                for i in feed["input"][0].tolist()
                if by_id[i] not in ("^", "_", "$")
            ]
            assert fed == want, code

    @pytest.mark.parametrize(
        "text", ["<speak>hello</speak>", '<speak><break time="10ms"/></speak>']
    )
    def test_ssml_code_not_in_map_raises(self, six_lang_engine, text):
        """An unknown code is an error on SSML too, also with no text."""
        import inference as inference_mod

        engine, session = six_lang_engine({"ja": 0, "en": 1})
        with pytest.raises(inference_mod.LanguageNotInModelError, match="'fr'"):
            engine.synthesize(text, language="fr")
        assert session.last_feed is None

    @pytest.mark.parametrize("code", sorted(_PT_CODES))
    def test_pt_codes_use_the_pt_id(self, six_lang_engine, monkeypatch, code):
        import inference as inference_mod

        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        engine, session = six_lang_engine()
        engine.synthesize("noite", language=code)
        assert session.last_feed["lid"].tolist() == [5]

    @pytest.mark.parametrize(
        ("language_id_map", "value"),
        [
            ({"ja": 0, "en": 1}, "fr"),
            ({"ja": 0, "en": 1}, "pt-PT"),
            (_SIX_LANGS, "PT-pt"),
            (_SIX_LANGS, "ko"),
        ],
    )
    def test_code_not_in_map_raises_with_available_codes(
        self, six_lang_engine, language_id_map, value
    ):
        import inference as inference_mod

        engine, session = six_lang_engine(language_id_map)
        available = ", ".join(sorted(language_id_map, key=language_id_map.get))
        with pytest.raises(inference_mod.LanguageNotInModelError) as excinfo:
            engine.synthesize("hello", language=value)
        assert repr(value) in str(excinfo.value)
        assert f"available: {available}" in str(excinfo.value)
        assert session.last_feed is None

    def test_no_map_warns_once_and_synthesizes(
        self, six_lang_engine, monkeypatch, caplog
    ):
        import inference as inference_mod

        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        engine, session = six_lang_engine(None, _PLAIN_INPUTS)
        caplog.set_level("WARNING")
        engine.synthesize("hola", language="es")
        engine.synthesize("hola", language="es")
        warnings = [
            r.getMessage()
            for r in caplog.records
            if "language_id_map" in r.getMessage()
        ]
        assert len(warnings) == 1, warnings
        assert session.last_feed is not None

    def test_no_language_without_map_does_not_warn(
        self, six_lang_engine, monkeypatch, caplog
    ):
        import inference as inference_mod

        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        engine, _ = six_lang_engine(None, _PLAIN_INPUTS)
        caplog.set_level("WARNING")
        engine.synthesize("hola")
        assert not [r for r in caplog.records if "language_id_map" in r.getMessage()]


class TestUnknownCodeWithoutMap:
    """docs/spec/cli-flag-contract.toml [language_resolution]
    no_map_unknown_text_code: a model without a language_id_map still needs
    a G2P for the text, so a code no G2P reads (``xx``, or one code of a
    combination) is ``piper-plus: language_id: unknown-language-code``
    (HTTP 400) before the G2P and the session, whatever the phoneme_type; a
    code the G2P reads warns once and goes on (TestLanguageCodes)."""

    @pytest.fixture()
    def no_map(self, six_lang_engine, monkeypatch):
        import inference as inference_mod

        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )

        def _build(phoneme_type="multilingual"):
            return six_lang_engine(None, _PLAIN_INPUTS, phoneme_type=phoneme_type)

        return _build

    @pytest.mark.parametrize("phoneme_type", ["multilingual", "openjtalk"])
    @pytest.mark.parametrize("code", ["xx", "ja-xx"])
    def test_engine(self, no_map, code, phoneme_type, caplog):
        engine, session = no_map(phoneme_type)
        caplog.set_level("WARNING")
        import inference as inference_mod

        with pytest.raises(
            inference_mod.LanguageNotInModelError,
            match=r"^piper-plus: language_id: unknown-language-code .*'xx'",
        ):
            engine.synthesize("hola", language=code)
        assert session.last_feed is None
        assert not [r for r in caplog.records if "language_id_map" in r.getMessage()]

    @pytest.mark.parametrize(
        "route", ["speech", "speech-stream", "synthesize", "timing"]
    )
    def test_http(self, no_map, monkeypatch, route):
        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        engine, session = no_map()
        client = TestClient(create_app(engine, __file__))
        if route.startswith("speech"):
            resp = client.post(
                "/v1/audio/speech",
                json={
                    "input": "hola",
                    "language": "xx",
                    "stream": route == "speech-stream",
                },
            )
        elif route == "synthesize":
            resp = client.get("/synthesize", params={"text": "hola", "language": "xx"})
        else:
            resp = client.post(
                "/api/phoneme-timing", json={"text": "hola", "language": "xx"}
            )
        assert resp.status_code == 400, resp.text
        detail = resp.json()["detail"]
        assert detail.startswith("piper-plus: language_id: unknown-language-code")
        assert session.last_feed is None


class TestLanguageCodesHttp:
    @pytest.fixture()
    def real_client(self, six_lang_engine, monkeypatch):
        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        engine, session = six_lang_engine({"ja": 0, "en": 1})
        return TestClient(create_app(engine, __file__)), session

    @pytest.mark.parametrize("stream", [False, True])
    def test_speech_unknown_language_is_400(self, real_client, stream):
        client, session = real_client
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hello there", "language": "fr", "stream": stream},
        )
        assert resp.status_code == 400
        assert "'fr'" in resp.json()["detail"]
        assert "available: ja, en" in resp.json()["detail"]
        assert session.last_feed is None

    def test_synthesize_unknown_language_is_400(self, real_client):
        client, _ = real_client
        resp = client.get("/synthesize", params={"text": "hello", "language": "fr"})
        assert resp.status_code == 400
        assert "available: ja, en" in resp.json()["detail"]

    def test_timing_unknown_language_is_400(self, real_client):
        client, _ = real_client
        resp = client.post(
            "/api/phoneme-timing", json={"text": "hello", "language": "fr"}
        )
        assert resp.status_code == 400
        assert "available: ja, en" in resp.json()["detail"]

    def test_languages_lists_the_model_languages(self, real_client):
        """The model's language_id_map keys; no pt, so no pt dialect codes."""
        client, _ = real_client
        assert client.get("/v1/audio/speech/languages").json() == {
            "languages": ["en", "ja"]
        }


class TestLanguageCodesCli:
    def _run(self, monkeypatch, tmp_path, language, capsys=None):
        import inference as inference_mod

        # The CLI refuses a --model path with no file before it loads; the
        # session itself is the fake of six_lang_engine.
        model = tmp_path / "model.onnx"
        model.write_bytes(b"")
        argv = [
            "inference.py",
            "--model",
            str(model),
            "--config",
            str(tmp_path / "config.json"),
            "--text",
            "noite",
            "--output",
            str(tmp_path / "out.wav"),
            "--language",
            language,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(inference_mod, "print_model_notice", lambda *a, **k: None)
        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        inference_mod.main()

    @pytest.mark.parametrize("code", sorted(_PT_CODES))
    def test_cli_accepts_pt_codes(self, six_lang_engine, monkeypatch, tmp_path, code):
        _, session = six_lang_engine()
        self._run(monkeypatch, tmp_path, code)
        assert session.last_feed["lid"].tolist() == [5]
        assert (tmp_path / "out.wav").exists()

    def test_cli_empty_language_is_the_default(
        self, six_lang_engine, monkeypatch, tmp_path, capsys
    ):
        """``--language ""`` is no ``--language`` (Issue #1019 rule 8)."""
        _, session = six_lang_engine()
        self._run(monkeypatch, tmp_path, "")
        assert session.last_feed["lid"].tolist() == [0]
        assert "language_id_map" not in capsys.readouterr().err

    def test_cli_unknown_language_is_one_line_exit_1(
        self, six_lang_engine, monkeypatch, tmp_path, capsys
    ):
        """A code the model lacks is one line "piper-plus: language_id:
        unknown-language-code (...)" and exit 1 (a str SystemExit code),
        not argparse's usage and exit 2 (B-2 D8 / D9), before the model
        loads."""
        _, session = six_lang_engine({"ja": 0, "en": 1})
        with pytest.raises(SystemExit) as excinfo:
            self._run(monkeypatch, tmp_path, "fr")
        line = excinfo.value.code
        assert isinstance(line, str)
        assert line.startswith("piper-plus: language_id: unknown-language-code")
        assert "\n" not in line
        assert "'fr'" in line
        assert "available: ja, en" in line
        assert "usage:" not in capsys.readouterr().err
        assert session.last_feed is None


# ---- rule 8 (an empty code is no code) and rule 9 (combinations) ----


class TestEmptyAndCombinedLanguageCodes:
    def test_empty_code_is_no_code(self, six_lang_engine, monkeypatch, caplog):
        import inference as inference_mod

        seen: list[str] = []

        def _encode(text, phoneme_id_map, language="ja", **_kw):
            seen.append(language)
            return [9, 1, 10], [None] * 3

        monkeypatch.setattr(inference_mod, "text_to_phoneme_ids_and_prosody", _encode)
        engine, session = six_lang_engine()
        caplog.set_level("WARNING")
        engine.synthesize("hola", language="")
        with_empty = session.last_feed["lid"].tolist()
        engine.synthesize("hola")
        assert with_empty == session.last_feed["lid"].tolist() == [0]
        assert seen == ["ja", "ja"]
        assert list(engine.synthesize_stream_pcm("hola.", language=""))
        assert not [r for r in caplog.records if "language_id_map" in r.getMessage()]

    def test_empty_code_without_map_does_not_warn(
        self, six_lang_engine, monkeypatch, caplog
    ):
        import inference as inference_mod

        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        engine, _ = six_lang_engine(None, _PLAIN_INPUTS)
        caplog.set_level("WARNING")
        engine.synthesize("hola", language="")
        assert not [r for r in caplog.records if "language_id_map" in r.getMessage()]

    @pytest.mark.parametrize("stream", [False, True])
    def test_speech_empty_language_is_200(self, six_lang_engine, monkeypatch, stream):
        import inference as inference_mod

        monkeypatch.delenv("PIPER_PLUS_API_KEYS", raising=False)
        monkeypatch.setenv("PIPER_PLUS_RATE_LIMIT_ENABLED", "false")
        monkeypatch.setattr(
            inference_mod,
            "text_to_phoneme_ids_and_prosody",
            lambda *_a, **_kw: ([9, 1, 10], [None] * 3),
        )
        engine, session = six_lang_engine()
        client = TestClient(create_app(engine, __file__))
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "hola.", "language": "", "stream": stream},
        )
        assert resp.status_code == 200
        assert session.last_feed["lid"].tolist() == [0]

    @pytest.mark.parametrize(
        ("code", "dialect"), [("ja-pt-PT", "eu"), ("ja-pt-BR", "br")]
    )
    def test_combination_with_a_pt_dialect_reads_the_dialect(
        self, six_lang_engine, code, dialect
    ):
        examples = _pt_examples()
        id_map = _pt_phoneme_id_map(examples)
        by_id = {ids[0]: ch for ch, ids in id_map.items()}
        engine, session = six_lang_engine(
            phoneme_id_map=id_map, phoneme_type="multilingual"
        )
        for ex in examples:
            engine.synthesize(ex["word"], language=code)
            fed = [
                by_id[i]
                for i in session.last_feed["input"][0].tolist()
                if by_id[i] not in ("^", "_", "$")
            ]
            assert fed == _pt_chars(ex[dialect]), (code, ex["word"])

    @pytest.mark.parametrize(
        ("language_id_map", "code", "missing"),
        [
            ({"ja": 0, "en": 1}, "ja-pt-PT", "pt-PT"),
            (_SIX_LANGS, "ja-ko", "ko"),
        ],
    )
    def test_combination_with_a_code_not_in_the_map_raises(
        self, six_lang_engine, language_id_map, code, missing
    ):
        import inference as inference_mod

        engine, session = six_lang_engine(language_id_map)
        with pytest.raises(inference_mod.LanguageNotInModelError) as excinfo:
            engine.synthesize("hello", language=code)
        assert repr(code) in str(excinfo.value)
        assert repr(missing) in str(excinfo.value)
        assert session.last_feed is None


def test_empty_model_audio_gives_empty_int16():
    """An empty model output is an empty int16 buffer, as in every runtime.

    ``tests/fixtures/int16_conversion/cases.json`` ``empty``: the image's
    copy of the canonical step raised numpy's ValueError on it, so a model
    that returns no samples (all durations 0) answered HTTP 500.
    """
    import inference as inference_mod

    out = inference_mod.audio_float_to_int16(np.array([], dtype=np.float32))
    assert out.dtype == np.int16
    assert out.size == 0
