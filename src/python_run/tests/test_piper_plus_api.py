"""Tests for PiperPlus -- high-level Python API for multilingual neural TTS.

Verifies initialization, synthesize() behaviour, parameter validation,
streaming, and the list_models() class method.
Uses mocks for ORT sessions and model resolution to keep tests fast and unit-level.
Follows t-wada TDD principles: behaviour-driven naming, Arrange-Act-Assert,
triangulation, and DAMP (descriptive and meaningful phrases).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from piper_plus.api.api import PiperPlus
from piper_plus.api.audio import AudioResult
from piper_plus.text_splitter import split_sentences


# ===================================================================
# Helper: build a minimal config dict
# ===================================================================


def _make_config(
    *,
    sample_rate: int = 22050,
    language_id_map: dict | None = None,
    speaker_id_map: dict | None = None,
) -> dict:
    config = {
        "audio": {"sample_rate": sample_rate},
        "phoneme_id_map": {"a": [1], "b": [2], "_": [0]},
    }
    if language_id_map is not None:
        config["language_id_map"] = language_id_map
    if speaker_id_map is not None:
        config["speaker_id_map"] = speaker_id_map
    return config


def _write_config(tmp_path: Path, config: dict | None = None) -> tuple[Path, Path]:
    """Write a dummy ONNX + config and return (onnx_path, config_path)."""
    config = config or _make_config()
    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    onnx.write_bytes(b"fake-onnx-model")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    return onnx, cfg


def _make_mock_session(
    *, has_sid: bool = False, has_lid: bool = False, has_prosody: bool = False
) -> MagicMock:
    """Create a mock ORT InferenceSession."""
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    if has_sid:
        inp = MagicMock()
        inp.name = "sid"
        inputs.append(inp)
    if has_lid:
        inp = MagicMock()
        inp.name = "lid"
        inputs.append(inp)
    if has_prosody:
        inp = MagicMock()
        inp.name = "prosody_features"
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    session.get_providers.return_value = ["CPUExecutionProvider"]
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [np.random.randn(1, 1, 500).astype(np.float32)]
    return session


# ===================================================================
# _split_sentences (internal helper exposed for testing)
# ===================================================================


@pytest.mark.unit
class TestSplitSentences:
    """The canonical splitter divides text at sentence boundaries."""

    def test_splits_at_period(self):
        result = split_sentences("Hello. World.")
        assert result == ["Hello.", "World."]

    def test_splits_at_exclamation_mark(self):
        result = split_sentences("Hello! World!")
        assert result == ["Hello!", "World!"]

    def test_splits_at_question_mark(self):
        result = split_sentences("Hello? World?")
        assert result == ["Hello?", "World?"]

    def test_returns_single_sentence_without_boundary(self):
        result = split_sentences("Hello World")
        assert result == ["Hello World"]

    def test_returns_empty_for_empty_string(self):
        result = split_sentences("")
        assert result == []

    def test_strips_whitespace_from_segments(self):
        result = split_sentences("Hello.   World.")
        assert all(s == s.strip() for s in result)

    def test_handles_cjk_period(self):
        result = split_sentences("hello\u3002world\u3002")
        assert len(result) >= 1


# ===================================================================
# PiperPlus.__init__
# ===================================================================


@pytest.mark.unit
class TestPiperPlusInit:
    """PiperPlus initialization loads model, config, and creates ORT session."""

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_init_with_direct_path(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config()
        mock_session = _make_mock_session()
        mock_create.return_value = mock_session

        PiperPlus(str(onnx), device="cpu")

        mock_resolve.assert_called_once()
        mock_load_config.assert_called_once_with(cfg)
        mock_create.assert_called_once()
        mock_warmup.assert_called_once_with(mock_session, mock_load_config.return_value)

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_sample_rate_from_config(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config(sample_rate=44100)
        mock_create.return_value = _make_mock_session()

        tts = PiperPlus(str(onnx), device="cpu")

        assert tts.sample_rate == 44100

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_languages_from_language_id_map(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config(
            language_id_map={"ja": 0, "en": 1, "zh": 2}
        )
        mock_create.return_value = _make_mock_session(has_lid=True)

        tts = PiperPlus(str(onnx), device="cpu")

        assert sorted(tts.languages) == ["en", "ja", "zh"]

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_speakers_from_speaker_id_map(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config(
            speaker_id_map={"alice": 0, "bob": 1}
        )
        mock_create.return_value = _make_mock_session()

        tts = PiperPlus(str(onnx), device="cpu")

        assert tts.speakers == {"alice": 0, "bob": 1}

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_speakers_empty_for_single_speaker_model(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config()
        mock_create.return_value = _make_mock_session()

        tts = PiperPlus(str(onnx), device="cpu")

        assert tts.speakers == {}

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_default_scales(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config()
        mock_create.return_value = _make_mock_session()

        tts = PiperPlus(str(onnx), device="cpu")

        assert tts.noise_scale == pytest.approx(0.4)
        assert tts.length_scale == pytest.approx(1.0)
        assert tts.noise_scale_w == pytest.approx(0.5)

    @patch("piper_plus.api.api.warmup_session")
    @patch("piper_plus.api.api.create_ort_session")
    @patch("piper_plus.api.api.load_config")
    @patch("piper_plus.api.api.resolve_model")
    def test_custom_scales(
        self, mock_resolve, mock_load_config, mock_create, mock_warmup, tmp_path
    ):
        onnx, cfg = _write_config(tmp_path)
        mock_resolve.return_value = (onnx, cfg)
        mock_load_config.return_value = _make_config()
        mock_create.return_value = _make_mock_session()

        tts = PiperPlus(
            str(onnx),
            device="cpu",
            noise_scale=0.5,
            length_scale=1.5,
            noise_scale_w=0.3,
        )

        assert tts.noise_scale == pytest.approx(0.5)
        assert tts.length_scale == pytest.approx(1.5)
        assert tts.noise_scale_w == pytest.approx(0.3)


# ===================================================================
# PiperPlus.synthesize -- normal cases
# ===================================================================


def _build_tts(tmp_path, *, config=None, session=None):
    """Construct a PiperPlus instance with all external deps mocked."""
    onnx, cfg = _write_config(tmp_path, config)
    config = config or _make_config()
    session = session or _make_mock_session()
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session", return_value=session),
        patch("piper_plus.api.api.warmup_session"),
    ):
        return PiperPlus(str(onnx), device="cpu")


def _text_splitter_contract_cases() -> list[dict]:
    """Load the shared split cases used by every runtime's parity tests."""
    fixture = Path(__file__).parents[3] / "tests/fixtures/text_splitter/contract.json"
    return json.loads(fixture.read_text(encoding="utf-8"))["split_cases"]


@pytest.mark.unit
class TestPiperPlusSynthesize:
    """PiperPlus.synthesize() returns AudioResult from text input."""

    def test_synthesize_returns_audio_result(self, tmp_path):
        tts = _build_tts(tmp_path)
        # Mock _phonemize to return deterministic data
        tts._phonemize = MagicMock(
            return_value=([1, 8, 5, 2], [None, None, None, None], None)
        )

        result = tts.synthesize("test text")

        assert isinstance(result, AudioResult)

    def test_synthesize_returns_int16_audio(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        result = tts.synthesize("test")

        assert result.audio.dtype == np.int16

    def test_synthesize_audio_result_has_correct_sample_rate(self, tmp_path):
        config = _make_config(sample_rate=44100)
        tts = _build_tts(tmp_path, config=config)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        result = tts.synthesize("test")

        assert result.sample_rate == 44100

    def test_synthesize_empty_text_returns_empty_audio(self, tmp_path):
        tts = _build_tts(tmp_path)

        result = tts.synthesize("")

        assert len(result.audio) == 0
        assert result.duration == 0.0

    def test_synthesize_whitespace_only_returns_empty_audio(self, tmp_path):
        tts = _build_tts(tmp_path)

        result = tts.synthesize("   ")

        assert len(result.audio) == 0

    def test_synthesize_returns_empty_when_phonemize_yields_nothing(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts._phonemize = MagicMock(return_value=([], [], None))

        result = tts.synthesize("test")

        assert len(result.audio) == 0


# ===================================================================
# PiperPlus.synthesize -- parameter validation
# ===================================================================


@pytest.mark.unit
class TestPiperPlusSynthesizeValidation:
    """PiperPlus.synthesize raises ValueError for invalid scale parameters.

    Ranges: docs/spec/inference-input-contract.toml [scales]; the shared
    boundary cases are in test_scale_range.py.
    """

    def test_raises_when_noise_scale_is_negative(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.noise_scale = -0.1

        with pytest.raises(ValueError, match="noise_scale"):
            tts.synthesize("hello")

    def test_raises_when_noise_scale_exceeds_upper_bound(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.noise_scale = 5.1

        with pytest.raises(ValueError, match="noise_scale"):
            tts.synthesize("hello")

    def test_raises_when_length_scale_is_zero(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.length_scale = 0.0

        with pytest.raises(ValueError, match="length_scale"):
            tts.synthesize("hello")

    def test_raises_when_length_scale_exceeds_upper_bound(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.length_scale = 5.1

        with pytest.raises(ValueError, match="length_scale"):
            tts.synthesize("hello")

    def test_raises_when_noise_w_is_negative(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.noise_scale_w = -0.1

        with pytest.raises(ValueError, match="noise_w"):
            tts.synthesize("hello")

    def test_raises_when_noise_w_exceeds_upper_bound(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts.noise_scale_w = 5.1

        with pytest.raises(ValueError, match="noise_w"):
            tts.synthesize("hello")

    def test_valid_boundary_noise_scale_does_not_raise(self, tmp_path):
        """noise_scale=5.0 (upper boundary) should not raise."""
        tts = _build_tts(tmp_path)
        tts.noise_scale = 5.0
        tts._phonemize = MagicMock(return_value=([1, 2], [None, None], None))

        # Should not raise
        result = tts.synthesize("test")
        assert isinstance(result, AudioResult)

    def test_valid_boundary_length_scale_lower(self, tmp_path):
        """length_scale=0.1 (near the exclusive lower bound) should not raise."""
        tts = _build_tts(tmp_path)
        tts.length_scale = 0.1
        tts._phonemize = MagicMock(return_value=([1, 2], [None, None], None))

        result = tts.synthesize("test")
        assert isinstance(result, AudioResult)

    def test_valid_boundary_noise_w_zero(self, tmp_path):
        """noise_scale_w=0.0 (lower boundary) should not raise."""
        tts = _build_tts(tmp_path)
        tts.noise_scale_w = 0.0
        tts._phonemize = MagicMock(return_value=([1, 2], [None, None], None))

        result = tts.synthesize("test")
        assert isinstance(result, AudioResult)


# ===================================================================
# PiperPlus.synthesize_stream
# ===================================================================


@pytest.mark.unit
class TestPiperPlusSynthesizeStream:
    """synthesize_stream yields AudioResult per sentence."""

    def test_yields_one_result_per_sentence(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        results = list(tts.synthesize_stream("Hello. World."))

        assert len(results) == 2
        assert all(isinstance(r, AudioResult) for r in results)

    def test_yields_nothing_for_empty_text(self, tmp_path):
        tts = _build_tts(tmp_path)

        results = list(tts.synthesize_stream(""))

        assert results == []

    def test_yields_single_result_for_single_sentence(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        results = list(tts.synthesize_stream("Hello World"))

        assert len(results) == 1

    @pytest.mark.parametrize("case", _text_splitter_contract_cases())
    def test_split_cases_are_forwarded_to_public_streaming_synthesis(
        self, tmp_path, case
    ):
        """The public API must use the canonical splitter for every case."""
        tts = _build_tts(tmp_path)
        tts._synthesize_raw = MagicMock(return_value=np.array([0], dtype=np.int16))

        list(tts.synthesize_stream(case["input"]))

        actual = [call.args[0] for call in tts._synthesize_raw.call_args_list]
        assert actual == case["expected"], case["input"]

    @pytest.mark.parametrize(
        "case", _text_splitter_contract_cases(), ids=lambda case: case["input"]
    )
    def test_one_inference_per_sentence_and_first_chunk_after_one(self, tmp_path, case):
        """One ONNX run per sentence, and the stream is lazy (Issue #1089).

        The session is the counter: a stream that synthesized the whole text
        first and then each sentence (#1017) yields the same chunks, so only
        the run count shows it, and only the count at the first chunk shows
        a stream that synthesizes every sentence before yielding any.
        """
        session = _make_mock_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        runs_at_first_chunk = None
        chunks = []
        for chunk in tts.synthesize_stream(case["input"]):
            if runs_at_first_chunk is None:
                runs_at_first_chunk = session.run.call_count
            chunks.append(chunk)

        expected = len(case["expected"])
        assert session.run.call_count == expected, case["input"]
        assert len(chunks) == expected, case["input"]
        if expected:
            assert runs_at_first_chunk == 1, case["input"]

    def test_synthesize_stream_close_runs_no_more_inference(self, tmp_path):
        """Closing the stream stops synthesis of the remaining sentences (#1416).

        The session is the counter. A stream that ran every sentence up
        front, or that kept running after ``close()``, would show more than
        one run once the consumer has taken one chunk and closed.
        """
        session = _make_mock_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))
        text = "One sentence here. Two sentence here. Three sentence here."
        assert len(split_sentences(text)) == 3

        stream = tts.synthesize_stream(text)
        first = next(stream)

        assert isinstance(first, AudioResult)
        assert session.run.call_count == 1
        stream.close()
        assert session.run.call_count == 1
        with pytest.raises(StopIteration):
            next(stream)
        assert session.run.call_count == 1

    def test_synthesize_stream_break_runs_no_more_inference(self, tmp_path):
        """Leaving a ``for`` loop and dropping the stream also stops it (#1416)."""
        session = _make_mock_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))
        text = "One sentence here. Two sentence here. Three sentence here."

        stream = tts.synthesize_stream(text)
        for _chunk in stream:
            break
        del stream

        assert session.run.call_count == 1

    def test_ssml_payload_with_break_is_kept_in_one_stream_chunk(self, tmp_path):
        """Markup and its break settings are not split by sentence punctuation.

        The document is rendered as SSML (#1080), not read as text: it goes
        to ``_synthesize_ssml`` once and never to the plain-text path.
        """
        tts = _build_tts(tmp_path)
        tts._synthesize_raw = MagicMock(return_value=np.array([0], dtype=np.int16))
        tts._synthesize_ssml = MagicMock(return_value=np.array([0], dtype=np.int16))
        ssml = '<speak>Hello<break time="500ms"/>world.</speak>'

        results = list(tts.synthesize_stream(ssml))

        assert len(results) == 1
        assert [call.args[0] for call in tts._synthesize_ssml.call_args_list] == [ssml]
        tts._synthesize_raw.assert_not_called()


def _zero_shot_session() -> MagicMock:
    """A mock session that declares the zero-shot speaker_embedding inputs."""
    session = _make_mock_session()
    inputs = list(session.get_inputs.return_value)
    for name, shape in (
        ("speaker_embedding", [1, 192]),
        ("speaker_embedding_mask", [1, 1]),
    ):
        inp = MagicMock()
        inp.name = name
        inp.shape = shape
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    return session


@pytest.mark.unit
class TestPiperPlusSpeakerEmbedding:
    """``speaker_embedding`` reaches the model with mask 1 (Issue #1089).

    The CLI's ``--streaming --speaker-embedding`` synthesizes with
    :meth:`PiperPlus.synthesize_stream`, so the high-level API takes the
    embedding as :class:`~piper_plus.voice.PiperVoice` does.
    """

    EMBEDDING = np.linspace(-1.0, 1.0, 192, dtype=np.float32)

    def _feeds(self, session):
        return [call.args[1] for call in session.run.call_args_list]

    def test_stream_feeds_the_embedding_to_every_sentence(self, tmp_path):
        session = _zero_shot_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None] * 3, None))

        chunks = list(
            tts.synthesize_stream("One. Two.", speaker_embedding=self.EMBEDDING)
        )

        assert len(chunks) == 2
        for feed in self._feeds(session):
            assert np.array_equal(feed["speaker_embedding"], self.EMBEDDING[None])
            assert feed["speaker_embedding_mask"].tolist() == [[1]]

    def test_synthesize_feeds_the_embedding(self, tmp_path):
        session = _zero_shot_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None] * 3, None))

        tts.synthesize("Hello there.", speaker_embedding=self.EMBEDDING)

        (feed,) = self._feeds(session)
        assert np.array_equal(feed["speaker_embedding"], self.EMBEDDING[None])
        assert feed["speaker_embedding_mask"].tolist() == [[1]]

    def test_without_an_embedding_zeros_and_mask_0_are_fed(self, tmp_path):
        session = _zero_shot_session()
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None] * 3, None))

        list(tts.synthesize_stream("One. Two."))

        for feed in self._feeds(session):
            assert not feed["speaker_embedding"].any()
            assert feed["speaker_embedding_mask"].tolist() == [[0]]


# ===================================================================
# PiperPlus.tts_to_file
# ===================================================================


@pytest.mark.unit
class TestPiperPlusTtsToFile:
    """tts_to_file synthesizes and saves to WAV."""

    def test_creates_wav_file(self, tmp_path):
        tts = _build_tts(tmp_path)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))
        out = tmp_path / "output.wav"

        result = tts.tts_to_file("test", out)

        assert out.exists()
        assert isinstance(result, AudioResult)


# ===================================================================
# PiperPlus.list_models
# ===================================================================


@pytest.mark.unit
class TestPiperPlusListModels:
    """PiperPlus.list_models() returns available model aliases."""

    def test_returns_dict(self):
        models = PiperPlus.list_models()
        assert isinstance(models, dict)

    def test_contains_known_aliases(self):
        models = PiperPlus.list_models()
        assert "tsukuyomi" in models

    def test_returns_copy_not_reference(self):
        """Mutating the returned dict does not affect internal state."""
        models_a = PiperPlus.list_models()
        models_a["fake"] = {"repo_id": "test"}
        models_b = PiperPlus.list_models()
        assert "fake" not in models_b


# ===================================================================
# PiperPlus.config property
# ===================================================================


@pytest.mark.unit
class TestPiperPlusConfigProperty:
    """PiperPlus.config returns a copy of the model config."""

    def test_config_returns_dict(self, tmp_path):
        tts = _build_tts(tmp_path)

        assert isinstance(tts.config, dict)

    def test_config_returns_copy(self, tmp_path):
        tts = _build_tts(tmp_path)

        cfg1 = tts.config
        cfg1["injected_key"] = True
        cfg2 = tts.config

        assert "injected_key" not in cfg2


# ===================================================================
# Strategy C (issue #1078): the same silence as PiperVoice
# ===================================================================


@pytest.mark.unit
class TestPiperPlusShortTextSilence:
    """Very short plain text gets SILENCE_PAD_MS of silence on both sides."""

    _PAD = 22050 * 300 // 1000  # SILENCE_PAD_MS at 22050 Hz
    # The sentence silence after every sentence of plain text (#1503).
    _SILENCE = int(0.2 * 22050)

    @staticmethod
    def _tts(tmp_path):
        session = _make_mock_session()
        session.run.return_value = [np.full((1, 1, 500), 0.5, dtype=np.float32)]
        tts = _build_tts(tmp_path, session=session)
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))
        return tts

    def test_short_text_is_wrapped_in_silence(self, tmp_path):
        tts = self._tts(tmp_path)

        audio = tts.synthesize("はい。").audio

        # [C pad] audio [C pad] [sentence silence] (#1503).
        assert len(audio) == 500 + 2 * self._PAD + self._SILENCE
        assert not audio[: self._PAD].any()
        assert not audio[self._PAD + 500 :].any()
        assert audio[self._PAD : self._PAD + 500].all()

    def test_long_text_is_not_wrapped(self, tmp_path):
        tts = self._tts(tmp_path)

        audio = tts.synthesize("This sentence is long enough.").audio

        # No Strategy C: the audio, then the sentence silence (#1503).
        assert len(audio) == 500 + self._SILENCE
        assert audio[:500].all()
        assert not audio[500:].any()

    def test_ssml_is_not_wrapped(self, tmp_path):
        # SSML is rendered by the [synthesis] rules (#1080): no Strategy C
        # padding before the speech, and the document ends with the SSML
        # sentence silence (round(0.2 * 22050) samples), not the 300 ms pad.
        tts = self._tts(tmp_path)
        tts._voice._phonemize_one_factory = lambda _lid: lambda _text, **_kw: ["a"]
        tts._voice._phonemes_to_ids_and_prosody = lambda _ph: ([1, 8, 2], None)

        audio = tts.synthesize("<speak>Hi</speak>").audio

        silence = round(0.2 * 22050)
        assert len(audio) == 500 + silence
        assert audio[:500].all()
        assert not audio[500:].any()

    def test_pad_follows_the_model_sample_rate(self, tmp_path):
        session = _make_mock_session()
        session.run.return_value = [np.full((1, 1, 500), 0.5, dtype=np.float32)]
        tts = _build_tts(
            tmp_path, config=_make_config(sample_rate=16000), session=session
        )
        tts._phonemize = MagicMock(return_value=([1, 8, 2], [None, None, None], None))

        audio = tts.synthesize("はい").audio

        # Both the Strategy C pad and the sentence silence follow 16 kHz.
        assert len(audio) == 500 + 2 * (16000 * 300 // 1000) + int(0.2 * 16000)

    def test_stream_wraps_every_chunk_of_short_text(self, tmp_path):
        tts = self._tts(tmp_path)

        chunks = [r.audio for r in tts.synthesize_stream("Hi. Yo.")]

        assert [len(c) for c in chunks] == [500 + 2 * self._PAD] * 2

    def test_stream_does_not_wrap_long_text(self, tmp_path):
        tts = self._tts(tmp_path)

        chunks = [r.audio for r in tts.synthesize_stream("Hello there. How are you?")]

        assert [len(c) for c in chunks] == [500, 500]


# ===================================================================
# Issue #1078: the IDs, prosody and audio of PiperVoice
# ===================================================================

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MULTILINGUAL_CONFIG = _REPO_ROOT / "test/models/multilingual-test-medium.onnx.json"
_OPENJTALK_FIXTURE = _REPO_ROOT / "tests/fixtures/g2p/ja_openjtalk_runtime_ids.json"
_LEGACY_GOLDEN = _REPO_ROOT / "tests/fixtures/preprocess/legacy_paths_golden.json"


def _multilingual_config() -> dict:
    return json.loads(_MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))


def _openjtalk_config() -> dict:
    golden = json.loads(_LEGACY_GOLDEN.read_text(encoding="utf-8"))
    return golden["cases"]["ja"]["config"]


def _openjtalk_single_sentence_cases() -> list[dict]:
    fixture = json.loads(_OPENJTALK_FIXTURE.read_text(encoding="utf-8"))
    return [c for c in fixture["cases"] if len(c["sentences"]) == 1]


def _model_session(config: dict, *, frames: int = 2) -> MagicMock:
    """A session with the inputs of *config*'s model and a ``durations`` output.

    Every ID gets ``frames`` frames of a fixed waveform at 0.3 amplitude, so
    the audio, its peak and the trims follow the IDs the model is given.
    """
    hop = config.get("audio", {}).get("hop_size", 256)
    names = ["input", "input_lengths", "scales", "prosody_features"]
    if config.get("language_id_map"):
        names.append("lid")
    if config.get("num_speakers", 1) > 1:
        names.append("sid")
    session = MagicMock()
    inputs = []
    for name in names:
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    session.get_providers.return_value = ["CPUExecutionProvider"]
    out, dur = MagicMock(), MagicMock()
    out.name, dur.name = "output", "durations"
    session.get_outputs.return_value = [out, dur]
    session.feeds = []

    def run(_names, feed):
        session.feeds.append(feed)
        ids = feed["input"][0]
        n = len(ids) * frames * hop
        t = np.arange(n, dtype=np.float32)
        audio = 0.3 * np.sin(t / 7.0) * (1.0 + (np.repeat(ids, frames * hop) % 5) / 10)
        durations = np.full((1, 1, len(ids)), float(frames), dtype=np.float32)
        return [audio.astype(np.float32).reshape(1, 1, -1), durations]

    session.run.side_effect = run
    return session


def _voice(config: dict, session: MagicMock):
    from piper_plus.config import PiperConfig
    from piper_plus.voice import PiperVoice

    return PiperVoice(session=session, config=PiperConfig.from_dict(config))


def _rows(prosody: list[dict | None]) -> list[list[int]]:
    return [[0, 0, 0] if p is None else [p["a1"], p["a2"], p["a3"]] for p in prosody]


@pytest.mark.unit
class TestPiperPlusIdsMatchPiperVoice:
    """PiperPlus gives the model the IDs and prosody PiperVoice gives it."""

    @pytest.mark.parametrize(
        "case", _openjtalk_single_sentence_cases(), ids=lambda c: c["text"]
    )
    def test_openjtalk_model_gets_the_runtime_fixture_ids(
        self, tmp_path, monkeypatch, case
    ):
        pytest.importorskip("pyopenjtalk", reason="pyopenjtalk-plus is required")
        from piper_plus.phonemize import japanese

        # The fixture pins the G2P without a custom dictionary
        # (scripts/regenerate_ja_openjtalk_runtime_ids.py).
        monkeypatch.setattr(japanese, "get_default_dictionary", lambda: None)
        config = _openjtalk_config()
        tts = _build_tts(tmp_path, config=config, session=_model_session(config))

        ids, prosody, _lid = tts._phonemize(case["text"])

        sentence = case["sentences"][0]
        assert ids == sentence["phoneme_ids"]
        assert _rows(prosody) == sentence["prosody"]

    @pytest.mark.parametrize(
        "text",
        [
            "はい。",
            "はい?",
            "本当ですか？",
            "本当ですか?!",
            "そうですね?~",
            "Hello world.",
            "Is it?",
        ],
    )
    def test_multilingual_model_gets_piper_voice_ids(self, tmp_path, text):
        pytest.importorskip("pyopenjtalk", reason="pyopenjtalk-plus is required")
        config = _multilingual_config()
        session = _model_session(config)
        tts = _build_tts(tmp_path, config=config, session=session)
        voice = _voice(config, session)

        ids, prosody, _lid = tts._phonemize(text)

        (phonemes,) = voice.phonemize(text)
        expected_ids, expected_rows = voice._phonemes_to_ids_and_prosody(phonemes)
        assert ids == expected_ids
        assert _rows(prosody) == expected_rows

    def test_japanese_question_on_a_multilingual_model_ends_with_pad_question(
        self, tmp_path
    ):
        """The training layout (piper_train.preprocess): ``..., PAD, ?``."""
        pytest.importorskip("pyopenjtalk", reason="pyopenjtalk-plus is required")
        config = _multilingual_config()
        tts = _build_tts(tmp_path, config=config, session=_model_session(config))
        id_map = config["phoneme_id_map"]

        ids, _prosody, _lid = tts._phonemize("はい?")

        assert ids[:2] == [id_map["^"][0], id_map["_"][0]]
        assert ids[-2:] == [id_map["_"][0], id_map["?"][0]]


@pytest.mark.unit
class TestPiperPlusAudioMatchesPiperVoice:
    """Same model output -> the same samples as PiperVoice (IDs, short-text
    steps, peak normalization)."""

    @pytest.mark.parametrize("model", ["openjtalk", "multilingual"])
    @pytest.mark.parametrize(
        "text", ["はい。", "今日はいい天気ですね、散歩に行きましょう。"]
    )
    def test_synthesize_matches_piper_voice(self, tmp_path, model, text):
        pytest.importorskip("pyopenjtalk", reason="pyopenjtalk-plus is required")
        config = _openjtalk_config() if model == "openjtalk" else _multilingual_config()
        tts = _build_tts(tmp_path, config=config, session=_model_session(config))
        voice = _voice(config, _model_session(config))

        audio = tts.synthesize(text).audio

        # PiperVoice.synthesize's samples, its sentence silence included
        # (docs/spec/streaming-api-contract.toml [non_streaming], #1503).
        expected = np.frombuffer(
            b"".join(voice.synthesize_stream_raw(text)),
            dtype=np.int16,
        )
        assert len(audio) == len(expected)
        np.testing.assert_array_equal(audio, expected)

    def test_openjtalk_short_text_is_padded_and_trimmed(self, tmp_path):
        """Strategy A and its trim run on the openjtalk path (BOS ... EOS)."""
        pytest.importorskip("pyopenjtalk", reason="pyopenjtalk-plus is required")
        config = _openjtalk_config()
        session = _model_session(config)
        tts = _build_tts(tmp_path, config=config, session=session)

        audio = tts.synthesize("はい。").audio

        fed = session.feeds[-1]["input"][0].tolist()
        # "はい。" is BOS + 5 phonemes + EOS (7 IDs): padded to 15.
        assert len(fed) == 15
        assert fed[0] == config["phoneme_id_map"]["^"][0]
        assert fed[-1] == config["phoneme_id_map"]["$"][0]
        # Only the 5 phonemes remain (2 frames x hop 256 each), between the
        # Strategy C silence (300 ms at 22050 Hz on both sides), then the
        # sentence silence (0.2 s, #1503).
        pad = config["audio"]["sample_rate"] * 300 // 1000
        silence = int(0.2 * config["audio"]["sample_rate"])
        assert len(audio) == 2 * pad + 5 * 2 * 256 + silence


# ===================================================================
# PiperPlus.synthesize_ids / synthesize_ssml -- PiperVoice's readings
# ===================================================================

# A multilingual model with two speakers and the zero-shot inputs, so sid,
# lid, prosody_features and speaker_embedding are all fed.
_IDS_CONFIG = {
    "num_symbols": 12,
    "num_speakers": 2,
    "audio": {"sample_rate": 16000},
    "phoneme_type": "multilingual",
    "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [8], "i": [9]},
    "language_id_map": {"ja": 0, "en": 1},
}
_IDS = [1, 0, 8, 0, 9, 0, 8, 0, 9, 0, 8, 0, 9, 0, 8, 0, 9, 0, 2]
_ROWS = [[i % 3 - 1, i % 4, i % 5] for i in range(len(_IDS))]


def _ids_session() -> MagicMock:
    """A session whose audio follows the fed IDs; records every feed."""
    session = MagicMock()
    inputs = []
    for name in (
        "input",
        "input_lengths",
        "scales",
        "sid",
        "lid",
        "prosody_features",
        "speaker_embedding",
        "speaker_embedding_mask",
    ):
        inp = MagicMock()
        inp.name = name
        inp.shape = [1, 192] if name == "speaker_embedding" else [1]
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    session.get_providers.return_value = ["CPUExecutionProvider"]
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.feeds = []

    def run(_names, feed):
        session.feeds.append({k: np.array(v) for k, v in feed.items()})
        ids = feed["input"][0].astype(np.float32)
        audio = np.repeat((ids + 1.0) / 32.0, 8) * np.linspace(0.2, 1.0, len(ids) * 8)
        return [audio.reshape(1, 1, -1).astype(np.float32)]

    session.run.side_effect = run
    return session


def _ids_tts(tmp_path, config: dict | None = None, **scales):
    config = _IDS_CONFIG if config is None else config
    session = _ids_session()
    onnx, cfg = _write_config(tmp_path, config)
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=dict(config)),
        patch("piper_plus.api.api.create_ort_session", return_value=session),
        patch("piper_plus.api.api.warmup_session"),
    ):
        return PiperPlus(str(onnx), device="cpu", **scales), session


def _reference_voice():
    session = _ids_session()
    return _voice(_IDS_CONFIG, session), session


def _assert_same_feeds(left: list[dict], right: list[dict]) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert sorted(a) == sorted(b)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.unit
class TestPiperPlusSynthesizeIds:
    """synthesize_ids: phoneme IDs as PiperVoice.synthesize_ids_to_raw reads them."""

    EMBEDDING = np.linspace(-1.0, 1.0, 192, dtype=np.float32)

    def test_returns_int16_audio_at_the_model_sample_rate(self, tmp_path):
        tts, _session = _ids_tts(tmp_path)

        result = tts.synthesize_ids(_IDS)

        assert isinstance(result, AudioResult)
        assert result.audio.dtype == np.int16
        assert result.sample_rate == 16000
        assert len(result.audio) > 0

    def test_matches_piper_voice_with_every_input(self, tmp_path):
        tts, session = _ids_tts(
            tmp_path, noise_scale=0.6, length_scale=1.3, noise_scale_w=0.7
        )
        voice, voice_session = _reference_voice()
        kwargs = {
            "speaker_id": 1,
            "language_id": 1,
            "speaker_embedding": self.EMBEDDING,
            "prosody_features": _ROWS,
            "volume": 0.5,
        }

        result = tts.synthesize_ids(_IDS, **kwargs)

        expected = voice.synthesize_ids_to_raw(
            _IDS, length_scale=1.3, noise_scale=0.6, noise_w=0.7, **kwargs
        )
        assert result.audio.tobytes() == expected
        _assert_same_feeds(session.feeds, voice_session.feeds)
        (feed,) = session.feeds
        # sid has the graph's rank-1 shape [batch] ([runtime_feed]); the old
        # [[1]] was rejected by ORT ("Invalid rank for input: sid").
        assert feed["sid"].tolist() == [1]
        assert feed["lid"].tolist() == [1]
        assert feed["prosody_features"][0].tolist() == _ROWS
        assert np.array_equal(feed["speaker_embedding"], self.EMBEDDING[None])
        assert feed["speaker_embedding_mask"].tolist() == [[1]]

    def test_without_prosody_or_embedding_feeds_zeros(self, tmp_path):
        tts, session = _ids_tts(tmp_path)

        tts.synthesize_ids(_IDS)

        (feed,) = session.feeds
        assert not feed["prosody_features"].any()
        assert not feed["speaker_embedding"].any()
        assert feed["speaker_embedding_mask"].tolist() == [[0]]

    def test_bad_prosody_rows_raise_value_error(self, tmp_path):
        tts, _session = _ids_tts(tmp_path)

        with pytest.raises(ValueError):
            tts.synthesize_ids(_IDS, prosody_features=[[0, 0, 0]] * 2)


@pytest.mark.unit
class TestPiperPlusSynthesizeSsml:
    """synthesize_ssml: a ``<speak>`` document on PiperVoice's SSML path."""

    SSML = '<speak>One. Two.<break time="250ms"/>Three.</speak>'

    @pytest.fixture(autouse=True)
    def _fixed_g2p(self, monkeypatch):
        """G2P is not under test: every text segment reads "a i a"."""
        from piper_plus.voice import PiperVoice

        monkeypatch.setattr(
            PiperVoice,
            "_phonemize_one_factory",
            lambda self, language_id=None, **_: (
                lambda text, language_hint=None: ["^", "a", "i", "a", "$"]
            ),
        )

    def test_matches_piper_voice_ssml_rendering(self, tmp_path):
        tts, session = _ids_tts(tmp_path, length_scale=1.2)
        voice, voice_session = _reference_voice()

        result = tts.synthesize_ssml(
            self.SSML,
            speaker_id=1,
            language="en",
            speaker_embedding=TestPiperPlusSynthesizeIds.EMBEDDING,
            sentence_silence=0.1,
            volume=0.5,
        )

        expected = b"".join(
            voice.synthesize_stream_raw(
                self.SSML,
                speaker_id=1,
                length_scale=1.2,
                noise_scale=0.4,
                noise_w=0.5,
                sentence_silence=0.1,
                volume=0.5,
                language_id=1,
                speaker_embedding=TestPiperPlusSynthesizeIds.EMBEDDING,
            )
        )
        assert isinstance(result, AudioResult)
        assert result.audio.dtype == np.int16
        assert result.audio.tobytes() == expected
        _assert_same_feeds(session.feeds, voice_session.feeds)
        assert all(feed["lid"].tolist() == [1] for feed in session.feeds)

    def test_break_is_rendered_and_silence_defaults_to_the_sentence_silence(
        self, tmp_path
    ):
        from piper_plus.const import DEFAULT_SENTENCE_SILENCE

        tts, _session = _ids_tts(tmp_path)

        with_break = tts.synthesize_ssml(self.SSML)
        silent_tail = tts.synthesize_ssml(self.SSML, sentence_silence=0.0)

        tail = round(DEFAULT_SENTENCE_SILENCE * 16000)
        assert len(with_break.audio) == len(silent_tail.audio) + tail
        assert not with_break.audio[-tail:].any()
        assert len(silent_tail.audio) >= int(0.25 * 16000)

    def test_unknown_language_raises_as_synthesize_does(self, tmp_path):
        """An unknown code is an error, as :meth:`synthesize` raises (Issue
        #1019 rule 3), before anything is synthesized."""
        from piper_plus.inference_config import LanguageNotInModelError

        tts, session = _ids_tts(tmp_path)

        with pytest.raises(LanguageNotInModelError, match="'xx'"):
            tts.synthesize_ssml(self.SSML, language="xx")
        with pytest.raises(LanguageNotInModelError, match="'xx'"):
            tts.synthesize(self.SSML, language="xx")

        assert session.feeds == []

    def test_portuguese_dialect_code_reaches_the_g2p(self, tmp_path, monkeypatch):
        """``pt-PT`` keeps its dialect for the G2P (pt-dialect-contract)."""
        from piper_plus.voice import PiperVoice

        seen: list[str | None] = []

        def factory(self, language_id=None, *, phonemizer_language=None):
            seen.append(phonemizer_language)
            return lambda text, language_hint=None: ["^", "a", "i", "a", "$"]

        monkeypatch.setattr(PiperVoice, "_phonemize_one_factory", factory)
        config = {**_IDS_CONFIG, "language_id_map": {"ja": 0, "en": 1, "pt": 2}}
        tts, session = _ids_tts(tmp_path, config)

        tts.synthesize_ssml(self.SSML, language="pt-PT")

        assert seen and set(seen) == {"pt-PT"}
        assert all(feed["lid"].tolist() == [2] for feed in session.feeds)

    @pytest.mark.parametrize("text", ["One. Two.", "", "   "])
    def test_text_that_is_not_ssml_raises_value_error(self, tmp_path, text):
        tts, session = _ids_tts(tmp_path)

        with pytest.raises(ValueError, match="SSML"):
            tts.synthesize_ssml(text)

        assert session.feeds == []
