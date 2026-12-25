"""Integration tests for PiperVoice streaming synthesis.

Verifies that ``synthesize_stream_raw()`` yields one audio chunk per
sentence after the text-splitter integration. Mocks the ONNX session
and the ``phonemize`` method so the test does not require a real model
or OpenJTalk.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from piper_plus.config import PhonemeType, PiperConfig
from piper_plus.voice import PiperVoice


def _make_mock_voice(*, sample_rate: int = 22050) -> PiperVoice:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=sample_rate,
        length_scale=1.0,
        noise_scale=0.4,
        noise_w=0.5,
        phoneme_id_map={
            "_": [0],
            "^": [1],
            "$": [2],
            "a": [10],
            "k": [12],
            "o": [15],
        },
        phoneme_type=PhonemeType.MULTILINGUAL,
    )

    session = MagicMock()

    input_mock = MagicMock()
    input_mock.name = "input"
    input_lengths_mock = MagicMock()
    input_lengths_mock.name = "input_lengths"
    scales_mock = MagicMock()
    scales_mock.name = "scales"
    session.get_inputs.return_value = [input_mock, input_lengths_mock, scales_mock]

    output_mock = MagicMock()
    output_mock.name = "output"
    session.get_outputs.return_value = [output_mock]

    audio_samples = np.zeros((1, 1, sample_rate), dtype=np.float32)
    session.run.return_value = [audio_samples]

    return PiperVoice(session=session, config=config)


def _text_splitter_split_cases() -> list[dict]:
    """The split cases every runtime shares (tests/fixtures/text_splitter)."""
    fixture = Path(__file__).parents[3] / "tests/fixtures/text_splitter/contract.json"
    return json.loads(fixture.read_text(encoding="utf-8"))["split_cases"]


class TestSynthesizeStreamRawInferenceCount:
    """One ONNX inference per sentence, no more (Issue #1089).

    The expected count is read from ``split_cases`` so the test follows the
    fixture when the splitter contract changes. A stream that synthesized
    the whole text first and then each sentence again (#1017) still yields
    correct audio, so only the call count catches it.
    """

    @pytest.mark.parametrize("parallelism", ["1", "4"])
    @pytest.mark.parametrize(
        "case", _text_splitter_split_cases(), ids=lambda case: case["input"]
    )
    def test_one_inference_per_split_case_sentence(
        self, case, parallelism, monkeypatch
    ):
        # "1" is the serial path, "4" the G2P thread-pool path.
        monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", parallelism)
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(
            return_value=lambda sentence: ["a", "k", "o"]
        )

        chunks = list(voice.synthesize_stream_raw(case["input"]))

        expected = len(case["expected"])
        assert voice.session.run.call_count == expected, case["input"]
        assert len(chunks) == expected, case["input"]

    @pytest.mark.parametrize("parallelism", ["1", "4"])
    @pytest.mark.parametrize(
        "case",
        [case for case in _text_splitter_split_cases() if case["expected"]],
        ids=lambda case: case["input"],
    )
    def test_first_chunk_arrives_after_one_inference(
        self, case, parallelism, monkeypatch
    ):
        # The stream is lazy: when the first sentence's audio is handed out,
        # only that sentence has been through the model. A stream that
        # synthesized the whole text up front (#1017) has run it already.
        monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", parallelism)
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(
            return_value=lambda sentence: ["a", "k", "o"]
        )

        stream = iter(voice.synthesize_stream_raw(case["input"]))
        next(stream)

        assert voice.session.run.call_count == 1, case["input"]
        rest = list(stream)
        assert 1 + len(rest) == len(case["expected"]), case["input"]
        assert voice.session.run.call_count == len(case["expected"]), case["input"]


class TestSynthesizeStreamRawClose:
    """Closing the raw stream stops the remaining inferences (Issue #1416)."""

    @pytest.mark.parametrize("parallelism", ["1", "4"])
    def test_close_after_first_chunk_runs_no_more_inference(
        self, parallelism, monkeypatch
    ):
        # "1" is the serial path, "4" the G2P thread-pool path.
        monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", parallelism)
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(
            return_value=lambda sentence: ["a", "k", "o"]
        )

        stream = voice.synthesize_stream_raw("こんにちは。元気ですか。さようなら。")
        next(stream)

        assert voice.session.run.call_count == 1
        stream.close()
        assert voice.session.run.call_count == 1
        with pytest.raises(StopIteration):
            next(stream)
        assert voice.session.run.call_count == 1


class TestSynthesizeStreamRawSentenceSplit:
    """Streaming should yield one chunk per sentence."""

    def test_japanese_three_sentences_yields_three_chunks(self):
        voice = _make_mock_voice()
        # phonemize returns one phoneme list per sentence — emulate the new behaviour.
        voice.phonemize = MagicMock(
            return_value=[["a", "k", "o"], ["k", "o", "a"], ["o", "a", "k"]]
        )

        chunks = list(
            voice.synthesize_stream_raw(
                "こんにちは。今日は良い天気ですね。明日も晴れるでしょう。"
            )
        )
        assert len(chunks) == 3
        assert all(len(c) > 0 for c in chunks)

    def test_english_two_sentences_yields_two_chunks(self):
        voice = _make_mock_voice()
        voice.phonemize = MagicMock(return_value=[["a", "k"], ["o", "k"]])

        chunks = list(voice.synthesize_stream_raw("Hello world. How are you?"))
        assert len(chunks) == 2

    def test_single_sentence_yields_single_chunk(self):
        voice = _make_mock_voice()
        voice.phonemize = MagicMock(return_value=[["a", "k", "o"]])

        chunks = list(voice.synthesize_stream_raw("こんにちは。"))
        assert len(chunks) == 1

    def test_japanese_compound_question_marker_yields_one_chunk(self):
        voice = _make_mock_voice()
        captured: list[str] = []

        def fake_factory(language_id):
            def fake_phonemize(sentence: str) -> list[str]:
                captured.append(sentence)
                return ["a", "k"]

            return fake_phonemize

        voice._phonemize_one_factory = MagicMock(side_effect=fake_factory)

        chunks = list(voice.synthesize_stream_raw("元気ですか？！"))

        assert len(chunks) == 1
        assert captured == ["元気ですか？！"]

    def test_text_without_terminator_yields_single_chunk(self):
        voice = _make_mock_voice()
        voice.phonemize = MagicMock(return_value=[["a", "k", "o"]])

        chunks = list(voice.synthesize_stream_raw("no terminator"))
        assert len(chunks) == 1

    def test_whitespace_only_yields_no_chunks(self):
        # When phonemize returns no sentences, the stream should be empty.
        voice = _make_mock_voice()
        voice.phonemize = MagicMock(return_value=[])

        chunks = list(voice.synthesize_stream_raw("   "))
        assert chunks == []

    def test_ssml_break_emits_one_chunk_with_exact_pause(self):
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(return_value=lambda text: ["a"])
        voice.synthesize_ids_to_raw = MagicMock(
            side_effect=[b"\x01\x00" * 10, b"\x02\x00" * 20]
        )

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak>Hello<break time="500ms"/>world.</speak>',
                language_id=1,
                noise_scale=0.0,
                noise_w=0.0,
                # Measure the break alone, not the 0.2 s default (#1074).
                sentence_silence=0.0,
            )
        )

        assert len(chunks) == 1
        assert chunks[0] == b"\x01\x00" * 10 + b"\x00\x00" * 11025 + b"\x02\x00" * 20
        assert voice.synthesize_ids_to_raw.call_count == 2

    def test_ssml_break_uses_configured_sample_rate(self):
        voice = _make_mock_voice(sample_rate=24000)
        voice._phonemize_one_factory = MagicMock(return_value=lambda text: ["a"])
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00" * 10)

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak>Hello<break time="500ms"/>world.</speak>',
                language_id=1,
                sentence_silence=0.0,
            )
        )

        assert len(chunks[0]) == 10 * 2 + 12000 * 2 + 10 * 2

    def test_ssml_prosody_rate_multiplies_base_length_scale(self):
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(return_value=lambda text: ["a"])
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        list(
            voice.synthesize_stream_raw(
                '<speak><prosody rate="slow">Hello</prosody></speak>',
                language_id=1,
                length_scale=0.8,
            )
        )

        assert voice.synthesize_ids_to_raw.call_args.kwargs["length_scale"] == 1.0

    def test_empty_ssml_emits_one_empty_chunk_without_inference(self):
        voice = _make_mock_voice()
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        chunks = list(voice.synthesize_stream_raw("<speak></speak>", language_id=1))

        assert chunks == [b""]
        voice.synthesize_ids_to_raw.assert_not_called()

    def test_ssml_namespace_and_whitespace_are_parsed_once(self):
        voice = _make_mock_voice()
        phonemizer = MagicMock(return_value=["a"])
        voice._phonemize_one_factory = MagicMock(return_value=phonemizer)
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak\n xmlns="urn:test">Hello world.</speak>', language_id=1
            )
        )

        assert len(chunks) == 1
        phonemizer.assert_called_once_with("Hello world.")

    def test_ssml_han_fragment_keeps_japanese_context(self):
        voice = _make_mock_voice()
        phonemizer = MagicMock(side_effect=lambda text, language_hint=None: ["a"])
        voice._phonemize_one_factory = MagicMock(return_value=phonemizer)
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")
        list(
            voice.synthesize_stream_raw(
                '<speak>こんにちは<break time="1ms"/>世界。</speak>', language_id=0
            )
        )
        assert phonemizer.call_args_list[0].args == ("こんにちは",)
        assert phonemizer.call_args_list[1].args == ("世界。",)
        assert phonemizer.call_args_list[1].kwargs == {"language_hint": "ja"}

    def test_ssml_explicit_chinese_hint_wins_after_kana(self):
        voice = _make_mock_voice()
        voice.config.language_id_map = {"ja": 0, "zh": 2}
        phonemizer = MagicMock(side_effect=lambda text, language_hint=None: ["a"])
        voice._phonemize_one_factory = MagicMock(return_value=phonemizer)
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        list(
            voice.synthesize_stream_raw(
                '<speak>こんにちは<break time="1ms"/>世界。</speak>', language_id=2
            )
        )

        assert phonemizer.call_args_list[1].kwargs == {"language_hint": "zh"}

    def test_ssml_han_fragment_with_latin_keeps_explicit_japanese_hint(self):
        voice = _make_mock_voice()
        phonemizer = MagicMock(side_effect=lambda text, language_hint=None: ["a"])
        voice._phonemize_one_factory = MagicMock(return_value=phonemizer)
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        list(
            voice.synthesize_stream_raw(
                '<speak>こんにちは<break time="1ms"/>世界Hello</speak>', language_id=0
            )
        )

        assert phonemizer.call_args_list[1].kwargs == {"language_hint": "ja"}

    def test_ssml_break_only_emits_pause_without_inference(self):
        voice = _make_mock_voice()
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak><break time="500ms"/></speak>',
                language_id=1,
                sentence_silence=0.0,
            )
        )

        assert chunks == [b"\x00\x00" * 11025]
        voice.synthesize_ids_to_raw.assert_not_called()

    def test_ssml_sentence_silence_is_added_once_per_document(self):
        voice = _make_mock_voice()
        voice._phonemize_one_factory = MagicMock(return_value=lambda text: ["a"])
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00" * 10)

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak>Hello<break time="1ms"/>world.</speak>',
                language_id=1,
                sentence_silence=0.1,
            )
        )

        assert len(chunks) == 1
        assert len(chunks[0]) == 20 + 44 + 20 + 4410

    def test_sentence_silence_defaults_to_contract_value(self):
        """Without sentence_silence, 0.2 s follows the sentence (#1074)."""
        voice = _make_mock_voice()
        voice.synthesize_ids_to_raw = MagicMock(return_value=b"\x01\x00")

        chunks = list(
            voice.synthesize_stream_raw(
                '<speak><break time="500ms"/></speak>', language_id=1
            )
        )

        # 0.5 s break + 0.2 s default sentence silence at 22050 Hz, 16-bit.
        assert chunks == [b"\x00\x00" * (11025 + 4410)]


class TestPhonemizeReturnsPerSentence:
    """``phonemize`` is the layer that performs the sentence split."""

    def _patch_multilingual(self, monkeypatch_target):
        """Replace MultilingualPhonemizer with a recording fake."""
        captured: list[str] = []

        class FakeMP:
            def __init__(self, languages, default_latin_language="en", **_options):
                # _options: with_prosody (PiperVoice asks for A1/A2/A3 rows
                # when the model reads them).
                self.languages = languages

            def phonemize(self, sentence: str) -> list[str]:
                captured.append(sentence)
                return [f"ph_{sentence}"]

        from piper_plus.phonemize import multilingual as ml

        original = ml.MultilingualPhonemizer
        ml.MultilingualPhonemizer = FakeMP  # type: ignore[assignment]
        return original, captured

    def _restore_multilingual(self, original):
        from piper_plus.phonemize import multilingual as ml

        ml.MultilingualPhonemizer = original  # type: ignore[assignment]

    def test_japanese_multi_sentence(self):
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            sentences = voice.phonemize("こんにちは。今日は晴れ。")
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 2
        assert captured == ["こんにちは。", "今日は晴れ。"]

    def test_english_multi_sentence(self):
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            sentences = voice.phonemize("Hello world. How are you?")
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 2
        assert captured == ["Hello world.", "How are you?"]

    def test_ssml_treated_as_single_unit(self):
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            ssml = "<speak>Hello. How are you?</speak>"
            sentences = voice.phonemize(ssml)
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 1
        assert captured == [ssml]

    def test_text_without_terminator_returns_single(self):
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            sentences = voice.phonemize("no terminator")
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 1
        assert captured == ["no terminator"]

    def test_ssml_with_newline_after_speak(self):
        # `<speak\n  lang="ja">...` should NOT be split as plain text — the
        # SSML detector must recognize whitespace after `<speak`.
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            ssml = '<speak\n  lang="ja">Hello. World.</speak>'
            sentences = voice.phonemize(ssml)
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 1
        assert captured == [ssml]

    def test_ssml_with_tab_after_speak(self):
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            ssml = '<speak\tversion="1.0">Hi.</speak>'
            sentences = voice.phonemize(ssml)
        finally:
            self._restore_multilingual(original)

        assert len(sentences) == 1
        assert captured == [ssml]

    def test_whitespace_only_returns_no_sentences(self):
        # Empty / whitespace-only input must not synthesize a BOS/EOS-only
        # chunk. phonemize() should return an empty list.
        voice = _make_mock_voice()
        original, captured = self._patch_multilingual(self)
        try:
            assert voice.phonemize("") == []
            assert voice.phonemize("   ") == []
            assert voice.phonemize("\n\t  \n") == []
        finally:
            self._restore_multilingual(original)

        assert captured == []
