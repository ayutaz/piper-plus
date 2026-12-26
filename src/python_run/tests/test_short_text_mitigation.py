"""
Tests for short-text synthesis quality mitigation strategies (A, B, C).

Strategy A: Silence padding + post-trim for short phoneme_ids
Strategy B: Dynamic noise/noise_w scale reduction for short sequences
Strategy C: Auto-inject silence padding around short plain text
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from piper_plus.config import PiperConfig
from piper_plus.voice import (
    MIN_BODY_FOR_STRATEGY_A,
    MIN_PHONEME_IDS,
    SHORT_TEXT_CHARS,
    SILENCE_PAD_MS,
    TRIM_EOS_MAX_FRAMES,
    TRIM_MIN_SAMPLES,
    TRIM_THRESHOLD_RMS,
    PiperVoice,
    _pad_phoneme_ids,
    _trim_eos_region,
    _trim_padding_by_durations,
    _trim_silence,
    is_short_text,
)


# ---------------------------------------------------------------
# Strategy A: _pad_phoneme_ids
# ---------------------------------------------------------------
class TestPadPhonemeIds:
    @pytest.mark.unit
    def test_no_pad_when_long_enough(self):
        ids = list(range(MIN_PHONEME_IDS))
        padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)
        assert not was_padded
        assert padded is ids
        assert front_pad == 0
        assert back_pad == 0

    @pytest.mark.unit
    def test_no_pad_when_exceeds_min(self):
        ids = list(range(MIN_PHONEME_IDS + 10))
        padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)
        assert not was_padded
        assert padded is ids
        assert front_pad == 0
        assert back_pad == 0

    @pytest.mark.unit
    def test_pads_short_sequence(self):
        bos, eos = 1, 2
        body = [10, 11, 12]
        ids = [bos] + body + [eos]  # length 5
        padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)

        assert was_padded
        assert len(padded) == MIN_PHONEME_IDS
        assert padded[0] == bos
        assert padded[-1] == eos
        assert front_pad + back_pad == MIN_PHONEME_IDS - len(ids)

    @pytest.mark.unit
    def test_preserves_body_content(self):
        bos, eos, pad_id = 1, 2, 0
        body = [10, 20, 30]
        ids = [bos] + body + [eos]
        padded, _, _, _ = _pad_phoneme_ids(ids, pad_id=pad_id)

        # body should appear contiguously in the padded result
        body_start = padded.index(10)
        assert padded[body_start : body_start + len(body)] == body

    @pytest.mark.unit
    def test_pad_distribution(self):
        """Front and back padding should be roughly equal.

        Uses a body of MIN_BODY_FOR_STRATEGY_A so Strategy A actually
        kicks in (smaller bodies are bypassed — see issue #356).
        """
        bos, eos, pad_id = 1, 2, 0
        body = list(range(10, 10 + MIN_BODY_FOR_STRATEGY_A))
        ids = [bos] + body + [eos]
        padded, _, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=pad_id)

        needed = MIN_PHONEME_IDS - len(ids)
        expected_front = needed // 2
        expected_back = needed - expected_front
        assert front_pad == expected_front
        assert back_pad == expected_back

        # After BOS, expect front pad tokens
        assert padded[1 : 1 + front_pad] == [pad_id] * front_pad
        # Before EOS, expect back pad tokens
        assert padded[-1 - back_pad : -1] == [pad_id] * back_pad

    @pytest.mark.unit
    def test_skips_strategy_a_when_body_too_short(self):
        """body shorter than MIN_BODY_FOR_STRATEGY_A skips Strategy A.

        Padding ratio explodes for tiny bodies — raw VITS output is
        preferable in that regime (issue #356 follow-up).
        """
        # body = 0 (only BOS + EOS)
        ids = [1, 2]
        padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)
        assert not was_padded
        assert padded is ids
        assert front_pad == 0 and back_pad == 0

        # body = 2, e.g. 「あ。」 → [BOS, a, ., EOS]
        if MIN_BODY_FOR_STRATEGY_A > 2:
            ids = [1, 10, 11, 2]
            padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)
            assert not was_padded
            assert padded is ids
            assert front_pad == 0 and back_pad == 0

    @pytest.mark.unit
    def test_pads_when_body_meets_min_body(self):
        """Body at MIN_BODY_FOR_STRATEGY_A should still be padded."""
        body = list(range(10, 10 + MIN_BODY_FOR_STRATEGY_A))
        ids = [1] + body + [2]  # BOS + body + EOS
        padded, was_padded, front_pad, back_pad = _pad_phoneme_ids(ids, pad_id=0)
        assert was_padded
        assert len(padded) == MIN_PHONEME_IDS
        assert front_pad + back_pad == MIN_PHONEME_IDS - len(ids)


# ---------------------------------------------------------------
# Strategy A: _trim_padding_by_durations (precise method, Issue #356)
# ---------------------------------------------------------------
class TestTrimPaddingByDurations:
    """Durations-based padding trim (preferred over RMS for Strategy A).

    Regression coverage for issue #356 where pad tokens (ID=0) produced
    voiced-looking audio that RMS-based trim could not strip, yielding
    'あこんにちはた' (extra 'a' / 'ta' at boundaries).
    """

    @pytest.mark.unit
    def test_no_op_when_no_padding(self):
        audio = np.arange(1000, dtype=np.int16)
        durations = np.array([1.0] * 5, dtype=np.float32)
        result = _trim_padding_by_durations(audio, durations, 0, 0, hop_size=256)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_trims_front_padding_only(self):
        # Layout: BOS=2, pad×3 (3+3+3 frames), body=4, EOS=1 → 19 frames total
        # Strategy A trims BOS + front padding from the start.
        # EOS=1 frame ≤ eos_max_frames=6, so it's preserved.
        durations = np.array([2.0, 3.0, 3.0, 3.0, 4.0, 1.0], dtype=np.float32)
        hop = 100
        total_samples = int(durations.sum() * hop)  # 1900
        audio = np.arange(total_samples, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=3, back_pad=0, hop_size=hop, eos_max_frames=6
        )
        # BOS + front padding samples = (2+3+3+3) * 100 = 1100
        assert len(result) == total_samples - 1100
        assert result[0] == audio[1100]

    @pytest.mark.unit
    def test_trims_back_padding_and_bos_preserving_normal_eos(self):
        # Layout: [BOS=2, body=4, pad=3, pad=3, pad=3, EOS=1], front_pad=0.
        #
        # BOS is stripped even with front_pad == 0: the front region is
        # durations[0 : 1 + front_pad], which is durations[0:1] = BOS. Python
        # used to gate the whole front trim on `front_pad > 0` and drop 0
        # samples here, while C++ / Rust / Go / C# all ran their loop once and
        # removed the BOS duration -- a 4-vs-1 split that the C++ comment
        # ("so every runtime produces byte-equal output") explicitly denied
        # (issue #688).
        durations = np.array([2.0, 4.0, 3.0, 3.0, 3.0, 1.0], dtype=np.float32)
        hop = 100
        total_samples = int(durations.sum() * hop)  # 1600
        audio = np.arange(total_samples, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=0, back_pad=3, hop_size=hop, eos_max_frames=6
        )
        # Front: BOS = 2 frames = 200 samples. Back: (3+3+3)*100 = 900.
        # EOS = 1 frame <= eos_max_frames = 6, so it stays.
        assert len(result) == total_samples - 200 - 900
        assert result[0] == audio[200]
        assert result[-1] == audio[total_samples - 900 - 1]

    @pytest.mark.unit
    def test_front_trim_covers_bos_at_front_pad_zero(self):
        """The front region is durations[0 : 1 + front_pad], never empty.

        Pinned separately from the case above because it is the whole content
        of issue #688: with front_pad == 0 the slice is still durations[0:1],
        so the BOS duration comes off. Gating on `front_pad > 0` made Python
        the only runtime that kept it.
        """
        durations = np.array([5.0, 4.0, 3.0, 2.0], dtype=np.float32)
        hop = 100
        total_samples = int(durations.sum() * hop)  # 1400
        audio = np.arange(total_samples, dtype=np.int16)

        result = _trim_padding_by_durations(
            audio, durations, front_pad=0, back_pad=1, hop_size=hop, eos_max_frames=6
        )

        # BOS = 5 frames = 500 samples off the front; back_pad = 1 takes
        # durations[-2] = 3 frames = 300 samples; EOS = 2 <= 6 stays.
        assert len(result) == total_samples - 500 - 300
        assert result[0] == audio[500], (
            "the BOS region must be trimmed at front_pad == 0, matching "
            "C++ / Rust / Go / C#"
        )

    @pytest.mark.unit
    def test_clamps_inflated_eos_duration(self):
        # EOS=10 frames is above eos_max_frames=6, excess 4 frames trimmed.
        durations = np.array([2.0, 3.0, 3.0, 4.0, 3.0, 3.0, 10.0], dtype=np.float32)
        hop = 100
        total = int(durations.sum() * hop)  # 2800
        audio = np.arange(total, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=2, back_pad=2, hop_size=hop, eos_max_frames=6
        )
        # BOS + front padding = (2+3+3) * 100 = 800
        # back padding + EOS excess = (3+3 + (10-6)) * 100 = 1000
        assert len(result) == total - 800 - 1000

    @pytest.mark.unit
    def test_trims_both_sides(self):
        # BOS=2, pad×2, body×2, pad×2, EOS=1
        # EOS=1 below eos_max_frames=6 so preserved entirely.
        durations = np.array([2.0, 5.0, 5.0, 4.0, 4.0, 5.0, 5.0, 1.0], dtype=np.float32)
        hop = 100
        total = int(durations.sum() * hop)  # 3100
        audio = np.arange(total, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=2, back_pad=2, hop_size=hop, eos_max_frames=6
        )
        # BOS + front padding = (2+5+5)*100 = 1200
        # back padding only (EOS preserved) = (5+5)*100 = 1000
        front_samples = int((2.0 + 5.0 + 5.0) * hop)
        back_samples = int((5.0 + 5.0) * hop)
        assert len(result) == total - front_samples - back_samples
        assert result[0] == audio[front_samples]
        assert result[-1] == audio[total - back_samples - 1]

    @pytest.mark.unit
    def test_eos_max_frames_override(self):
        # Custom eos_max_frames=2 clamps EOS=5 → excess 3 frames trimmed.
        durations = np.array([1.0, 3.0, 3.0, 4.0, 3.0, 3.0, 5.0], dtype=np.float32)
        hop = 100
        total = int(durations.sum() * hop)  # 2200
        audio = np.arange(total, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=2, back_pad=2, hop_size=hop, eos_max_frames=2
        )
        # BOS + front = (1+3+3)*100 = 700
        # back + EOS excess = (3+3 + (5-2))*100 = 900
        assert len(result) == total - 700 - 900

    @pytest.mark.unit
    def test_default_strips_eos_completely(self):
        # Default eos_max_frames=0: VITS predicts an inflated EOS under padded
        # context that emits "だぁ"-like artifacts (issue #356 follow-up), so
        # the entire EOS region is dropped along with back padding.
        durations = np.array([2.0, 5.0, 5.0, 4.0, 4.0, 5.0, 5.0, 8.0], dtype=np.float32)
        hop = 100
        total = int(durations.sum() * hop)  # 3800
        audio = np.arange(total, dtype=np.int16)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=2, back_pad=2, hop_size=hop
        )
        # BOS + front padding = (2+5+5)*100 = 1200
        # back padding + entire EOS = (5+5+8)*100 = 1800
        assert len(result) == total - 1200 - 1800

    @pytest.mark.unit
    def test_returns_input_when_durations_none(self):
        audio = np.arange(1000, dtype=np.int16)
        result = _trim_padding_by_durations(audio, None, 3, 3, hop_size=256)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_returns_input_when_durations_too_short(self):
        # durations has fewer entries than 1+front+back+1
        audio = np.arange(1000, dtype=np.int16)
        durations = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        result = _trim_padding_by_durations(
            audio, durations, front_pad=5, back_pad=5, hop_size=256
        )
        assert np.array_equal(result, audio)


# ---------------------------------------------------------------
# Tier 1 (Issue #499): _trim_eos_region — drop EOS region for ALL inputs
# ---------------------------------------------------------------
class TestTrimEosRegion:
    """EOS-region trim applied to every inference path (long-text included).

    Background: ``VitsModel.infer()`` expands attention with ``ceil(w)`` but
    exposes the raw float ``w`` as the ``durations`` output. The EOS
    frame(s) generated under the ``ceil`` expansion carry decoder leakage
    that sounds like the final syllable was repeated (Issue #499 —
    ``piper-plus-tsukuyomi-chan`` doubled-tail bug). ``_trim_padding_by_durations``
    drops the EOS region only when Strategy A short-text padding was
    applied; ``_trim_eos_region`` applies the same drop to **every** input.
    """

    @pytest.mark.unit
    def test_default_strips_full_eos_region(self):
        """Default eos_max_frames=0 drops ``ceil(durations[-1])`` frames."""
        # EOS = 2.0 frames → ceil = 2 → 200 samples (hop=100)
        durations = np.array([1.0, 2.0, 3.0, 2.0], dtype=np.float32)
        hop = 100
        total_samples = int(durations.sum() * hop)  # 800
        audio = np.arange(total_samples, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=hop)
        assert len(result) == total_samples - 200
        assert np.array_equal(result, audio[:600])

    @pytest.mark.unit
    def test_default_uses_module_constant(self):
        """``TRIM_EOS_MAX_FRAMES`` must default to 0 (cross-runtime contract)."""
        assert TRIM_EOS_MAX_FRAMES == 0

    @pytest.mark.unit
    def test_applies_ceil_to_fractional_duration(self):
        """``durations[-1]=1.99`` must trim ``ceil(1.99)=2`` frames, not 1."""
        # Raw float 1.99 frames; ceil rounds UP to 2 to match the attention
        # path's ``ceil(w)`` expansion (root cause of Issue #499).
        durations = np.array([1.0, 1.0, 1.0, 1.99], dtype=np.float32)
        hop = 256
        # Use an audio buffer wide enough for the trim to be observable.
        audio = np.arange(2048, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=hop)
        # ceil(1.99) * 256 = 512 samples dropped
        assert len(result) == 2048 - 512

    @pytest.mark.unit
    def test_eos_max_frames_override_keeps_head_of_eos(self):
        # EOS=10 raw, eos_max_frames=6 → excess = ceil(10) - 6 = 4 frames
        durations = np.array([2.0, 3.0, 3.0, 10.0], dtype=np.float32)
        hop = 100
        audio = np.arange(2000, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=hop, eos_max_frames=6)
        assert len(result) == 2000 - 400

    @pytest.mark.unit
    def test_no_op_when_eos_below_max(self):
        # ceil(1.99)=2 ≤ eos_max_frames=4 → no trim
        durations = np.array([1.0, 1.0, 1.99], dtype=np.float32)
        hop = 256
        audio = np.arange(1024, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=hop, eos_max_frames=4)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_returns_input_when_durations_empty(self):
        audio = np.arange(1000, dtype=np.int16)
        durations = np.array([], dtype=np.float32)
        result = _trim_eos_region(audio, durations, hop_size=256)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_returns_input_when_hop_size_zero(self):
        audio = np.arange(1000, dtype=np.int16)
        durations = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = _trim_eos_region(audio, durations, hop_size=0)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_returns_input_when_trim_exceeds_audio(self):
        """Safety: if the trim length would consume the buffer, keep audio."""
        # EOS=5 frames * 100 hop = 500 samples, audio has 200 samples
        durations = np.array([1.0, 5.0], dtype=np.float32)
        audio = np.arange(200, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=100)
        assert np.array_equal(result, audio)

    @pytest.mark.unit
    def test_integer_duration_unaffected_by_ceil(self):
        """``ceil(2.0) == 2`` — integer-valued durations must trim ``int(d)`` frames."""
        durations = np.array([1.0, 1.0, 2.0], dtype=np.float32)
        hop = 100
        audio = np.arange(400, dtype=np.int16)
        result = _trim_eos_region(audio, durations, hop_size=hop)
        assert len(result) == 400 - 200


# ---------------------------------------------------------------
# Strategy A: _trim_silence (RMS fallback)
# ---------------------------------------------------------------
class TestTrimSilence:
    @pytest.mark.unit
    def test_no_trim_for_short_audio(self):
        audio = np.zeros(TRIM_MIN_SAMPLES - 1, dtype=np.int16)
        result = _trim_silence(audio)
        assert len(result) == len(audio)

    @pytest.mark.unit
    def test_trims_leading_silence(self):
        sr = 22050
        silence = np.zeros(sr, dtype=np.int16)  # 1s silence
        signal = (np.sin(np.linspace(0, 100, sr)) * 16000).astype(np.int16)
        audio = np.concatenate([silence, signal])

        trimmed = _trim_silence(audio)
        assert len(trimmed) < len(audio)
        assert len(trimmed) >= TRIM_MIN_SAMPLES

    @pytest.mark.unit
    def test_trims_trailing_silence(self):
        sr = 22050
        signal = (np.sin(np.linspace(0, 100, sr)) * 16000).astype(np.int16)
        silence = np.zeros(sr, dtype=np.int16)
        audio = np.concatenate([signal, silence])

        trimmed = _trim_silence(audio)
        assert len(trimmed) < len(audio)
        assert len(trimmed) >= TRIM_MIN_SAMPLES

    @pytest.mark.unit
    def test_preserves_signal(self):
        signal = (np.sin(np.linspace(0, 100, 5000)) * 16000).astype(np.int16)
        trimmed = _trim_silence(signal)
        assert len(trimmed) >= TRIM_MIN_SAMPLES

    @pytest.mark.unit
    def test_all_silence_returns_min_samples(self):
        audio = np.zeros(10000, dtype=np.int16)
        trimmed = _trim_silence(audio)
        assert len(trimmed) == TRIM_MIN_SAMPLES

    @pytest.mark.unit
    def test_respects_min_samples(self):
        """Even with trimming, result should not be shorter than min_samples."""
        sr = 22050
        silence = np.zeros(sr, dtype=np.int16)
        # Very short signal burst
        burst = (np.ones(100, dtype=np.float32) * 20000).astype(np.int16)
        audio = np.concatenate([silence, burst, silence])

        trimmed = _trim_silence(audio)
        assert len(trimmed) >= TRIM_MIN_SAMPLES


# ---------------------------------------------------------------
# Strategy B: Dynamic scales (tested via synthesize_ids_to_raw)
# ---------------------------------------------------------------
class TestDynamicScales:
    @pytest.mark.unit
    def test_scales_reduced_for_short_ids(self):
        """Verify that noise_scale and noise_w are reduced for short sequences."""
        from unittest.mock import MagicMock

        from piper_plus.config import PiperConfig

        config = PiperConfig(
            num_symbols=100,
            num_speakers=1,
            sample_rate=22050,
            noise_scale=0.4,
            length_scale=1.0,
            noise_w=0.5,
            phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
            phoneme_type="multilingual",
        )

        voice = MagicMock()
        voice.config = config
        voice.session = MagicMock()

        # Return dummy audio from ONNX
        dummy_audio = np.random.randn(1, 1, 4000).astype(np.float32)
        voice.session.run.return_value = [dummy_audio]
        voice.session.get_inputs.return_value = []
        # The audio output by name, as the real graph declares it
        # ([runtime_feed] read_outputs_by_name).
        voice.session.get_outputs.return_value = [SimpleNamespace(name="output")]

        # Short phoneme_ids (< MIN_PHONEME_IDS)
        short_ids = [1, 10, 10, 10, 2]  # BOS + 3 phonemes + EOS

        from piper_plus.voice import PiperVoice

        PiperVoice._synthesize_ids_core(voice, short_ids)

        # Check that session.run was called
        voice.session.run.assert_called_once()
        call_args = voice.session.run.call_args[0][1]
        scales = call_args["scales"]

        # noise_scale should be reduced (< original 0.4)
        assert scales[0] < 0.4
        # length_scale should be unchanged
        assert scales[1] == pytest.approx(1.0)
        # noise_w should be reduced (< original 0.5)
        assert scales[2] < 0.5

    @pytest.mark.unit
    def test_scales_unchanged_for_long_ids(self):
        """For sequences >= MIN_PHONEME_IDS, scales should not be modified."""
        from unittest.mock import MagicMock

        from piper_plus.config import PiperConfig

        config = PiperConfig(
            num_symbols=100,
            num_speakers=1,
            sample_rate=22050,
            noise_scale=0.4,
            length_scale=1.0,
            noise_w=0.5,
            phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
            phoneme_type="multilingual",
        )

        voice = MagicMock()
        voice.config = config
        voice.session = MagicMock()

        dummy_audio = np.random.randn(1, 1, 8000).astype(np.float32)
        voice.session.run.return_value = [dummy_audio]
        voice.session.get_inputs.return_value = []
        # The audio output by name, as the real graph declares it
        # ([runtime_feed] read_outputs_by_name).
        voice.session.get_outputs.return_value = [SimpleNamespace(name="output")]

        # Long phoneme_ids (>= MIN_PHONEME_IDS)
        long_ids = [1] + [10] * (MIN_PHONEME_IDS - 1) + [2]

        from piper_plus.voice import PiperVoice

        PiperVoice._synthesize_ids_core(voice, long_ids)

        call_args = voice.session.run.call_args[0][1]
        scales = call_args["scales"]

        assert scales[0] == pytest.approx(0.4)
        assert scales[1] == pytest.approx(1.0)
        assert scales[2] == pytest.approx(0.5)


# ---------------------------------------------------------------
# Strategy C: shared is_short_cases (tests/fixtures/short_text/contract.json)
# ---------------------------------------------------------------
_SHORT_TEXT_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "short_text"
    / "contract.json"
)
_SHORT_TEXT_CASES = json.loads(_SHORT_TEXT_FIXTURE.read_text(encoding="utf-8"))[
    "is_short_cases"
]


@pytest.mark.unit
@pytest.mark.parametrize(
    "case", _SHORT_TEXT_CASES, ids=[case["name"] for case in _SHORT_TEXT_CASES]
)
def test_is_short_text_matches_shared_cases(case):
    # #1092 / #1080: is_short_text uses the SSML envelope helper, so
    # "<speak\t>" / "<speak\n>" / "<speak\u3000>" are SSML as well.
    assert is_short_text(case["text"]) is case["is_short"]


@pytest.mark.unit
def test_shared_is_short_cases_cover_empty_and_ssml_whitespace():
    # #1084 item 6: empty and whitespace-only input are short (no special
    # case). The SSML cases that were strict xfail before #1080 (#1092)
    # stay in the shared fixture.
    names = {case["name"] for case in _SHORT_TEXT_CASES}
    assert {
        "empty",
        "whitespace_only",
        "ideographic_space_only",
        "ssml_speak_tab",
        "ssml_speak_newline",
        "ssml_speak_ideographic_space",
    } <= names


# ---------------------------------------------------------------
# Strategy C: Short-text detection in synthesize_stream_raw
# ---------------------------------------------------------------
class TestShortTextDetection:
    """Exercise the canonical ``piper_plus.voice.is_short_text`` helper.

    Each test invokes the real production helper directly; if the inline
    SHORT_TEXT_CHARS / SSML fast-path policy in voice.py drifts, these
    tests will catch it (no fixture-side copy of the logic).
    """

    @pytest.mark.unit
    def test_short_plain_text_detected(self):
        # "abc" has 3 non-space chars and SHORT_TEXT_CHARS is 10.
        assert is_short_text("abc") is True

    @pytest.mark.unit
    def test_text_at_boundary_detected_as_short(self):
        # Exactly SHORT_TEXT_CHARS non-space chars must still trigger short.
        text = "a" * SHORT_TEXT_CHARS
        assert is_short_text(text) is True

    @pytest.mark.unit
    def test_long_text_not_detected(self):
        text = "a" * (SHORT_TEXT_CHARS + 1)
        assert is_short_text(text) is False

    @pytest.mark.unit
    def test_ssml_text_with_short_payload_not_short(self):
        # SSML must always bypass the short-text path (Strategy C uses SSML
        # `<break>` instead of silence padding) — even when payload is short.
        assert is_short_text("<speak>hi</speak>") is False

    @pytest.mark.unit
    def test_ssml_with_attributes_not_detected(self):
        # `<speak xml:lang="ja">` is the namespaced canonical form.
        assert is_short_text('<speak xml:lang="ja">hi</speak>') is False

    @pytest.mark.unit
    def test_ssml_with_leading_whitespace_still_skipped(self):
        # Leading whitespace before `<speak>` must still trigger SSML detection
        # (production code does `text.lstrip().startswith(...)`).
        assert is_short_text("   <speak>hi</speak>") is False

    @pytest.mark.unit
    def test_spaces_excluded_from_count(self):
        # 5 non-space chars + 4 spaces = below the 10-char threshold.
        assert is_short_text("a b c d e") is True

    @pytest.mark.unit
    def test_only_spaces_counts_as_zero_chars(self):
        # Pure whitespace has 0 non-space chars -> definitely "short" by count
        # (caller usually filters this earlier, but pin the helper behaviour).
        assert is_short_text("     ") is True

    @pytest.mark.unit
    def test_unicode_characters_counted_correctly(self):
        # Each Japanese char is 1 char.  "こんにちは" = 5 -> short.
        assert is_short_text("こんにちは") is True

    @pytest.mark.unit
    def test_very_long_unicode_not_short(self):
        # 100 Japanese chars >> 10 -> not short.
        assert is_short_text("あ" * 100) is False

    @pytest.mark.unit
    def test_stream_raw_adds_break_for_short_text(self):
        """synthesize_stream_raw should prepend/append silence for short text."""
        from unittest.mock import MagicMock

        from piper_plus.config import PiperConfig
        from piper_plus.voice import PiperVoice

        config = PiperConfig(
            num_symbols=100,
            num_speakers=1,
            sample_rate=22050,
            noise_scale=0.4,
            length_scale=1.0,
            noise_w=0.5,
            phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
            phoneme_type="multilingual",
        )

        voice = MagicMock(spec=PiperVoice)
        voice.config = config
        voice.session = MagicMock()

        # Phase 2 (issue #383): synthesize_stream_raw drives G2P through
        # _split_sentences + _phonemize_one_factory (instead of phonemize()
        # directly) so we can pipeline G2P with ORT inference.
        voice._split_sentences = MagicMock(return_value=["hi"])
        voice._phonemize_one_factory = MagicMock(return_value=lambda s: ["a"])
        voice.phonemes_to_ids = MagicMock(return_value=[1, 10, 2])

        # Stub the helper that actually runs ORT inference.
        audio_marker = b"\x01\x02" * 100
        voice._stream_phonemes_to_audio = (
            lambda phonemes_iter, break_b, silence_b, **kw: (
                break_b + audio_marker + break_b + silence_b for _ in phonemes_iter
            )
        )

        short_text = "hi"
        results = list(PiperVoice.synthesize_stream_raw(voice, short_text))

        assert len(results) == 1
        result = results[0]

        # Result should be: break_bytes + audio_marker + break_bytes + silence_bytes
        break_samples = int(22050 * SILENCE_PAD_MS / 1000)
        break_len = break_samples * 2

        assert result[:break_len] == bytes(break_len)
        assert audio_marker in result

    @pytest.mark.unit
    def test_stream_raw_no_break_for_long_text(self):
        """synthesize_stream_raw should NOT add breaks for long text."""
        from unittest.mock import MagicMock

        from piper_plus.config import PiperConfig
        from piper_plus.voice import PiperVoice

        config = PiperConfig(
            num_symbols=100,
            num_speakers=1,
            sample_rate=22050,
            noise_scale=0.4,
            length_scale=1.0,
            noise_w=0.5,
            phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
            phoneme_type="multilingual",
        )

        voice = MagicMock(spec=PiperVoice)
        voice.config = config
        voice.session = MagicMock()

        long_text = "a" * (SHORT_TEXT_CHARS + 1)

        # Phase 2: drive through the new internal hooks.
        voice._split_sentences = MagicMock(return_value=[long_text])
        voice._phonemize_one_factory = MagicMock(return_value=lambda s: ["a"] * 20)
        voice.phonemes_to_ids = MagicMock(return_value=list(range(50)))

        audio_marker = b"\xff\xfe" * 100
        voice._stream_phonemes_to_audio = (
            lambda phonemes_iter, break_b, silence_b, **kw: (
                break_b + audio_marker + break_b + silence_b for _ in phonemes_iter
            )
        )

        results = list(PiperVoice.synthesize_stream_raw(voice, long_text))

        assert len(results) == 1
        # Should start with the audio directly (no break silence prepended)
        assert results[0].startswith(audio_marker)


# ---------------------------------------------------------------
# Constants consistency
# ---------------------------------------------------------------
class TestConstants:
    @pytest.mark.unit
    def test_min_phoneme_ids(self):
        # Empirically tuned for tsukuyomi 6lang (issue #356).
        # Was 40 — caused Strategy A to fire on stable inputs and leak
        # padding artifacts. See voice.py for the threshold rationale.
        assert MIN_PHONEME_IDS == 15

    @pytest.mark.unit
    def test_min_body_for_strategy_a(self):
        # Bodies smaller than this skip Strategy A (issue #356 follow-up
        # for inputs like 「あ。」). See voice.py for rationale.
        assert MIN_BODY_FOR_STRATEGY_A == 3

    @pytest.mark.unit
    def test_short_text_chars(self):
        assert SHORT_TEXT_CHARS == 10

    @pytest.mark.unit
    def test_silence_pad_ms(self):
        assert SILENCE_PAD_MS == 300

    @pytest.mark.unit
    def test_trim_threshold_rms(self):
        assert pytest.approx(0.01) == TRIM_THRESHOLD_RMS

    @pytest.mark.unit
    def test_trim_min_samples(self):
        assert TRIM_MIN_SAMPLES == 2205


# ---------------------------------------------------------------
# prosody_features through Strategy A (Issue #1086)
# ---------------------------------------------------------------
# PiperVoice._synthesize_ids_core(prosody_features=...) feeds the rows as
# int64[1, T, 3]; padding inserts zero rows next to the pad ids (after BOS,
# before EOS); a row count that differs from phoneme_ids raises ValueError
# with the contract code.


def _prosody_voice(*, prosody_input: bool = True) -> MagicMock:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=22050,
        noise_scale=0.0,
        length_scale=1.0,
        noise_w=0.0,
        phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
        phoneme_type="multilingual",
    )
    voice = MagicMock()
    voice.config = config
    voice.session = MagicMock()
    voice.session.run.return_value = [np.zeros((1, 1, 4000), dtype=np.float32)]
    names = ["input", "input_lengths", "scales"]
    if prosody_input:
        names.append("prosody_features")
    voice.session.get_inputs.return_value = [SimpleNamespace(name=n) for n in names]
    voice.session.get_outputs.return_value = [SimpleNamespace(name="output")]
    return voice


def _fed_inputs(voice: MagicMock) -> dict:
    return voice.session.run.call_args[0][1]


@pytest.mark.unit
def test_rows_fed_unchanged_without_padding():
    ids = [1] + [10] * (MIN_PHONEME_IDS - 2) + [2]
    rows = [[i, i + 1, i + 2] for i in range(len(ids))]
    voice = _prosody_voice()
    PiperVoice._synthesize_ids_core(voice, ids, prosody_features=rows)
    fed = _fed_inputs(voice)["prosody_features"]
    assert fed.dtype == np.int64
    assert fed.shape == (1, len(ids), 3)
    assert fed[0].tolist() == rows


@pytest.mark.unit
def test_padding_inserts_zero_rows_next_to_pad_ids():
    ids = [1, 10, 10, 10, 2]  # body 3 -> Strategy A pads to MIN_PHONEME_IDS
    rows = [[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5]]
    voice = _prosody_voice()
    PiperVoice._synthesize_ids_core(voice, ids, prosody_features=rows)
    fed_ids = _fed_inputs(voice)["input"][0].tolist()
    fed_rows = _fed_inputs(voice)["prosody_features"][0].tolist()
    assert len(fed_ids) == MIN_PHONEME_IDS
    assert len(fed_rows) == len(fed_ids)
    # Every pad id (0) carries a zero row; every original id keeps its row
    # in order, so BOS / body / EOS stay aligned with their features.
    kept = [row for pid, row in zip(fed_ids, fed_rows, strict=True) if pid != 0]
    assert kept == rows
    for pid, row in zip(fed_ids, fed_rows, strict=True):
        if pid == 0:
            assert row == [0, 0, 0]
    assert fed_rows[0] == rows[0]
    assert fed_rows[-1] == rows[-1]


@pytest.mark.unit
def test_none_feeds_zeros():
    ids = [1] + [10] * (MIN_PHONEME_IDS - 2) + [2]
    voice = _prosody_voice()
    PiperVoice._synthesize_ids_core(voice, ids)
    fed = _fed_inputs(voice)["prosody_features"]
    assert fed.shape == (1, len(ids), 3)
    assert not fed.any()


@pytest.mark.unit
def test_length_mismatch_raises_time_dim():
    ids = [1, 10, 10, 10, 2]
    with pytest.raises(ValueError, match="wrong-shape-time-dim"):
        PiperVoice._synthesize_ids_core(
            _prosody_voice(), ids, prosody_features=[[0, 0, 0]] * 4
        )


@pytest.mark.unit
def test_length_mismatch_raises_without_model_input():
    """Validation does not depend on the model declaring the input."""
    ids = [1, 10, 10, 10, 2]
    voice = _prosody_voice(prosody_input=False)
    with pytest.raises(ValueError, match="wrong-shape-time-dim"):
        PiperVoice._synthesize_ids_core(voice, ids, prosody_features=[[0, 0, 0]])
    voice.session.run.assert_not_called()


@pytest.mark.unit
def test_wrong_feature_width_raises_feature_dim():
    ids = [1, 10, 10, 10, 2]
    with pytest.raises(ValueError, match="wrong-shape-feature-dim"):
        PiperVoice._synthesize_ids_core(
            _prosody_voice(), ids, prosody_features=[[0, 0]] * 5
        )
