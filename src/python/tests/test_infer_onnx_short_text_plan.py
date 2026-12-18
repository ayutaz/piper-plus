"""Shared short-text helpers of piper_train.infer_onnx (issue #1078).

The docker inference server and the WebUI run the short-text steps of
PiperVoice (docs/spec/short-text-contract.toml) through
``prepare_short_text_input`` / ``trim_short_text_output``. Strategy A and the
post-trims treat the first and last IDs as BOS / EOS, so they are skipped for
a sequence that is not bracketed by them (``ids_have_bos_eos``).
"""

import numpy as np
import pytest

from piper_train.infer_onnx import (
    MIN_PHONEME_IDS,
    ids_have_bos_eos,
    prepare_short_text_input,
    trim_short_text_output,
)


pytestmark = pytest.mark.unit

BOS, EOS = 1, 2
ID_MAP = {"^": [BOS], "$": [EOS], "_": [0], "a": [5], "i": [6], "u": [7]}
HOP = 256


def _plan(ids, *, has_bos_eos=True, noise_scale=0.4, noise_scale_w=0.5):
    return prepare_short_text_input(
        ids,
        [None] * len(ids),
        noise_scale=noise_scale,
        length_scale=1.0,
        noise_scale_w=noise_scale_w,
        has_bos_eos=has_bos_eos,
    )


class TestIdsHaveBosEos:
    @pytest.mark.parametrize(
        ("ids", "expected"),
        [
            ([BOS, 5, 6, EOS], True),
            ([5, 6, 7], False),
            ([BOS, 5, 6], False),
            ([5, 6, EOS], False),
            ([], False),
        ],
    )
    def test_detects_bracketing(self, ids, expected):
        assert ids_have_bos_eos(ids, ID_MAP) is expected

    def test_map_without_bos_eos_symbols(self):
        assert ids_have_bos_eos([1, 5, 2], {"a": [5]}) is False


class TestPrepareShortTextInput:
    def test_pads_and_lowers_scales_for_short_bracketed_input(self):
        plan = _plan([BOS, 5, 6, 7, EOS])
        assert len(plan.phoneme_ids) == MIN_PHONEME_IDS
        assert plan.phoneme_ids[0] == BOS and plan.phoneme_ids[-1] == EOS
        assert (plan.was_padded, plan.front_pad, plan.back_pad) == (True, 5, 5)
        assert len(plan.prosody_features) == MIN_PHONEME_IDS
        # Strategy B reads the length before padding: 5 / 15.
        assert plan.noise_scale == pytest.approx(0.4 * 0.5)
        assert plan.noise_scale_w == pytest.approx(0.5 * 0.4)
        assert plan.length_scale == 1.0

    def test_unbracketed_input_keeps_ids_but_lowers_scales(self):
        ids = [5, 6, 7, 5, 6]
        plan = _plan(ids, has_bos_eos=False)
        assert plan.phoneme_ids == ids
        assert plan.was_padded is False
        assert plan.noise_scale == pytest.approx(0.2)
        assert plan.noise_scale_w == pytest.approx(0.2)

    def test_long_input_is_unchanged(self):
        ids = [BOS] + [5] * 18 + [EOS]
        plan = _plan(ids)
        assert plan.phoneme_ids == ids
        assert plan.was_padded is False
        assert (plan.noise_scale, plan.noise_scale_w) == (0.4, 0.5)


class TestTrimShortTextOutput:
    def _audio(self, n_ids):
        return np.full(n_ids * HOP, 1000, dtype=np.int16)

    def test_padded_input_drops_padding_by_durations(self):
        plan = _plan([BOS, 5, 6, 7, EOS])
        durations = np.ones(MIN_PHONEME_IDS, dtype=np.float32)
        out = trim_short_text_output(
            self._audio(MIN_PHONEME_IDS),
            durations,
            plan,
            hop_size=HOP,
            sample_rate=22050,
        )
        assert len(out) == (MIN_PHONEME_IDS - 6 - 6) * HOP

    def test_padded_input_without_durations_trims_by_rms(self):
        plan = _plan([BOS, 5, 6, 7, EOS])
        audio = np.zeros(10_000, dtype=np.int16)
        audio[4000:6000] = 8000
        out = trim_short_text_output(audio, None, plan, hop_size=HOP, sample_rate=22050)
        assert len(out) < len(audio)

    def test_long_input_drops_eos_region(self):
        ids = [BOS] + [5] * 18 + [EOS]
        plan = _plan(ids)
        out = trim_short_text_output(
            self._audio(len(ids)),
            np.ones(len(ids), dtype=np.float32),
            plan,
            hop_size=HOP,
            sample_rate=22050,
        )
        assert len(out) == (len(ids) - 1) * HOP

    def test_unbracketed_input_is_not_trimmed(self):
        ids = [5] * 20
        plan = _plan(ids, has_bos_eos=False)
        audio = self._audio(len(ids))
        out = trim_short_text_output(
            audio,
            np.ones(len(ids), dtype=np.float32),
            plan,
            hop_size=HOP,
            sample_rate=22050,
        )
        assert len(out) == len(audio)
