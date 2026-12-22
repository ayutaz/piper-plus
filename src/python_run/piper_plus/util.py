"""Utilities"""

import numpy as np


def audio_float_to_int16(
    audio: np.ndarray, max_wav_value: float = 32767.0, volume: float = 1.0
) -> np.ndarray:
    """Normalize audio and convert to int16 range.

    Same as the training-side ``piper_train.vits.utils.audio_float_to_int16``
    (checked against ``tests/fixtures/int16_conversion/cases.json``, #1084):
    with float32 input every step stays in float32 and the cast truncates
    toward zero. Empty input returns an empty array (numpy's ``max`` has no
    value for it).
    """
    audio = np.asarray(audio)
    if audio.size == 0:
        return np.array([], dtype=np.int16)

    # First normalize to avoid clipping
    audio_norm = audio * (max_wav_value / max(0.01, np.max(np.abs(audio))))

    # Then apply volume adjustment
    audio_norm = audio_norm * volume

    # Clip to valid range and convert to int16
    audio_norm = np.clip(audio_norm, -max_wav_value, max_wav_value)
    audio_norm = audio_norm.astype("int16")
    return audio_norm
