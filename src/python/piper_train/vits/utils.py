try:
    import torch

    def to_gpu(x: torch.Tensor) -> torch.Tensor:
        return x.contiguous().cuda(non_blocking=True)

except ImportError:
    pass

import numpy as np


def audio_float_to_int16(
    audio: np.ndarray, max_wav_value: float = 32767.0
) -> np.ndarray:
    """Normalize audio and convert to int16 range.

    Empty input returns an empty array, as every runtime does
    (``tests/fixtures/int16_conversion/cases.json`` ``empty``); numpy's
    ``max`` has no value for it.
    """
    if np.size(audio) == 0:
        return np.array([], dtype=np.int16)
    audio_norm = audio * (max_wav_value / max(0.01, np.max(np.abs(audio))))
    audio_norm = np.clip(audio_norm, -max_wav_value, max_wav_value)
    audio_norm = audio_norm.astype("int16")
    return audio_norm
