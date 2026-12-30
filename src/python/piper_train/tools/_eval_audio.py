"""Reading and resampling shared by the evaluation tools (issue #1443).

``measure_highband_deviation`` and ``eval_zs_secs`` resample real recordings
before they compare them with synthesized audio. Two resamplers are offered
because the numbers move with the choice:

``soxr-hq``
    ``soxr.resample(..., quality="HQ")``. The research branch
    (``feat/zero-shot-speaker-identity``) measured every value of its record
    and of the #1443 baselines with it.
``torchaudio-kaiser-best``
    ``torchaudio.functional.resample`` with the "kaiser_best" filter of
    ``piper_train.campplus_frontend``: the filter the runtimes and
    ``extract_speaker_embedding.preprocess_audio`` use for CAM++ (#1522).

Both packages are in the ``train`` extra and are imported only when used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


RESAMPLERS = ("soxr-hq", "torchaudio-kaiser-best")
DEFAULT_RESAMPLER = "soxr-hq"


def check_resampler(name: str) -> str:
    if name not in RESAMPLERS:
        raise ValueError(f"unknown resampler {name!r}; choose one of {RESAMPLERS}")
    return name


def read_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """float32 samples (channels averaged) and the sample rate of ``path``."""
    import soundfile as sf  # noqa: PLC0415

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def resample(audio: np.ndarray, sr: int, target_sr: int, resampler: str) -> np.ndarray:
    """``audio`` at ``target_sr`` (returned unchanged when the rates match)."""
    check_resampler(resampler)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr == target_sr:
        return audio
    if resampler == "soxr-hq":
        import soxr  # noqa: PLC0415

        return np.asarray(soxr.resample(audio, sr, target_sr, quality="HQ"), np.float32)
    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415

    from ..campplus_frontend import KAISER_BEST  # noqa: PLC0415

    wave = torchaudio.functional.resample(
        torch.from_numpy(audio).unsqueeze(0), sr, target_sr, **KAISER_BEST
    )
    return wave.squeeze(0).numpy()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect_wavs(directory: str | Path) -> list[Path]:
    """The ``*.wav`` / ``*.WAV`` files directly in ``directory``, sorted."""
    d = Path(directory)
    if not d.is_dir():
        raise ValueError(f"not a directory: {d}")
    return sorted({p.resolve() for p in [*d.glob("*.wav"), *d.glob("*.WAV")]})


def file_entries(paths: list[Path]) -> list[dict]:
    return [{"file": Path(p).name, "sha256": sha256_file(p)} for p in paths]
