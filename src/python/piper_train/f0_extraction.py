"""F0 extraction utilities for training data preparation."""

import logging
import os
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .cache_paths import audio_cache_id


_LOGGER = logging.getLogger("piper_train.f0_extraction")

# Try to import pyworld, but make it optional. The `train` extra installs it
# from pyworld-prebuilt (same WORLD wrapper, wheels for Linux / macOS /
# Windows). Upstream pyworld 0.3.5 (sdist only on Linux / macOS) imports
# pkg_resources, which setuptools 81 removed: it then fails to import
# although it is installed.
PYWORLD_IMPORT_ERROR: str | None = None
try:
    import pyworld as pw

    HAS_PYWORLD = True
except ImportError as exc:
    HAS_PYWORLD = False
    PYWORLD_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    _LOGGER.warning(
        "pyworld could not be imported (%s). F0 extraction will be disabled.",
        PYWORLD_IMPORT_ERROR,
    )


def _align_f0_to_frame_centers(
    f0: np.ndarray,
    voiced: np.ndarray,
    timeaxis: np.ndarray,
    target_times: np.ndarray,
    f0_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample F0 at target centers without inventing pitch across silence."""
    aligned_f0 = np.empty(len(target_times), dtype=np.float64)
    aligned_voiced = np.zeros(len(target_times), dtype=np.float32)
    for target_idx, target_time in enumerate(target_times):
        right = int(np.searchsorted(timeaxis, target_time, side="left"))
        if right <= 0:
            left = right = 0
        elif right >= len(timeaxis):
            left = right = len(timeaxis) - 1
        else:
            left = right - 1

        if left != right and voiced[left] > 0 and voiced[right] > 0:
            fraction = (target_time - timeaxis[left]) / (
                timeaxis[right] - timeaxis[left]
            )
            aligned_f0[target_idx] = f0[left] + fraction * (f0[right] - f0[left])
            aligned_voiced[target_idx] = 1.0
            continue

        nearest = left
        if left != right and abs(timeaxis[right] - target_time) < abs(
            timeaxis[left] - target_time
        ):
            nearest = right
        if voiced[nearest] > 0:
            aligned_f0[target_idx] = f0[nearest]
            aligned_voiced[target_idx] = 1.0
        else:
            aligned_f0[target_idx] = f0_min

    return aligned_f0, aligned_voiced


def extract_f0_pyworld(
    audio: np.ndarray,
    sample_rate: int,
    hop_length: int = 256,
    f0_min: float = 80.0,
    f0_max: float = 880.0,
    frame_offset_samples: int = 0,
    target_num_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract F0 using WORLD vocoder.

    Args:
        audio: Audio signal as numpy array
        sample_rate: Sample rate of the audio
        hop_length: Hop length for F0 extraction
        f0_min: Minimum F0 value
        f0_max: Maximum F0 value
        frame_offset_samples: Sample offset of the target feature centers.
        target_num_frames: Number of target feature frames.

    Returns:
        f0: F0 values (0 for unvoiced frames)
        voiced: Binary voicing decisions
    """
    if not HAS_PYWORLD:
        raise RuntimeError("pyworld is required for F0 extraction")

    # Ensure audio is double precision
    audio = audio.astype(np.float64)

    # Extract F0 using DIO algorithm
    f0, timeaxis = pw.dio(
        audio,
        sample_rate,
        f0_floor=f0_min,
        f0_ceil=f0_max,
        frame_period=hop_length * 1000.0 / sample_rate,  # Convert to ms
    )

    # Refine F0 using StoneMask
    f0 = pw.stonemask(audio, f0, timeaxis, sample_rate)

    # Get voicing decisions before replacing unvoiced values. WORLD's time
    # axis starts at sample 0, while the model spectrogram (n_fft=1024,
    # hop=256, center=False after 384-sample reflect padding) is centered at
    # sample 128 + k * hop. Interpolate to those centers when requested.
    voiced = (f0 > 0).astype(np.float32)
    if frame_offset_samples:
        if target_num_frames is None:
            target_num_frames = len(f0)
        target_times = (
            frame_offset_samples + np.arange(target_num_frames) * hop_length
        ) / sample_rate
        if len(f0):
            f0, voiced = _align_f0_to_frame_centers(
                f0, voiced, timeaxis, target_times, f0_min
            )
        else:
            f0 = np.empty(0, dtype=np.float64)
            voiced = np.empty(0, dtype=np.float32)

    # Preserve unvoiced semantics after interpolation, then replace unvoiced
    # F0 with f0_min (better for neural networks than 0).
    f0[voiced == 0] = 0.0
    f0[f0 == 0] = f0_min

    return f0.astype(np.float32), voiced


def extract_f0_torch(
    audio_path: Path,
    sample_rate: int,
    hop_length: int = 256,
    f0_min: float = 80.0,
    f0_max: float = 880.0,
    method: str = "pyworld",
    normalized_audio_path: Path | None = None,
    frame_offset_samples: int = 0,
    target_num_frames: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract F0 from audio file or a normalized, already-trimmed tensor.

    Args:
        audio_path: Path to audio file
        sample_rate: Expected sample rate
        hop_length: Hop length for F0 extraction
        f0_min: Minimum F0 value
        f0_max: Maximum F0 value
        method: F0 extraction method (currently only "pyworld")
        normalized_audio_path: Optional path to the mono, target-rate tensor
            produced by the spectrogram cache. When set, this is the exact
            trimmed waveform used to calculate the spectrogram.
        frame_offset_samples: Sample offset of the target feature centers.
        target_num_frames: Number of target feature frames.

    Returns:
        f0_tensor: F0 values as tensor
        voiced_tensor: Voicing decisions as tensor
        Or None if extraction fails
    """
    try:
        if normalized_audio_path is None:
            # Read and resample like the spectrogram cache (norm_audio) does.
            # torchaudio.load of the pinned torchaudio 2.11 needs torchcodec,
            # which is not a dependency, so it failed for every file (Issue
            # #1009).
            import soxr  # noqa: PLC0415 — lazy import, like norm_audio

            audio_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=1)  # stereo -> mono
            if sr != sample_rate:
                audio_np = soxr.resample(audio_np, sr, sample_rate, quality="HQ")
        else:
            normalized = torch.load(normalized_audio_path, weights_only=True)
            if not isinstance(normalized, torch.Tensor):
                raise TypeError("normalized audio cache must contain a tensor")
            if normalized.ndim == 2 and normalized.shape[0] == 1:
                normalized = normalized.squeeze(0)
            if normalized.ndim != 1:
                raise ValueError(
                    "normalized audio cache must be mono with shape (samples,)"
                )
            audio_np = normalized.detach().cpu().numpy()

        # Extract F0
        if method == "pyworld":
            f0, voiced = extract_f0_pyworld(
                audio_np,
                sample_rate,
                hop_length,
                f0_min,
                f0_max,
                frame_offset_samples=frame_offset_samples,
                target_num_frames=target_num_frames,
            )
        else:
            raise ValueError(f"Unknown F0 extraction method: {method}")

        # Convert to tensors
        f0_tensor = torch.from_numpy(f0)
        voiced_tensor = torch.from_numpy(voiced)

        return f0_tensor, voiced_tensor

    except Exception as e:
        _LOGGER.error(f"Failed to extract F0 from {audio_path}: {e}")
        return None


def _fit_frame_count(
    f0: torch.Tensor,
    voiced: torch.Tensor,
    target_num_frames: int | None,
    f0_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit WORLD output to the exact frame grid used by the spectrogram."""
    if target_num_frames is None:
        return f0, voiced
    if target_num_frames < 0:
        raise ValueError("target_num_frames must be non-negative")

    current_num_frames = f0.numel()
    if current_num_frames > target_num_frames:
        return f0[:target_num_frames], voiced[:target_num_frames]
    if current_num_frames < target_num_frames:
        pad = target_num_frames - current_num_frames
        f0 = torch.cat((f0, torch.full((pad,), f0_min, dtype=f0.dtype)))
        voiced = torch.cat((voiced, torch.zeros(pad, dtype=voiced.dtype)))
    return f0, voiced


def _atomic_torch_save(obj: object, path: Path) -> None:
    """Write a cache entry without leaving a partial file on interruption."""
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        os.close(fd)
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            # Cleanup is best-effort; preserve the original save failure.
            pass
        raise


def _waveform_fingerprint(path: Path, *, normalized: bool) -> str | None:
    """Fingerprint the waveform represented by a source or normalized cache."""
    try:
        if normalized:
            value = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(value, torch.Tensor):
                return None
            value = value.detach().contiguous()
            return sha256(
                f"{value.dtype}:{tuple(value.shape)}:".encode()
                + value.numpy().tobytes()
            ).hexdigest()

        digest = sha256()
        with path.open("rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _cache_is_current(
    cache_path: Path,
    expected: dict[str, object],
    target_num_frames: int | None,
) -> bool:
    """Reject old, incomplete, or parameter-mismatched F0 cache entries."""
    try:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    if not isinstance(cached, dict):
        return False
    for key, value in expected.items():
        actual = cached.get(key)
        if type(actual) is not type(value) or actual != value:
            return False
    f0 = cached.get("f0")
    voiced = cached.get("voiced")
    if not isinstance(f0, torch.Tensor) or not isinstance(voiced, torch.Tensor):
        return False
    if f0.ndim != 1 or voiced.ndim != 1 or f0.numel() != voiced.numel():
        return False
    return target_num_frames is None or f0.numel() == target_num_frames


def interpolate_f0(f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Interpolate F0 in unvoiced regions.

    Args:
        f0: F0 values
        voiced: Binary voicing decisions

    Returns:
        Interpolated F0 values
    """
    # Find voiced segments
    voiced_indices = np.where(voiced > 0)[0]

    if len(voiced_indices) == 0:
        # No voiced frames, return as is
        return f0

    if len(voiced_indices) == len(f0):
        # All voiced, no interpolation needed
        return f0

    # Interpolate unvoiced regions
    f0_interp = f0.copy()
    unvoiced_indices = np.where(voiced == 0)[0]

    # Use linear interpolation
    f0_interp[unvoiced_indices] = np.interp(
        unvoiced_indices, voiced_indices, f0[voiced_indices]
    )

    return f0_interp


def f0_to_discrete_bins(
    f0: torch.Tensor,
    n_bins: int = 256,
    f0_min: float = 80.0,
    f0_max: float = 880.0,
    use_log: bool = True,
) -> torch.Tensor:
    """Convert continuous F0 to discrete bins.

    Args:
        f0: Continuous F0 values
        n_bins: Number of discrete bins
        f0_min: Minimum F0 value
        f0_max: Maximum F0 value
        use_log: Use log scale for binning

    Returns:
        Discrete F0 bin indices
    """
    if use_log:
        # Convert to log scale
        f0_log = torch.log(f0.clamp(min=f0_min))
        f0_min_log = np.log(f0_min)
        f0_max_log = np.log(f0_max)

        # Normalize to [0, 1]
        f0_norm = (f0_log - f0_min_log) / (f0_max_log - f0_min_log)
    else:
        # Linear scale
        f0_norm = (f0 - f0_min) / (f0_max - f0_min)

    # Convert to bins
    f0_bins = (f0_norm * (n_bins - 1)).round().long()
    f0_bins = f0_bins.clamp(0, n_bins - 1)

    return f0_bins


def cache_f0(
    audio_path: Path,
    cache_dir: Path,
    sample_rate: int,
    hop_length: int = 256,
    f0_min: float = 80.0,
    f0_max: float = 880.0,
    method: str = "pyworld",
    normalized_audio_path: Path | None = None,
    target_num_frames: int | None = None,
) -> Path | None:
    """Extract and cache F0 for an audio file or trimmed audio cache.

    Args:
        audio_path: Path to audio file
        cache_dir: Directory to store cached F0
        sample_rate: Sample rate
        hop_length: Hop length for F0 extraction
        f0_min: Minimum F0 value
        f0_max: Maximum F0 value
        method: F0 extraction method
        normalized_audio_path: Optional normalized/trimmed waveform cache.
        target_num_frames: Spectrogram frame count to match exactly.

    Returns:
        Path to cached F0 file, or None if extraction fails
    """
    audio_path = Path(audio_path).absolute()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = audio_cache_id(audio_path)
    cache_path = cache_dir / f"{cache_key}.f0.pt"
    waveform_fingerprint = _waveform_fingerprint(
        normalized_audio_path if normalized_audio_path is not None else audio_path,
        normalized=normalized_audio_path is not None,
    )
    expected = {
        "cache_version": 1,
        "audio_cache_id": cache_key,
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "f0_min": f0_min,
        "f0_max": f0_max,
        "method": method,
        "source": "trimmed_audio"
        if normalized_audio_path is not None
        else "source_audio",
        "waveform_fingerprint": waveform_fingerprint,
    }

    # Check if already cached
    if (
        waveform_fingerprint is not None
        and cache_path.exists()
        and _cache_is_current(cache_path, expected, target_num_frames)
    ):
        return cache_path

    # Extract F0
    result = extract_f0_torch(
        audio_path,
        sample_rate,
        hop_length,
        f0_min,
        f0_max,
        method,
        normalized_audio_path=normalized_audio_path,
        frame_offset_samples=hop_length // 2 if target_num_frames is not None else 0,
        target_num_frames=target_num_frames,
    )

    if result is None:
        return None

    f0, voiced = _fit_frame_count(result[0], result[1], target_num_frames, f0_min)

    # Save to cache
    _atomic_torch_save({"f0": f0, "voiced": voiced, **expected}, cache_path)

    return cache_path
