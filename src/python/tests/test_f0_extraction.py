"""Regression tests for the optional preprocessing F0 sidecar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from piper_train import f0_extraction
from piper_train.cache_paths import audio_cache_id


@pytest.mark.unit
def test_extract_f0_reads_the_trimmed_normalized_tensor(monkeypatch, tmp_path: Path):
    audio_path = tmp_path / "source.wav"
    normalized_path = tmp_path / "cache.pt"
    trimmed = torch.tensor([[0.25, -0.5, 0.75]], dtype=torch.float32)
    torch.save(trimmed, normalized_path)
    observed: list[object] = []

    def fake_extract(audio, sample_rate, hop_length, f0_min, f0_max, **kwargs):
        observed.append(audio.copy())
        return np.array([110.0, 120.0]), np.ones(2, dtype=np.float32)

    monkeypatch.setattr(f0_extraction, "extract_f0_pyworld", fake_extract)
    result = f0_extraction.extract_f0_torch(
        audio_path,
        sample_rate=22050,
        normalized_audio_path=normalized_path,
    )

    assert result is not None
    assert observed[0].tolist() == pytest.approx(trimmed.squeeze(0).tolist())


@pytest.mark.unit
def test_extract_f0_aligns_to_spectrogram_centers(monkeypatch):
    class FakeWorld:
        @staticmethod
        def dio(*args, **kwargs):
            return np.array([100.0, 200.0, 300.0, 400.0]), np.array(
                [0.0, 0.256, 0.512, 0.768]
            )

        @staticmethod
        def stonemask(_audio, f0, _timeaxis, _sample_rate):
            return f0

    monkeypatch.setattr(f0_extraction, "HAS_PYWORLD", True)
    monkeypatch.setattr(f0_extraction, "pw", FakeWorld(), raising=False)
    f0, voiced = f0_extraction.extract_f0_pyworld(
        np.zeros(1024, dtype=np.float32),
        sample_rate=1000,
        hop_length=256,
        frame_offset_samples=128,
        target_num_frames=3,
    )

    assert f0.tolist() == pytest.approx([150.0, 250.0, 350.0])
    assert voiced.tolist() == [1.0, 1.0, 1.0]


@pytest.mark.unit
def test_extract_f0_does_not_interpolate_through_unvoiced_frames(monkeypatch):
    class FakeWorld:
        @staticmethod
        def dio(*args, **kwargs):
            return np.array([100.0, 0.0, 300.0, 400.0]), np.array(
                [0.0, 0.256, 0.512, 0.768]
            )

        @staticmethod
        def stonemask(_audio, f0, _timeaxis, _sample_rate):
            return f0

    monkeypatch.setattr(f0_extraction, "HAS_PYWORLD", True)
    monkeypatch.setattr(f0_extraction, "pw", FakeWorld(), raising=False)
    f0, voiced = f0_extraction.extract_f0_pyworld(
        np.zeros(1024, dtype=np.float32),
        sample_rate=1000,
        hop_length=256,
        frame_offset_samples=128,
        target_num_frames=3,
    )

    assert f0.tolist() == pytest.approx([100.0, 80.0, 350.0])
    assert voiced.tolist() == [1.0, 0.0, 1.0]


@pytest.mark.unit
def test_cache_f0_uses_full_audio_path_and_rejects_stale_entries(
    monkeypatch, tmp_path: Path
):
    first = tmp_path / "one" / "same.wav"
    second = tmp_path / "two" / "same.wav"
    first.parent.mkdir()
    second.parent.mkdir()
    normalized = tmp_path / "normalized.pt"
    torch.save(torch.zeros(1, 256), normalized)
    calls: list[Path | None] = []

    def fake_extract(*args, **kwargs):
        calls.append(kwargs["normalized_audio_path"])
        return torch.tensor([110.0, 120.0]), torch.ones(2)

    monkeypatch.setattr(f0_extraction, "extract_f0_torch", fake_extract)
    first_cache = f0_extraction.cache_f0(
        first,
        tmp_path / "cache",
        22050,
        normalized_audio_path=normalized,
        target_num_frames=3,
    )
    second_cache = f0_extraction.cache_f0(
        second,
        tmp_path / "cache",
        22050,
        normalized_audio_path=normalized,
        target_num_frames=3,
    )

    assert first_cache is not None and second_cache is not None
    assert first_cache != second_cache
    assert first_cache.name == f"{audio_cache_id(first)}.f0.pt"
    assert second_cache.name == f"{audio_cache_id(second)}.f0.pt"
    assert len(calls) == 2
    cached = torch.load(first_cache, weights_only=False)
    assert cached["source"] == "trimmed_audio"
    assert cached["audio_cache_id"] == audio_cache_id(first)
    assert cached["f0"].numel() == 3
    assert cached["voiced"].numel() == 3

    # A cache with the right name but the wrong frame count is stale and must
    # not silently feed an unrelated spectrogram grid.
    torch.save({**cached, "f0": cached["f0"][:1], "voiced": cached["voiced"][:1]}, first_cache)
    f0_extraction.cache_f0(
        first,
        tmp_path / "cache",
        22050,
        normalized_audio_path=normalized,
        target_num_frames=3,
    )
    assert len(calls) == 3

    # A regenerated trimmed waveform with the same shape is also stale.
    torch.save(torch.ones(1, 256), normalized)
    f0_extraction.cache_f0(
        first,
        tmp_path / "cache",
        22050,
        normalized_audio_path=normalized,
        target_num_frames=3,
    )
    assert len(calls) == 4
