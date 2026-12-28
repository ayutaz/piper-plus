"""Optional F0 / V-UV / energy auxiliary heads for training (Issue #1448).

``preprocess --extract-f0`` caches F0 (``f0_path``) on the spectrogram's
exact frame grid, but the training loader used to ignore it. This file pins
the path from that cache to a training loss and the guarantees around it:

* Dataset -> collate -> batch keep F0 on the spectrogram's frame grid
  (same frame count, same order after the collate sorts by length, padding
  masked). An unvoiced frame (``vuv = 0``) and a frame without F0 data
  (``f0_mask = 0``: ``f0_path`` null, or padding) are different things.
* The heads are opt-in (``--aux-f0`` / ``--aux-vuv`` / ``--aux-energy``).
  Off, nothing changes: no ``aux_head`` keys, the same optimizer parameters,
  the same loss, and F0 in the batch is ignored.
* The log-F0 statistics come from the training split only.
* On, the losses are finite (also for an all-unvoiced batch), reach the
  text encoder through the expanded prior mean, and the head never reaches
  the exported ONNX graph.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="torch required")
pytest.importorskip("pytorch_lightning", reason="pytorch_lightning required")

from piper_train.vits.dataset import (  # noqa: E402
    PiperDataset,
    UtteranceCollate,
    UtteranceTensors,
)


pytestmark = [pytest.mark.unit, pytest.mark.training]

HOP = 256
SPEC_CHANNELS = 513

TINY = {
    "num_symbols": 20,
    "num_speakers": 1,
    "num_languages": 1,
    "hidden_channels": 32,
    "inter_channels": 32,
    "filter_channels": 64,
    "n_heads": 2,
    "n_layers": 1,
    "upsample_rates": (4, 4),
    "upsample_kernel_sizes": (16, 16),
    "upsample_initial_channel": 32,
    "use_wavlm_discriminator": False,
    "batch_size": 2,
    "num_workers": 0,
    "d_update_interval": 1,
    "validation_split": 0.0,
    "num_test_examples": 0,
}

ALL_AUX = {"aux_f0": True, "aux_vuv": True, "aux_energy": True}


def _make_model(**overrides):
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    kwargs = {**TINY, "dataset": None, **overrides}
    return VitsModel(**kwargs)


# ---------------------------------------------------------------------------
# Synthetic dataset on disk
# ---------------------------------------------------------------------------


def _write_utterance(
    root: Path,
    stem: str,
    num_frames: int,
    *,
    f0: torch.Tensor | None = None,
    voiced: torch.Tensor | None = None,
    write_f0: bool = True,
    speaker_id: int | None = None,
    seed: int = 0,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    audio = (torch.rand(1, num_frames * HOP, generator=gen) - 0.5) * 0.2
    spec = torch.rand(SPEC_CHANNELS, num_frames, generator=gen) + 0.01
    torch.save(audio, root / f"{stem}.pt")
    torch.save(spec.half(), root / f"{stem}.spec.pt")
    row = {
        "phoneme_ids": [1, 5, 6, 7, 8, 2],
        "audio_norm_path": f"{stem}.pt",
        "audio_spec_path": f"{stem}.spec.pt",
        "text": stem,
        "f0_path": None,
    }
    if speaker_id is not None:
        row["speaker_id"] = speaker_id
    if write_f0:
        if f0 is None:
            f0 = 120.0 + 30.0 * torch.sin(torch.arange(num_frames) / 4.0)
        if voiced is None:
            voiced = torch.ones(num_frames)
        torch.save(
            {
                "f0": f0.float(),
                "voiced": voiced.float(),
                "cache_version": 1,
                "hop_length": HOP,
            },
            root / f"{stem}.f0.pt",
        )
        row["f0_path"] = f"{stem}.f0.pt"
    return row


def _write_dataset(root: Path, rows: list[dict]) -> Path:
    path = root / "dataset.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _tensors(
    num_frames: int,
    *,
    f0: torch.Tensor | None = None,
    voiced: torch.Tensor | None = None,
    spec_value: float | None = None,
) -> UtteranceTensors:
    spec = (
        torch.full((SPEC_CHANNELS, num_frames), spec_value)
        if spec_value is not None
        else torch.rand(SPEC_CHANNELS, num_frames) + 0.01
    )
    return UtteranceTensors(
        phoneme_ids=torch.LongTensor([1, 5, 6, 2]),
        spectrogram=spec,
        audio_norm=torch.zeros(1, num_frames * HOP),
        f0=f0,
        voiced=voiced,
    )


# ---------------------------------------------------------------------------
# Dataset: F0 is read from the preprocessing cache on the spectrogram grid
# ---------------------------------------------------------------------------


def test_dataset_reads_f0_cache_on_the_spectrogram_frame_grid(tmp_path):
    f0 = torch.linspace(100.0, 200.0, 40)
    voiced = (torch.arange(40) % 5 != 0).float()
    rows = [_write_utterance(tmp_path, "a", 40, f0=f0, voiced=voiced)]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)

    item = dataset[0]

    assert item.f0 is not None and item.voiced is not None
    assert item.f0.shape == (item.spectrogram.size(1),)
    assert item.f0.dtype == torch.float32
    assert torch.equal(item.f0, f0)
    assert torch.equal(item.voiced, voiced)


def test_dataset_ignores_f0_unless_asked(tmp_path):
    rows = [_write_utterance(tmp_path, "a", 40)]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)])

    item = dataset[0]

    assert dataset.utterances[0].f0_path == tmp_path / "a.f0.pt"
    assert item.f0 is None and item.voiced is None


def test_dataset_treats_null_f0_path_as_missing(tmp_path):
    rows = [_write_utterance(tmp_path, "a", 40, write_f0=False)]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)

    item = dataset[0]

    assert item.f0 is None and item.voiced is None


def test_dataset_rejects_f0_cache_off_the_spectrogram_grid(tmp_path):
    rows = [_write_utterance(tmp_path, "a", 40)]
    # A spectrogram regenerated after the F0 cache: one frame longer.
    torch.save(torch.rand(SPEC_CHANNELS, 41).half(), tmp_path / "a.spec.pt")
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)

    with pytest.raises(ValueError, match="frame"):
        dataset[0]


# ---------------------------------------------------------------------------
# Collate: order, padding, unvoiced vs missing
# ---------------------------------------------------------------------------


def test_collate_keeps_f0_with_its_spectrogram_after_sorting():
    short = _tensors(
        10, f0=torch.full((10,), 110.0), voiced=torch.ones(10), spec_value=0.1
    )
    long = _tensors(
        16, f0=torch.full((16,), 220.0), voiced=torch.ones(16), spec_value=0.2
    )
    batch = UtteranceCollate(False, segment_size=8192, with_f0=True)([short, long])

    # The collate sorts by decreasing spectrogram length.
    assert batch.spectrogram_lengths.tolist() == [16, 10]
    assert batch.f0.shape == (2, 1, 16)
    assert torch.allclose(batch.spectrograms[0, 0, :16], torch.tensor(0.2))
    assert torch.equal(batch.f0[0, 0], torch.full((16,), 220.0))
    assert torch.allclose(batch.spectrograms[1, 0, :10], torch.tensor(0.1))
    assert torch.equal(batch.f0[1, 0, :10], torch.full((10,), 110.0))
    # Padding has no F0 data.
    assert batch.f0_mask[1, 0, 10:].sum() == 0
    assert batch.vuv[1, 0, 10:].sum() == 0
    assert batch.f0_mask[0, 0].sum() == 16
    assert batch.f0_mask[1, 0, :10].sum() == 10


def test_collate_distinguishes_unvoiced_from_missing():
    unvoiced = _tensors(8, f0=torch.full((8,), 80.0), voiced=torch.zeros(8))
    missing = _tensors(8)
    batch = UtteranceCollate(False, segment_size=8192, with_f0=True)(
        [unvoiced, missing]
    )

    by_mask = sorted(range(2), key=lambda i: float(batch.f0_mask[i].sum()))
    missing_row, unvoiced_row = by_mask
    # Unvoiced: F0 data present (mask 1), voicing 0.
    assert batch.f0_mask[unvoiced_row, 0].tolist() == [1.0] * 8
    assert batch.vuv[unvoiced_row, 0].tolist() == [0.0] * 8
    # Missing: no F0 data at all.
    assert batch.f0_mask[missing_row, 0].tolist() == [0.0] * 8
    assert batch.vuv[missing_row, 0].tolist() == [0.0] * 8


def test_collate_without_f0_leaves_the_batch_unchanged():
    items = [_tensors(8, f0=torch.full((8,), 100.0), voiced=torch.ones(8))]
    batch = UtteranceCollate(False, segment_size=8192)(items)

    assert batch.f0 is None and batch.vuv is None and batch.f0_mask is None


# ---------------------------------------------------------------------------
# End to end with real audio: trimmed wav -> spectrogram + F0 caches -> batch
# ---------------------------------------------------------------------------


def test_spectrogram_and_f0_frames_line_up_through_the_batch(tmp_path):
    pytest.importorskip("pyworld", reason="pyworld required for --extract-f0")
    import argparse

    import soundfile as sf

    from piper_train import preprocess
    from piper_train.norm_audio import cache_norm_audio_fast
    from piper_train.preprocess import Utterance as PreUtterance

    sr = 22050
    # 0.3 s of silence, 0.5 s at 150 Hz, 0.5 s at 300 Hz, 0.3 s of silence.
    # The silence is trimmed by the VAD, so the frame where the pitch steps
    # is not known in advance: it is read off the spectrogram.
    silence = np.zeros(int(0.3 * sr), dtype=np.float32)
    t = np.arange(int(0.5 * sr)) / sr
    low = 0.5 * np.sin(2 * np.pi * 150.0 * t).astype(np.float32)
    phase = 2 * np.pi * 150.0 * t[-1]
    high = 0.5 * np.sin(2 * np.pi * 300.0 * t + phase).astype(np.float32)
    wav = np.concatenate([silence, low, high, silence])
    wav_path = tmp_path / "tone.wav"
    sf.write(wav_path, wav, sr)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    norm_path, spec_path = cache_norm_audio_fast(wav_path, cache_dir, sr)
    utt = PreUtterance(
        text="tone",
        audio_path=wav_path,
        audio_norm_path=norm_path,
        audio_spec_path=spec_path,
    )
    args = argparse.Namespace(cache_dir=cache_dir, sample_rate=sr)
    f0_path = preprocess._cache_f0(args, utt)
    assert f0_path is not None

    row = {
        "phoneme_ids": [1, 5, 2],
        "audio_norm_path": str(norm_path),
        "audio_spec_path": str(spec_path),
        "f0_path": str(f0_path),
    }
    dataset = PiperDataset([_write_dataset(tmp_path, [row])], load_f0=True)
    batch = UtteranceCollate(False, segment_size=8192, with_f0=True)([dataset[0]])

    spec = batch.spectrograms[0]
    f0 = batch.f0[0, 0]
    vuv = batch.vuv[0, 0]
    n = int(batch.spectrogram_lengths[0])
    assert f0.shape[-1] == spec.shape[-1] == n

    bin_hz = sr / 1024
    peak_hz = spec.argmax(dim=0).float() * bin_hz
    loud = spec.pow(2).sum(dim=0) > spec.pow(2).sum(dim=0).max() * 0.1
    spec_high = (peak_hz > 225.0) & loud
    f0_high = (f0 > 225.0) & (vuv > 0)
    spec_step = int(torch.nonzero(spec_high)[0])
    f0_step = int(torch.nonzero(f0_high)[0])
    assert abs(spec_step - f0_step) <= 1, (spec_step, f0_step)

    # Within each steady segment F0 is the tone's pitch, frame for frame.
    steady_low = range(spec_step - 15, spec_step - 3)
    steady_high = range(spec_step + 3, spec_step + 15)
    assert all(vuv[i] == 1 for i in [*steady_low, *steady_high])
    assert all(abs(float(f0[i]) - 150.0) < 8.0 for i in steady_low)
    assert all(abs(float(f0[i]) - 300.0) < 15.0 for i in steady_high)


# ---------------------------------------------------------------------------
# Normalisation statistics: training split only
# ---------------------------------------------------------------------------


def test_f0_statistics_come_from_the_given_split_per_speaker(tmp_path):
    from torch.utils.data import Subset

    from piper_train.vits.prosody_aux import compute_f0_stats

    rows = [
        _write_utterance(
            tmp_path, "s0a", 20, f0=torch.full((20,), 100.0), speaker_id=0
        ),
        _write_utterance(
            tmp_path, "s0b", 20, f0=torch.full((20,), 400.0), speaker_id=0
        ),
        _write_utterance(
            tmp_path, "s1a", 20, f0=torch.full((20,), 200.0), speaker_id=1
        ),
        # Only unvoiced frames: contributes nothing to the statistics.
        _write_utterance(
            tmp_path,
            "s1u",
            20,
            f0=torch.full((20,), 80.0),
            voiced=torch.zeros(20),
            speaker_id=1,
        ),
        _write_utterance(tmp_path, "s1x", 20, write_f0=False, speaker_id=1),
    ]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)
    train = Subset(dataset, [0, 2, 3, 4])  # "s0b" (400 Hz) is held out

    mean, std = compute_f0_stats(train, num_speakers=2, min_voiced_frames=1)

    assert mean.tolist() == pytest.approx([math.log(100.0), math.log(200.0)])
    # Constant pitch: the std floor applies.
    assert all(s > 0 for s in std.tolist())


def test_f0_statistics_fall_back_to_global_for_sparse_speakers(tmp_path):
    from piper_train.vits.prosody_aux import compute_f0_stats

    rows = [
        _write_utterance(tmp_path, "a", 20, f0=torch.full((20,), 100.0), speaker_id=0),
        _write_utterance(tmp_path, "b", 20, f0=torch.full((20,), 400.0), speaker_id=0),
    ]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)

    mean, std = compute_f0_stats(dataset, num_speakers=2, min_voiced_frames=10)

    expected = (math.log(100.0) + math.log(400.0)) / 2
    assert mean.tolist() == pytest.approx([expected, expected])
    assert std.tolist() == pytest.approx([std[0].item(), std[0].item()])


def test_f0_statistics_require_voiced_training_frames(tmp_path):
    from piper_train.vits.prosody_aux import compute_f0_stats

    rows = [_write_utterance(tmp_path, "a", 20, write_f0=False)]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=True)

    with pytest.raises(ValueError, match="--extract-f0"):
        compute_f0_stats(dataset, num_speakers=1)


def test_model_uses_training_split_statistics_only(tmp_path):
    rows = [
        _write_utterance(tmp_path, f"u{i}", 40, f0=torch.full((40,), 100.0 + i), seed=i)
        for i in range(8)
    ]
    dataset_path = _write_dataset(tmp_path, rows)
    model = _make_model(
        dataset=[dataset_path],
        dataset_dir=tmp_path,
        validation_split=0.25,
        aux_f0=True,
    )

    train_idx = list(model._train_dataset.indices)
    val_idx = list(model._val_dataset.indices)
    assert len(val_idx) == 2
    expected = float(np.mean([math.log(100.0 + i) for i in train_idx]))
    with_val = float(np.mean([math.log(100.0 + i) for i in range(8)]))
    assert expected != pytest.approx(with_val, abs=1e-6)
    assert model.aux_head.f0_log_mean.tolist() == pytest.approx([expected], abs=1e-5)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_masked_losses_ignore_masked_frames_and_stay_finite():
    from piper_train.vits.losses import masked_bce_with_logits_loss, masked_l1_loss

    pred = torch.tensor([[[1.0, 2.0, 3.0, 99.0]]])
    target = torch.tensor([[[1.5, 2.0, 2.0, -99.0]]])
    mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])
    assert masked_l1_loss(pred, target, mask).item() == pytest.approx(0.5)

    empty = torch.zeros_like(mask)
    assert masked_l1_loss(pred, target, empty).item() == 0.0
    assert masked_bce_with_logits_loss(pred, target.clamp(0, 1), empty).item() == 0.0

    logits = torch.tensor([[[0.0, 0.0, 50.0]]])
    labels = torch.tensor([[[1.0, 0.0, 0.0]]])
    bce = masked_bce_with_logits_loss(logits, labels, torch.ones(1, 1, 3))
    assert torch.isfinite(bce)
    assert bce.item() == pytest.approx((math.log(2) * 2 + 50.0) / 3, rel=1e-4)


def _aux_inputs(batch_size=2, frames=12, channels=32):
    torch.manual_seed(1)
    prior = torch.randn(batch_size, channels, frames, requires_grad=True)
    lengths = torch.tensor([frames, frames - 4])
    frame_mask = (torch.arange(frames)[None, :] < lengths[:, None]).float()[:, None]
    spec = torch.rand(batch_size, SPEC_CHANNELS, frames) + 0.01
    return prior, frame_mask, spec


def test_all_unvoiced_batch_gives_finite_losses_and_zero_f0_term():
    from piper_train.vits.prosody_aux import ProsodyAuxHead

    head = ProsodyAuxHead(32, ("f0", "vuv", "energy"))
    prior, frame_mask, spec = _aux_inputs()
    f0 = torch.full((2, 1, 12), 80.0)
    vuv = torch.zeros(2, 1, 12)
    losses = head.compute_losses(prior, frame_mask, spec, f0, vuv, frame_mask, None)

    assert set(losses) == {"f0", "vuv", "energy"}
    assert all(torch.isfinite(v) for v in losses.values())
    assert losses["f0"].item() == 0.0
    assert losses["vuv"].item() > 0.0


def test_f0_target_is_standardised_with_each_speakers_statistics():
    from piper_train.vits.prosody_aux import ProsodyAuxHead

    head = ProsodyAuxHead(32, ("f0",), n_speakers=3)
    head.set_f0_stats(
        torch.tensor([math.log(100.0), math.log(200.0), math.log(300.0)]),
        torch.tensor([0.5, 0.25, 1.0]),
    )
    f0 = torch.tensor([[[200.0, 400.0]], [[100.0, 200.0]]])
    target = head.f0_target(f0, torch.tensor([1, 0]))

    expected = [
        [[0.0, math.log(2.0) / 0.25]],
        [[0.0, math.log(2.0) / 0.5]],
    ]
    torch.testing.assert_close(target, torch.tensor(expected), atol=1e-5, rtol=0)
    # Single-speaker batches carry no speaker ids: row 0 of the statistics.
    single = head.f0_target(torch.tensor([[[100.0]]]), None)
    assert single.item() == pytest.approx(0.0, abs=1e-6)


def test_padding_frames_do_not_change_the_losses():
    from piper_train.vits.prosody_aux import ProsodyAuxHead

    head = ProsodyAuxHead(32, ("f0", "vuv", "energy")).eval()
    prior, frame_mask, spec = _aux_inputs()
    f0 = 100.0 + 50.0 * torch.rand(2, 1, 12)
    vuv = (torch.rand(2, 1, 12) > 0.3).float()

    base = head.compute_losses(prior, frame_mask, spec, f0, vuv, frame_mask, None)
    # Garbage in the padded frames of the second utterance.
    pad = frame_mask == 0
    f0_bad = f0.masked_fill(pad, 900.0)
    vuv_bad = vuv.masked_fill(pad, 1.0)
    spec_bad = spec.masked_fill(pad.expand_as(spec), 50.0)
    prior_bad = prior.detach().masked_fill(pad.expand_as(prior), 7.0)
    again = head.compute_losses(
        prior_bad, frame_mask, spec_bad, f0_bad, vuv_bad, frame_mask, None
    )
    for name in base:
        assert again[name].item() == pytest.approx(base[name].item(), rel=1e-5)


def test_missing_f0_utterance_contributes_nothing():
    from piper_train.vits.prosody_aux import ProsodyAuxHead

    head = ProsodyAuxHead(32, ("f0", "vuv")).eval()
    prior, frame_mask, spec = _aux_inputs()
    f0 = 100.0 + 50.0 * torch.rand(2, 1, 12)
    vuv = (torch.rand(2, 1, 12) > 0.3).float()
    f0_mask = frame_mask.clone()
    f0_mask[1] = 0.0  # the second utterance has no F0 cache

    base = head.compute_losses(prior, frame_mask, spec, f0, vuv, f0_mask, None)
    f0_other = f0.clone()
    f0_other[1] = 500.0
    vuv_other = vuv.clone()
    vuv_other[1] = 1.0 - vuv_other[1]
    again = head.compute_losses(
        prior, frame_mask, spec, f0_other, vuv_other, f0_mask, None
    )
    assert again["f0"].item() == pytest.approx(base["f0"].item())
    assert again["vuv"].item() == pytest.approx(base["vuv"].item())


# ---------------------------------------------------------------------------
# Model wiring
# ---------------------------------------------------------------------------


def _batch_from_rows(tmp_path, *, with_f0: bool):
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = [
        _write_utterance(tmp_path, "a", 48, seed=1),
        _write_utterance(
            tmp_path,
            "b",
            40,
            f0=torch.full((40,), 90.0),
            voiced=(torch.arange(40) % 3 != 0).float(),
            seed=2,
        ),
    ]
    dataset = PiperDataset([_write_dataset(tmp_path, rows)], load_f0=with_f0)
    collate = UtteranceCollate(False, segment_size=8192, with_f0=with_f0)
    return collate([dataset[0], dataset[1]])


def _run_generator_step(model, batch, seed=123):
    logged: dict[str, float] = {}

    def record(key, value, *_args, **_kwargs):
        logged[key] = float(value)

    model._log_with_batch_info = record
    torch.manual_seed(seed)
    loss = model.training_step_g(batch)
    return loss, logged


def test_disabled_heads_change_nothing(tmp_path):
    plain = _make_model()
    off = _make_model(aux_f0=False, aux_vuv=False, aux_energy=False, c_aux_f0=3.0)

    assert plain.aux_head is None and off.aux_head is None
    plain_sd, off_sd = plain.state_dict(), off.state_dict()
    assert list(plain_sd) == list(off_sd)
    assert not any("aux" in key for key in plain_sd)
    assert all(torch.equal(plain_sd[k], off_sd[k]) for k in plain_sd)

    plain_opts, _ = plain.configure_optimizers()
    off_opts, _ = off.configure_optimizers()
    for a, b in zip(plain_opts, off_opts, strict=True):
        assert len(a.param_groups) == len(b.param_groups) == 1
        assert [p.shape for p in a.param_groups[0]["params"]] == [
            p.shape for p in b.param_groups[0]["params"]
        ]
    assert [n for n, _ in plain._generator_named_params()] == [
        n for n, _ in off._generator_named_params()
    ]

    # F0 data in the batch is ignored while the heads are off.
    plain_loss, plain_logs = _run_generator_step(
        plain, _batch_from_rows(tmp_path / "p", with_f0=False)
    )
    off_loss, off_logs = _run_generator_step(
        off, _batch_from_rows(tmp_path / "o", with_f0=True)
    )
    assert plain_loss.item() == off_loss.item()
    assert plain_logs == off_logs
    assert not any("aux" in key for key in plain_logs)


def test_enabling_heads_keeps_generator_initialisation():
    plain = _make_model()
    aux = _make_model(**ALL_AUX)

    g_plain = plain.model_g.state_dict()
    g_aux = aux.model_g.state_dict()
    assert all(torch.equal(g_plain[k], g_aux[k]) for k in g_plain)
    assert {k for k in aux.state_dict() if "aux" in k} == {
        f"aux_head.{k}" for k in aux.aux_head.state_dict()
    }
    # The normalisation statistics are recomputed from the data each run.
    assert not any("f0_log" in k for k in aux.state_dict())


def test_enabled_heads_join_the_generator_optimizer_and_clipping():
    model = _make_model(**ALL_AUX)
    optimizers, _ = model.configure_optimizers()
    opt_g = optimizers[0]
    ids = {id(p) for group in opt_g.param_groups for p in group["params"]}
    aux_ids = {id(p) for p in model.aux_head.parameters()}
    assert aux_ids <= ids
    assert len(opt_g.param_groups) == 1

    names = [n for n, _ in model._generator_named_params()]
    assert names[-len(aux_ids) :] == [
        f"aux_head.{n}" for n, _ in model.aux_head.named_parameters()
    ]


def test_aux_losses_reach_the_head_and_the_text_encoder(tmp_path):
    model = _make_model(**ALL_AUX)
    batch = _batch_from_rows(tmp_path / "a", with_f0=True)
    loss, logged = _run_generator_step(model, batch)

    assert torch.isfinite(loss)
    for name in ("loss_aux_f0", "loss_aux_vuv", "loss_aux_energy"):
        assert math.isfinite(logged[name]) and logged[name] > 0

    # Gradient of the auxiliary losses alone.
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    out = model.model_g(
        batch.phoneme_ids,
        batch.phoneme_lengths,
        batch.spectrograms,
        batch.spectrogram_lengths,
    )
    aux = model.aux_head.compute_losses(
        out.latents[2],
        out.y_mask,
        batch.spectrograms,
        batch.f0,
        batch.vuv,
        batch.f0_mask,
        batch.speaker_ids,
    )
    sum(aux.values()).backward()

    def has_grad(module):
        return any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )

    assert has_grad(model.aux_head)
    assert has_grad(model.model_g.enc_p)
    for frozen in (model.model_g.enc_q, model.model_g.flow, model.model_g.dec):
        assert not has_grad(frozen)


def test_enabled_f0_head_requires_f0_in_the_batch(tmp_path):
    model = _make_model(aux_f0=True)
    batch = _batch_from_rows(tmp_path / "a", with_f0=False)
    with pytest.raises(ValueError, match="--extract-f0"):
        _run_generator_step(model, batch)


def test_energy_head_alone_needs_no_f0(tmp_path):
    model = _make_model(aux_energy=True)
    batch = _batch_from_rows(tmp_path / "a", with_f0=False)
    loss, logged = _run_generator_step(model, batch)
    assert torch.isfinite(loss)
    assert {k for k in logged if "aux" in k} == {"loss_aux_energy"}


def test_training_split_without_f0_is_rejected_at_startup(tmp_path):
    rows = [_write_utterance(tmp_path, f"u{i}", 40, write_f0=False) for i in range(4)]
    with pytest.raises(ValueError, match="--extract-f0"):
        _make_model(
            dataset=[_write_dataset(tmp_path, rows)], dataset_dir=tmp_path, aux_vuv=True
        )


# ---------------------------------------------------------------------------
# Checkpoints: switching the heads on or off on resume
# ---------------------------------------------------------------------------


def _checkpoint_of(model):
    optimizers, _ = model.configure_optimizers()
    # Give every generator parameter an Adam state, like a trained run.
    for opt in optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                p.grad = torch.zeros_like(p)
        opt.step()
    return {
        "state_dict": {k: v.clone() for k, v in model.state_dict().items()},
        "optimizer_states": [opt.state_dict() for opt in optimizers],
    }


def _load_like_lightning(model, checkpoint):
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizers, _ = model.configure_optimizers()
    for opt, state in zip(optimizers, checkpoint["optimizer_states"], strict=True):
        opt.load_state_dict(state)
    return optimizers


def test_resume_without_heads_into_a_model_with_heads():
    checkpoint = _checkpoint_of(_make_model())
    model = _make_model(**ALL_AUX)
    optimizers = _load_like_lightning(model, checkpoint)

    opt_g = optimizers[0]
    params = opt_g.param_groups[0]["params"]
    aux = list(model.aux_head.parameters())
    assert params[-len(aux) :] == aux
    # The generator keeps its moments; the new head starts without any.
    assert all(len(opt_g.state[p]) > 0 for p in params[: -len(aux)])
    assert all(len(opt_g.state[p]) == 0 for p in aux)


def test_resume_with_heads_into_a_model_without_heads():
    checkpoint = _checkpoint_of(_make_model(**ALL_AUX))
    model = _make_model()
    optimizers = _load_like_lightning(model, checkpoint)

    opt_g = optimizers[0]
    params = opt_g.param_groups[0]["params"]
    assert len(params) == len(list(model.model_g.parameters()))
    assert all(len(opt_g.state[p]) > 0 for p in params)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_flags_default_off():
    from piper_train.__main__ import create_parser

    args = create_parser().parse_args(["--dataset-dir", "/tmp/x", "--batch-size", "4"])
    assert (args.aux_f0, args.aux_vuv, args.aux_energy) == (False, False, False)
    assert (args.c_aux_f0, args.c_aux_vuv, args.c_aux_energy) == (1.0, 1.0, 1.0)


def test_cli_flags_parse():
    from piper_train.__main__ import create_parser

    args = create_parser().parse_args(
        [
            "--dataset-dir",
            "/tmp/x",
            "--batch-size",
            "4",
            "--aux-f0",
            "--aux-vuv",
            "--aux-energy",
            "--c-aux-f0",
            "0.5",
            "--c-aux-vuv",
            "0.25",
            "--c-aux-energy",
            "2",
        ]
    )
    assert (args.aux_f0, args.aux_vuv, args.aux_energy) == (True, True, True)
    assert (args.c_aux_f0, args.c_aux_vuv, args.c_aux_energy) == (0.5, 0.25, 2.0)


# ---------------------------------------------------------------------------
# CPU smoke: a few real training steps, then export
# ---------------------------------------------------------------------------


def _initializer_digests(onnx_path: Path) -> list[str]:
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(onnx_path)).graph
    return sorted(
        hashlib.sha256(numpy_helper.to_array(t).tobytes()).hexdigest()
        for t in graph.initializer
    )


def _io_names(onnx_path: Path) -> tuple[list[str], list[str]]:
    import onnx

    graph = onnx.load(str(onnx_path)).graph
    return [i.name for i in graph.input], [o.name for o in graph.output]


def _save_ckpt(model, path: Path) -> Path:
    import pytorch_lightning as pl

    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        path,
    )
    return path


def _export(monkeypatch, ckpt: Path, out: Path) -> Path:
    from piper_train import export_onnx

    monkeypatch.setattr(
        sys,
        "argv",
        ["export_onnx", str(ckpt), str(out), "--no-fp16", "--no-stochastic"],
    )
    export_onnx.main()
    return out


def test_export_has_no_aux_head(monkeypatch, tmp_path):
    plain = _export(
        monkeypatch, _save_ckpt(_make_model(), tmp_path / "p.ckpt"), tmp_path / "p.onnx"
    )
    aux = _export(
        monkeypatch,
        _save_ckpt(_make_model(**ALL_AUX), tmp_path / "a.ckpt"),
        tmp_path / "a.onnx",
    )
    assert _io_names(aux) == _io_names(plain)
    assert _initializer_digests(aux) == _initializer_digests(plain)


def test_cpu_smoke_trains_the_heads_and_exports(monkeypatch, tmp_path):
    import pytorch_lightning as pl

    data = tmp_path / "data"
    data.mkdir()
    rows = [
        _write_utterance(
            data,
            f"u{i}",
            48 + 4 * i,
            voiced=(torch.arange(48 + 4 * i) % (i + 2) != 0).float(),
            seed=i,
        )
        for i in range(5)
    ]
    # One utterance whose F0 extraction failed, one with only unvoiced frames.
    rows.append(_write_utterance(data, "missing", 52, write_f0=False, seed=10))
    rows.append(
        _write_utterance(
            data, "unvoiced", 56, voiced=torch.zeros(56), f0=torch.full((56,), 80.0)
        )
    )
    model = _make_model(
        dataset=[_write_dataset(data, rows)],
        dataset_dir=data,
        max_epochs=1,
        **ALL_AUX,
    )
    before = {k: v.clone() for k, v in model.aux_head.state_dict().items()}

    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=6,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    trainer.fit(model)

    metrics = trainer.callback_metrics
    for name in ("loss_aux_f0", "loss_aux_vuv", "loss_aux_energy", "loss_gen_all"):
        assert torch.isfinite(metrics[name]), name
    after = model.aux_head.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)

    ckpt = tmp_path / "smoke.ckpt"
    trainer.save_checkpoint(ckpt)
    onnx_path = _export(monkeypatch, ckpt, tmp_path / "smoke.onnx")
    inputs, outputs = _io_names(onnx_path)
    assert outputs == ["output", "durations"]
    assert "input" in inputs
