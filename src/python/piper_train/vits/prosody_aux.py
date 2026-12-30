"""Training-only F0 / V-UV / energy heads (Issue #1448).

Each head predicts one frame-level prosody target from the expanded prior
mean ``m_p`` (the text encoder output spread over the spectrogram frames by
the monotonic alignment). The losses therefore train the text encoder to put
pitch, voicing and loudness into the prior that inference samples from,
while the heads themselves are never used at inference: the exported graph
only runs ``SynthesizerTrn.infer`` and does not contain them.

Targets, all on the spectrogram's frame grid:

* ``f0``: log F0 standardised per speaker with statistics of the training
  split (:func:`compute_f0_stats`), L1 over voiced frames with F0 data.
* ``vuv``: voicing logit, binary cross-entropy over frames with F0 data.
* ``energy``: log frame energy of the linear spectrogram, standardised within
  each utterance (recording gain is arbitrary; the contour is the target),
  L1 over valid frames. Needs no F0 cache.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn

from . import modules
from .dataset import load_f0_cache
from .losses import masked_bce_with_logits_loss, masked_l1_loss, pitch_spread_loss


_LOGGER = logging.getLogger("vits.prosody_aux")

AUX_TARGETS = ("f0", "vuv", "energy")
# Targets read from the ``preprocess --extract-f0`` cache.
F0_TARGETS = frozenset({"f0", "vuv"})

# Smallest standard deviation used to standardise log F0 (a speaker with a
# monotone training set) and log energy (a flat utterance).
_MIN_LOG_F0_STD = 0.05
_MIN_LOG_ENERGY_STD = 0.1


def enabled_aux_targets(hparams) -> tuple[str, ...]:
    """Targets switched on by ``--aux-f0`` / ``--aux-vuv`` / ``--aux-energy``."""
    return tuple(t for t in AUX_TARGETS if bool(hparams.get(f"aux_{t}", False)))


def frame_log_energy(spec: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Log L2 norm of each frame of a linear magnitude spectrogram.

    ``spec`` is ``[B, C, T]`` (the cached ``.spec.pt``); returns ``[B, 1, T]``.
    """
    power = spec.float().pow(2).sum(dim=1, keepdim=True)
    return 0.5 * torch.log(power + eps)


def _standardise_per_utterance(values: torch.Tensor, mask: torch.Tensor):
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (values * mask).sum(dim=-1, keepdim=True) / count
    var = (((values - mean) * mask) ** 2).sum(dim=-1, keepdim=True) / count
    std = var.sqrt().clamp(min=_MIN_LOG_ENERGY_STD)
    return (values - mean) / std


def _utterances(dataset):
    """``Utterance`` records of a ``PiperDataset`` or a ``Subset`` of one."""
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        base = dataset.dataset.utterances
        return [base[i] for i in dataset.indices]
    return list(dataset.utterances)


def compute_f0_stats(
    dataset, num_speakers: int, min_voiced_frames: int = 100
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-speaker mean and std of log F0 over the voiced frames of ``dataset``.

    Pass the training split only, so validation utterances do not leak into
    the targets. Utterances without an F0 cache and unvoiced frames are
    skipped. A speaker with fewer than ``min_voiced_frames`` voiced frames
    gets the statistics of the whole split. Returns two ``[num_speakers]``
    float tensors.
    """
    num_speakers = max(1, num_speakers)
    total = torch.zeros(num_speakers, dtype=torch.float64)
    total_sq = torch.zeros(num_speakers, dtype=torch.float64)
    count = torch.zeros(num_speakers, dtype=torch.float64)
    for utt in _utterances(dataset):
        if utt.f0_path is None:
            continue
        f0, voiced = load_f0_cache(utt.f0_path)
        log_f0 = torch.log(f0[voiced > 0].double().clamp(min=1.0))
        if log_f0.numel() == 0:
            continue
        speaker = utt.speaker_id if utt.speaker_id is not None else 0
        total[speaker] += log_f0.sum()
        total_sq[speaker] += log_f0.pow(2).sum()
        count[speaker] += log_f0.numel()

    n_all = count.sum()
    if n_all == 0:
        raise ValueError(
            "--aux-f0 needs voiced F0 frames in the training split, but none of "
            "its utterances has an F0 cache with a voiced frame. Run "
            "preprocess with --extract-f0 (dataset.jsonl f0_path)."
        )
    mean_all = total.sum() / n_all
    std_all = (total_sq.sum() / n_all - mean_all**2).clamp(min=0).sqrt()

    sparse = count < min_voiced_frames
    mean = torch.where(sparse, mean_all, total / count.clamp(min=1))
    var = total_sq / count.clamp(min=1) - mean**2
    std = torch.where(sparse, std_all, var.clamp(min=0).sqrt())
    std = std.clamp(min=_MIN_LOG_F0_STD)
    _LOGGER.info(
        "log F0 statistics from %d voiced training frames: mean %.3f (%.1f Hz), "
        "std %.3f; %d of %d speaker(s) use the global values",
        int(n_all),
        float(mean_all),
        math.exp(float(mean_all)),
        float(std_all),
        int(sparse.sum()),
        num_speakers,
    )
    return mean.float(), std.float()


class ProsodyAuxHead(nn.Module):
    """Frame-level F0 / V-UV / energy predictor on the expanded prior mean.

    Two conv layers with channel-wise LayerNorm (padding does not leak into
    the statistics, as in VITS's ``DurationPredictor``), then one 1x1
    projection per enabled target. Only the targets passed in exist as
    parameters, so the state_dict says which heads were trained.
    """

    def __init__(
        self,
        in_channels: int,
        targets: tuple[str, ...],
        n_speakers: int = 1,
        hidden_channels: int = 96,
        kernel_size: int = 5,
        n_layers: int = 2,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        unknown = set(targets) - set(AUX_TARGETS)
        if unknown or not targets:
            raise ValueError(f"aux targets must be a subset of {AUX_TARGETS}")
        self.targets = tuple(t for t in AUX_TARGETS if t in targets)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_layers):
            self.convs.append(
                nn.Conv1d(
                    in_channels if i == 0 else hidden_channels,
                    hidden_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                )
            )
            self.norms.append(modules.LayerNorm(hidden_channels))
        self.drop = nn.Dropout(p_dropout)
        self.proj = nn.ModuleDict(
            {t: nn.Conv1d(hidden_channels, 1, 1) for t in self.targets}
        )
        # Not saved in checkpoints: recomputed from the training split of each
        # run (resume reproduces them; fine-tuning uses its own data).
        if "f0" in self.targets:
            self.register_buffer(
                "f0_log_mean", torch.zeros(max(1, n_speakers)), persistent=False
            )
            self.register_buffer(
                "f0_log_std", torch.ones(max(1, n_speakers)), persistent=False
            )

    def set_f0_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.f0_log_mean.copy_(mean)
        self.f0_log_std.copy_(std)

    def f0_target(
        self, f0: torch.Tensor, speaker_ids: torch.Tensor | None
    ) -> torch.Tensor:
        """Log F0 standardised with the statistics of each utterance's speaker.

        ``f0`` is ``[B, 1, T]`` in Hz; ``speaker_ids`` ``[B]`` or None (single
        speaker: row 0 of the statistics).
        """
        if speaker_ids is None:
            speakers = torch.zeros(f0.size(0), dtype=torch.long, device=f0.device)
        else:
            speakers = speaker_ids.view(-1).long()
        mean = self.f0_log_mean[speakers].view(-1, 1, 1)
        std = self.f0_log_std[speakers].view(-1, 1, 1)
        return (torch.log(f0.float().clamp(min=1.0)) - mean) / std

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> dict:
        for conv, norm in zip(self.convs, self.norms, strict=True):
            x = conv(x * x_mask)
            x = torch.relu(x)
            x = norm(x)
            x = self.drop(x)
        x = x * x_mask
        return {t: self.proj[t](x) * x_mask for t in self.targets}

    def compute_losses(
        self,
        prior_mean: torch.Tensor,
        frame_mask: torch.Tensor,
        spec: torch.Tensor,
        f0: torch.Tensor | None,
        vuv: torch.Tensor | None,
        f0_mask: torch.Tensor | None,
        speaker_ids: torch.Tensor | None,
        pitch_spread: bool = False,
    ) -> dict:
        """Unweighted loss of each target.

        ``prior_mean`` / ``frame_mask``: ``[B, C, T]`` / ``[B, 1, T]`` (the
        expanded ``m_p`` and ``y_mask`` of ``SynthesizerTrn.forward``).
        ``spec``: the batch's linear spectrogram ``[B, F, T]``. ``f0`` / ``vuv``
        / ``f0_mask``: the batch's ``[B, 1, T]`` F0 tensors (see ``Batch``).
        ``pitch_spread`` (``--aux-pitch-spread``, Issue #1449, needs the f0
        head) adds ``losses["pitch_spread"]``: the per-utterance std of the
        predicted against the recorded log F0 over the same voiced frames.
        """
        frame_mask = frame_mask.float()
        if F0_TARGETS & set(self.targets) and f0_mask is None:
            raise ValueError(
                "--aux-f0 / --aux-vuv need F0 in the batch: the dataset must "
                "come from preprocess --extract-f0 and the collate needs with_f0"
            )
        if pitch_spread and "f0" not in self.targets:
            raise ValueError("--aux-pitch-spread needs the --aux-f0 head")
        pred = self(prior_mean.float(), frame_mask)
        losses = {}
        if "f0" in self.targets:
            voiced = frame_mask * f0_mask.float() * vuv.float()
            target = self.f0_target(f0, speaker_ids)
            losses["f0"] = masked_l1_loss(pred["f0"], target, voiced)
            if pitch_spread:
                losses["pitch_spread"] = pitch_spread_loss(pred["f0"], target, voiced)
        if "vuv" in self.targets:
            losses["vuv"] = masked_bce_with_logits_loss(
                pred["vuv"], vuv, frame_mask * f0_mask.float()
            )
        if "energy" in self.targets:
            target = _standardise_per_utterance(frame_log_energy(spec), frame_mask)
            losses["energy"] = masked_l1_loss(pred["energy"], target, frame_mask)
        return losses
