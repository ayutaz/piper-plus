"""Training-only pitch-spread and pause losses (Issue #1449).

Pitch spread (``--aux-pitch-spread``, :func:`.losses.pitch_spread_loss`)
    Per utterance, the standard deviation of log F0 over its voiced frames:
    the ``--aux-f0`` head's prediction against the recorded F0 (both in the
    per-speaker standardised units of :mod:`.prosody_aux`). An L1 loss on
    frame values pulls a prediction towards the mean and so flattens the
    contour; this term asks each utterance to keep the recorded range.

Pause (``--pause-loss``)
    Candidate positions come from the phoneme ids alone. Piper sequences are
    ``^ _ p1 _ p2 _ ... pN _ $``: one PAD after every symbol except PAD
    itself. A *gap* is the run of non-phoneme tokens between two phonemes;
    it is a candidate when it holds a punctuation / word-boundary symbol, or
    two PAD tokens in a row (Japanese ``pau`` is written ``_``, so a pause
    shows up as an extra PAD; a single PAD between phonemes is only the
    interleaved padding). The runs before the first and after the last
    phoneme (BOS, EOS, sentence-final punctuation whose silence is set by the
    trimming) are never candidates, and a gap holding a BOS/EOS id is a
    missing label.

    Teacher, from the recording and the monotonic alignment:

    * ``silent``: frames of the gap whose log energy lies ``silence_db``
      below the utterance's loud level (95th percentile of its frames).
    * ``present``: ``silent >= min_pause_frames``; ``absent``:
      ``silent <= (min_pause_frames - 1) // 2``. In between the label is
      missing and the gap is left out of the loss.
    * ``frames``: the frames the alignment gives the gap's tokens, the pause
      length the duration predictor has to produce.

    Prediction: the duration predictor's log durations (the stochastic one
    sampled without noise), summed over the gap's tokens in the linear
    domain. Loss: L1 between ``log(1 + predicted frames)`` and
    ``log(1 + frames)``, the mean over present gaps and the mean over absent
    gaps averaged, so frequent word boundaries do not drown the pauses.

Neither loss adds parameters, checkpoint keys or anything to the exported
graph; off (the default), nothing here runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .prosody_aux import frame_log_energy


# Token classes of :func:`build_token_classes`.
TOKEN_PHONE = 0
TOKEN_PAD = 1
TOKEN_BOUNDARY = 2
TOKEN_PAUSE = 3
TOKEN_MARK = 4

PAD_SYMBOL = "_"
# BOS / EOS. Japanese questions end with a marker instead of "$".
BOUNDARY_SYMBOLS = ("^", "$", "?!", "?.", "?~")
# Where a speaker may pause: punctuation and word / accent-phrase boundaries.
PAUSE_SYMBOLS = (
    " ",
    ",",
    ".",
    ";",
    ":",
    "!",
    "?",
    "…",
    "—",
    "–",
    "#",
    "、",
    "。",
    "，",
    "！",
    "？",
    "；",
    "：",
)
# Neither a phoneme nor a pause position (pitch marks, opening and quote
# marks, hyphen, apostrophe). They do not split a gap.
MARK_SYMBOLS = ("[", "]", "¡", "¿", "«", "»", '"', "'", "-")

DEFAULT_PAUSE_SILENCE_DB = 40.0
DEFAULT_PAUSE_MIN_MS = 50.0
_DB_PER_NEPER = 20.0 / math.log(10.0)
_LOUD_QUANTILE = 0.95


# ---------------------------------------------------------------------------
# Pause candidates
# ---------------------------------------------------------------------------


def _pua(symbol: str) -> str:
    """The phoneme_id_map key of ``symbol`` (multi-character markers use PUA)."""
    try:
        from piper_plus_g2p.encode.pua import map_token  # noqa: PLC0415
    except ImportError:  # pragma: no cover - the G2P package ships with training
        return symbol
    return map_token(symbol)


def build_token_classes(phoneme_id_map: dict, num_symbols: int) -> torch.Tensor:
    """``[num_symbols]`` class of each phoneme id (``TOKEN_*``).

    Ids the map does not name, and every other symbol, are phonemes.
    """
    if not isinstance(phoneme_id_map, dict) or PAD_SYMBOL not in phoneme_id_map:
        raise ValueError(
            "--pause-loss needs the dataset's phoneme_id_map with the PAD "
            f"symbol {PAD_SYMBOL!r} (config.json of --dataset-dir)"
        )
    size = max(
        int(num_symbols),
        1 + max(int(i) for ids in phoneme_id_map.values() for i in ids),
    )
    classes = torch.full((size,), TOKEN_PHONE, dtype=torch.long)

    def mark(symbols, cls):
        for symbol in symbols:
            for key in {symbol, _pua(symbol)}:
                for i in phoneme_id_map.get(key, ()):
                    classes[int(i)] = cls

    mark(MARK_SYMBOLS, TOKEN_MARK)
    mark(PAUSE_SYMBOLS, TOKEN_PAUSE)
    mark(BOUNDARY_SYMBOLS, TOKEN_BOUNDARY)
    mark((PAD_SYMBOL,), TOKEN_PAD)
    return classes


@dataclass
class PauseTargets:
    """Pause candidates and teacher of a batch; gap tensors are ``[B, G]``.

    ``gap_index`` (``[B, Tx]``) gives each token's gap: the number of
    phonemes before it for a non-phoneme token, ``G - 1`` (a bucket that is
    never a candidate) for phonemes and padding.
    """

    gap_index: torch.Tensor
    candidate: torch.Tensor
    labeled: torch.Tensor
    present: torch.Tensor
    frames: torch.Tensor
    silent: torch.Tensor


def _loud_level(energy: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``[B]`` 95th percentile of each utterance's valid frame energies."""
    filled = torch.where(valid, energy, torch.full_like(energy, -math.inf))
    ordered, _ = filled.sort(dim=1, descending=True)
    count = valid.sum(dim=1)
    k = ((count - 1).clamp(min=0).float() * (1.0 - _LOUD_QUANTILE)).floor().long()
    return ordered.gather(1, k.view(-1, 1)).squeeze(1)


@torch.no_grad()
def pause_targets(
    phoneme_ids: torch.Tensor,
    x_mask: torch.Tensor,
    attn: torch.Tensor,
    spec: torch.Tensor,
    y_mask: torch.Tensor,
    token_classes: torch.Tensor,
    *,
    silence_db: float = DEFAULT_PAUSE_SILENCE_DB,
    min_pause_frames: int = 4,
) -> PauseTargets:
    """Candidates, labels and lengths of the pauses of a batch.

    ``phoneme_ids`` ``[B, Tx]``, ``x_mask`` ``[B, 1, Tx]``, ``attn`` the hard
    alignment ``[B, 1, Ty, Tx]``, ``spec`` the linear spectrogram
    ``[B, F, Ty]``, ``y_mask`` ``[B, 1, Ty]``.
    """
    batch, tx = phoneme_ids.shape
    device = phoneme_ids.device
    num_gaps = tx + 1
    trash = num_gaps - 1
    tok_valid = x_mask[:, 0] > 0
    classes = token_classes.to(device)[phoneme_ids.clamp(min=0)]
    classes = torch.where(tok_valid, classes, torch.full_like(classes, -1))
    is_phone = classes == TOKEN_PHONE
    is_pad = classes == TOKEN_PAD

    phones_before = is_phone.long().cumsum(dim=1)
    n_phone = phones_before[:, -1:]
    gap_index = torch.where(
        tok_valid & ~is_phone, phones_before, torch.full_like(phones_before, trash)
    )

    def per_gap(values: torch.Tensor, index: torch.Tensor = gap_index):
        out = torch.zeros(batch, num_gaps, device=device, dtype=torch.float)
        return out.scatter_add_(1, index, values.float())

    # Two PAD tokens in a row: a real pause (pau), not interleaved padding.
    double_pad = torch.zeros_like(is_pad)
    double_pad[:, 1:] = is_pad[:, 1:] & is_pad[:, :-1]
    n_pause_sym = per_gap(classes == TOKEN_PAUSE)
    n_double_pad = per_gap(double_pad)
    n_boundary = per_gap(classes == TOKEN_BOUNDARY)

    durations = attn.sum(dim=2)[:, 0] * tok_valid  # [B, Tx]
    frames = per_gap(torch.where(is_phone, torch.zeros_like(durations), durations))

    # Silent frames, attributed to the gap of the token they are aligned to.
    frame_valid = (y_mask[:, 0] > 0) & (attn[:, 0].sum(dim=-1) > 0)
    energy = frame_log_energy(spec)[:, 0]
    loud = _loud_level(energy, frame_valid)
    silent_frame = frame_valid & (energy < (loud - silence_db / _DB_PER_NEPER)[:, None])
    frame_gap = gap_index.gather(1, attn[:, 0].argmax(dim=-1))
    frame_gap = torch.where(frame_valid, frame_gap, torch.full_like(frame_gap, trash))
    silent = per_gap(silent_frame, frame_gap)

    gap_ids = torch.arange(num_gaps, device=device).view(1, -1)
    interior = (gap_ids >= 1) & (gap_ids < n_phone)
    candidate = interior & ((n_pause_sym > 0) | (n_double_pad > 0))
    min_frames = max(1, int(min_pause_frames))
    present = silent >= min_frames
    absent = silent <= (min_frames - 1) // 2
    has_frames = frame_valid.any(dim=1, keepdim=True)
    labeled = (
        candidate & (present | absent) & (n_boundary == 0) & (frames > 0) & has_frames
    )
    return PauseTargets(
        gap_index=gap_index,
        candidate=candidate,
        labeled=labeled,
        present=present,
        frames=frames,
        silent=silent,
    )


def group_log_durations(
    log_durations: torch.Tensor, gap_index: torch.Tensor, num_gaps: int
) -> torch.Tensor:
    """``log(1 + sum(exp(log_durations)))`` over each gap's tokens, ``[B, G]``.

    Computed as a log-sum-exp with the ``1`` as an extra zero term, so large
    log durations do not overflow.
    """
    logw = log_durations[:, 0].float()
    batch = logw.size(0)
    peak = torch.zeros(batch, num_gaps, device=logw.device, dtype=logw.dtype)
    peak = peak.scatter_reduce(
        1, gap_index, logw.detach(), reduce="amax", include_self=True
    )
    total = torch.exp(-peak)
    total = total.scatter_add(1, gap_index, torch.exp(logw - peak.gather(1, gap_index)))
    return torch.log(total) + peak


def pause_loss(
    log_durations: torch.Tensor, x_mask: torch.Tensor, targets: PauseTargets
) -> torch.Tensor:
    """Balanced L1 of the log pause length over the labelled gaps.

    ``log_durations``: ``[B, 1, Tx]`` predicted log frames per token.
    """
    num_gaps = targets.candidate.size(1)
    logw = torch.where(
        x_mask > 0, log_durations.float(), torch.zeros_like(log_durations.float())
    )
    pred = group_log_durations(logw, targets.gap_index, num_gaps)
    error = (pred - torch.log1p(targets.frames)).abs()
    total = torch.zeros((), device=pred.device, dtype=pred.dtype)
    classes = torch.zeros((), device=pred.device, dtype=pred.dtype)
    for cls in (targets.present, ~targets.present):
        sel = targets.labeled & cls
        count = sel.sum()
        mean = torch.where(sel, error, torch.zeros_like(error)).sum() / count.clamp(
            min=1
        )
        total = total + mean
        classes = classes + (count > 0).to(pred.dtype)
    # Without labels both means are zeros that keep the graph.
    return total / classes.clamp(min=1)


class PauseLoss(nn.Module):
    """``--pause-loss``: candidates from the ids, teacher from spec + alignment.

    Holds the token classes as a non-persistent buffer: no parameters and
    no checkpoint keys.
    """

    def __init__(
        self,
        phoneme_id_map: dict,
        num_symbols: int,
        *,
        silence_db: float = DEFAULT_PAUSE_SILENCE_DB,
        min_pause_frames: int = 4,
    ):
        super().__init__()
        self.register_buffer(
            "token_classes",
            build_token_classes(phoneme_id_map, num_symbols),
            persistent=False,
        )
        self.silence_db = float(silence_db)
        self.min_pause_frames = int(min_pause_frames)
        self.last_stats: dict = {}

    def targets(self, phoneme_ids, x_mask, attn, spec, y_mask) -> PauseTargets:
        return pause_targets(
            phoneme_ids,
            x_mask,
            attn,
            spec,
            y_mask,
            self.token_classes,
            silence_db=self.silence_db,
            min_pause_frames=self.min_pause_frames,
        )

    def forward(self, phoneme_ids, x_mask, attn, spec, y_mask, log_durations):
        targets = self.targets(phoneme_ids, x_mask, attn, spec, y_mask)
        # Teacher rates of the batch, for checking the thresholds per corpus
        # (logged by the training step; tensors, so no host sync).
        labeled = targets.labeled.sum().float()
        self.last_stats = {
            "pause_labeled_frac": labeled / targets.candidate.sum().clamp(min=1),
            "pause_present_frac": (targets.labeled & targets.present).sum()
            / labeled.clamp(min=1),
        }
        return pause_loss(log_durations, x_mask, targets)
