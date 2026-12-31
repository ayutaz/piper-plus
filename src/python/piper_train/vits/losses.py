import logging

import torch
from librosa.filters import mel as librosa_mel_fn
from torch.nn import functional as F


_LOGGER = logging.getLogger(__name__)


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g, strict=False):
        for rl, gl in zip(dr, dg, strict=False):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))

    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs, strict=False):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        # Detached tensors, not .item(): reading each scale to the host was a GPU sync.
        r_losses.append(r_loss.detach())
        g_losses.append(g_loss.detach())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l_dg = torch.mean((1 - dg) ** 2)
        gen_losses.append(l_dg)
        loss += l_dg

    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """
    z_p, logs_q: [b, h, t_t]
    m_p, logs_p: [b, h, t_t]
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l_kl = kl / torch.sum(z_mask)
    return l_kl


def masked_l1_loss(pred, target, mask):
    """Mean absolute error over the frames where ``mask`` is 1.

    Computed in fp32 (like ``kl_loss``). A mask without any 1 gives 0, not
    0/0: a batch with no voiced frame must not produce NaN and make the
    non-finite check skip the whole batch.
    """
    mask = mask.float()
    err = (pred.float() - target.float()).abs() * mask
    return err.sum() / mask.sum().clamp(min=1.0)


def masked_bce_with_logits_loss(logits, target, mask):
    """Binary cross-entropy on logits over the frames where ``mask`` is 1."""
    mask = mask.float()
    bce = F.binary_cross_entropy_with_logits(
        logits.float(), target.float(), reduction="none"
    )
    return (bce * mask).sum() / mask.sum().clamp(min=1.0)


def speaker_consistency_loss(gen_embedding, ref_embedding):
    """Speaker Consistency Loss (SCL) — コサイン類似度ベースの話者一貫性損失

    Parameters
    ----------
    gen_embedding : torch.Tensor
        生成音声から抽出した話者埋め込み [B, D]
    ref_embedding : torch.Tensor
        参照音声の話者埋め込み [B, D]

    Returns
    -------
    torch.Tensor
        スカラー損失値 (範囲: 0-2, 0が完全一致)
    """
    # NaN/Infチェック: CAM++ ONNX出力が異常な場合は0を返す
    if torch.isnan(gen_embedding).any() or torch.isnan(ref_embedding).any():
        return torch.tensor(0.0, device=gen_embedding.device)
    return 1.0 - F.cosine_similarity(gen_embedding, ref_embedding, dim=-1).mean()


def dino_loss(student_emb, teacher_emb, center, tau_s=0.1, tau_t=0.07):
    """DINO自己蒸留損失 — 話者埋め込み空間の正則化

    Parameters
    ----------
    student_emb : torch.Tensor
        学生ネットワーク出力 [B, D]
    teacher_emb : torch.Tensor
        教師ネットワーク出力 [B, D] (通常は detach 済み)
    center : torch.Tensor
        EMA センター [D]
    tau_s : float
        学生温度パラメータ (default: 0.1)
    tau_t : float
        教師温度パラメータ (default: 0.07)

    Returns
    -------
    torch.Tensor
        スカラー損失値 (正の値、NaN/Inf 時は 0)
    """
    # NaN/Inf を入力段階で検出し、後段でロガーが原因を切り分けられるようにする。
    # PyTorch の clamp は NaN を素通しするため、上流から NaN が伝播してきた場合は
    # log_softmax → NaN → loss=0 マスクで「DINO が黙って機能停止する」状態に陥る。
    # 既知の現象 (multi-6lang スクラッチで step ~1249 から発生)。
    if not torch.isfinite(student_emb).all():
        _LOGGER.warning(
            "dino_loss: student_emb has non-finite values "
            "(NaN=%d, Inf=%d, total=%d). Returning 0.",
            int(torch.isnan(student_emb).sum().item()),
            int(torch.isinf(student_emb).sum().item()),
            student_emb.numel(),
        )
        return torch.tensor(0.0, device=student_emb.device)
    if not torch.isfinite(teacher_emb).all():
        _LOGGER.warning(
            "dino_loss: teacher_emb has non-finite values "
            "(NaN=%d, Inf=%d). Returning 0.",
            int(torch.isnan(teacher_emb).sum().item()),
            int(torch.isinf(teacher_emb).sum().item()),
        )
        return torch.tensor(0.0, device=student_emb.device)
    if not torch.isfinite(center).all():
        _LOGGER.warning("dino_loss: dino_center has non-finite values. Returning 0.")
        return torch.tensor(0.0, device=student_emb.device)

    # Clamp softmax inputs to prevent exp overflow (NaN fix #8)
    student_logits = (student_emb / tau_s).clamp(min=-50.0, max=50.0)
    teacher_logits = ((teacher_emb - center.to(teacher_emb.dtype)) / tau_t).clamp(
        min=-50.0, max=50.0
    )
    student_out = F.log_softmax(student_logits, dim=-1)
    teacher_out = F.softmax(teacher_logits, dim=-1)
    loss = -(teacher_out * student_out).sum(dim=-1).mean()
    # NaN防止: 損失が異常な場合は0を返す (上流チェックで漏れた数値発散の最終ガード)
    if torch.isnan(loss) or torch.isinf(loss):
        _LOGGER.warning(
            "dino_loss: post-softmax loss is non-finite "
            "(student_emb stats: min=%.3f max=%.3f, teacher_emb: min=%.3f max=%.3f). "
            "Returning 0.",
            float(student_emb.min()),
            float(student_emb.max()),
            float(teacher_emb.min()),
            float(teacher_emb.max()),
        )
        return torch.tensor(0.0, device=student_emb.device)
    return loss


# ---------------------------------------------------------------------------
# Pre-computed mel filterbank cache (keyed by (n_fft, n_mels, sr, fmin, fmax))
# ---------------------------------------------------------------------------
_mel_basis_cache: dict[tuple, torch.Tensor] = {}


def _get_mel_basis(
    n_fft: int = 1024,
    n_mels: int = 80,
    sample_rate: int = 22050,
    fmin: float = 0.0,
    fmax: float | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a mel filterbank matrix, caching across calls."""
    key = (n_fft, n_mels, sample_rate, fmin, fmax)
    if key not in _mel_basis_cache:
        fb = librosa_mel_fn(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        _mel_basis_cache[key] = torch.from_numpy(fb)
    basis = _mel_basis_cache[key]
    if device is not None:
        basis = basis.to(device=device, dtype=dtype)
    return basis


def mel_speaker_consistency_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    n_fft: int = 1024,
    n_mels: int = 80,
    hop_length: int = 256,
    win_length: int = 1024,
    sample_rate: int = 22050,
    mel_fmin: float = 0.0,
    mel_fmax: float | None = None,
) -> torch.Tensor:
    """Differentiable speaker consistency loss via mel spectrogram statistics.

    Compares per-band mean and standard-deviation of the mel spectrograms of
    generated audio (``y_hat``) and real audio (``y``) from the **same
    speaker**.  This captures speaker-specific spectral characteristics such as
    formant structure and spectral tilt without requiring a separate speaker
    encoder, and -- crucially -- the entire computation is differentiable so
    gradients flow back through the generator.

    Parameters
    ----------
    y_hat : Tensor [B, 1, T]
        Generated waveform (in the computation graph).
    y : Tensor [B, 1, T]
        Ground-truth waveform from the same speaker (detached).

    Returns
    -------
    loss : scalar Tensor
        L1 distance between per-band (mean, std) statistics.
    """
    # Squeeze to [B, T]
    if y_hat.dim() == 3:
        y_hat = y_hat.squeeze(1)
    if y.dim() == 3:
        y = y.squeeze(1)

    # cuFFT does not support BFloat16 / FP16, and a bf16 window / mel basis would
    # quantise the analysis itself. Under bf16-mixed autocast the generator output
    # arrives here in bf16, so the whole mel path runs in fp32 for half inputs.
    compute_dtype = (
        torch.float32 if y_hat.dtype in (torch.bfloat16, torch.float16) else y_hat.dtype
    )
    window = torch.hann_window(win_length, device=y_hat.device, dtype=compute_dtype)

    mel_basis = _get_mel_basis(
        n_fft=n_fft,
        n_mels=n_mels,
        sample_rate=sample_rate,
        fmin=mel_fmin,
        fmax=mel_fmax,
        device=y_hat.device,
        dtype=compute_dtype,
    )

    def _to_mel(wav: torch.Tensor) -> torch.Tensor:
        """wav [B, T] -> log-mel [B, n_mels, frames]"""
        wav = wav.to(compute_dtype)
        pad = (n_fft - hop_length) // 2
        wav = torch.nn.functional.pad(wav, (pad, pad), mode="reflect")
        stft = torch.stft(
            wav,
            n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=False,
            return_complex=True,
        )
        mag = stft.abs().clamp(min=1e-5)
        if torch.is_autocast_enabled(mag.device.type):
            # Autocast would run the filterbank matmul in bf16 even on fp32
            # inputs; keep it and the log in fp32 like the rest of the path.
            with torch.autocast(device_type=mag.device.type, enabled=False):
                mel = torch.matmul(mel_basis.to(mag.dtype), mag)
                return torch.log(mel.clamp(min=1e-5))
        mel = torch.matmul(mel_basis.to(mag.dtype), mag)
        log_mel = torch.log(mel.clamp(min=1e-5))
        return log_mel

    mel_hat = _to_mel(y_hat)
    mel_real = _to_mel(y.detach())

    mean_hat = mel_hat.mean(dim=-1)
    std_hat = mel_hat.std(dim=-1) + 1e-6
    mean_real = mel_real.mean(dim=-1)
    std_real = mel_real.std(dim=-1) + 1e-6

    loss = F.l1_loss(mean_hat, mean_real) + F.l1_loss(std_hat, std_real)
    return loss


# Smallest number of voiced frames for a pitch spread to be measured
# (--aux-pitch-spread, Issue #1449).
DEFAULT_MIN_SPREAD_FRAMES = 10


def masked_utterance_std(
    values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Population std of ``values`` over ``mask`` per utterance, and the count.

    ``values`` / ``mask``: ``[B, 1, T]``. Masked positions may hold anything
    (NaN included): they are replaced before any arithmetic. Returns ``[B]``
    tensors.
    """
    mask = mask.float()
    keep = mask > 0
    values = torch.where(keep, values.float(), torch.zeros_like(values.float()))
    count = mask.sum(dim=(1, 2))
    denom = count.clamp(min=1.0)
    mean = values.sum(dim=(1, 2)) / denom
    centred = torch.where(keep, values - mean.view(-1, 1, 1), torch.zeros_like(values))
    var = centred.pow(2).sum(dim=(1, 2)) / denom
    return (var + eps).sqrt(), count


def pitch_spread_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    voiced_mask: torch.Tensor,
    min_frames: int = DEFAULT_MIN_SPREAD_FRAMES,
) -> torch.Tensor:
    """Mean ``|std(pred) - std(target)|`` over utterances with enough voiced frames.

    ``pred`` / ``target`` / ``voiced_mask``: ``[B, 1, T]`` log F0 (same
    units) and the frames that are voiced, have F0 data and are not
    padding. Utterances with fewer than ``max(2, min_frames)`` such frames
    are left out; with none left the loss is a zero that keeps the graph.
    """
    pred_std, count = masked_utterance_std(pred, voiced_mask)
    with torch.no_grad():
        target_std, _ = masked_utterance_std(target, voiced_mask)
    enough = count >= max(2, int(min_frames))
    # No branch on the data (no host sync): with no utterance left the sum
    # is a zero that keeps the graph.
    diff = torch.where(
        enough, (pred_std - target_std).abs(), torch.zeros_like(pred_std)
    )
    return diff.sum() / enough.sum().clamp(min=1)
