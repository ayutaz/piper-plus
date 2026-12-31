import torch
import torch.utils.data
from librosa.filters import mel as librosa_mel_fn


MAX_WAV_VALUE = 32768.0


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    """
    PARAMS
    ------
    C: compression factor
    """
    return torch.log(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    """
    PARAMS
    ------
    C: compression factor used to compress
    """
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output


def spectral_de_normalize_torch(magnitudes):
    output = dynamic_range_decompression_torch(magnitudes)
    return output


mel_basis = {}
hann_window = {}


def spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=False):
    if torch.min(y) < -1.0:
        print("min value is ", torch.min(y))
    if torch.max(y) > 1.0:
        print("max value is ", torch.max(y))

    # cuFFT does not support BFloat16 / FP16 (2026-07 confirmed on A100 SXM4,
    # torch 2.11 + cu128). Under bf16-mixed autocast the generator output flows
    # here in bf16 and torch.stft raises `cuFFT doesn't support tensor of
    # type: BFloat16`. Upcast to fp32 for the STFT path; the mel filterbank
    # and log stay fp32 too (_linear_to_log_mel).
    if y.dtype in (torch.bfloat16, torch.float16):
        y = y.float()
    global hann_window  # noqa: PLW0602
    dtype_device = str(y.dtype) + "_" + str(y.device)
    wnsize_dtype_device = str(win_size) + "_" + dtype_device
    if wnsize_dtype_device not in hann_window:
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).type_as(y)

    y = torch.nn.functional.pad(
        y.unsqueeze(1),
        (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
        mode="reflect",
    )
    y = y.squeeze(1)

    spec = torch.view_as_real(
        torch.stft(
            y,
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=hann_window[wnsize_dtype_device],
            center=center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )

    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-6)

    return spec


def _linear_to_log_mel(mel_filter, spec):
    """Mel filterbank and log compression in fp32, even under autocast.

    Under bf16-mixed autocast ``torch.matmul`` would run in bf16 and the
    log-mel of silent frames would come out in steps of 1/16, so the mel loss
    would not see the mel fp32 training sees.
    """
    spec = spec.float()
    if torch.is_autocast_enabled(spec.device.type):
        with torch.autocast(device_type=spec.device.type, enabled=False):
            return spectral_normalize_torch(torch.matmul(mel_filter.float(), spec))
    return spectral_normalize_torch(torch.matmul(mel_filter.float(), spec))


def spec_to_mel_torch(spec, n_fft, num_mels, sampling_rate, fmin, fmax):
    global mel_basis  # noqa: PLW0602
    dtype_device = str(spec.dtype) + "_" + str(spec.device)
    fmax_dtype_device = str(fmax) + "_" + dtype_device
    if fmax_dtype_device not in mel_basis:
        mel = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        mel_basis[fmax_dtype_device] = torch.from_numpy(mel).type_as(spec)
    return _linear_to_log_mel(mel_basis[fmax_dtype_device], spec)


def mel_spectrogram_torch(
    y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False
):
    if torch.min(y) < -1.0:
        print("min value is ", torch.min(y))
    if torch.max(y) > 1.0:
        print("max value is ", torch.max(y))

    # cuFFT does not support BFloat16 / FP16 (see spectrogram_torch note).
    # Upcast for STFT; _linear_to_log_mel keeps the filterbank in fp32.
    if y.dtype in (torch.bfloat16, torch.float16):
        y = y.float()
    global mel_basis, hann_window  # noqa: PLW0602
    dtype_device = str(y.dtype) + "_" + str(y.device)
    fmax_dtype_device = str(fmax) + "_" + dtype_device
    wnsize_dtype_device = str(win_size) + "_" + dtype_device
    if fmax_dtype_device not in mel_basis:
        mel = librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax
        )
        mel_basis[fmax_dtype_device] = torch.from_numpy(mel).type_as(y)
    if wnsize_dtype_device not in hann_window:
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).type_as(y)

    y = torch.nn.functional.pad(
        y.unsqueeze(1),
        (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
        mode="reflect",
    )
    y = y.squeeze(1)
    spec = torch.view_as_real(
        torch.stft(
            y,
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=hann_window[wnsize_dtype_device],
            center=center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )

    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-6)

    return _linear_to_log_mel(mel_basis[fmax_dtype_device], spec)
