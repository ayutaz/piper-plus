"""MB-iSTFT-VITS2 decoder components: PQMF and MBiSTFTGenerator.

Implements the Multi-Band inverse STFT decoder from:
  Kawamura et al., "Lightweight and High-Fidelity End-to-End Text-to-Speech
  with Multi-Band Generation and Inverse Short-Time Fourier Transform",
  ICASSP 2023 (arXiv:2210.15975)
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import Conv1d, ConvTranspose1d, functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from .commons import init_weights
from .modules import ResBlock1, ResBlock2
from .stft_onnx import OnnxISTFT


LRELU_SLOPE = 0.1


class PQMF(nn.Module):
    """Pseudo Quadrature Mirror Filterbank (canonical near-perfect design).

    Decomposes a fullband signal into *subbands* equal-width sub-band signals
    (analysis) and reconstructs the fullband signal from sub-bands (synthesis).

    Coefficients follow the canonical cosine-modulated design (Nguyen 1994,
    "Near-perfect-reconstruction pseudo-QMF banks"; reference implementation:
    kan-bayashi/ParallelWaveGAN ``pqmf.py``). Round-trip reconstruction SNR is
    ~60 dB with the default Kaiser prototype — alias components of adjacent
    bands cancel in synthesis thanks to the ``±(-1)^k·π/4`` modulation phase.

    HISTORY (2026-08; root-cause analysis in docs/design/
    zero-shot-noise-root-cause-pqmf.md on the feat/zero-shot-v8-dataset-scaling
    research branch): the
    original implementation omitted the phase term, centred the modulation at
    ``subbands/2`` instead of ``taps/2``, and decimated band *k* at offset *k*
    (grouped-eye updown filter). Alias cancellation was broken (round-trip
    SNR 7-8 dB; band-edge tones down to -1.6 dB) and the resulting
    sub-band-loss target contamination is the root cause of the audible
    zero-shot "gabi-gabi" noise. All buffer SHAPES are unchanged, so legacy
    checkpoints restore their original (buggy) coefficients via state_dict
    and keep their trained behaviour; only newly-constructed banks get the
    canonical coefficients, unless a load asks for the switch explicitly
    (``--pqmf-bank canonical``, :func:`load_canonical_pqmf_`; issue #1444)
    and the decoder is retrained against it
    (``piper_train.tools.train_decoder_only``).

    All filter tensors are registered as buffers so that they follow the
    module's device automatically (no ``.cuda()`` hard-coding).
    """

    def __init__(
        self,
        subbands: int = 4,
        taps: int = 62,
        cutoff_ratio: float = 0.142,
        beta: float = 9.0,
    ):
        super().__init__()
        self.subbands = subbands
        self.taps = taps

        # --- Prototype lowpass filter: Kaiser-windowed sinc ---
        filter_length = taps + 1  # 63
        omega_c = np.pi * cutoff_ratio
        t = np.arange(-(taps // 2), taps // 2 + 1, dtype=np.float64)

        # sinc(omega_c * t / pi) * omega_c / pi  (normalised cutoff)
        with np.errstate(divide="ignore", invalid="ignore"):
            sinc = np.where(t == 0, omega_c / np.pi, np.sin(omega_c * t) / (np.pi * t))
        window = np.kaiser(filter_length, beta)
        prototype = sinc * window

        # --- Cosine-modulated analysis / synthesis filter banks ---
        # h_k[n] = 2h[n]·cos((2k+1)·π/(2M)·(n − taps/2) + (−1)^k·π/4)
        # g_k[n] = 2h[n]·cos((2k+1)·π/(2M)·(n − taps/2) − (−1)^k·π/4)
        # The ±(−1)^k·π/4 phase pair is what makes adjacent-band aliases
        # cancel on reconstruction — do NOT remove it.
        n = np.arange(filter_length, dtype=np.float64)
        analysis_filter = np.zeros((subbands, 1, filter_length), dtype=np.float64)
        synthesis_filter = np.zeros((subbands, 1, filter_length), dtype=np.float64)
        for k in range(subbands):
            arg = (2 * k + 1) * np.pi / (2 * subbands) * (n - taps / 2)
            phase = (-1) ** k * np.pi / 4
            analysis_filter[k, 0] = 2.0 * prototype * np.cos(arg + phase)
            synthesis_filter[k, 0] = 2.0 * prototype * np.cos(arg - phase)

        # Register as buffers (float32)
        self.register_buffer(
            "analysis_filter", torch.from_numpy(analysis_filter).float()
        )
        self.register_buffer(
            "synthesis_filter", torch.from_numpy(synthesis_filter).float()
        )

        # Up/down-sampling filter: every band decimates/interpolates at the
        # SAME polyphase offset (j=0). The previous grouped-eye construction
        # (band k sampled at offset k) skewed the bands against each other
        # and was part of the alias-cancellation breakage.
        updown = np.zeros((subbands, 1, subbands), dtype=np.float32)
        updown[:, 0, 0] = 1.0
        self.register_buffer("updown_filter", torch.from_numpy(updown))

        # Padding
        self.pad = nn.ConstantPad1d(taps // 2, 0.0)

    def analysis(self, x: torch.Tensor) -> torch.Tensor:
        """Decompose fullband signal into sub-band signals.

        Args:
            x: Fullband waveform ``[B, 1, T]``.

        Returns:
            Sub-band signals ``[B, subbands, T // subbands]``.
        """
        x = self.pad(x)  # [B, 1, T + taps]
        x = F.conv1d(x, self.analysis_filter)  # [B, subbands, T]
        # Polyphase downsampling: stride-decimate each subband independently
        # updown_filter: [subbands, 1, subbands] -- groups=subbands
        # Input x: [B, subbands, T] -> output: [B, subbands, T // subbands]
        x = F.conv1d(
            x,
            self.updown_filter,
            stride=self.subbands,
            groups=self.subbands,
        )
        return x

    def synthesis(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct fullband signal from sub-band signals.

        Args:
            x: Sub-band signals ``[B, subbands, T_sub]``.

        Returns:
            Fullband waveform ``[B, 1, T]`` where ``T = T_sub * subbands``.
        """
        # Upsample: insert zeros between samples
        # updown_filter: [subbands, 1, subbands] -- groups=subbands conv_transpose1d
        # Input x: [B, subbands, T_sub] -> output: [B, subbands, T_sub * subbands]
        x = F.conv_transpose1d(
            x,
            self.updown_filter * self.subbands,
            stride=self.subbands,
            groups=self.subbands,
        )
        x = self.pad(x)  # [B, subbands, T + taps]
        # Synthesis filter: (1, subbands, filter_length)
        x = F.conv1d(x, self.synthesis_filter.permute(1, 0, 2))  # [B, 1, T]
        return x


def legacy_pqmf_coefficients(
    subbands: int = 4,
    taps: int = 62,
    cutoff_ratio: float = 0.15,
    beta: float = 9.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reproduce the pre-2026-08 (buggy) PQMF coefficients.

    Returns ``(analysis_filter, synthesis_filter, updown_filter)`` with the
    same shapes as the :class:`PQMF` buffers. Every MB-iSTFT checkpoint
    trained before the fix restores these values through ``state_dict`` and
    keeps exporting them. The bugs (no ``(-1)^k·π/4`` phase, modulation
    centred at ``subbands/2``, cutoff 0.15, grouped-eye ``updown`` skew) are
    described in the :class:`PQMF` docstring.

    For identifying legacy models and for tests ONLY
    (``piper_train.tools.detect_pqmf_variant``, ``tests/test_pqmf.py``).
    Do NOT use it to build a new bank.
    """
    filter_length = taps + 1
    omega_c = np.pi * cutoff_ratio
    t = np.arange(-(taps // 2), taps // 2 + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(t == 0, omega_c / np.pi, np.sin(omega_c * t) / (np.pi * t))
    prototype = sinc * np.kaiser(filter_length, beta)
    analysis = np.zeros((subbands, 1, filter_length))
    n = np.arange(filter_length, dtype=np.float64)
    for k in range(subbands):
        analysis[k, 0] = (
            2.0
            * prototype
            * np.cos((2 * k + 1) * np.pi / (2 * subbands) * (n - subbands / 2))
        )
    synthesis = analysis[:, :, ::-1].copy()
    updown = np.eye(subbands, dtype=np.float32).reshape(subbands, 1, subbands)
    return (
        torch.from_numpy(analysis).float(),
        torch.from_numpy(synthesis).float(),
        torch.from_numpy(updown),
    )


# --- Which bank a model carries (issue #1444) ---------------------------------
#
# ``--pqmf-bank`` / hparam ``pqmf_bank``: "checkpoint" keeps whatever bank a
# load restores (the default), "canonical" replaces it with ``PQMF()``'s after
# the load. A switch is recorded under ``PQMF_BANK_RECORD_KEY`` in the
# checkpoint and ``PQMF_BANK_ONNX_METADATA_KEY`` in exported ONNX metadata;
# ``piper_train.tools.detect_pqmf_variant`` reports that record.
PQMF_BANK_OPTIONS = ("checkpoint", "canonical")
PQMF_BANK_RECORD_KEY = "pqmf_bank"
PQMF_BANK_ONNX_METADATA_KEY = "piper_plus.pqmf_bank"
PQMF_BANK_RECORD_SCHEMA = 1
_PQMF_BUFFERS = ("analysis_filter", "synthesis_filter", "updown_filter")


def canonical_pqmf_state(subbands: int = 4) -> dict[str, torch.Tensor]:
    """The canonical bank as a ``PQMF`` state dict (float32, CPU)."""
    return dict(PQMF(subbands=subbands).state_dict())


def identify_pqmf_bank(pqmf) -> str:
    """``"legacy"`` / ``"canonical"`` / ``"unknown"`` for a PQMF or its buffers.

    Accepts a :class:`PQMF` or a mapping with its three buffers. Unlike
    ``detect_pqmf_variant`` (which tolerates FP16 rounding of exported
    models), this compares the float32 buffers of a live model, so any other
    value is ``unknown``.
    """
    state = pqmf.state_dict() if isinstance(pqmf, nn.Module) else pqmf
    try:
        values = [
            state[name].detach().to("cpu", torch.float32) for name in _PQMF_BUFFERS
        ]
    except KeyError:
        return "unknown"
    subbands = int(values[0].shape[0])
    references = {
        "canonical": [canonical_pqmf_state(subbands)[n] for n in _PQMF_BUFFERS],
        "legacy": list(legacy_pqmf_coefficients(subbands=subbands)),
    }
    for bank, refs in references.items():
        if all(
            v.shape == r.shape and torch.allclose(v, r, rtol=0.0, atol=1e-6)
            for v, r in zip(values, refs, strict=True)
        ):
            return bank
    return "unknown"


def load_canonical_pqmf_(pqmf: "PQMF") -> None:
    """Overwrite ``pqmf``'s buffers in place with the canonical bank.

    In place, so every module sharing this PQMF (the decoder's synthesis and
    the sub-band loss target) changes together and the buffers keep their
    device and dtype.
    """
    canonical = canonical_pqmf_state(pqmf.subbands)
    with torch.no_grad():
        for name in _PQMF_BUFFERS:
            buffer = getattr(pqmf, name)
            buffer.copy_(canonical[name].to(buffer.device, buffer.dtype))


class MBiSTFTGenerator(nn.Module):
    """Multi-Band inverse STFT Generator.

    The sole VITS decoder. Generates fullband audio from latents via two
    transposed-convolution upsample stages followed by sub-band iSTFT and
    PQMF synthesis. Total upsample factor is
    ``upsample_rates(16x) * iSTFT_hop(4x) * PQMF_subbands(4x) = 256x``.
    """

    def __init__(
        self,
        initial_channel: int,
        resblock: str | None,
        resblock_kernel_sizes: tuple[int, ...],
        resblock_dilation_sizes: tuple[tuple[int, ...], ...],
        upsample_rates: tuple[int, ...] = (4, 4),
        upsample_initial_channel: int = 256,
        upsample_kernel_sizes: tuple[int, ...] = (16, 16),
        gin_channels: int = 0,
        n_fft: int = 16,
        hop_length: int = 4,
        subbands: int = 4,
        pqmf: "PQMF | None" = None,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.subbands = subbands
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.onnx_export_mode = False

        # --- conv_pre ---
        self.conv_pre = weight_norm(
            Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        )

        # --- ResBlock selection ---
        resblock_module = ResBlock1 if resblock == "1" else ResBlock2

        # --- Upsampling layers (2 stages: 4x, 4x = 16x total) ---
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(
            zip(upsample_rates, upsample_kernel_sizes, strict=False)
        ):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        # --- ResBlocks after each upsampling stage ---
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for _j, (k, d) in enumerate(
                zip(resblock_kernel_sizes, resblock_dilation_sizes, strict=False)
            ):
                self.resblocks.append(resblock_module(ch, k, d))

        # --- Sub-band convolution (no weight_norm) ---
        post_in_channels = upsample_initial_channel // (2 ** len(upsample_rates))
        self.subband_conv_post = Conv1d(
            post_in_channels, subbands * (n_fft + 2), 7, padding=3
        )

        # --- iSTFT ---
        self.istft = OnnxISTFT(n_fft=n_fft, hop_length=hop_length)

        # --- PQMF (shared instance or create new) ---
        self.pqmf = pqmf if pqmf is not None else PQMF(subbands=subbands)

        # --- Weight initialisation (ups only) ---
        self.ups.apply(init_weights)

        # --- Speaker conditioning (Multi-scale FiLM) ---
        # ``conv_pre`` 直後の Input-stage FiLM と各 upsample 段ごとの FiLM 層を
        # 持つことで、speaker 情報を decoder の各解像度に注入する。
        # 旧 Generator (HiFi-GAN) の Multi-scale FiLM 構造を MB-iSTFT に移植
        # (zero-shot multi-6lang スクラッチ学習で 32-true 数値安定性向上が目的)。
        self.gin_channels = gin_channels
        if gin_channels != 0:
            # Input-stage FiLM: 出力 channel を 2 倍 (scale + shift)
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel * 2, 1)

            # Multi-scale FiLM: 各 upsample 段の出力チャネルに対する scale + shift
            self.cond_layers = nn.ModuleList()
            for i in range(self.num_upsamples):
                ch_stage = upsample_initial_channel // (2 ** (i + 1))
                layer = nn.Conv1d(gin_channels, ch_stage * 2, 1)
                # Zero-init: scale_raw=0 → sigmoid(0)+0.5=1.0, shift=0
                # → 学習開始時 FiLM は identity、徐々に speaker 条件付けを獲得
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
                self.cond_layers.append(layer)

    @staticmethod
    def _apply_film(x: torch.Tensor, scale_shift: torch.Tensor) -> torch.Tensor:
        """FiLM (Feature-wise Linear Modulation) を適用する。

        ``scale_shift`` を channel 軸で 2 分割し、前半を scale_raw、後半を shift とする。
        ``scale = sigmoid(scale_raw) + 0.5`` で [0.5, 1.5] のレンジに制限し、
        ``x = x * scale + shift`` を計算する。
        sigmoid 中心 0.5 によりチャネル完全抑制 (=0) を起こさず安定。
        """
        scale_raw, shift = scale_shift.split(scale_shift.size(1) // 2, dim=1)
        scale = torch.sigmoid(scale_raw) + 0.5
        return x * scale + shift

    def forward(
        self, x: torch.Tensor, g: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Generate waveform from latent representation.

        Args:
            x: Latent ``[B, initial_channel, T_frames]``.
            g: Speaker embedding ``[B, gin_channels, 1]`` (optional).

        Returns:
            If ``onnx_export_mode`` is False (training):
                ``(fullband, subbands)`` where fullband is ``[B, 1, T]``
                and subbands is ``[B, subbands, T_sub]``.
            If ``onnx_export_mode`` is True (ONNX inference):
                ``fullband`` only ``[B, 1, T]``.
        """
        x = self.conv_pre(x)
        if g is not None and self.gin_channels != 0:
            # Input-stage FiLM (scale + shift) — 旧加算のみから FiLM へ強化
            x = self._apply_film(x, self.cond(g))

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)
            xs = None
            for j, resblock in enumerate(self.resblocks):
                index = j - (i * self.num_kernels)
                if index == 0:
                    xs = resblock(x)
                elif (index > 0) and (index < self.num_kernels):
                    xs = xs + resblock(x)
            x = xs / self.num_kernels
            # Multi-scale FiLM: 各 upsample 段の出力に speaker 条件付けを注入
            if g is not None and self.gin_channels != 0:
                x = self._apply_film(x, self.cond_layers[i](g))

        x = F.leaky_relu(x, LRELU_SLOPE)
        # The spectral tail runs in fp32 even under bf16-mixed autocast. In
        # bf16 its log-magnitudes and phases are too coarse to render silence:
        # the mel loss on silent frames cannot go down and its gradient into
        # the latent there is mostly rounding, so in a fine-tune the posterior
        # and the text encoder drift and the frozen duration predictor shortens
        # pauses to about 0.2x of the recording. The conv stack above keeps
        # autocast (where bf16-mixed saves its time). Without autocast (fp32
        # training, ONNX export) nothing changes.
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            with torch.autocast(device_type=device_type, enabled=False):
                fullband, subbands_signal = self._spectral_tail(x.float())
        else:
            fullband, subbands_signal = self._spectral_tail(x)

        if self.onnx_export_mode:
            return fullband
        return fullband, subbands_signal

    def _spectral_tail(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Conv-stack features -> ``(fullband, subbands)`` via iSTFT and PQMF."""
        x = self.subband_conv_post(x)  # [B, subbands * (n_fft + 2), T_frames]

        B = x.size(0)
        T_frames = x.size(-1)
        n_half = self.n_fft // 2 + 1  # 9

        # Reshape: [B, subbands, n_fft+2, T_frames]
        x = x.reshape(B, self.subbands, self.n_fft + 2, T_frames)

        # Magnitude (positive via exp) and phase (bounded to [-pi, pi] via sin)
        mag = torch.exp(x[:, :, :n_half, :])  # [B, subbands, 9, T_frames]
        phase = torch.sin(x[:, :, n_half:, :]) * math.pi  # [B, subbands, 9, T_frames]

        # Flatten subbands into batch for iSTFT (expects [B, n_fft//2+1, T])
        mag = mag.reshape(B * self.subbands, n_half, T_frames)
        phase = phase.reshape(B * self.subbands, n_half, T_frames)
        sub_wav = self.istft(mag, phase)  # [B*subbands, 1, T_sub_raw]
        subbands_signal = sub_wav.reshape(
            B, self.subbands, -1
        )  # [B, subbands, T_sub_raw]

        # Trim iSTFT output to expected length.
        # conv_transpose1d produces (T-1)*stride + kernel extra samples;
        # trim to T_frames * hop_length so PQMF synthesis yields exact segment_size.
        expected_sub_T = T_frames * self.hop_length
        subbands_signal = subbands_signal[..., :expected_sub_T]  # [B, subbands, T_sub]

        # PQMF synthesis: [B, subbands, T_sub] -> [B, 1, T]
        fullband = self.pqmf.synthesis(subbands_signal)

        return fullband, subbands_signal

    def remove_weight_norm(self):
        """Remove weight normalization from conv_pre and all upsampling layers.

        Called before ONNX export. ``subband_conv_post`` is excluded
        (no weight_norm was applied to it).
        """
        print("Removing weight norm...")
        remove_weight_norm(self.conv_pre)
        for l in self.ups:  # noqa: E741
            remove_weight_norm(l)
        for l in self.resblocks:  # noqa: E741
            l.remove_weight_norm()
