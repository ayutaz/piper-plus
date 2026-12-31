"""Measure the ONNX size, parameters, CPU latency and memory of model variants.

Issue #1451 compares lighter decoders and acoustic models against the current
one before any of them is trained. Size, speed and memory do not depend on
the trained values, so each variant is built from the dev ``SynthesizerTrn``
with random weights (fixed seed), exported through the same function as
``piper_train.export_onnx`` (same inputs, outputs and operators, FP16 on), and
timed with ONNX Runtime on the CPU with the session options of the runtimes
(``ort_utils.create_session_options``).

Random weights would give random phoneme durations, and the output length
drives most of the cost. The duration predictor is therefore set so that
every phoneme gets ``--frames-per-phoneme`` frames (7 frames = 81 ms at
22050 Hz / hop 256, about the pace of read speech); only weights change, the
graph is the shipped one. The report records the output length of each run.

Variants are named in ``VARIANTS``; ``a+b`` composes them. The full-band
iSTFT decoder (``fullband-*``) is a cost-only prototype after the research
branch (zero-shot decoder P1 design, D5); it is not wired into training.

Usage::

    uv run --no-sync python -m piper_train.tools.measure_variant_cost \\
        --out-dir variant-cost \\
        --variants baseline,flow-3,dec-nfft32+flow-3,fullband-256+flow-2

Writes ``<out-dir>/<variant>.onnx``, ``report.json`` and ``report.md``.

``--extra-onnx NAME=PATH`` also times an existing model of any kind of
``docs/spec/onnx-io-signature.toml`` (the legacy 256-wide embedding with its
mask, ``sid``, ...). Like the runtimes, it is fed only the inputs its graph
declares (``ort_utils.build_conditioning_feed``), with the embedding width
resolved when it loads (the graph's static width, else config.json's
``speaker_embedding_dim``). config.json is the one the runtimes would load:
``<PATH>.json``, else ``config.json`` beside it. The phoneme ids are shared
by every model and stay below the smallest ``num_symbols``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..vits.stft_onnx import OnnxISTFT


SAMPLE_RATE = 22050
HOP_LENGTH = 256
DEFAULT_SCALES = (0.667, 1.0, 0.8)
DEFAULT_VARIANTS = "baseline,flow-3,dec-nfft32+flow-3,fullband-256+flow-2"
# Inputs this tool can feed: the phoneme side (the same for every model) and
# the conditioning a graph may declare (build_conditioning_feed).
PHONEME_INPUTS = ("input", "input_lengths", "scales", "prosody_features")
CONDITIONING_INPUTS = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")
# Width of the zero-shot exports (CAM++); only used to keep the phoneme ids of
# earlier reports (make_feeds).
_ZERO_SHOT_EMBEDDING_DIM = 192

# SynthesizerTrn as training builds it today for the 6-language zero-shot
# base (``__main__.py`` --quality medium; VitsModel defaults; num_symbols 173,
# 571 speakers, 6 languages, gin_channels 512 for multi-speaker).
BASE_HPARAMS: dict = {
    "n_vocab": 173,
    "spec_channels": 1024 // 2 + 1,
    "segment_size": 8192 // HOP_LENGTH,
    "inter_channels": 192,
    "hidden_channels": 192,
    "filter_channels": 768,
    "n_heads": 2,
    "n_layers": 6,
    "kernel_size": 3,
    "p_dropout": 0.1,
    "resblock": "2",
    "resblock_kernel_sizes": (3, 5, 7),
    "resblock_dilation_sizes": ((1, 2), (2, 6), (3, 12)),
    "upsample_rates": (4, 4),
    "upsample_initial_channel": 256,
    "upsample_kernel_sizes": (16, 16),
    "n_speakers": 571,
    "n_languages": 6,
    "gin_channels": 512,
    "use_sdp": True,
    "prosody_dim": 16,
}


# ---------------------------------------------------------------------------
# Full-band iSTFT prototype (cost only)
# ---------------------------------------------------------------------------


class _ConvNeXtBlock(nn.Module):
    """Vocos ConvNeXt block with a per-utterance speaker scale/shift."""

    def __init__(self, dim: int, intermediate_dim: int, gin_channels: int):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))
        self.cond = nn.Linear(gin_channels, dim * 2) if gin_channels else None

    def forward(self, x: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
        h = self.norm(self.dwconv(x).transpose(1, 2))  # [B, T, C]
        if self.cond is not None and g is not None:
            scale, shift = self.cond(g.transpose(1, 2)).chunk(2, dim=-1)
            h = h * (1 + scale) + shift
        h = self.pwconv2(nn.functional.gelu(self.pwconv1(h)))
        return x + (self.gamma * h).transpose(1, 2)


class FullbandISTFTDecoder(nn.Module):
    """ConvNeXt backbone at the latent frame rate + one full-band iSTFT.

    Same interface as ``MBiSTFTGenerator`` (``dec(z, g=g)`` -> ``[B, 1, T]``
    in export mode). Only for measuring cost; never trained here.
    """

    def __init__(
        self,
        in_channels: int,
        dim: int = 256,
        num_blocks: int = 8,
        n_fft: int = 1024,
        hop_length: int = HOP_LENGTH,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.onnx_export_mode = False
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.embed = nn.Conv1d(in_channels, dim, kernel_size=7, padding=3)
        self.blocks = nn.ModuleList(
            [_ConvNeXtBlock(dim, dim * 3, gin_channels) for _ in range(num_blocks)]
        )
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, n_fft + 2)
        self.istft = OnnxISTFT(n_fft=n_fft, hop_length=hop_length)

    def forward(self, x: torch.Tensor, g: torch.Tensor | None = None):
        frames = x.size(-1)
        h = self.embed(x)
        for block in self.blocks:
            h = block(h, g)
        h = self.head(self.final_norm(h.transpose(1, 2))).transpose(1, 2)
        half = self.n_fft // 2 + 1
        wav = self.istft(torch.exp(h[:, :half].clamp(max=6.0)), h[:, half:])
        start = (self.n_fft - self.hop_length) // 2
        wav = wav[..., start : start + frames * self.hop_length]
        return wav if self.onnx_export_mode else (wav, None)

    def remove_weight_norm(self) -> None:
        """No weight norm here; the export path calls this unconditionally."""


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantSpec:
    """``model``: SynthesizerTrn kwargs; ``decoder``: extra MBiSTFTGenerator
    kwargs (rebuilds ``dec``); ``flow``: ResidualCouplingBlock kwargs
    (rebuilds ``flow``); ``fullband``: FullbandISTFTDecoder kwargs (replaces
    ``dec``)."""

    description: str
    model: dict = field(default_factory=dict)
    decoder: dict = field(default_factory=dict)
    flow: dict = field(default_factory=dict)
    fullband: dict | None = None


VARIANTS: dict[str, VariantSpec] = {
    "baseline": VariantSpec(
        "dev の今の構成 (MB-iSTFT n_fft 16・4 帯域・幅 256、flow 4 段・幅 192、"
        "text encoder 6 層)"
    ),
    "dec-nfft32": VariantSpec(
        "decoder: 帯域ごとの iSTFT n_fft 16 → 32", decoder={"n_fft": 32}
    ),
    "dec-nfft64": VariantSpec(
        "decoder: 帯域ごとの iSTFT n_fft 16 → 64", decoder={"n_fft": 64}
    ),
    "dec-ch192": VariantSpec(
        "decoder: 幅 256 → 192", model={"upsample_initial_channel": 192}
    ),
    "dec-ch384": VariantSpec(
        "decoder: 幅 256 → 384", model={"upsample_initial_channel": 384}
    ),
    "dec-rb2": VariantSpec(
        "decoder: resblock 3 種 → 2 種 (kernel 3・5)",
        model={
            "resblock_kernel_sizes": (3, 5),
            "resblock_dilation_sizes": ((1, 2), (2, 6)),
        },
    ),
    "fullband-256": VariantSpec(
        "decoder: 全帯域 iSTFT (ConvNeXt dim 256 × 8、n_fft 1024) の試作",
        fullband={"dim": 256, "num_blocks": 8},
    ),
    "fullband-192": VariantSpec(
        "decoder: 全帯域 iSTFT (ConvNeXt dim 192 × 6、n_fft 1024) の試作",
        fullband={"dim": 192, "num_blocks": 6},
    ),
    "flow-3": VariantSpec("flow: 段数 4 → 3", flow={"n_flows": 3}),
    "flow-2": VariantSpec("flow: 段数 4 → 2", flow={"n_flows": 2}),
    "flow-h128": VariantSpec("flow: 幅 192 → 128", flow={"hidden_channels": 128}),
    "flow-2-h128": VariantSpec(
        "flow: 段数 4 → 2、幅 192 → 128",
        flow={"n_flows": 2, "hidden_channels": 128},
    ),
    "enc-4": VariantSpec("text encoder: 6 層 → 4 層", model={"n_layers": 4}),
}


def resolve_variant(name: str) -> VariantSpec:
    """``a+b`` composes variants; later parts win on the same key."""
    parts = []
    for part in name.split("+"):
        if part not in VARIANTS:
            raise KeyError(part)
        parts.append(VARIANTS[part])
    model: dict = {}
    decoder: dict = {}
    flow: dict = {}
    fullband = None
    for part in parts:
        model.update(part.model)
        decoder.update(part.decoder)
        flow.update(part.flow)
        if part.fullband is not None:
            fullband = dict(part.fullband)
    return VariantSpec(
        " + ".join(p.description for p in parts), model, decoder, flow, fullband
    )


def build_variant(
    spec: VariantSpec, *, seed: int, base: dict | None = None
) -> nn.Module:
    """SynthesizerTrn for ``spec`` with random weights drawn from ``seed``."""
    from ..vits.mb_istft import MBiSTFTGenerator  # noqa: PLC0415
    from ..vits.models import (  # noqa: PLC0415
        ResidualCouplingBlock,
        SynthesizerTrn,
    )

    hp = {**BASE_HPARAMS, **(base or {}), **spec.model}
    torch.manual_seed(seed)
    model = SynthesizerTrn(**hp)
    if spec.decoder:
        model.dec = MBiSTFTGenerator(
            initial_channel=hp["inter_channels"],
            resblock=hp["resblock"],
            resblock_kernel_sizes=hp["resblock_kernel_sizes"],
            resblock_dilation_sizes=hp["resblock_dilation_sizes"],
            upsample_rates=hp["upsample_rates"],
            upsample_initial_channel=hp["upsample_initial_channel"],
            upsample_kernel_sizes=hp["upsample_kernel_sizes"],
            gin_channels=hp["gin_channels"],
            **spec.decoder,
        )
    if spec.fullband is not None:
        model.dec = FullbandISTFTDecoder(
            hp["inter_channels"], gin_channels=hp["gin_channels"], **spec.fullband
        )
    if spec.flow:
        flow = model.flow
        args = {
            "channels": flow.channels,
            "hidden_channels": flow.hidden_channels,
            "kernel_size": flow.kernel_size,
            "dilation_rate": flow.dilation_rate,
            "n_layers": flow.n_layers,
            "n_flows": flow.n_flows,
            "gin_channels": flow.gin_channels,
            **spec.flow,
        }
        model.flow = ResidualCouplingBlock(**args)
    return model


# The last transform of the stochastic duration predictor in reverse is an
# ElementwiseAffine: logw = (z - m) * exp(-logs). With logs = 10 the input z
# is scaled by 4.5e-5, so logw is the constant -m * exp(-10). |m| stays below
# the FP16 maximum (65504) up to 15 frames.
_PIN_LOGS = 10.0
MAX_FRAMES_PER_PHONEME = 15


def pin_durations(model_g: nn.Module, frames_per_phoneme: int) -> None:
    """Make every phoneme last ``frames_per_phoneme`` frames (weights only)."""
    from ..vits.models import (  # noqa: PLC0415
        DurationPredictor,
        StochasticDurationPredictor,
    )

    if not 1 <= frames_per_phoneme <= MAX_FRAMES_PER_PHONEME:
        raise ValueError(
            f"frames_per_phoneme must be 1..{MAX_FRAMES_PER_PHONEME}, "
            f"got {frames_per_phoneme}"
        )
    # ceil(exp(logw)) == frames_per_phoneme with margin on both sides.
    logw = math.log(frames_per_phoneme - 0.5)
    dp = model_g.dp
    with torch.no_grad():
        if isinstance(dp, StochasticDurationPredictor):
            affine = dp.flows[0]
            affine.logs.fill_(_PIN_LOGS)
            affine.m.fill_(-logw * math.exp(_PIN_LOGS))
        elif isinstance(dp, DurationPredictor):
            dp.proj.weight.zero_()
            dp.proj.bias.fill_(logw)
        else:
            raise TypeError(f"unknown duration predictor {type(dp).__name__}")


def count_parameters(model_g: nn.Module) -> dict[str, int]:
    """Parameters per top-level part; ``shipped_total`` leaves out enc_q."""
    counts = {
        name: sum(p.numel() for p in child.parameters())
        for name, child in model_g.named_children()
    }
    counts["shipped_total"] = sum(v for k, v in counts.items() if k != "enc_q")
    return counts


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_variant(model_g: nn.Module, out_fp16: Path, *, seed: int) -> dict:
    """Export like ``export_onnx.main`` (stochastic, FP16); returns file facts.

    Consumes ``model_g`` (weight norm removed, ``forward`` replaced).
    """
    import onnx  # noqa: PLC0415

    from ..export_onnx import (  # noqa: PLC0415
        OPSET_VERSION,
        export_generator_graph,
        set_export_mode,
    )
    from .convert_fp16 import convert_fp16  # noqa: PLC0415

    set_export_mode(model_g, True)
    model_g.eval()
    with torch.no_grad():
        model_g.dec.remove_weight_norm()
    out_fp16.parent.mkdir(parents=True, exist_ok=True)
    fp32 = out_fp16.with_suffix(".fp32.onnx")
    torch.manual_seed(seed)
    export_generator_graph(
        model_g,
        fp32,
        stochastic=True,
        use_zero_shot=model_g.n_speakers > 1 and hasattr(model_g, "spk_proj"),
    )
    fp32_bytes = fp32.stat().st_size
    convert_fp16(fp32, out_fp16)
    fp32.unlink()
    graph = onnx.load(str(out_fp16))
    nonstandard = sorted(
        {
            f"{node.domain}::{node.op_type}"
            for node in graph.graph.node
            if node.domain not in ("", "ai.onnx")
        }
    )
    return {
        "onnx_fp16_bytes": out_fp16.stat().st_size,
        "onnx_fp32_bytes": fp32_bytes,
        "opset": OPSET_VERSION,
        "op_types": len({node.op_type for node in graph.graph.node}),
        "nonstandard_ops": nonstandard,
    }


# ---------------------------------------------------------------------------
# Inputs, timing, memory
# ---------------------------------------------------------------------------


def make_feeds(
    lengths: list[int],
    *,
    seed: int,
    n_vocab: int,
    scales: tuple[float, float, float] = DEFAULT_SCALES,
) -> dict[str, dict[str, np.ndarray]]:
    """The phoneme-side inputs (``PHONEME_INPUTS``) per phoneme count.

    The same for every model; :func:`feed_for_session` keeps the ones a
    graph declares and adds the conditioning it declares.
    """
    rng = np.random.default_rng(seed)
    # The speaker embedding was the first draw of this generator; it now has
    # its own (speaker_embedding_for). Skipping it keeps the phoneme ids.
    rng.standard_normal(_ZERO_SHOT_EMBEDDING_DIM)
    feeds = {}
    for n in lengths:
        feeds[f"{n}ph"] = {
            "input": rng.integers(1, n_vocab, size=(1, n), dtype=np.int64),
            "input_lengths": np.asarray([n], dtype=np.int64),
            "scales": np.asarray(scales, dtype=np.float32),
            "prosody_features": np.zeros((1, n, 3), dtype=np.int64),
        }
    return feeds


def speaker_embedding_for(seed: int, width: int) -> np.ndarray:
    """A unit-norm embedding of ``width`` values drawn from ``seed``."""
    embedding = np.random.default_rng(seed).standard_normal(width).astype(np.float32)
    return embedding / np.linalg.norm(embedding)


def find_config(path: Path) -> Path | None:
    """config.json the runtimes load with ``path``: ``<path>.json``, else
    ``config.json`` beside it; ``None`` when neither is a file."""
    for candidate in (Path(f"{path}.json"), path.parent / "config.json"):
        if candidate.is_file():
            return candidate
    return None


def feed_for_session(
    session,
    phoneme_feed: dict[str, np.ndarray],
    *,
    seed: int,
    speaker_embedding_dim: int | None,
) -> dict[str, np.ndarray]:
    """Exactly the inputs ``session`` declares (onnx-io-signature.toml
    ``[runtime_feed]``).

    The phoneme side comes from ``phoneme_feed``; ``sid`` / ``lid`` are 0,
    ``speaker_embedding`` is :func:`speaker_embedding_for` at
    ``speaker_embedding_dim`` (resolved when the model was loaded) and the
    mask, when declared, is 1 (the embedding is used). An input outside
    ``PHONEME_INPUTS`` / ``CONDITIONING_INPUTS`` raises ``ValueError``.
    """
    from ..ort_utils import (  # noqa: PLC0415
        build_conditioning_feed,
        declared_input_names,
    )

    names = declared_input_names(session)
    unknown = sorted(names - {*PHONEME_INPUTS, *CONDITIONING_INPUTS})
    if unknown:
        raise ValueError(
            f"the model declares inputs this tool cannot feed: {unknown} "
            f"(known: {[*PHONEME_INPUTS, *CONDITIONING_INPUTS]})"
        )
    feed = {name: phoneme_feed[name] for name in PHONEME_INPUTS if name in names}
    embedding = (
        None
        if speaker_embedding_dim is None
        else speaker_embedding_for(seed, speaker_embedding_dim)
    )
    feed.update(
        build_conditioning_feed(
            session,
            language_id=0,
            speaker_embedding=embedding,
            speaker_embedding_dim=speaker_embedding_dim,
        )
    )
    return feed


def build_model_feeds(
    paths: dict[str, Path],
    feeds: dict[str, dict],
    *,
    seed: int,
    configs: dict[str, dict | None] | None = None,
) -> dict[str, dict]:
    """Per model: ``feeds`` (label -> the feed its graph declares) and the
    ``speaker_embedding_dim`` resolved from the graph and ``configs[name]``.

    A model that cannot be fed raises ``ValueError`` naming it.
    """
    from ..ort_utils import (  # noqa: PLC0415
        onnxruntime,
        resolve_session_speaker_embedding_dim,
    )

    configs = configs or {}
    result = {}
    for name, path in paths.items():
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        try:
            dim = resolve_session_speaker_embedding_dim(session, configs.get(name))
            per_label = {
                label: feed_for_session(
                    session, feed, seed=seed, speaker_embedding_dim=dim
                )
                for label, feed in feeds.items()
            }
        except ValueError as exc:
            raise ValueError(f"{name} ({path}): {exc}") from None
        result[name] = {"feeds": per_label, "speaker_embedding_dim": dim}
        del session
    return result


def describe_feed(feed: dict[str, np.ndarray]) -> dict:
    """``{input: {"dtype", "shape"}}`` of one feed, for the report."""
    return {
        name: {"dtype": str(value.dtype), "shape": list(value.shape)}
        for name, value in feed.items()
    }


def summarize(seconds: list[float]) -> dict:
    ms = sorted(s * 1000.0 for s in seconds)
    return {
        "runs": len(ms),
        "p50_ms": statistics.median(ms),
        "p95_ms": ms[max(0, math.ceil(0.95 * len(ms)) - 1)],
        "mean_ms": statistics.fmean(ms),
        "min_ms": ms[0],
    }


def bench(
    paths: dict[str, Path],
    feeds: dict[str, dict[str, dict]],
    *,
    threads: int | None,
    warmup: int,
    runs: int,
) -> dict:
    """Round-robin timing, so that drift of the machine hits every model alike.

    ``feeds[name][label]`` is the feed of model ``name`` (build_model_feeds).
    """
    from ..ort_utils import create_session_options, onnxruntime  # noqa: PLC0415

    sessions = {}
    opts = None
    for name, path in paths.items():
        opts = create_session_options(intra_op_threads=threads)
        sessions[name] = onnxruntime.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
    labels = list(next(iter(feeds.values())))
    model_feeds = {
        (name, label): feeds[name][label] for name in sessions for label in labels
    }
    samples_out = {}
    for (name, label), feed in model_feeds.items():
        out = None
        for _ in range(max(1, warmup)):
            out = sessions[name].run(["output"], feed)[0]
        samples_out[(name, label)] = int(out.shape[-1])
    samples: dict = {key: [] for key in model_feeds}
    order = list(sessions)
    for r in range(runs):
        for name in order[r % len(order) :] + order[: r % len(order)]:
            for label in labels:
                feed = model_feeds[(name, label)]
                t0 = time.perf_counter()
                sessions[name].run(["output"], feed)
                samples[(name, label)].append(time.perf_counter() - t0)
    result: dict = {}
    for name in sessions:
        result[name] = {}
        for label in labels:
            feed = model_feeds[(name, label)]
            stats = summarize(samples[(name, label)])
            n_out = samples_out[(name, label)]
            audio_s = n_out / SAMPLE_RATE
            result[name][label] = {
                "phonemes": int(feed["input"].shape[1]),
                "samples_out": n_out,
                "audio_seconds": audio_s,
                **stats,
                "rtf": stats["p50_ms"] / 1000.0 / audio_s if audio_s else None,
            }
    return {
        "intra_op_threads": opts.intra_op_num_threads if opts else None,
        "inter_op_threads": opts.inter_op_num_threads if opts else None,
        "variants": result,
    }


# Runs in a fresh interpreter, so each model's memory is measured alone. It
# loads ort_utils as a submodule of a stand-in package: importing piper_train
# would pull in torch and dwarf the numbers being measured.
_MEMORY_PROBE = r"""
import ctypes, importlib, json, sys, types

def peak():
    # (high-water mark, current) resident bytes of this process.
    if sys.platform == "win32":
        class C(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (n, ctypes.c_size_t) for n in ("peak_wset", "wset", "qpp", "qp",
                "qnpp", "qnp", "pagefile", "peak_pagefile")]
        c = C(); c.cb = ctypes.sizeof(C)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.WinDLL("psapi").GetProcessMemoryInfo(
            ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return c.peak_wset, c.wset
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    high = rss if sys.platform == "darwin" else rss * 1024
    if sys.platform == "darwin":
        import os, subprocess
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, check=True).stdout
        return high, int(out.split()[0]) * 1024
    import os
    with open("/proc/self/statm") as f:
        return high, int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

pkg_dir, onnx_path, npz_path, threads, warmup, runs = sys.argv[1:7]
pkg = types.ModuleType("_piper_ort"); pkg.__path__ = [pkg_dir]
sys.modules["_piper_ort"] = pkg
ort_utils = importlib.import_module("_piper_ort.ort_utils")
import numpy as np
data = np.load(npz_path)
feeds = {}
for key in data.files:
    i, name = key.split(":", 1)
    feeds.setdefault(i, {})[name] = data[key]
before_high, before = peak()
sess = ort_utils.onnxruntime.InferenceSession(
    onnx_path, ort_utils.create_session_options(intra_op_threads=int(threads)),
    providers=["CPUExecutionProvider"])
loaded_high, loaded = peak()
names = [i.name for i in sess.get_inputs()]
for feed in feeds.values():
    feed = {n: feed[n] for n in names}
    for _ in range(int(warmup) + int(runs)):
        sess.run(None, feed)
high, now = peak()
print(json.dumps({"before_high": before_high, "before": before,
                  "loaded_high": loaded_high, "loaded": loaded,
                  "peak": high, "after": now,
                  "torch_loaded": "torch" in sys.modules}))
"""


def _growth(sample: dict, high_key: str, now_key: str) -> int:
    """Growth since ``before``: the larger of the high-water mark's growth and
    the current resident size's growth (see ``measure_memory``)."""
    return max(
        sample[high_key] - sample["before_high"],
        sample[now_key] - sample["before"],
        0,
    )


def measure_memory(
    path: Path,
    feeds: dict[str, dict],
    *,
    threads: int,
    warmup: int,
    runs: int,
    repeats: int,
) -> dict:
    """Peak memory of fresh processes that load ``path`` and run ``feeds``
    (label -> the feed the model declares, build_model_feeds).

    ``model_delta_bytes`` is the growth from just before the session is
    created to the end of inference: what the model adds to a host process.

    The high-water mark alone undercounts it: importing onnxruntime and
    numpy can raise the mark above anything a small model reaches, and
    then the mark does not move at all (0 on Linux CI). The growth of the
    mark and the growth of the current resident size are both no larger
    than the true growth, so the larger of the two is used.
    """
    from .. import ort_utils  # noqa: PLC0415

    pkg_dir = str(Path(ort_utils.__file__).parent)
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "feeds.npz"
        arrays = {
            f"{i}:{k}": v for i, f in enumerate(feeds.values()) for k, v in f.items()
        }
        np.savez(npz, **arrays)
        samples = []
        for _ in range(repeats):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _MEMORY_PROBE,
                    pkg_dir,
                    str(path),
                    str(npz),
                    str(threads),
                    str(warmup),
                    str(runs),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            samples.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    deltas = [_growth(s, "peak", "after") for s in samples]
    return {
        "repeats": repeats,
        "peak_bytes": int(statistics.median(s["peak"] for s in samples)),
        "model_delta_bytes": int(statistics.median(deltas)),
        "load_delta_bytes": int(
            statistics.median(_growth(s, "loaded_high", "loaded") for s in samples)
        ),
        "model_delta_range_bytes": int(max(deltas) - min(deltas)),
        "torch_loaded": any(s["torch_loaded"] for s in samples),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _ratio(value: float | None, ref: float | None) -> str:
    if value is None or not ref:
        return "—"
    return f"{value / ref - 1:+.1%}"


def _mega(n: int | None) -> str:
    return "—" if n is None else f"{n / 1e6:.2f}"


def render_markdown(report: dict) -> str:
    """Summary table, per-length table and the measuring conditions."""
    variants = report["variants"]
    ref = variants.get(report["reference"], {})
    labels = list(next(iter(variants.values()))["latency"])

    def total(v: dict, key: str) -> float:
        return sum(v["latency"][label][key] for label in labels)

    def mem(v: dict) -> int | None:
        return v.get("memory", {}).get("model_delta_bytes")

    lines = [
        "# 変種の大きさ・速さ・メモリ (ランダムな重み)",
        "",
        (
            f"基準: `{report['reference']}`。速さは各文長の p50 / p95 の合計、"
            "メモリはモデルの読み込みから推論の終わりまでの増分 (新しいプロセス、"
            "回数の中央値)。"
        ),
        "",
        (
            "| 構成 | FP16 (MiB) | 対基準 | 配布パラメータ (M) | decoder (M) | flow (M) "
            "| text encoder (M) | p50 合計 (ms) | 対基準 | p95 合計 (ms) "
            "| RTF (最長) | メモリ増分 (MiB) | 対基準 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in variants.items():
        params = v.get("parameters", {})
        p50 = total(v, "p50_ms")
        m = mem(v)
        cells = [
            f"`{name}`",
            f"{v['onnx_fp16_bytes'] / 2**20:.2f}",
            _ratio(v["onnx_fp16_bytes"], ref.get("onnx_fp16_bytes")),
            _mega(params.get("shipped_total")),
            _mega(params.get("dec")),
            _mega(params.get("flow")),
            _mega(params.get("enc_p")),
            f"{p50:.1f}",
            _ratio(p50, total(ref, "p50_ms") if ref else None),
            f"{total(v, 'p95_ms'):.1f}",
            f"{v['latency'][labels[-1]]['rtf']:.3f}",
            "—" if m is None else f"{m / 2**20:.1f}",
            _ratio(m, mem(ref) if ref else None),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 文長ごと (p50 / p95 ms、出力の長さ)",
        "",
        "| 構成 | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for name, v in variants.items():
        cells = [
            f"{v['latency'][label]['p50_ms']:.1f} / "
            f"{v['latency'][label]['p95_ms']:.1f} "
            f"({v['latency'][label]['audio_seconds']:.2f} s)"
            for label in labels
        ]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += ["", "## 構成の説明", ""]
    for name, v in variants.items():
        ops = v.get("nonstandard_ops")
        extra = "" if not ops else f" — 標準外の演算: {', '.join(ops)}"
        fed = ", ".join(
            f"{k} {'x'.join(str(d) for d in i['shape'])}"
            for k, i in v.get("fed_inputs", {}).items()
        )
        if fed:
            extra += f" — 入力: {fed}"
        lines.append(f"- `{name}`: {v['description']}{extra}")
    cond = report["conditions"]
    lines += [
        "",
        "## 測定の条件",
        "",
        f"- ORT {cond['onnxruntime']} CPU、intra_op {cond['intra_op_threads']} / "
        f"inter_op {cond['inter_op_threads']} スレッド "
        "(`ort_utils.create_session_options`)",
        f"- warmup {cond['warmup']} 回、計測 {cond['runs']} 回 (全構成を交互に)",
        f"- 音素数 {cond['phoneme_lengths']}、1 音素 {cond['frames_per_phoneme']} "
        f"フレーム (hop {HOP_LENGTH}、{SAMPLE_RATE} Hz)、scales {cond['scales']}、"
        f"音素 ID 1..{cond['n_vocab'] - 1} の乱数 (全モデルで同じ)",
        f"- seed {cond['seed']}、ONNX opset {cond['opset']}、FP16、"
        f"torch {cond['torch']}、onnx {cond['onnx']}",
        f"- {cond['platform']} / {cond['machine']} / 論理 CPU {cond['cpu_count']}、"
        f"Python {cond['python']}、commit {cond['git_commit']}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _tuplify(value):
    if isinstance(value, list):
        return tuple(_tuplify(v) for v in value)
    return value


def _int_list(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("expected positive integers")
    return values


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.measure_variant_cost",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        default=DEFAULT_VARIANTS,
        help=f"comma-separated, a+b composes (known: {', '.join(VARIANTS)})",
    )
    parser.add_argument(
        "--base-hparams",
        type=Path,
        help="JSON object overriding SynthesizerTrn kwargs of the dev base",
    )
    parser.add_argument("--phoneme-lengths", type=_int_list, default=[25, 100, 200])
    parser.add_argument("--frames-per-phoneme", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="intra-op threads (default: the runtimes' min(cores/2, 4); "
        "PIPER_PLUS_INTRA_THREADS still wins)",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument(
        "--memory-repeats",
        type=int,
        default=3,
        help="fresh processes per model for the peak-memory measurement (0 skips)",
    )
    parser.add_argument(
        "--extra-onnx",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="also time an existing ONNX (e.g. the shipped model), repeatable",
    )
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    try:
        args.specs = {n: resolve_variant(n) for n in names}
    except KeyError as exc:
        parser.error(f"unknown variant {exc}; known: {', '.join(VARIANTS)}")
    args.extra = {}
    for item in args.extra_onnx:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"--extra-onnx expects NAME=PATH of a file, got {item!r}")
        args.extra[name] = Path(path)
    if not args.specs and not args.extra:
        parser.error("nothing to measure")
    if not 1 <= args.frames_per_phoneme <= MAX_FRAMES_PER_PHONEME:
        parser.error(f"--frames-per-phoneme must be 1..{MAX_FRAMES_PER_PHONEME}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite {args.out_dir}")

    args.base = dict(BASE_HPARAMS)
    if args.base_hparams is not None:
        overrides = json.loads(args.base_hparams.read_text(encoding="utf-8"))
        unknown = set(overrides) - set(BASE_HPARAMS)
        if unknown:
            parser.error(f"unknown base hparams: {sorted(unknown)}")
        args.base.update({k: _tuplify(v) for k, v in overrides.items()})
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import onnx  # noqa: PLC0415

    from ..export_onnx import OPSET_VERSION  # noqa: PLC0415
    from ..ort_utils import onnxruntime  # noqa: PLC0415

    # Ratios are against ``baseline`` when it is measured, else the first model.
    reference = (
        "baseline" if "baseline" in args.specs else [*args.specs, *args.extra][0]
    )
    report: dict = {
        "tool": "piper_train.tools.measure_variant_cost",
        "reference": reference,
        "conditions": {},
        "variants": {},
    }
    paths: dict[str, Path] = {}
    for name, spec in args.specs.items():
        model_g = build_variant(spec, seed=args.seed, base=args.base)
        pin_durations(model_g, args.frames_per_phoneme)
        params = count_parameters(model_g)
        path = args.out_dir / f"{name}.onnx"
        info = export_variant(model_g, path, seed=args.seed)
        paths[name] = path
        report["variants"][name] = {
            "description": spec.description,
            "parameters": params,
            **info,
        }
        print(
            f"{name}: {params['shipped_total'] / 1e6:.2f}M params, "
            f"{info['onnx_fp16_bytes'] / 2**20:.2f} MiB",
            file=sys.stderr,
        )
        del model_g
    from ..ort_utils import config_num_symbols, load_config_json  # noqa: PLC0415

    configs: dict[str, dict | None] = {}
    vocab_sizes = [args.base["n_vocab"]] if args.specs else []
    for name, path in args.extra.items():
        paths[name] = path
        config_path = find_config(path)
        try:
            configs[name] = (
                None if config_path is None else load_config_json(config_path)
            )
        except ValueError as exc:
            raise SystemExit(f"{name} ({path}): {exc}") from None
        num_symbols = config_num_symbols(configs[name])
        if num_symbols is not None:
            vocab_sizes.append(num_symbols)
        report["variants"][name] = {
            "description": f"既存の ONNX: {path}",
            "config": None if config_path is None else str(config_path),
            "onnx_fp16_bytes": path.stat().st_size,
        }
    # Shared ids must be valid for every model; without any number (only
    # extra models, no config) the dev base's vocabulary is assumed.
    n_vocab = min(vocab_sizes) if vocab_sizes else args.base["n_vocab"]

    feeds = make_feeds(args.phoneme_lengths, seed=args.seed, n_vocab=n_vocab)
    try:
        prepared = build_model_feeds(paths, feeds, seed=args.seed, configs=configs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    model_feeds = {name: p["feeds"] for name, p in prepared.items()}
    for name, p in prepared.items():
        first = next(iter(p["feeds"].values()))
        mask = first.get("speaker_embedding_mask")
        report["variants"][name].update(
            {
                "fed_inputs": describe_feed(first),
                "speaker_embedding_dim": p["speaker_embedding_dim"],
                "speaker_embedding_mask": None if mask is None else int(mask[0, 0]),
            }
        )
    timing = bench(
        paths, model_feeds, threads=args.threads, warmup=args.warmup, runs=args.runs
    )
    for name, per_input in timing["variants"].items():
        report["variants"][name]["latency"] = per_input
    if args.memory_repeats > 0:
        for name, path in paths.items():
            report["variants"][name]["memory"] = measure_memory(
                path,
                model_feeds[name],
                threads=timing["intra_op_threads"],
                warmup=1,
                runs=2,
                repeats=args.memory_repeats,
            )
    report["conditions"] = {
        "seed": args.seed,
        "frames_per_phoneme": args.frames_per_phoneme,
        "phoneme_lengths": args.phoneme_lengths,
        "n_vocab": n_vocab,
        "scales": list(DEFAULT_SCALES),
        "warmup": args.warmup,
        "runs": args.runs,
        "memory_repeats": args.memory_repeats,
        "intra_op_threads": timing["intra_op_threads"],
        "inter_op_threads": timing["inter_op_threads"],
        "intra_threads_env": os.environ.get("PIPER_PLUS_INTRA_THREADS"),
        "onnxruntime": onnxruntime.__version__,
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "opset": OPSET_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "git_commit": _git_commit(),
        "base_hparams": {k: args.base[k] for k in sorted(args.base)},
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    markdown = render_markdown(report)
    (args.out_dir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
