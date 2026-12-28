"""Tests for ``piper_train.tools.measure_variant_cost`` (Issue #1451).

The tool builds decoder / flow / encoder variants of the dev SynthesizerTrn
with random weights, exports each one through the production export path,
and times it with ONNX Runtime on the CPU. These tests use a tiny base
configuration so that every export takes about a second.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from piper_train.tools import measure_variant_cost as mvc
from piper_train.vits.mb_istft import MBiSTFTGenerator
from piper_train.vits.models import SynthesizerTrn


pytestmark = [pytest.mark.unit, pytest.mark.training]

# Small enough to export in about a second, with every optional input of the
# shipped zero-shot model (speaker_embedding, lid, prosody_features).
TINY = {
    "n_vocab": 20,
    "inter_channels": 32,
    "hidden_channels": 32,
    "filter_channels": 64,
    "n_heads": 2,
    "n_layers": 2,
    "upsample_initial_channel": 32,
    "n_speakers": 2,
    "n_languages": 2,
    "gin_channels": 16,
}


def _write_tiny(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(TINY), encoding="utf-8")
    return path


def _run(tmp_path: Path, *extra: str, variants: str = "baseline,flow-2") -> Path:
    out = tmp_path / "out"
    mvc.main(
        [
            "--out-dir",
            str(out),
            "--base-hparams",
            str(_write_tiny(tmp_path)),
            "--variants",
            variants,
            "--phoneme-lengths",
            "8,16",
            "--warmup",
            "1",
            "--runs",
            "3",
            "--threads",
            "1",
            *extra,
        ]
    )
    return out


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def test_baseline_is_the_dev_architecture():
    """The built-in base is what training builds today (6lang zero-shot medium)."""
    model = mvc.build_variant(mvc.resolve_variant("baseline"), seed=0)
    assert isinstance(model, SynthesizerTrn)
    assert isinstance(model.dec, MBiSTFTGenerator)
    assert (model.dec.n_fft, model.dec.hop_length, model.dec.subbands) == (16, 4, 4)
    assert model.flow.n_flows == 4
    assert model.flow.hidden_channels == 192
    assert model.enc_p.encoder.n_layers == 6
    assert model.n_speakers > 1 and hasattr(model, "spk_proj")
    assert model.n_languages == 6
    assert model.prosody_dim == 16


def test_variants_change_only_their_part():
    base = mvc.count_parameters(
        mvc.build_variant(mvc.resolve_variant("baseline"), seed=0)
    )
    flow2 = mvc.count_parameters(
        mvc.build_variant(mvc.resolve_variant("flow-2"), seed=0)
    )
    nfft32 = mvc.count_parameters(
        mvc.build_variant(mvc.resolve_variant("dec-nfft32"), seed=0)
    )
    assert flow2["flow"] * 2 == base["flow"]
    assert flow2["dec"] == base["dec"]
    assert nfft32["dec"] > base["dec"]
    assert nfft32["flow"] == base["flow"]
    # enc_q is training-only and is not part of the shipped total.
    assert base["shipped_total"] == sum(
        v for k, v in base.items() if k not in ("enc_q", "shipped_total")
    )


def test_composed_variant_merges_parts():
    spec = mvc.resolve_variant("dec-nfft32+flow-2")
    model = mvc.build_variant(spec, seed=0, base=TINY)
    assert model.dec.n_fft == 32
    assert model.flow.n_flows == 2
    assert "+" in spec.description


def test_unknown_variant_fails_before_any_work(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        mvc.main(["--out-dir", str(out), "--variants", "baseline,no-such-variant"])
    assert not out.exists()


def test_refuses_to_overwrite(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        mvc.main(["--out-dir", str(out), "--variants", "baseline"])
    assert (out / "keep.txt").read_text(encoding="utf-8") == "x"


def test_same_seed_gives_the_same_size(tmp_path):
    sizes = []
    for i in range(2):
        model = mvc.build_variant(mvc.resolve_variant("flow-2"), seed=7, base=TINY)
        info = mvc.export_variant(model, tmp_path / f"m{i}.onnx", seed=7)
        sizes.append(info["onnx_fp16_bytes"])
    assert sizes[0] == sizes[1]
    assert sizes[0] == (tmp_path / "m0.onnx").stat().st_size


# ---------------------------------------------------------------------------
# End to end: export -> time -> memory -> report
# ---------------------------------------------------------------------------


def test_end_to_end_report(tmp_path):
    out = _run(tmp_path, "--memory-repeats", "1", "--frames-per-phoneme", "5")
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))

    cond = report["conditions"]
    for key in (
        "seed",
        "frames_per_phoneme",
        "phoneme_lengths",
        "warmup",
        "runs",
        "intra_op_threads",
        "inter_op_threads",
        "scales",
        "onnxruntime",
        "torch",
        "opset",
        "platform",
        "base_hparams",
    ):
        assert key in cond, key
    assert cond["intra_op_threads"] == 1
    assert cond["phoneme_lengths"] == [8, 16]
    assert cond["frames_per_phoneme"] == 5
    assert report["reference"] == "baseline"

    assert list(report["variants"]) == ["baseline", "flow-2"]
    for name, v in report["variants"].items():
        assert (out / f"{name}.onnx").is_file()
        assert v["onnx_fp16_bytes"] == (out / f"{name}.onnx").stat().st_size
        assert v["nonstandard_ops"] == []
        assert v["parameters"]["shipped_total"] > 0
        assert set(v["latency"]) == {"8ph", "16ph"}
        for label, n in (("8ph", 8), ("16ph", 16)):
            lat = v["latency"][label]
            assert lat["runs"] == 3
            assert 0 < lat["p50_ms"] <= lat["p95_ms"]
            # Durations are pinned: every phoneme gets the same frame count,
            # so the output length does not depend on the random weights.
            assert lat["samples_out"] == n * 5 * 256
            assert lat["rtf"] > 0
        mem = v["memory"]
        assert mem["repeats"] == 1
        assert mem["model_delta_bytes"] > 0
    assert (
        report["variants"]["flow-2"]["onnx_fp16_bytes"]
        < report["variants"]["baseline"]["onnx_fp16_bytes"]
    )

    md = (out / "report.md").read_text(encoding="utf-8")
    rows = [line for line in md.splitlines() if line.startswith("| ")]
    assert any("baseline" in r for r in rows)
    assert any("flow-2" in r for r in rows)
    assert "p95" in md
    assert "intra_op" in md


def test_fullband_prototype_exports(tmp_path):
    out = _run(
        tmp_path,
        "--memory-repeats",
        "0",
        variants="baseline,fullband-256+flow-2",
    )
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    v = report["variants"]["fullband-256+flow-2"]
    assert v["nonstandard_ops"] == []
    assert v["latency"]["8ph"]["samples_out"] == 8 * 7 * 256
    assert "memory" not in v


def test_extra_onnx_is_timed(tmp_path):
    model = mvc.build_variant(mvc.resolve_variant("baseline"), seed=0, base=TINY)
    existing = tmp_path / "existing.onnx"
    mvc.export_variant(model, existing, seed=0)
    out = _run(
        tmp_path,
        "--memory-repeats",
        "0",
        "--extra-onnx",
        f"shipped={existing}",
        variants="baseline",
    )
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["variants"]["shipped"]["onnx_fp16_bytes"] == existing.stat().st_size
    assert "8ph" in report["variants"]["shipped"]["latency"]


def test_memory_probe_does_not_load_torch(tmp_path):
    model = mvc.build_variant(mvc.resolve_variant("baseline"), seed=0, base=TINY)
    path = tmp_path / "m.onnx"
    mvc.export_variant(model, path, seed=0)
    feeds = mvc.make_feeds([8], seed=0, n_vocab=TINY["n_vocab"])
    mem = mvc.measure_memory(path, feeds, threads=1, warmup=1, runs=1, repeats=1)
    assert mem["torch_loaded"] is False
    assert mem["peak_bytes"] >= mem["model_delta_bytes"] > 0


def test_frames_per_phoneme_is_bounded():
    model = mvc.build_variant(mvc.resolve_variant("baseline"), seed=0, base=TINY)
    with pytest.raises(ValueError):
        mvc.pin_durations(model, 0)
    with pytest.raises(ValueError):
        mvc.pin_durations(model, 40)


def test_pinned_durations_in_torch():
    model = mvc.build_variant(mvc.resolve_variant("baseline"), seed=0, base=TINY)
    mvc.pin_durations(model, 6)
    model.eval()
    with torch.no_grad():
        text = torch.randint(1, TINY["n_vocab"], (1, 10))
        audio, *_rest, durations = model.infer(
            text,
            torch.LongTensor([10]),
            lid=torch.LongTensor([0]),
            speaker_embeddings=torch.zeros(1, 192),
            noise_scale_w=0.8,
        )
    assert torch.all(torch.ceil(durations) == 6)
    assert audio.shape[-1] == 10 * 6 * 256


def test_memory_growth_counts_a_model_below_the_import_high_water_mark():
    # Linux CI: importing onnxruntime raised the high-water mark above
    # anything the small model reached, so the mark did not move and the
    # model's memory read as 0. The current resident size still grew.
    sample = {
        "before_high": 300_000_000,
        "before": 120_000_000,
        "loaded_high": 300_000_000,
        "loaded": 150_000_000,
        "peak": 300_000_000,
        "after": 160_000_000,
    }
    assert mvc._growth(sample, "peak", "after") == 40_000_000
    assert mvc._growth(sample, "loaded_high", "loaded") == 30_000_000


def test_memory_growth_keeps_a_transient_peak():
    # A peak during inference that is freed again is still counted.
    sample = {
        "before_high": 100_000_000,
        "before": 90_000_000,
        "loaded_high": 130_000_000,
        "loaded": 120_000_000,
        "peak": 200_000_000,
        "after": 125_000_000,
    }
    assert mvc._growth(sample, "peak", "after") == 100_000_000
