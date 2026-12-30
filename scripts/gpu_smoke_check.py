"""Checks run by scripts/gpu_smoke_check.sh on a CUDA machine (Issue #987).

Subcommands (each exits non-zero with the reason on failure):

  env --precision P          torch / torchaudio 2.11.0 built for CUDA 12.8
                             see the GPU (and support bf16 when P is bf16).
  ort --out DIR              ONNX Runtime is onnxruntime-gpu alone and a tiny
                             model's session really runs on CUDA.
  profile --model M --config C --out DIR
                             one synthesis with ORT profiling on CUDA; writes
                             the provider of every node to DIR and fails when
                             a compute-heavy node (Conv, MatMul, ...) ran on
                             the CPU provider.
  finetune-check ...         the real-checkpoint fine-tune and its resume
                             (see --help).

The pure helpers are tested without a GPU in
tests/scripts/test_gpu_smoke_check.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


# Ops that do the model's arithmetic. ORT places shape / index ops on the
# CPU on purpose; one of these on the CPU means a CUDA kernel was missing.
HEAVY_OPS = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "FusedConv",
        "MatMul",
        "FusedMatMul",
        "MatMulInteger",
        "Gemm",
        "Einsum",
        "LSTM",
        "GRU",
        "Attention",
        "MultiHeadAttention",
    }
)
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


def normalize_dist(name: str) -> str:
    """PEP 503 normalization (``onnxruntime_gpu`` == ``onnxruntime-gpu``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def node_placements(events: list[dict]) -> dict[tuple[str, str], int]:
    """``(provider, op)`` -> number of kernel runs, from an ORT profile."""
    counts: Counter[tuple[str, str]] = Counter()
    for event in events:
        args = event.get("args") or {}
        if event.get("cat") == "Node" and "provider" in args and "op_name" in args:
            counts[(args["provider"], args["op_name"])] += 1
    return dict(counts)


def cpu_heavy_ops(placements: dict[tuple[str, str], int]) -> dict[str, int]:
    return {
        op: n
        for (provider, op), n in sorted(placements.items())
        if provider == CPU and op in HEAVY_OPS
    }


def placement_report(placements: dict[tuple[str, str], int]) -> str:
    by_provider: dict[str, dict[str, int]] = {}
    for (provider, op), n in sorted(placements.items()):
        by_provider.setdefault(provider, {})[op] = n
    return json.dumps(by_provider, indent=1, sort_keys=True)


def expected_step_delta(batches: int, d_update_interval: int) -> tuple[int, int]:
    """Bounds of the global_step a run of ``batches`` adds.

    The discriminator optimizer steps every batch and the generator every
    ``d_update_interval``-th one (training_step); Lightning counts every
    ``optimizer.step()`` call, also one a GradScaler skips. With an interval
    of 1 the count is exact; otherwise it depends on where the batch counter
    stands, so only the bounds are known.
    """
    if d_update_interval == 1:
        return 2 * batches, 2 * batches
    return batches, 2 * batches


def write_tiny_model(path: Path) -> None:
    import onnx  # noqa: PLC0415
    from onnx import TensorProto, helper  # noqa: PLC0415

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 8])],
        [
            helper.make_tensor(
                "w", TensorProto.FLOAT, [8, 8], np.eye(8, dtype=np.float32).ravel()
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def tiny_feed() -> dict[str, np.ndarray]:
    return {"x": np.ones((4, 8), dtype=np.float32)}


def embedding_width(inp, config_dim: int | None) -> int:
    """Width of a ``speaker_embedding`` input: the graph's static axis, else
    config.json ``speaker_embedding_dim`` (the rule of
    ``piper_train.ort_utils.resolve_speaker_embedding_dim``; this script
    imports no piper_train). Raises ``dim-unknown`` instead of guessing."""
    shape = getattr(inp, "shape", None) or []
    axis = shape[1] if len(shape) > 1 else None
    if isinstance(axis, int) and not isinstance(axis, bool) and axis > 0:
        return axis
    if config_dim is None:
        raise ValueError(
            "piper-plus: speaker_embedding: dim-unknown (the model's "
            "speaker_embedding axis is dynamic and config.json has no "
            "speaker_embedding_dim)"
        )
    return config_dim


def synthesis_feed(
    inputs,
    num_symbols: int,
    length: int = 24,
    speaker_embedding_dim: int | None = None,
) -> dict:
    """Inputs for one synthesis, following the model's own input list.

    ``speaker_embedding`` has the graph's width (a dynamic axis takes
    ``speaker_embedding_dim``, from config.json); a declared
    ``speaker_embedding_mask`` (the legacy v1.12 exports) is 1.
    """
    rng = np.random.default_rng(987)
    feed = {}
    for inp in inputs:
        if inp.name == "input":
            # IDs 0-2 are PAD / BOS / EOS in the piper layouts.
            ids = 3 + np.arange(length) % max(1, num_symbols - 3)
            feed[inp.name] = ids.astype(np.int64)[None, :]
        elif inp.name == "input_lengths":
            feed[inp.name] = np.array([length], dtype=np.int64)
        elif inp.name == "scales":
            feed[inp.name] = np.array([0.667, 1.0, 0.8], dtype=np.float32)
        elif inp.name in ("sid", "lid"):
            feed[inp.name] = np.array([0], dtype=np.int64)
        elif inp.name == "speaker_embedding":
            width = embedding_width(inp, speaker_embedding_dim)
            v = rng.standard_normal(width).astype(np.float32)
            feed[inp.name] = (v / np.linalg.norm(v))[None, :]
        elif inp.name == "speaker_embedding_mask":
            feed[inp.name] = np.ones((1, 1), dtype=np.int64)
        elif inp.name == "prosody_features":
            dtype = np.int64 if "int64" in inp.type else np.float32
            feed[inp.name] = np.zeros((1, length, 3), dtype=dtype)
        else:
            raise ValueError(f"unknown input {inp.name!r} ({inp.type}, {inp.shape})")
    return feed


def profile_model(
    model: Path, providers: list[str], feed, out_dir: Path
) -> tuple[list[str], dict[tuple[str, str], int]]:
    """Run once with profiling; the session's providers and node placements.

    ``feed`` is a dict, or a callable that builds it from the session inputs.
    """
    import onnxruntime as ort  # noqa: PLC0415

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(out_dir / f"{model.stem}-profile")
    session = ort.InferenceSession(str(model), options, providers=providers)
    inputs = feed(session.get_inputs()) if callable(feed) else feed
    outputs = session.run(None, inputs)
    if not all(np.isfinite(o).all() for o in outputs if o.dtype.kind == "f"):
        raise RuntimeError(f"{model}: non-finite output")
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding="utf-8"))
    return session.get_providers(), node_placements(events)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_env(args) -> None:
    import importlib.metadata as md  # noqa: PLC0415
    import platform  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415

    print("python", sys.version.replace("\n", " "), platform.platform())
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("cudnn", torch.backends.cudnn.version(), "torchaudio", torchaudio.__version__)
    for name in (
        "pytorch-lightning",
        "numpy",
        "onnx",
        "onnxruntime",
        "onnxruntime-gpu",
    ):
        try:
            print(name, md.version(name))
        except md.PackageNotFoundError:
            print(name, "not installed")
    assert torch.__version__.split("+")[0] == "2.11.0", torch.__version__
    assert torchaudio.__version__.split("+")[0] == "2.11.0", torchaudio.__version__
    assert torch.version.cuda == "12.8", f"torch is built for CUDA {torch.version.cuda}"
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print("bf16 supported", torch.cuda.is_bf16_supported())
    if args.precision.startswith("bf16"):
        assert torch.cuda.is_bf16_supported(), "no bf16 here: pass --precision 16-mixed"
    x = torch.randn(256, 256, device="cuda")
    assert torch.isfinite(x @ x).all()
    print("torch CUDA matmul OK")


def cmd_ort(args) -> None:
    import importlib.metadata as md  # noqa: PLC0415

    import onnxruntime as ort  # noqa: PLC0415

    installed = {normalize_dist(d.metadata["Name"]) for d in md.distributions()}
    ort_dists = installed & {"onnxruntime", "onnxruntime-gpu"}
    print("onnxruntime", ort.__version__, "distributions", sorted(ort_dists))
    print("available providers", ort.get_available_providers())
    assert ort_dists == {"onnxruntime-gpu"}, (
        "install onnxruntime-gpu alone: with both wheels the CPU one can shadow it"
    )
    assert CUDA in ort.get_available_providers()
    model = args.out / "tiny.onnx"
    write_tiny_model(model)
    providers, placements = profile_model(model, [CUDA, CPU], tiny_feed(), args.out)
    print("tiny model session providers", providers, "nodes", placements)
    # Listing CUDA as available does not mean the session could load it
    # (missing libcudart / cuDNN): the session then quietly runs on CPU.
    assert providers[0] == CUDA, f"the session fell back to {providers}"
    assert placements.get((CUDA, "MatMul")) == 1, placements


def cmd_profile(args) -> None:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    num_symbols = int(config.get("num_symbols") or len(config["phoneme_id_map"]))
    providers, placements = profile_model(
        args.model,
        [CUDA, CPU],
        lambda inputs: synthesis_feed(
            inputs,
            num_symbols,
            speaker_embedding_dim=config.get("speaker_embedding_dim"),
        ),
        args.out,
    )
    report = placement_report(placements)
    (args.out / f"{args.model.stem}-placements.json").write_text(report, "utf-8")
    print(f"{args.model.name}: session providers {providers}")
    for (provider, op), n in sorted(placements.items()):
        print(f"  {provider:24s} {op:20s} {n}")
    assert providers[0] == CUDA, f"the session fell back to {providers}"
    heavy = cpu_heavy_ops(placements)
    assert not heavy, f"compute-heavy nodes ran on the CPU provider: {heavy}"


def cmd_finetune_check(args) -> None:
    import torch  # noqa: PLC0415

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    base, ft, resumed = load(args.base), load(args.ft), load(args.resumed)
    ft_log = args.ft_log.read_text(encoding="utf-8", errors="replace")
    resume_log = args.resume_log.read_text(encoding="utf-8", errors="replace")
    gpu_used = "GPU available: True (cuda), used: True"
    assert gpu_used in ft_log and gpu_used in resume_log, "a run did not use the GPU"
    assert "Auto-enabled --freeze-dp" in ft_log
    assert "Graceful resume failed" not in resume_log, "weights-only fallback"
    assert "Non-finite loss" not in ft_log + resume_log, "a batch had a NaN/Inf loss"
    # The resumed run takes freeze_dp from the checkpoint (apply_transfer_defaults).
    assert "Enabled --freeze-dp: the checkpoint being resumed" in resume_log
    assert ft["hyper_parameters"]["freeze_dp"] is True
    assert resumed["hyper_parameters"]["freeze_dp"] is True
    assert ft["epoch"] == 0 and resumed["epoch"] == 1, (ft["epoch"], resumed["epoch"])

    interval = int(ft["hyper_parameters"].get("d_update_interval", 1))
    low, high = expected_step_delta(args.batches, interval)
    delta = resumed["global_step"] - ft["global_step"]
    assert low <= delta <= high, (ft["global_step"], resumed["global_step"], low, high)
    # EMACallback updates once per batch whatever the optimizer did.
    ema_ft = ft["ema_generator_state"]["num_updates"]
    ema_resumed = resumed["ema_generator_state"]["num_updates"]
    assert ema_ft == args.batches, ema_ft
    assert ema_resumed == ema_ft + args.batches, (ema_ft, ema_resumed)

    base_sd = base["state_dict"]
    dp = [k for k in base_sd if k.startswith("model_g.dp.")]
    assert dp, "the base has no model_g.dp.* weights"
    moved = [
        k
        for k in dp
        for sd in (ft["state_dict"], resumed["state_dict"])
        if not torch.equal(sd[k].float(), base_sd[k].float())
    ]
    assert not moved, (
        f"--freeze-dp did not keep the base's DP: {sorted(set(moved))[:5]}"
    )
    for name, t in resumed["state_dict"].items():
        assert not t.is_floating_point() or torch.isfinite(t).all(), name
    print(
        f"fine-tune: freeze_dp kept on resume, DP equal to the base ({len(dp)} tensors), "
        f"global_step {ft['global_step']} -> {resumed['global_step']} "
        f"(d_update_interval {interval}), EMA updates {ema_ft} -> {ema_resumed}, "
        "weights finite"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("env")
    p.add_argument("--precision", default="bf16-mixed")
    p.set_defaults(func=cmd_env)
    p = sub.add_parser("ort")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_ort)
    p = sub.add_parser("profile")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_profile)
    p = sub.add_parser("finetune-check")
    p.add_argument("--base", type=Path, required=True, help="the base checkpoint")
    p.add_argument("--ft", type=Path, required=True, help="last.ckpt of the fine-tune")
    p.add_argument(
        "--resumed", type=Path, required=True, help="last.ckpt of the resume"
    )
    p.add_argument("--ft-log", type=Path, required=True)
    p.add_argument("--resume-log", type=Path, required=True)
    p.add_argument("--batches", type=int, required=True, help="batches per run")
    p.set_defaults(func=cmd_finetune_check)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
