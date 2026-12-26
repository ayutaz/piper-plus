#!/usr/bin/env bash
# GPU smoke check for training, fine-tuning, export and inference (Issue #987).
#
# Run by hand on a Linux / WSL2 / Windows (Git Bash) machine with an NVIDIA
# GPU. CI never runs it: GitHub-hosted runners have no GPU. The CPU half of
# the same stages runs in CI (.github/workflows/training-smoke.yml).
#
# What it checks, in order, and fails on:
#   1. torch 2.11.0 / torchaudio 2.11.0 built for CUDA 12.8 see the GPU.
#   2. ONNX Runtime is the GPU wheel alone (onnxruntime-gpu, not also the
#      CPU onnxruntime) and offers CUDAExecutionProvider.
#   3. src/python/smoke_tests on the GPU (PIPER_PLUS_SMOKE_DEVICE=gpu):
#      preprocess -> train -> resume -> multi-speaker base -> fine-tune ->
#      export -> infer. Lightning must report the GPU as used, and every
#      infer_onnx session must start with CUDAExecutionProvider (ORT falls
#      back to CPU without an error when CUDA cannot be loaded).
#   4. With --model / --config: the real ONNX model synthesizes on the GPU
#      (session on CUDAExecutionProvider) and on the CPU.
#   5. With --base-ckpt / --ft-dataset: a short fine-tune of a real
#      checkpoint on the GPU (Template B settings, a few batches), a resume
#      of that run, its export, and GPU / CPU inference of the export.
#
# Setup (a fresh virtual environment, from the repository root):
#   python -m venv .venv-gpu && . .venv-gpu/bin/activate
#   pip install uv
#   uv pip install --torch-backend cu128 -e "src/python/g2p[all]" -e "src/python[test,train]"
#   uv pip uninstall onnxruntime
#   uv pip install "onnxruntime-gpu>=1.20.1,<1.26"   # CUDA 12 builds (see src/python/pyproject.toml)
#   (cd src/python && python piper_train/vits/monotonic_align/setup.py build_ext --inplace)
#
# Usage:
#   scripts/gpu_smoke_check.sh [--out DIR] [--precision bf16-mixed|16-mixed|32-true]
#                              [--model REAL.onnx --config REAL.onnx.json [--language ja] [--text TEXT]]
#                              [--base-ckpt BASE.ckpt --ft-dataset DATASET_DIR [--ft-batches N]]
#
#   --precision   training precision (default bf16-mixed, Template A/B; use
#                 16-mixed on sm_75 and older, e.g. T4)
#   --ft-dataset  a preprocessed single-speaker dataset whose vocabulary
#                 matches the base (scripts/prepare_single_speaker_finetune.py)
#
# Everything is written to --out (default ./gpu-smoke-<date>); report.txt
# there holds the environment and the result of each stage, to paste into
# the issue along with what was not checked.
set -euo pipefail

OUT="gpu-smoke-$(date +%Y%m%d-%H%M%S)"
PRECISION="bf16-mixed"
MODEL=""
CONFIG=""
LANGUAGE="ja"
TEXT="こんにちは。今日はいい天気です。"
BASE_CKPT=""
FT_DATASET=""
FT_BATCHES=4
PYTHON="${PYTHON:-python}"

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --precision) PRECISION="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --language) LANGUAGE="$2"; shift 2 ;;
        --text) TEXT="$2"; shift 2 ;;
        --base-ckpt) BASE_CKPT="$2"; shift 2 ;;
        --ft-dataset) FT_DATASET="$2"; shift 2 ;;
        --ft-batches) FT_BATCHES="$2"; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -n "$MODEL" ] && [ -z "$CONFIG" ]; then
    echo "--model needs --config" >&2
    exit 2
fi
if [ -n "$BASE_CKPT" ] && [ -z "$FT_DATASET" ]; then
    echo "--base-ckpt needs --ft-dataset" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
REPORT="$OUT/report.txt"
: > "$REPORT"
export WANDB_MODE=disabled PYTHONUTF8=1 PIPER_PLUS_DISABLE_CACHE=1

log() { echo "$*" | tee -a "$REPORT"; }

# A session on CUDA has CUDAExecutionProvider first in the providers
# infer_onnx logs ("Loaded model from ... (providers: [...])").
assert_provider() {
    local logfile="$1" expected="$2" line
    line="$(grep -m1 'Loaded model from' "$logfile" || true)"
    if [[ "$line" != *"providers: ['$expected'"* ]]; then
        log "FAIL: expected $expected first, got: ${line:-<no providers line>} ($logfile)"
        exit 1
    fi
    log "  session providers: ${line#*providers: }"
}

infer() {
    local model="$1" config="$2" device="$3" dir="$4"
    mkdir -p "$dir"
    "$PYTHON" -m piper_train.infer_onnx --model "$model" --config "$config" \
        --output-dir "$dir" --text "$TEXT" --language "$LANGUAGE" \
        --device "$device" > "$dir/infer.log" 2>&1 ||
        { log "FAIL: infer_onnx --device $device (see $dir/infer.log)"; exit 1; }
    ls "$dir"/*.wav > /dev/null
}

log "== 1. environment ($(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
{ nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv 2>&1 || echo "nvidia-smi not found"; } | tee -a "$REPORT"
if ! "$PYTHON" - "$PRECISION" <<'EOF' 2>&1 | tee -a "$REPORT"; then
import importlib.metadata as md
import platform
import sys

import torch
import torchaudio

precision = sys.argv[1]
print("python", sys.version.replace("\n", " "), platform.platform())
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("torchaudio", torchaudio.__version__)
for name in ("pytorch-lightning", "numpy", "onnx", "onnxruntime", "onnxruntime-gpu"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "not installed")
assert torch.__version__.split("+")[0] == "2.11.0", torch.__version__
assert torchaudio.__version__.split("+")[0] == "2.11.0", torchaudio.__version__
assert torch.version.cuda == "12.8", f"torch is built for CUDA {torch.version.cuda}, not 12.8"
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
if precision.startswith("bf16"):
    assert torch.cuda.is_bf16_supported(), "bf16 not supported here: use --precision 16-mixed"
x = torch.randn(256, 256, device="cuda")
assert torch.isfinite(x @ x).all()
print("torch CUDA matmul OK")
EOF
    log "FAIL: torch / CUDA environment"
    exit 1
fi

log "== 2. ONNX Runtime"
if ! "$PYTHON" - <<'EOF' 2>&1 | tee -a "$REPORT"; then
import importlib.metadata as md

import onnxruntime as ort

installed = {d.metadata["Name"].lower() for d in md.distributions()}
ort_dists = installed & {"onnxruntime", "onnxruntime-gpu"}
print("onnxruntime", ort.__version__, "distributions", sorted(ort_dists))
print("available providers", ort.get_available_providers())
assert ort_dists == {"onnxruntime-gpu"}, (
    "install onnxruntime-gpu alone: with both wheels the CPU one can shadow the GPU one"
)
assert "CUDAExecutionProvider" in ort.get_available_providers()
EOF
    log "FAIL: ONNX Runtime GPU"
    exit 1
fi

log "== 3. smoke pipeline on the GPU (precision $PRECISION)"
set +e
PIPER_PLUS_SMOKE_DEVICE=gpu PIPER_PLUS_SMOKE_PRECISION="$PRECISION" \
    "$PYTHON" -m pytest src/python/smoke_tests -v -s --no-cov -p no:cacheprovider \
    --basetemp "$OUT/smoke" > "$OUT/smoke.log" 2>&1
status=$?
set -e
grep -E '^\[smoke\]|PASSED|FAILED|SKIPPED|ERROR|passed|failed' "$OUT/smoke.log" | tee -a "$REPORT"
[ "$status" -eq 0 ] || { log "FAIL: smoke pipeline on the GPU (see $OUT/smoke.log)"; exit 1; }

if [ -n "$MODEL" ]; then
    log "== 4. real model: $MODEL"
    infer "$MODEL" "$CONFIG" gpu "$OUT/real-gpu"
    assert_provider "$OUT/real-gpu/infer.log" CUDAExecutionProvider
    infer "$MODEL" "$CONFIG" cpu "$OUT/real-cpu"
    assert_provider "$OUT/real-cpu/infer.log" CPUExecutionProvider
    log "  wrote $(ls "$OUT"/real-gpu/*.wav) and $(ls "$OUT"/real-cpu/*.wav): listen to both"
else
    log "== 4. real model: skipped (no --model)"
fi

if [ -n "$BASE_CKPT" ]; then
    log "== 5. fine-tune of $BASE_CKPT on $FT_DATASET ($FT_BATCHES batches)"
    train() {
        "$PYTHON" -m piper_train --dataset-dir "$FT_DATASET" \
            --accelerator gpu --devices 1 --precision "$PRECISION" \
            --batch-size 4 --samples-per-speaker 4 --checkpoint-epochs 1 \
            --quality medium --prosody-dim 16 --base_lr 2e-5 --disable_auto_lr_scaling \
            --ema-decay 0.9995 --max-phoneme-ids 400 --audio-log-epochs 0 \
            --limit-train-batches "$FT_BATCHES" "$@"
    }
    train --max_epochs 1 --resume-from-multispeaker-checkpoint "$BASE_CKPT" \
        --default_root_dir "$OUT/ft" > "$OUT/ft.log" 2>&1 ||
        { log "FAIL: fine-tune run (see $OUT/ft.log)"; exit 1; }
    train --max_epochs 2 --resume_from_checkpoint "$OUT/ft/checkpoints/last.ckpt" \
        --default_root_dir "$OUT/ft-resume" > "$OUT/ft-resume.log" 2>&1 ||
        { log "FAIL: resumed run (see $OUT/ft-resume.log)"; exit 1; }
    if grep -q 'Graceful resume failed' "$OUT/ft-resume.log"; then
        log "FAIL: the resume fell back to a weights-only restart (see $OUT/ft-resume.log)"
        exit 1
    fi
    if ! "$PYTHON" - "$OUT/ft/checkpoints/last.ckpt" "$OUT/ft-resume/checkpoints/last.ckpt" \
        "$OUT/ft.log" "$OUT/ft-resume.log" <<'EOF' 2>&1 | tee -a "$REPORT"; then
import sys

import torch

ft = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
resumed = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ft_log = open(sys.argv[3], encoding="utf-8", errors="replace").read()
resume_log = open(sys.argv[4], encoding="utf-8", errors="replace").read()
assert "Auto-enabled --freeze-dp" in ft_log
assert "GPU available: True (cuda), used: True" in ft_log, "the fine-tune did not train on the GPU"
assert "Non-finite loss" not in ft_log + resume_log, "a batch was skipped for a NaN / Inf loss"
assert ft["hyper_parameters"]["freeze_dp"] is True
assert ft["epoch"] == 0 and resumed["epoch"] == 1, (ft["epoch"], resumed["epoch"])
assert resumed["global_step"] > ft["global_step"], (ft["global_step"], resumed["global_step"])
ema_ft = ft["ema_generator_state"]["num_updates"]
ema_resumed = resumed["ema_generator_state"]["num_updates"]
assert ema_resumed > ema_ft, (ema_ft, ema_resumed)
for name, t in resumed["state_dict"].items():
    assert not t.is_floating_point() or torch.isfinite(t).all(), name
print("fine-tune: freeze_dp on, global_step", ft["global_step"], "->", resumed["global_step"],
      "EMA updates", ema_ft, "->", ema_resumed, "all weights finite")
EOF
        log "FAIL: fine-tune / resume checks"
        exit 1
    fi
    "$PYTHON" -m piper_train.export_onnx "$OUT/ft-resume/checkpoints/last.ckpt" "$OUT/ft.onnx" \
        > "$OUT/ft-export.log" 2>&1 || { log "FAIL: export (see $OUT/ft-export.log)"; exit 1; }
    infer "$OUT/ft.onnx" "$FT_DATASET/config.json" gpu "$OUT/ft-gpu"
    assert_provider "$OUT/ft-gpu/infer.log" CUDAExecutionProvider
    infer "$OUT/ft.onnx" "$FT_DATASET/config.json" cpu "$OUT/ft-cpu"
    assert_provider "$OUT/ft-cpu/infer.log" CPUExecutionProvider
    log "  exported $OUT/ft.onnx; wrote $(ls "$OUT"/ft-gpu/*.wav) and $(ls "$OUT"/ft-cpu/*.wav)"
else
    log "== 5. real checkpoint fine-tune: skipped (no --base-ckpt)"
fi

log "== all requested checks passed; report: $REPORT"
