#!/usr/bin/env bash
# GPU smoke check for training, fine-tuning, export and inference (Issue #987).
#
# Run by hand on a Linux / WSL2 machine with an NVIDIA GPU (Windows: Git
# Bash, see Setup). CI never runs it: GitHub-hosted runners have no GPU. The
# CPU half of the same stages runs in CI (.github/workflows/training-smoke.yml);
# the checks that need no GPU are tested in tests/scripts/test_gpu_smoke_check.py.
#
# What it checks, in order, and fails on:
#   1. torch 2.11.0 / torchaudio 2.11.0 built for CUDA 12.8 see the GPU.
#   2. ONNX Runtime is the GPU wheel alone (onnxruntime-gpu, not also the CPU
#      onnxruntime), and a tiny model's session really runs on
#      CUDAExecutionProvider (a provider listed as available can still fail
#      to load, and ORT then runs on the CPU without an error).
#   3. src/python/smoke_tests on the GPU (PIPER_PLUS_SMOKE_DEVICE=gpu):
#      preprocess -> train -> resume -> multi-speaker base -> fine-tune ->
#      export -> infer. Every training run must report the GPU as used and
#      every infer_onnx session must start with CUDAExecutionProvider.
#      Precision: bf16-mixed where the GPU has bf16, else 32-true (the smoke
#      test counts optimizer steps exactly, and 16-mixed's GradScaler skips
#      the steps whose scaled gradients overflow, which the first ones do).
#   4. One profiled synthesis per ONNX model on CUDA (the smoke exports, and
#      the models of 5 and 6): the provider of every node goes to report.txt,
#      and a compute-heavy node (Conv, ConvTranspose, MatMul, Gemm, ...) on
#      CPUExecutionProvider fails the run. Shape / index ops on the CPU are
#      normal (ORT puts them there on purpose).
#   5. With --model / --config: the real ONNX model synthesizes text with
#      infer_onnx on the GPU and on the CPU. Pass a single-speaker model (for
#      example the Tsukuyomi releases/zs-v1 ONNX); a zero-shot base without a
#      speaker embedding synthesizes from a zero embedding, which fails here.
#   6. With --base-ckpt / --ft-dataset: a short fine-tune of a real
#      checkpoint on the GPU (Template B settings, --ft-batches batches) in
#      --precision, a resume of that run, exact step / EMA counts, freeze-dp
#      kept on resume with the DP equal to the base, its export, and GPU /
#      CPU inference of the export.
#
# Setup (a fresh virtual environment, from the repository root):
#   python -m venv .venv-gpu
#   . .venv-gpu/bin/activate            # Windows Git Bash: . .venv-gpu/Scripts/activate
#   pip install uv
#   uv pip install --torch-backend cu128 -e "src/python/g2p[all]" -e "src/python[test,train]"
#   uv pip uninstall onnxruntime
#   uv pip install "onnxruntime-gpu>=1.20.1,<1.26"
#   uv pip install cython
#   (cd src/python && python piper_train/vits/monotonic_align/setup.py build_ext --inplace)
#
#   onnxruntime-gpu stays below 1.26 because 1.26+ needs CUDA 13
#   (src/python/pyproject.toml, inference-gpu extra), while the train extra
#   installs the CPU onnxruntime >= 1.26: the two versions differ on purpose.
#   Whether a cp314 onnxruntime-gpu wheel exists in that range is part of
#   what this check finds out. On Windows the Cython build needs the MSVC
#   Build Tools; without it monotonic_align falls back to numba (slower, same
#   result), so the step may be skipped there.
#
# Usage:
#   scripts/gpu_smoke_check.sh [--out DIR] [--precision bf16-mixed|16-mixed|32-true]
#                              [--model REAL.onnx --config REAL.onnx.json [--language ja] [--text TEXT]]
#                              [--base-ckpt BASE.ckpt --ft-dataset DATASET_DIR [--ft-batches N]]
#
#   --precision   precision of the real-checkpoint fine-tune (default
#                 bf16-mixed, Template A/B; 16-mixed on sm_75 and older such
#                 as T4). The smoke stage picks its own (see 3).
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

case "$PRECISION" in
    bf16-mixed | 16-mixed | 32-true) ;;
    *) echo "--precision must be bf16-mixed, 16-mixed or 32-true" >&2; exit 2 ;;
esac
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
CHECK=(scripts/gpu_smoke_check.py)

log() { echo "$*" | tee -a "$REPORT"; }
fail() { log "FAIL: $*"; exit 1; }

# Runs a check, copying its output to the report; fails with $1 as reason.
check() {
    local reason="$1"
    shift
    if ! "$PYTHON" "${CHECK[@]}" "$@" 2>&1 | tee -a "$REPORT"; then
        fail "$reason"
    fi
}

# A session on CUDA has CUDAExecutionProvider first in the providers
# infer_onnx logs ("Loaded model from ... (providers: [...])").
assert_provider() {
    local logfile="$1" expected="$2" line
    line="$(grep -m1 'Loaded model from' "$logfile" || true)"
    if [[ "$line" != *"providers: ['$expected'"* ]]; then
        fail "expected $expected first, got: ${line:-<no providers line>} ($logfile)"
    fi
    log "  session providers: ${line#*providers: }"
}

infer() {
    local model="$1" config="$2" device="$3" dir="$4"
    mkdir -p "$dir"
    "$PYTHON" -m piper_train.infer_onnx --model "$model" --config "$config" \
        --output-dir "$dir" --text "$TEXT" --language "$LANGUAGE" \
        --device "$device" > "$dir/infer.log" 2>&1 ||
        fail "infer_onnx --device $device (see $dir/infer.log)"
    if grep -q 'Using zero embedding' "$dir/infer.log"; then
        fail "$model needs a speaker embedding (zero-shot base): pass a single-speaker model"
    fi
    compgen -G "$dir/*.wav" > /dev/null || fail "infer_onnx wrote no WAV in $dir"
}

log "== 1. environment ($(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
{ nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv 2>&1 || echo "nvidia-smi not found"; } | tee -a "$REPORT"
check "torch / CUDA environment" env --precision "$PRECISION"

log "== 2. ONNX Runtime"
check "ONNX Runtime GPU" ort --out "$OUT"

SMOKE_PRECISION="32-true"
if "$PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_bf16_supported() else 1)'; then
    SMOKE_PRECISION="bf16-mixed"
fi
log "== 3. smoke pipeline on the GPU (precision $SMOKE_PRECISION)"
set +e
PIPER_PLUS_SMOKE_DEVICE=gpu PIPER_PLUS_SMOKE_PRECISION="$SMOKE_PRECISION" \
    "$PYTHON" -m pytest src/python/smoke_tests -v -s --no-cov -p no:cacheprovider \
    --basetemp "$OUT/smoke" > "$OUT/smoke.log" 2>&1
status=$?
set -e
grep -E '^\[smoke\]|PASSED|FAILED|SKIPPED|ERROR|passed|failed' "$OUT/smoke.log" | tee -a "$REPORT"
[ "$status" -eq 0 ] || fail "smoke pipeline on the GPU (see $OUT/smoke.log)"

log "== 4. node placement of the smoke exports"
SMOKE="$OUT/smoke/training_smoke0"
check "node placement (single speaker)" profile --model "$SMOKE/export/smoke.onnx" \
    --config "$SMOKE/dataset/config.json" --out "$OUT"
check "node placement (fine-tune)" profile --model "$SMOKE/export_finetune/finetune.onnx" \
    --config "$SMOKE/dataset_finetune/config.json" --out "$OUT"

if [ -n "$MODEL" ]; then
    log "== 5. real model: $MODEL"
    check "node placement (real model)" profile --model "$MODEL" --config "$CONFIG" --out "$OUT"
    infer "$MODEL" "$CONFIG" gpu "$OUT/real-gpu"
    assert_provider "$OUT/real-gpu/infer.log" CUDAExecutionProvider
    infer "$MODEL" "$CONFIG" cpu "$OUT/real-cpu"
    assert_provider "$OUT/real-cpu/infer.log" CPUExecutionProvider
    log "  wrote $(ls "$OUT"/real-gpu/*.wav) and $(ls "$OUT"/real-cpu/*.wav): listen to both"
else
    log "== 5. real model: skipped (no --model)"
fi

if [ -n "$BASE_CKPT" ]; then
    log "== 6. fine-tune of $BASE_CKPT on $FT_DATASET ($FT_BATCHES batches, $PRECISION)"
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
        fail "fine-tune run (see $OUT/ft.log)"
    train --max_epochs 2 --resume_from_checkpoint "$OUT/ft/checkpoints/last.ckpt" \
        --default_root_dir "$OUT/ft-resume" > "$OUT/ft-resume.log" 2>&1 ||
        fail "resumed run (see $OUT/ft-resume.log)"
    check "fine-tune / resume checks" finetune-check --base "$BASE_CKPT" \
        --ft "$OUT/ft/checkpoints/last.ckpt" --resumed "$OUT/ft-resume/checkpoints/last.ckpt" \
        --ft-log "$OUT/ft.log" --resume-log "$OUT/ft-resume.log" --batches "$FT_BATCHES"
    "$PYTHON" -m piper_train.export_onnx "$OUT/ft-resume/checkpoints/last.ckpt" "$OUT/ft.onnx" \
        > "$OUT/ft-export.log" 2>&1 || fail "export (see $OUT/ft-export.log)"
    check "node placement (fine-tune export)" profile --model "$OUT/ft.onnx" \
        --config "$FT_DATASET/config.json" --out "$OUT"
    infer "$OUT/ft.onnx" "$FT_DATASET/config.json" gpu "$OUT/ft-gpu"
    assert_provider "$OUT/ft-gpu/infer.log" CUDAExecutionProvider
    infer "$OUT/ft.onnx" "$FT_DATASET/config.json" cpu "$OUT/ft-cpu"
    assert_provider "$OUT/ft-cpu/infer.log" CPUExecutionProvider
    log "  exported $OUT/ft.onnx; wrote $(ls "$OUT"/ft-gpu/*.wav) and $(ls "$OUT"/ft-cpu/*.wav)"
else
    log "== 6. real checkpoint fine-tune: skipped (no --base-ckpt)"
fi

log "== all requested checks passed; report: $REPORT"
