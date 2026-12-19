#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.json}"
DATA_DIR="${DATA_DIR:-data/beyond_beat}"
OUT_ROOT="${OUT_ROOT:-runs}"
EVAL_DIR="${EVAL_DIR:-eval/generated}"
RESULTS_JSON="${RESULTS_JSON:-eval/results.json}"
DEVICE="${DEVICE:-cuda}"

EPOCHS="${EPOCHS:-400}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-15}"
MIN_LR="${MIN_LR:-2e-5}"
VAL_EVERY="${VAL_EVERY:-10}"
SAVE_EVERY="${SAVE_EVERY:-100}"

OVERLAP="${OVERLAP:-30}"
MOTIF_GUIDANCE="${MOTIF_GUIDANCE:-3.5}"
COMPLETION_GUIDANCE="${COMPLETION_GUIDANCE:-1.0}"
ROOT_SG_WINDOW="${ROOT_SG_WINDOW:-11}"
ROT_SG_WINDOW="${ROT_SG_WINDOW:-7}"
SEEDS="${SEEDS:-1234 1235 1236}"

PARALLEL="${PARALLEL:-0}"
MOTIF_GPU="${MOTIF_GPU:-0}"
COMP_GPU="${COMP_GPU:-1}"

if [[ -z "${EXTRA_CUDA_FLAGS+x}" ]]; then
  if [[ "$DEVICE" == cuda* ]]; then
    EXTRA_CUDA_FLAGS="--amp --tf32"
  else
    EXTRA_CUDA_FLAGS=""
  fi
fi

CUDA_ARGS=()
if [[ -n "$EXTRA_CUDA_FLAGS" ]]; then
  read -r -a CUDA_ARGS <<< "$EXTRA_CUDA_FLAGS"
fi

INFER_TF32_ARGS=()
if [[ "$DEVICE" == cuda* ]]; then
  INFER_TF32_ARGS=(--tf32)
fi

read -r -a SEED_LIST <<< "$SEEDS"
if [[ "${#SEED_LIST[@]}" -eq 0 ]]; then
  echo "SEEDS must contain at least one integer seed" >&2
  exit 1
fi

run_train() {
  local stage="$1"
  local out_dir="$2"
  "$PYTHON" train.py \
    --stage "$stage" \
    --config "$CONFIG" \
    --data "$DATA_DIR" \
    --output "$out_dir" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr-schedule cosine \
    --warmup-epochs "$WARMUP_EPOCHS" \
    --min-lr "$MIN_LR" \
    --ema-warmup \
    --cache-ram \
    --val-every "$VAL_EVERY" \
    --save-every "$SAVE_EVERY" \
    ${CUDA_ARGS[@]+"${CUDA_ARGS[@]}"}
}

mkdir -p "$OUT_ROOT" "$(dirname "$RESULTS_JSON")" "$EVAL_DIR"

if [[ "$PARALLEL" == "1" ]]; then
  CUDA_VISIBLE_DEVICES="$MOTIF_GPU" run_train motif "$OUT_ROOT/motif" &
  PID_MOTIF=$!
  CUDA_VISIBLE_DEVICES="$COMP_GPU" run_train completion "$OUT_ROOT/completion" &
  PID_COMP=$!
  wait "$PID_MOTIF"
  wait "$PID_COMP"
else
  run_train motif "$OUT_ROOT/motif"
  run_train completion "$OUT_ROOT/completion"
fi

MOTIF_CKPT="$OUT_ROOT/motif/motif_ep${EPOCHS}.pt"
COMP_CKPT="$OUT_ROOT/completion/completion_ep${EPOCHS}.pt"

"$PYTHON" infer.py \
  --motif-checkpoint "$MOTIF_CKPT" \
  --completion-checkpoint "$COMP_CKPT" \
  --data "$DATA_DIR" \
  --split test \
  --output-dir "$EVAL_DIR" \
  --seeds "${SEED_LIST[@]}" \
  --motif-guidance "$MOTIF_GUIDANCE" \
  --completion-guidance "$COMPLETION_GUIDANCE" \
  --root-sg-window "$ROOT_SG_WINDOW" \
  --rot-sg-window "$ROT_SG_WINDOW" \
  --overlap "$OVERLAP" \
  --device "$DEVICE" \
  ${INFER_TF32_ARGS[@]+"${INFER_TF32_ARGS[@]}"}

SEED_DIRS=()
for seed in "${SEED_LIST[@]}"; do
  SEED_DIRS+=("$EVAL_DIR/seed_${seed}")
done

"$PYTHON" evaluate.py \
  --data "$DATA_DIR" \
  --multi-seed-dirs "${SEED_DIRS[@]}" \
  --split test \
  --device "$DEVICE" \
  --output "$RESULTS_JSON"
