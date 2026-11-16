#!/usr/bin/env bash
# Convert one FSDP checkpoint to HF and evaluate it on the three held-out sets.
# Usage: bash repro/eval_checkpoint_holdout.sh <fsdp_checkpoint_dir> <experiment_tag>
set -euo pipefail

R=/mnt/workspace/data/mayue/research/S2D-OPD
CKPT=${1:?usage: eval_checkpoint_holdout.sh <fsdp_checkpoint_dir> <experiment_tag>}
TAG=${2:?usage: eval_checkpoint_holdout.sh <fsdp_checkpoint_dir> <experiment_tag>}
HF=${CKPT%/}_hf

export PYTHON_BIN=$R/.venv/bin/python
export PYTHONFAULTHANDLER=1
if [[ "${CKPT%/}" == *_hf ]]; then
  HF=${CKPT%/}
else
  HF=${CKPT%/}_hf
  bash "$R/scripts/convert_fsdp_to_hf.sh" "$CKPT" "$HF"
fi

export ACTOR_MODEL_PATH=$HF
export TEST_DATASET="['$R/eval/aime26_clean.parquet','$R/eval/hmmt_nov_2025.parquet','$R/eval/hmmt_feb_2026.parquet']"
export TRAIN_DATASET=$R/eval/aime24.parquet
export EXPERIMENT_NAME=$TAG
export MAX_VAL_RESP_LENGTH=31744
export VAL_N=32
export MANAGE_RAY=False
export PYTHONFAULTHANDLER=1
export LOGGER="['console']"

echo "=== eval $TAG from $HF $(date '+%F %T')"
bash "$R/scripts/eval.sh"
echo "=== eval $TAG done rc=$? $(date '+%F %T')"
