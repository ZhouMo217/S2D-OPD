#!/usr/bin/env bash
# Step 2: same-budget training of dense / top10 / random10 (300 steps each, AIME24/25 val + checkpoint every 20 steps).
# Usage: bash repro/run_train_step2.sh [dense] [top10] [random10]   (default: all three, one after another)
# Re-running a group resumes from its latest checkpoint (trainer.resume_mode=auto); finished groups are skipped.
set -uo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

TOTAL_STEPS=300
declare -A SCRIPTS=(
  [dense]=scripts/train_s2d_opd.sh
  [top10]=scripts/train_justrl_qwen_js_top10.sh
  [random10]=scripts/train_justrl_qwen_random_top10.sh
)
TAGS=("$@")
if [ ${#TAGS[@]} -eq 0 ]; then
  TAGS=(dense top10 random10)
fi

export PYTHON_BIN=${REPO_ROOT}/.venv/bin/python
# Let verl's ray.init() start a private local cluster instead of `ray stop --force` on the host.
export MANAGE_RAY=False
export LOGGER="['console']"
# See run_eval_step1.sh: ray.init fails with ENOMEM on this AMX CPU without it.
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export ACTOR_MODEL_PATH=/mnt/data-1/models/Qwen3-1.7B
# Same as step 1 and paper Table 2; the script default is 32768.
export MAX_VAL_RESP_LENGTH=${MAX_VAL_RESP_LENGTH:-31744}
export TOTAL_TRAINING_STEPS=${TOTAL_STEPS}
export LOG_ROOT=${REPO_ROOT}/logs
export OUTPUT_ROOT=${REPO_ROOT}/checkpoints

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "Missing ${PYTHON_BIN}; run: bash repro/setup_env.sh" >&2
  exit 1
fi

# The GLM-5.3 vllm service (tmux glm53_vllm_8080) must be stopped while this runs.
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "${BUSY}" -gt 0 ]; then
  echo "GPUs are in use; refusing to start:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi

for tag in "${TAGS[@]}"; do
  script=${SCRIPTS[$tag]:-}
  if [ -z "${script}" ]; then
    echo "Unknown tag: ${tag}" >&2
    continue
  fi
  name=step2_${tag}
  if [ -d "${OUTPUT_ROOT}/${name}/global_step_${TOTAL_STEPS}" ]; then
    echo "=== skip ${tag}: ${OUTPUT_ROOT}/${name}/global_step_${TOTAL_STEPS} exists"
    continue
  fi
  echo "=== $(date '+%F %T') train ${tag}: ${script}"
  if [ "${tag}" = dense ]; then
    EXPERIMENT_NAME=${name} JS_TOKEN_FILTER_ENABLED=False bash "${script}"
  else
    EXPERIMENT_NAME=${name} bash "${script}"
  fi
  if [ -d "${OUTPUT_ROOT}/${name}/global_step_${TOTAL_STEPS}" ]; then
    echo "=== $(date '+%F %T') done ${tag}"
  else
    echo "=== $(date '+%F %T') FAILED: ${tag} (see ${LOG_ROOT}/${name}.log)"
  fi
done
echo "STEP2_DONE"
