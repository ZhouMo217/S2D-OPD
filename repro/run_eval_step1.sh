#!/usr/bin/env bash
# Step 1: eval-only check of S2D-OPD Table 1 (JustRL-1.5B teacher, Qwen3-1.7B student). No training.
# Usage: bash repro/run_eval_step1.sh [base] [direct] [top10] [random10]   (default: all four)
# Each model: 5 eval sets x 32 samples, temperature 0.7, top_p 0.95 (set inside train_s2d_opd.sh).
set -uo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

declare -A MODEL_PATHS=(
  [base]=/mnt/data-1/models/Qwen3-1.7B
  [direct]=${REPO_ROOT}/models/JustRL-Qwen3-1p7b-DirectOPD
  [top10]=${REPO_ROOT}/models/JustRL-Qwen3-1p7b-Selective-Top10pct
  [random10]=${REPO_ROOT}/models/JustRL-Qwen3-1p7b-Random10pct-seed42
)
TAGS=("$@")
if [ ${#TAGS[@]} -eq 0 ]; then
  TAGS=(base direct top10 random10)
fi

E=${REPO_ROOT}/eval
export PYTHON_BIN=${REPO_ROOT}/.venv/bin/python
# Let verl's ray.init() start a private local cluster instead of `ray stop --force` on the host.
export MANAGE_RAY=False
export LOGGER="['console']"
# On this AMX CPU, importing vllm (-> torch._inductor) requests AMX state, after which
# faulthandler's ~9KB sigaltstack is too small and ray.init fails with ENOMEM.
# Enabling faulthandler at interpreter start installs the stack before that happens.
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export TEST_DATASET="['${E}/aime24.parquet','${E}/aime25.parquet','${E}/aime26.parquet','${E}/hmmt_nov_2025.parquet','${E}/hmmt_feb_2026.parquet']"
# Paper Table 2 uses 31,744; the repo default is 32768.
export MAX_VAL_RESP_LENGTH=${MAX_VAL_RESP_LENGTH:-31744}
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
  path=${MODEL_PATHS[$tag]:-}
  if [ -z "${path}" ] || [ ! -d "${path}" ]; then
    echo "Unknown tag or missing model dir: ${tag} -> ${path}" >&2
    continue
  fi
  name=step1_eval_${tag}
  # The metrics line is printed by a Ray actor, so it has a "(TaskRunner pid=...)" prefix.
  if grep -q 'step:0 - .*val-core/' "${LOG_ROOT}/${name}.log" 2>/dev/null; then
    echo "=== skip ${tag}: metrics already in ${LOG_ROOT}/${name}.log"
    continue
  fi
  echo "=== $(date '+%F %T') eval ${tag}: ${path}"
  EXPERIMENT_NAME=${name} bash scripts/eval.sh "${path}" || echo "=== FAILED: ${tag} (see ${LOG_ROOT}/${name}.log)"
done

"${PYTHON_BIN}" repro/summarize.py
echo "STEP1_DONE"
