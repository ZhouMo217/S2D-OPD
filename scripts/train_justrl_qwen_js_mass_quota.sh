#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Adaptive-budget variant of the top-10% run: instead of a fixed 10% of positions, keep per
# response the fewest tokens that cover JS_MASS_FRACTION of its divergence mass (default 0.5,
# which matches ~10% on average for the JustRL teacher pair).
# JS_BUDGET_NORMALIZE=True rescales the loss to the fixed JS_TOP_FRACTION reference budget so
# that a varying keep ratio does not also change the update magnitude.

export PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export NUM_NODES=${NUM_NODES:-1}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-justrl_qwen3_1p7b_js_mass_quota_kl_8xh200}
export JS_TOKEN_FILTER_ENABLED=${JS_TOKEN_FILTER_ENABLED:-True}
export JS_TOP_FRACTION=${JS_TOP_FRACTION:-0.10}
export JS_TOKEN_SELECTION_MODE=mass_quota
export JS_TOKEN_SELECTION_AGGREGATION=response-agg
export JS_MASS_FRACTION=${JS_MASS_FRACTION:-0.5}
export JS_MASS_MIN_FRACTION=${JS_MASS_MIN_FRACTION:-0.02}
export JS_MASS_MAX_FRACTION=${JS_MASS_MAX_FRACTION:-0.25}
export JS_BUDGET_NORMALIZE=${JS_BUDGET_NORMALIZE:-True}
export USE_KL_LOSS=${USE_KL_LOSS:-True}
export ADAPTIVE_KL_LOSS_COEF=${ADAPTIVE_KL_LOSS_COEF:-True}

export MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-128}
export TEST_FREQ=${TEST_FREQ:-20}
export SAVE_FREQ=${SAVE_FREQ:-20}
export VAL_N=${VAL_N:-32}

export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.75}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-65536}

exec bash "${SCRIPT_DIR}/train_s2d_opd.sh"
