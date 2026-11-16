#!/usr/bin/env bash
# Isolated env for S2D-OPD eval-only reproduction (step 1).
# Lives in S2D-OPD/.venv; does not touch system python3.12 or the GLM-5.3 vllm service.
# Pins follow verl/scripts/install_vllm_sglang_mcore.sh (sglang / Megatron skipped)
# and the authors' docker tag cu128-py312-np226.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

# Same index as /etc/pip.conf (uv does not read pip.conf).
export UV_INDEX_URL=${UV_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
PY=${REPO_ROOT}/.venv/bin/python

if [ ! -x "${PY}" ]; then
  uv venv .venv --python /usr/local/bin/python3.12
fi

# vllm 0.11.0 pins torch 2.8.0 (cu128); resolve everything in one pass.
uv pip install --python "${PY}" \
  "vllm==0.11.0" \
  "transformers>=4.56.0,<4.58" \
  "numpy==2.2.6" \
  "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
  "pyarrow>=19,<22" \
  "datasets>=3.6,<4.2" \
  "pandas<3" \
  "ray[default]>=2.41.0" \
  accelerate peft hf-transfer torchdata codetiming hydra-core \
  pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
  nvidia-ml-py fastapi uvicorn optree pydantic grpcio packaging \
  latex2sympy2_extended math-verify \
  "flashinfer-python==0.3.1"

# flash-attn wheel must match torch's C++ ABI.
ABI=$("${PY}" -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
FA_WHL="flash_attn-2.8.1+cu12torch2.8cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"
uv pip install --python "${PY}" --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/${FA_WHL}"

# Smoke test: imports only, no GPU work.
PYTHONPATH="${REPO_ROOT}/verl" "${PY}" - <<'EOF'
import torch, vllm, transformers, flash_attn, ray, tensordict, numpy, math_verify
import verl.trainer.main_ppo  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "abi", torch._C._GLIBCXX_USE_CXX11_ABI)
print("vllm", vllm.__version__, "transformers", transformers.__version__, "flash_attn", flash_attn.__version__)
print("ray", ray.__version__, "tensordict", tensordict.__version__, "numpy", numpy.__version__)
print("SETUP_OK")
EOF
