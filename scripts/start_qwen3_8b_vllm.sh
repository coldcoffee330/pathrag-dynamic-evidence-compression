#!/usr/bin/env bash
set -euo pipefail

# Start Qwen3-8B vLLM server using the PathRAG repository's existing .venv.
# Expected project location:
# /home/ubuntu/llm/zh/PathRAG/pathrag-dynamic-evidence-demo

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}
PATHRAG_ROOT=${PATHRAG_ROOT:-$(cd "${PROJECT_DIR}/.." && pwd)}
MODEL_PATH=${MODEL_PATH:-/home/ubuntu/llm/base_llm/Qwen/Qwen3-8B}
SERVING_GPU=${SERVING_GPU:-3}

if [[ ! -f "${PATHRAG_ROOT}/.venv/bin/activate" ]]; then
  echo "[ERROR] Python environment not found: ${PATHRAG_ROOT}/.venv/bin/activate"
  exit 1
fi

cd "${PATHRAG_ROOT}"
# shellcheck disable=SC1091
source .venv/bin/activate

export HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
unset TRANSFORMERS_CACHE || true

CUDA_VISIBLE_DEVICES="${SERVING_GPU}" python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name qwen-local \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8003 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --max-num-seqs 4
