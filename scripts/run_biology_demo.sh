#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}
PATHRAG_ROOT=${PATHRAG_ROOT:-$(cd "${PROJECT_DIR}/.." && pwd)}
QUESTION_FILE=${QUESTION_FILE:-${PATHRAG_ROOT}/processed_dataset/biology/biology_qa_test.jsonl}
TEST_LIMIT=${TEST_LIMIT:-60}
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_DIR}/results/biology_n${TEST_LIMIT}}
RESUME_BASELINE=${RESUME_BASELINE:-0}

if [[ ! -f "${PATHRAG_ROOT}/.venv/bin/activate" ]]; then
  echo "[ERROR] Python environment not found: ${PATHRAG_ROOT}/.venv/bin/activate"
  exit 1
fi
if [[ ! -d "${PATHRAG_ROOT}/PathRAG" ]]; then
  echo "[ERROR] PathRAG package directory not found: ${PATHRAG_ROOT}/PathRAG"
  exit 1
fi
if [[ ! -f "${QUESTION_FILE}" ]]; then
  echo "[ERROR] Question file not found: ${QUESTION_FILE}"
  exit 1
fi

cd "${PATHRAG_ROOT}"
# shellcheck disable=SC1091
source .venv/bin/activate

export PYTHONPATH="${PATHRAG_ROOT}:${PROJECT_DIR}:${PYTHONPATH:-}"
export HF_HOME=${HF_HOME:-${HOME}/.cache/huggingface}
unset TRANSFORMERS_CACHE || true

# Local Jina embedding runs in the benchmark process.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
export EMBEDDING_DEVICE=${EMBEDDING_DEVICE:-cuda:0}
export EMBEDDING_BACKEND=${EMBEDDING_BACKEND:-local_jina_v5}

# The Qwen3-8B OpenAI-compatible service is expected on port 8003.
export LLM_MODEL=${LLM_MODEL:-qwen-local}
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://127.0.0.1:8003/v1}
export OPENAI_API_BASE=${OPENAI_API_BASE:-http://127.0.0.1:8003/v1}
export LLM_API_BASE=${LLM_API_BASE:-http://127.0.0.1:8003/v1}
export OPENAI_API_KEY=${OPENAI_API_KEY:-EMPTY}
export LLM_API_KEY=${LLM_API_KEY:-EMPTY}
export JUDGE_MODEL=${JUDGE_MODEL:-qwen-local}
export JUDGE_BASE_URL=${JUDGE_BASE_URL:-http://127.0.0.1:8003/v1}
export JUDGE_API_KEY=${JUDGE_API_KEY:-EMPTY}
export NO_PROXY=localhost,127.0.0.1,0.0.0.0
export no_proxy=localhost,127.0.0.1,0.0.0.0

if ! curl -fsS http://127.0.0.1:8003/v1/models >/dev/null; then
  echo "[ERROR] vLLM endpoint is unavailable: http://127.0.0.1:8003/v1/models"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

BENCHMARK_ARGS=(
  --working-dir "${PATHRAG_ROOT}/data"
  --question-file "${QUESTION_FILE}"
  --output-dir "${OUTPUT_DIR}"
  --mode hybrid
  --top-k 60
  --test-limit "${TEST_LIMIT}"
  --concurrency 4
  --response-type "Multiple Paragraphs"
  --max-tokens 1024
  --min-output-tokens 64
  --context-safety-tokens 32
  --context-overflow-retries 2
  --request-retries 2
  --temperature 0
  --top-p 1
  --judge-concurrency 1
  --judge-max-tokens 1024
  --judge-retries 2
  --judge-context-max-chars 20000
  --win-tie-threshold 0.15
  --save-detail-count 0
)

if [[ "${RESUME_BASELINE}" == "1" ]]; then
  BENCHMARK_ARGS+=(--resume-baseline)
else
  BENCHMARK_ARGS+=(--clean-output)
fi

python "${PROJECT_DIR}/src/run_pathrag_demo.py" "${BENCHMARK_ARGS[@]}"
python "${PROJECT_DIR}/src/plot_results.py" \
  --input "${OUTPUT_DIR}/samples.csv" \
  --output-dir "${OUTPUT_DIR}/figures" \
  --dpi 300

echo "[DONE] Results written to ${OUTPUT_DIR}"
