#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
KEEPALIVE_GPUS="${KEEPALIVE_GPUS:-0,1,2,3}"
KEEPALIVE_CONDA_ENV="${KEEPALIVE_CONDA_ENV:-nanogpt}"
SKIP_KEEPALIVE="${SKIP_KEEPALIVE:-0}"

CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/openevolve_optimizer/config.yaml}"
INITIAL_PROGRAM="${INITIAL_PROGRAM:-$ROOT_DIR/openevolve_optimizer/initial_program.py}"
EVALUATION_FILE="${EVALUATION_FILE:-$ROOT_DIR/openevolve_optimizer/evaluator.py}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/openevolve_optimizer/multi_agent_runs/run_${TIMESTAMP}}"

if [[ -n "${AUTORESEARCH_MULTI_AGENT_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$AUTORESEARCH_MULTI_AGENT_PYTHON_BIN"
elif [[ -x "$ROOT_DIR/.venv/bin/python3" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python3"
else
  PYTHON_BIN="${AUTORESEARCH_PYTHON_BIN:-python3}"
fi

KEEPALIVE_SCRIPT="${KEEPALIVE_SCRIPT:-$ROOT_DIR/../gpu_run.py}"
if [[ ! -f "$KEEPALIVE_SCRIPT" ]]; then
  KEEPALIVE_SCRIPT="$ROOT_DIR/gpu_run.py"
fi

MAX_STAGE1_ROUNDS="${MAX_STAGE1_ROUNDS:-}"
MAX_STAGE2_ROUNDS="${MAX_STAGE2_ROUNDS:-}"
SEARCH_SEED="${SEARCH_SEED:-}"
REASONING_EFFORT="${REASONING_EFFORT:-}"

echo "============================================================"
echo " Multi-Agent Optimizer Search"
echo "============================================================"
echo " Root dir          : $ROOT_DIR"
echo " Python            : $PYTHON_BIN"
echo " Config            : $CONFIG_PATH"
echo " Initial program   : $INITIAL_PROGRAM"
echo " Evaluation file   : $EVALUATION_FILE"
echo " Search GPUs       : $TRAIN_GPUS"
echo " Output dir        : $OUTPUT_DIR"
echo " Keepalive GPUs    : $KEEPALIVE_GPUS"
echo " Keepalive script  : $KEEPALIVE_SCRIPT"
echo "============================================================"

CMD=(
  "$PYTHON_BIN"
  "$ROOT_DIR/multi_agent_search.py"
  --config "$CONFIG_PATH"
  --output-dir "$OUTPUT_DIR"
  --initial-program "$INITIAL_PROGRAM"
  --evaluation-file "$EVALUATION_FILE"
  --train-gpu "$TRAIN_GPUS"
)

if [[ -n "$MAX_STAGE1_ROUNDS" ]]; then
  CMD+=(--max-stage1-rounds "$MAX_STAGE1_ROUNDS")
fi

if [[ -n "$MAX_STAGE2_ROUNDS" ]]; then
  CMD+=(--max-stage2-rounds "$MAX_STAGE2_ROUNDS")
fi

if [[ -n "$SEARCH_SEED" ]]; then
  CMD+=(--seed "$SEARCH_SEED")
fi

if [[ -n "$REASONING_EFFORT" ]]; then
  CMD+=(--reasoning-effort "$REASONING_EFFORT")
fi

CMD+=("$@")

echo "[run] Starting multi-agent search..."
set +e
"${CMD[@]}"
SEARCH_EXIT_CODE=$?
set -e
echo "[run] Multi-agent search finished with exit code: $SEARCH_EXIT_CODE"

if [[ "$SKIP_KEEPALIVE" == "1" ]]; then
  echo "[run] SKIP_KEEPALIVE=1, not starting gpu_run."
  exit "$SEARCH_EXIT_CODE"
fi

echo "[run] Starting gpu keepalive: python $KEEPALIVE_SCRIPT $KEEPALIVE_GPUS"

activate_conda() {
  local conda_exe=""
  local conda_base=""

  if [[ -n "${CONDA_EXE:-}" ]]; then
    conda_exe="$CONDA_EXE"
  elif command -v conda >/dev/null 2>&1; then
    conda_exe="$(command -v conda)"
  fi

  if [[ -z "$conda_exe" ]]; then
    return 1
  fi

  conda_base="$("$conda_exe" info --base 2>/dev/null || true)"
  if [[ -n "$conda_base" && -f "$conda_base/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "$conda_base/etc/profile.d/conda.sh"
    conda activate "$KEEPALIVE_CONDA_ENV"
    return 0
  fi

  return 1
}

if ! activate_conda; then
  echo "[run] WARN: failed to activate conda env '$KEEPALIVE_CONDA_ENV'; using current python."
fi

exec python "$KEEPALIVE_SCRIPT" "$KEEPALIVE_GPUS"
