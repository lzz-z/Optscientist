#!/usr/bin/env bash
# ============================================================
# 启动 OpenEvolve DSL 优化器搜索
# ============================================================
# 前提条件：
#   1. vLLM 已在 GPU 4,5,6,7 上运行（localhost:8000）
#      如未运行，请先执行：
#      CUDA_VISIBLE_DEVICES=4,5,6,7 uv run vllm serve \
#        Qwen/Qwen3-Coder-30B-A3B-Instruct \
#        --tensor-parallel-size 4 --port 8000 &
#   2. 训练在 GPU 0 上运行（TRAIN_GPU=0）
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTORESEARCH_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON_BIN="${AUTORESEARCH_PYTHON_BIN:-python3}"
export AUTORESEARCH_SERVED_MODEL_NAME="${AUTORESEARCH_SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
OPENEVOLVE_DIR="$AUTORESEARCH_DIR/third_party/openevolve"
DSL_COMPILER_DIR="$AUTORESEARCH_DIR/third_party/nanoGPT_visual/auto_design"

# 训练 GPU
export TRAIN_GPU="${TRAIN_GPU:-0}"
export CUDA_VISIBLE_DEVICES="$TRAIN_GPU"   # 评估器子进程继承此设置

# 结果输出目录
OUTPUT_DIR="${SCRIPT_DIR}/openevolve_results"

echo "=========================================="
echo " OpenEvolve DSL Optimizer Search"
echo "=========================================="
echo " Work dir    : $AUTORESEARCH_DIR"
echo " Train GPU   : $TRAIN_GPU"
echo " Output dir  : $OUTPUT_DIR"
echo " vLLM URL    : ${VLLM_BASE_URL:-http://localhost:8000/v1}"
echo "=========================================="

# ── 检查 vLLM 服务是否就绪 ─────────────────────────────────────────────────
echo "[run] Checking vLLM health..."
VLLM_URL="${VLLM_BASE_URL:-http://localhost:8000}"
MAX_WAIT=120
WAITED=0
until curl -sf "${VLLM_URL}/health" > /dev/null 2>&1; do
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "[run] ERROR: vLLM not ready after ${MAX_WAIT}s. Start it first."
        echo "  Run: CUDA_VISIBLE_DEVICES=4,5,6,7 uv run vllm serve <model> --tensor-parallel-size 4 --port 8000 &"
        exit 1
    fi
    echo "[run] Waiting for vLLM... (${WAITED}s)"
    sleep 10
    WAITED=$((WAITED + 10))
done
echo "[run] vLLM is ready."

# ── 确认 openevolve 可用 ───────────────────────────────────────────────────
"$PYTHON_BIN" -c "import sys; sys.path.insert(0,'$OPENEVOLVE_DIR'); import openevolve; print('[run] openevolve imported OK')"

# ── 启动进化 ───────────────────────────────────────────────────────────────
echo "[run] Starting evolution..."
cd "$AUTORESEARCH_DIR"

OE_DIR="$SCRIPT_DIR"

"$PYTHON_BIN" - "$OE_DIR" "$OPENEVOLVE_DIR" "$DSL_COMPILER_DIR" <<'PYEOF'
import sys, os

OE_DIR, OPENEVOLVE_DIR, DSL_COMPILER_DIR = sys.argv[1:4]

# 加入 openevolve 和 DSL 编译器路径
sys.path.insert(0, OPENEVOLVE_DIR)
sys.path.insert(0, DSL_COMPILER_DIR)

from openevolve import run_evolution

# 切换到 openevolve_optimizer/ 目录（config.yaml 里的相对路径从此展开）
os.chdir(OE_DIR)

result = run_evolution(
    initial_program='initial_program.py',
    evaluator='evaluator.py',
    config='config.yaml',
    output_dir='openevolve_results',
)

print("\n" + "="*60)
print("EVOLUTION COMPLETE")
print("="*60)
print(f"Best val_bpb  : {result.metrics.get('val_bpb', 'N/A'):.4f}")
print(f"Best score    : {result.best_score:.4f}")
print(f"Opt state mem : {result.metrics.get('opt_state_mem_mb', 'N/A'):.0f} MB")
print(f"n_states      : {result.metrics.get('n_states', 'N/A')}")
print("\nBest DSL program:")
print("-"*60)
print(result.best_code)
PYEOF
