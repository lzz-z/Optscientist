#!/bin/bash
# =============================================================================
# autoresearch 自动研究启动脚本
# - GPU 4,5,6,7: 运行 vLLM 服务 (Qwen3-Coder-30B-A3B-Instruct)
# - GPU 0:       运行 autoresearch 训练迭代 (train.py, 5分钟/次)
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(dirname "$SCRIPT_DIR")"
VLLM_PORT=8000
VLLM_LOG="/tmp/vllm_server.log"
AGENT_LOG="/tmp/autoresearch_agent.log"
CONDA_PYTHON="${AUTORESEARCH_PYTHON_BIN:-python3}"
MODEL_PATH="${AUTORESEARCH_VLLM_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
SERVED_MODEL_NAME="${AUTORESEARCH_SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
VLLM_GPUS="${AUTORESEARCH_VLLM_GPUS:-4,5,6,7}"
TRAIN_GPU_ID="${AUTORESEARCH_TRAIN_GPU:-0}"
IFS=',' read -ra GPU_ARRAY <<< "$VLLM_GPUS"
TP_SIZE="${#GPU_ARRAY[@]}"

echo "========================================================"
echo "  autoresearch 自动研究系统"
echo "  vLLM: GPU 4,5,6,7  |  训练: GPU 0"
echo "  Python: $CONDA_PYTHON"
echo "========================================================"

# ---------------------------------------------------------------------------
# 1. 启动 vLLM 服务（后台）
# ---------------------------------------------------------------------------
echo "[vLLM] 启动服务（GPU $VLLM_GPUS，端口 $VLLM_PORT）..."

# 杀掉旧的 vLLM 进程（如有）
pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2

CUDA_VISIBLE_DEVICES="$VLLM_GPUS" \
    nohup "$CONDA_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_PATH" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --tensor-parallel-size "$TP_SIZE" \
        --host "0.0.0.0" \
        --port "$VLLM_PORT" \
        --max-model-len 16384 \
        --gpu-memory-utilization 0.90 \
        --trust-remote-code \
        --enable-prefix-caching \
        --disable-log-requests \
    > "$VLLM_LOG" 2>&1 &

VLLM_PID=$!
echo "[vLLM] 进程 PID=$VLLM_PID，日志: $VLLM_LOG"

# ---------------------------------------------------------------------------
# 3. 等待 vLLM 就绪
# ---------------------------------------------------------------------------
echo "[vLLM] 等待服务就绪（最长 5 分钟）..."
MAX_WAIT=300
ELAPSED=0
while true; do
    if curl -s "http://localhost:$VLLM_PORT/v1/models" > /dev/null 2>&1; then
        echo "[vLLM] ✅ 服务就绪！"
        break
    fi

    # 检查 vLLM 是否崩溃
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "[vLLM] ❌ vLLM 进程已退出，查看日志："
        tail -30 "$VLLM_LOG"
        exit 1
    fi

    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "[vLLM] ❌ 超时！查看日志："
        tail -30 "$VLLM_LOG"
        exit 1
    fi

    sleep 5
    ELAPSED=$((ELAPSED + 5))
    echo "[vLLM] 等待中... ${ELAPSED}s / ${MAX_WAIT}s"
done

# ---------------------------------------------------------------------------
# 4. 启动 agent
# ---------------------------------------------------------------------------
echo ""
echo "[Agent] 启动 autoresearch agent（GPU 0 训练）..."
echo "[Agent] 日志: $AGENT_LOG"
echo ""

export VLLM_BASE_URL="http://localhost:$VLLM_PORT/v1"
export TRAIN_GPU="$TRAIN_GPU_ID"

# 捕获信号，退出时一并停止 vLLM
cleanup() {
    echo ""
    echo "[Cleanup] 停止 vLLM 服务（PID=$VLLM_PID）..."
    kill $VLLM_PID 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM

# 运行 agent（前台，输出同时写入日志）
"$CONDA_PYTHON" "$SCRIPT_DIR/agent.py" 2>&1 | tee "$AGENT_LOG"

# 如果 agent 退出，也停止 vLLM
cleanup
