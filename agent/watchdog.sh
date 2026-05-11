#!/bin/bash
# watchdog.sh —— 守护进程脚本
# 在 tmux 里运行，自动重启 vLLM 和 agent，永不停止。
# 用法: bash watchdog.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON="${AUTORESEARCH_PYTHON_BIN:-python3}"
MODEL="${AUTORESEARCH_VLLM_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
SERVED_MODEL_NAME="${AUTORESEARCH_SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
VLLM_GPUS="${AUTORESEARCH_VLLM_GPUS:-4,5,6,7}"
AGENT_GPU="${AUTORESEARCH_TRAIN_GPU:-0}"
IFS=',' read -ra GPU_ARRAY <<< "$VLLM_GPUS"
TP_SIZE="${#GPU_ARRAY[@]}"
AGENT_SCRIPT="$WORK_DIR/agent/agent.py"
VLLM_LOG="/tmp/vllm_server.log"
AGENT_LOG="/tmp/autoresearch_agent.log"
VLLM_PORT=8000
VLLM_PID_FILE="/tmp/watchdog_vllm.pid"
AGENT_PID_FILE="/tmp/watchdog_agent.pid"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

# ── 颜色输出 ────────────────────────────────────────────────────────────────
log()  { echo "[$(date '+%H:%M:%S')] $*"; }
info() { echo -e "\033[32m[$(date '+%H:%M:%S')] $*\033[0m"; }
warn() { echo -e "\033[33m[$(date '+%H:%M:%S')] $*\033[0m"; }
err()  { echo -e "\033[31m[$(date '+%H:%M:%S')] $*\033[0m"; }

# ── 进程存活检测 ─────────────────────────────────────────────────────────────
pid_alive() {
    local pid="$1"
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

vllm_healthy() {
    curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1
}

# ── 启动 vLLM ────────────────────────────────────────────────────────────────
start_vllm() {
    info "[vLLM] 启动服务（GPU ${VLLM_GPUS}，端口 ${VLLM_PORT}）..."
    export CUDA_VISIBLE_DEVICES="$VLLM_GPUS"

    nohup "$PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --tensor-parallel-size "$TP_SIZE" \
        --host 0.0.0.0 \
        --port "$VLLM_PORT" \
        --max-model-len 32768 \
        --gpu-memory-utilization 0.90 \
        --trust-remote-code \
        --enable-prefix-caching \
        --disable-log-requests \
        > "$VLLM_LOG" 2>&1 &

    local pid=$!
    echo "$pid" > "$VLLM_PID_FILE"
    info "[vLLM] PID=$pid，等待就绪（最长 5 分钟）..."

    for i in $(seq 1 60); do
        sleep 5
        if ! pid_alive "$pid"; then
            err "[vLLM] 进程意外退出，最后 10 行日志："
            tail -10 "$VLLM_LOG" | sed 's/^/    /'
            return 1
        fi
        if vllm_healthy; then
            info "[vLLM] ✅ 服务就绪（等待 $((i*5))s）"
            return 0
        fi
        log "[vLLM] 等待中... $((i*5))s / 300s"
    done

    err "[vLLM] ❌ 超时未就绪，强制杀掉重试"
    kill "$pid" 2>/dev/null || true
    return 1
}

# ── 启动 Agent ────────────────────────────────────────────────────────────────
start_agent() {
    info "[Agent] 启动 autoresearch agent（GPU ${AGENT_GPU}）..."
    export CUDA_VISIBLE_DEVICES="$AGENT_GPU"

    nohup "$PYTHON" -u "$AGENT_SCRIPT" >> "$AGENT_LOG" 2>&1 &

    local pid=$!
    echo "$pid" > "$AGENT_PID_FILE"
    info "[Agent] PID=$pid，日志: $AGENT_LOG"
}

# ── 清理函数（Ctrl+C 时执行）────────────────────────────────────────────────
cleanup() {
    warn "[Watchdog] 收到信号，关闭所有子进程..."
    local vllm_pid agent_pid
    vllm_pid=$(cat "$VLLM_PID_FILE" 2>/dev/null || echo "")
    agent_pid=$(cat "$AGENT_PID_FILE" 2>/dev/null || echo "")
    [[ -n "$agent_pid" ]] && kill "$agent_pid" 2>/dev/null || true
    [[ -n "$vllm_pid"  ]] && kill "$vllm_pid"  2>/dev/null || true
    # 等待子进程退出
    sleep 3
    [[ -n "$agent_pid" ]] && kill -9 "$agent_pid" 2>/dev/null || true
    [[ -n "$vllm_pid"  ]] && kill -9 "$vllm_pid"  2>/dev/null || true
    rm -f "$VLLM_PID_FILE" "$AGENT_PID_FILE"
    warn "[Watchdog] 已退出"
    exit 0
}
trap cleanup SIGINT SIGTERM

# ── 主守护循环 ────────────────────────────────────────────────────────────────
info "========================================================"
info "  autoresearch 守护脚本（watchdog）启动"
info "  vLLM: GPU 4,5,6,7  |  Agent: GPU 0"
info "  按 Ctrl+C 停止所有服务"
info "========================================================"

# 先杀掉之前可能残留的进程，避免 GPU 冲突
old_vllm=$(cat "$VLLM_PID_FILE" 2>/dev/null || echo "")
old_agent=$(cat "$AGENT_PID_FILE" 2>/dev/null || echo "")
[[ -n "$old_agent" ]] && kill "$old_agent" 2>/dev/null || true
[[ -n "$old_vllm"  ]] && kill "$old_vllm"  2>/dev/null || true
sleep 2

RESTART_COUNT=0

while true; do
    VLLM_PID=$(cat "$VLLM_PID_FILE" 2>/dev/null || echo "")
    AGENT_PID=$(cat "$AGENT_PID_FILE" 2>/dev/null || echo "")

    # ── 检查 vLLM ─────────────────────────────────────────────────
    if ! pid_alive "$VLLM_PID" || ! vllm_healthy; then
        if [[ -n "$AGENT_PID" ]]; then
            warn "[Watchdog] vLLM 异常，先停止 agent..."
            kill "$AGENT_PID" 2>/dev/null || true
            sleep 2
            AGENT_PID=""
            echo "" > "$AGENT_PID_FILE"
        fi

        warn "[Watchdog] vLLM 需要重启（第 $((++RESTART_COUNT)) 次重启）"
        if ! start_vllm; then
            err "[Watchdog] vLLM 启动失败，60s 后重试..."
            sleep 60
            continue
        fi
    fi

    # ── 检查 Agent ─────────────────────────────────────────────────
    if ! pid_alive "$AGENT_PID"; then
        warn "[Watchdog] Agent 未运行，重新启动..."
        start_agent
    fi

    # ── 每 30s 检查一次 ────────────────────────────────────────────
    sleep 30

    # ── 打印当前状态 ───────────────────────────────────────────────
    VLLM_PID=$(cat "$VLLM_PID_FILE" 2>/dev/null || echo "?")
    AGENT_PID=$(cat "$AGENT_PID_FILE" 2>/dev/null || echo "?")
    LAST_LINE=$(tail -1 "$AGENT_LOG" 2>/dev/null || echo "(无日志)")
    log "[状态] vLLM=$VLLM_PID  Agent=$AGENT_PID  | $LAST_LINE"
done
