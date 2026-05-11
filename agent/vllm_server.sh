#!/bin/bash
CONDA_PYTHON="${AUTORESEARCH_PYTHON_BIN:-python3}"
# 在 GPU 4,5,6,7 上启动 vLLM 服务
# 提供 OpenAI 兼容 API，供 agent 调用

MODEL_PATH="${AUTORESEARCH_VLLM_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
SERVED_MODEL_NAME="${AUTORESEARCH_SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
VLLM_GPUS="${AUTORESEARCH_VLLM_GPUS:-4,5,6,7}"
PORT=${VLLM_PORT:-8000}
HOST=${VLLM_HOST:-0.0.0.0}
IFS=',' read -ra GPU_ARRAY <<< "$VLLM_GPUS"
TP_SIZE="${#GPU_ARRAY[@]}"

echo "[vLLM] 启动 $SERVED_MODEL_NAME 服务"
echo "[vLLM] GPUs: $VLLM_GPUS  |  Port: $PORT"
echo "[vLLM] 模型路径: $MODEL_PATH"

export CUDA_VISIBLE_DEVICES="$VLLM_GPUS"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

"$CONDA_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --tensor-parallel-size "$TP_SIZE" \
    --host "$HOST" \
    --port "$PORT" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --enable-prefix-caching \
    --disable-log-requests \
    2>&1 | tee /tmp/vllm_server.log
