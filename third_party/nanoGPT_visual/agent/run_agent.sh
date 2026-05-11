#!/bin/bash
# =============================================================================
# run_agent.sh — 自动优化器设计与训练一键脚本
#
# 使用 Qwen3-Coder-30B-A3B-Instruct (vllm, GPU 4-7) 自动设计优化器，
# 然后在 Shakespeare char 数据集上只训练新设计的优化器（默认不跑 baseline）。
#
# 用法:
#   bash agent/run_agent.sh                       # 默认：设计4个新优化器并训练
#   bash agent/run_agent.sh --n_optimizers 6      # 设计6个新优化器
#   bash agent/run_agent.sh --skip_training       # 只生成优化器，不训练
#   bash agent/run_agent.sh --skip_llm            # 跳过LLM，用缓存结果重新训练
#   bash agent/run_agent.sh --with_baseline       # 同时训练 adamw/adam/lion/sgd 对比
#   bash agent/run_agent.sh --n_optimizers 6 \
#                           --with_baseline       # 6个新优化器 + baseline 对比
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "  Optimizer Agent — 自动优化器设计与训练"
echo "  (默认：只训练新设计的优化器)"
echo "=========================================="
echo "项目目录: $REPO_DIR"
echo "Agent 目录: $SCRIPT_DIR"
echo ""

# ── 参数说明 ──────────────────────────────────────────────────────────────────
# 检查是否传入了 --with_baseline，用于提示用户
WITH_BASELINE=false
for arg in "$@"; do
    if [[ "$arg" == "--with_baseline" ]]; then
        WITH_BASELINE=true
    fi
done

if $WITH_BASELINE; then
    echo "[模式] 训练新优化器 + baseline (adamw/adam/lion/sgd) 对比"
else
    echo "[模式] 只训练新设计的优化器（如需 baseline 对比请加 --with_baseline）"
fi
echo ""

# ── GPU 设置 ──────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES=4,5,6,7
echo "使用 GPU: $CUDA_VISIBLE_DEVICES"
echo ""

# ── 环境检查 ──────────────────────────────────────────────────────────────────
echo "[检查] Python 版本:"
python3 --version

echo "[检查] vllm 是否可用:"
python3 -c "import vllm; print(f'vllm {vllm.__version__} OK')" || {
    echo "ERROR: vllm 未安装，请先安装: pip install vllm"
    exit 1
}

echo "[检查] torch 是否可用:"
python3 -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

MODEL_PATH="${OPTSCIENIST_MODEL_PATH:-${AUTORESEARCH_VLLM_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}}"
echo "[检查] 模型或 Hugging Face ID: $MODEL_PATH"
if [[ "$MODEL_PATH" == /* && ! -e "$MODEL_PATH" ]]; then
    echo "ERROR: 本地模型路径不存在: $MODEL_PATH"
    exit 1
fi
echo "[检查] 模型配置可用 ✓"
echo ""

# ── 数据准备 ──────────────────────────────────────────────────────────────────
echo "=========================================="
echo "准备 Shakespeare 数据集..."
echo "=========================================="
cd "$REPO_DIR"
if [ ! -f "data/shakespeare_char/train.bin" ]; then
    echo "生成 train.bin / val.bin ..."
    python3 data/shakespeare_char/prepare.py
    echo "数据准备完成 ✓"
else
    echo "数据已存在，跳过 ✓"
fi
echo ""

# ── 运行 Agent ────────────────────────────────────────────────────────────────
echo "=========================================="
echo "启动 Optimizer Agent..."
echo "=========================================="
cd "$REPO_DIR"

python3 "$SCRIPT_DIR/optimizer_agent.py" "$@"

echo ""
echo "=========================================="
echo "Agent 运行完成！"
echo "=========================================="
echo ""
echo "生成文件:"
echo "  优化器代码   : $REPO_DIR/optimizers/"
echo "  训练配置     : $REPO_DIR/config/"
echo "  编译报告     : $SCRIPT_DIR/compile_report.json"
echo "  训练结果     : $SCRIPT_DIR/training_results.json"
echo "  LLM 原始输出 : $SCRIPT_DIR/llm_raw_output.txt"
echo "  帕累托图     : $REPO_DIR/pareto_frontier.png (如果已生成)"
echo ""
if ! $WITH_BASELINE; then
    echo "提示: 如需与 AdamW/Adam/Lion/SGD 对比，下次运行加上 --with_baseline"
fi
echo ""
