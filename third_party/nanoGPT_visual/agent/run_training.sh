#!/bin/bash
# =============================================================================
# run_training.sh — 训练所有优化器（baseline + agent设计的新优化器）并对比
#
# 此脚本独立于 LLM 推理，假设优化器代码已由 optimizer_agent.py 生成。
# 遵循与 run_optimizer_comparison.sh 相同的训练逻辑。
#
# 用法:
#   bash agent/run_training.sh
#   bash agent/run_training.sh --only_new      # 只训练新优化器，跳过 baseline
#   bash agent/run_training.sh --gpu 0,1,2,3   # 使用不同的 GPU
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

# ── 参数解析 ──────────────────────────────────────────────────────────────────
ONLY_NEW=false
GPU_IDS="4,5,6,7"

while [[ $# -gt 0 ]]; do
    case $1 in
        --only_new)   ONLY_NEW=true; shift ;;
        --gpu)        GPU_IDS="$2"; shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

export CUDA_VISIBLE_DEVICES="$GPU_IDS"

echo "=========================================="
echo "  nanoGPT 优化器训练对比"
echo "=========================================="
echo "项目目录: $REPO_DIR"
echo "使用 GPU: $CUDA_VISIBLE_DEVICES"
echo ""

cd "$REPO_DIR"

# ── 数据准备 ──────────────────────────────────────────────────────────────────
if [ ! -f "data/shakespeare_char/train.bin" ]; then
    echo "准备 Shakespeare 数据集..."
    python3 data/shakespeare_char/prepare.py
fi

# ── 检测 agent 生成的新优化器 ─────────────────────────────────────────────────
NEW_OPTIMIZERS=()
if [ -f "$SCRIPT_DIR/compile_report.json" ]; then
    NEW_OPTIMIZERS=($(python3 -c "
import json
with open('$SCRIPT_DIR/compile_report.json') as f:
    data = json.load(f)
ok = [d['name'] for d in data if d.get('compile_ok')]
print(' '.join(ok))
"))
    echo "检测到 Agent 生成的优化器: ${NEW_OPTIMIZERS[*]:-（无）}"
else
    echo "未找到 compile_report.json，跳过新优化器"
fi

# ── 训练函数 ──────────────────────────────────────────────────────────────────
RESULTS_FILE="$SCRIPT_DIR/training_results.json"
echo "[]" > "$RESULTS_FILE"

run_optimizer() {
    local opt="$1"
    echo ""
    echo "=========================================="
    echo "训练优化器: $opt"
    echo "=========================================="

    local cfg_file
    if [ -f "config/train_shakespeare_char_${opt}.py" ]; then
        cfg_file="config/train_shakespeare_char_${opt}.py"
    else
        cfg_file="config/train_shakespeare_char.py"
    fi

    local start_ts
    start_ts=$(date +%s)

    if python3 train.py "$cfg_file" --optimizer_name="$opt"; then
        local status="success"
        echo "✓ $opt 训练完成"
    else
        local status="failed"
        echo "✗ $opt 训练失败"
    fi

    local end_ts
    end_ts=$(date +%s)
    local elapsed=$(( end_ts - start_ts ))

    # 追加到结果 JSON
    python3 - <<PYEOF
import json, os
path = "$RESULTS_FILE"
with open(path) as f:
    data = json.load(f)
data.append({"name": "$opt", "status": "$status", "elapsed_s": $elapsed})
with open(path, "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
PYEOF
}

# ── 训练 Baseline ─────────────────────────────────────────────────────────────
if [ "$ONLY_NEW" = false ]; then
    BASELINES=("adamw" "adam" "lion" "sgd")
    echo ""
    echo "=========================================="
    echo "Baseline 优化器训练: ${BASELINES[*]}"
    echo "=========================================="
    for opt in "${BASELINES[@]}"; do
        run_optimizer "$opt"
    done
fi

# ── 训练 Agent 生成的新优化器 ─────────────────────────────────────────────────
if [ ${#NEW_OPTIMIZERS[@]} -gt 0 ]; then
    echo ""
    echo "=========================================="
    echo "Agent 设计的新优化器训练: ${NEW_OPTIMIZERS[*]}"
    echo "=========================================="
    for opt in "${NEW_OPTIMIZERS[@]}"; do
        run_optimizer "$opt"
    done
fi

# ── 生成帕累托前沿图 ──────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo "生成对比图..."
echo "=========================================="
if [ -f "plot_pareto_frontier.py" ]; then
    python3 plot_pareto_frontier.py && echo "✓ 帕累托图已生成: pareto_frontier.png"
fi

# ── 汇总报告 ──────────────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo "训练汇总"
echo "=========================================="
python3 - "$RESULTS_FILE" <<'PYEOF'
import json, sys
with open(sys.argv[1]) as f:
    results = json.load(f)
print(f"{'优化器':<25} {'状态':<12} {'耗时(s)'}")
print("-" * 50)
for r in results:
    icon = "✓" if r["status"] == "success" else "✗"
    print(f"  {icon} {r['name']:<23} {r['status']:<12} {r['elapsed_s']}")
print("=" * 50)
PYEOF

echo ""
echo "所有实验完成！结果保存在:"
echo "  训练结果 : $RESULTS_FILE"
echo "  对比图   : $REPO_DIR/pareto_frontier.png"
echo ""
