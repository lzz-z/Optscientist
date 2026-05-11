#!/bin/bash
# Speedrun comparison for all 6 optimizers

echo "=========================================="
echo "nanoGPT Optimizer Speedrun Comparison"
echo "=========================================="

# Prepare data if needed
if [ ! -f "data/shakespeare_char/train.bin" ]; then
    echo "Preparing Shakespeare dataset..."
    python data/shakespeare_char/prepare.py
fi

# All 6 optimizers
OPTIMIZERS=("adamw" "adam" "lion" "muon" "sophia" "sgd")

# 记录开始时间
START_TIME=$(date +%s)

# 运行每个优化器的训练
for opt in "${OPTIMIZERS[@]}"
do
    echo ""
    echo "=========================================="
    echo "Training: $opt"
    echo "=========================================="
    
    OPT_START=$(date +%s)
    
    python train.py config/speedrun_${opt}.py
    EXIT_CODE=$?
    
    OPT_END=$(date +%s)
    OPT_DURATION=$((OPT_END - OPT_START))
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✓ $opt done (${OPT_DURATION}s)"
    else
        echo "✗ $opt failed"
    fi
done

END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo ""
echo "=========================================="
echo "All done! Total time: ${TOTAL_DURATION}s"
echo "=========================================="
echo ""
echo "Plotting Pareto frontier..."
python plot_pareto_frontier.py

echo ""
echo "=========================================="
echo "Results:"
echo "=========================================="
echo "  - pareto_frontier.png"
echo "  - out-speedrun-*/results_*.json"
echo ""
echo "Summary:"
for opt in "${OPTIMIZERS[@]}"
do
    if [ -f "out-speedrun-${opt}/results_${opt}.json" ]; then
        ppl=$(python -c "import json; f=open('out-speedrun-${opt}/results_${opt}.json'); d=json.load(f); print(f\"{d['final_val_perplexity']:.2f}\")")
        mem=$(python -c "import json; f=open('out-speedrun-${opt}/results_${opt}.json'); d=json.load(f); m=d.get('peak_memory_gb'); print(f\"{m:.2f}\" if m else \"N/A\")")
        echo "  $opt: perplexity=$ppl, memory=${mem}GB"
    fi
done
