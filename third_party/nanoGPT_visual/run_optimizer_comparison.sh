#!/bin/bash
# 运行所有优化器的训练对比实验

echo "=========================================="
echo "nanoGPT 优化器对比实验"
echo "=========================================="

# 设置Python环境（如果需要）
# source /path/to/your/venv/bin/activate

# 准备数据（如果还没有准备）
if [ ! -f "data/shakespeare_char/train.bin" ]; then
    echo "准备Shakespeare数据集..."
    python data/shakespeare_char/prepare.py
fi

# 优化器列表
OPTIMIZERS=("adamw" "adam" "lion" "sgd")

# 运行每个优化器的训练
for opt in "${OPTIMIZERS[@]}"
do
    echo ""
    echo "=========================================="
    echo "训练优化器: $opt"
    echo "=========================================="
    
    # 检查是否有对应的配置文件
    if [ -f "config/train_shakespeare_char_${opt}.py" ]; then
        config_file="config/train_shakespeare_char_${opt}.py"
    else
        # 使用默认配置，通过命令行参数指定优化器
        config_file="config/train_shakespeare_char.py"
    fi
    
    # 运行训练
    python train.py $config_file --optimizer_name=$opt
    
    if [ $? -eq 0 ]; then
        echo "✓ $opt 训练完成"
    else
        echo "✗ $opt 训练失败"
    fi
done

echo ""
echo "=========================================="
echo "所有训练完成！"
echo "=========================================="
echo ""
echo "生成帕累托前沿图..."
python plot_pareto_frontier.py

echo ""
echo "实验完成！请查看 pareto_frontier.png"
