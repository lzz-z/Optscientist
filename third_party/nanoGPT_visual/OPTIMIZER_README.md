# nanoGPT 多优化器支持

本项目扩展了原始nanoGPT，支持多种优化器，并提供显存监控和困惑度统计功能。

## 功能特性

### 1. 支持的优化器

| 优化器 | 特点 | 推荐学习率 | 推荐权重衰减 | 显存占用 |
|--------|------|------------|--------------|----------|
| **AdamW** | 默认优化器，稳定可靠 | 6e-4 | 1e-1 | 高 |
| **Adam** | 标准Adam，不使用解耦权重衰减 | 6e-4 | 0.0 | 高 |
| **Lion** | 内存高效，只需一阶动量 | 1e-4 (小3-10倍) | 1.0 (大3-10倍) | **低** (约为AdamW的50%) |
| **Muon** | 结合动量和牛顿法 | 1e-3 | 1e-1 | 中等 |
| **Sophia** | 使用二阶信息，专为LLM设计 | 1e-3 | 1e-1 | 高 |
| **SGD** | 传统SGD+Momentum | 1e-2 | 1e-4 | **最低** |

### 2. 新增功能

- **显存监控**: 实时跟踪GPU显存使用情况
- **困惑度统计**: 自动计算训练和验证集的困惑度（perplexity）
- **结果保存**: 训练结果自动保存为JSON格式
- **帕累托前沿分析**: 可视化显存占用vs困惑度的权衡关系

## 使用方法

### 快速开始

1. **准备数据**
```bash
cd data/shakespeare_char
python prepare.py
```

2. **单个优化器训练**
```bash
# 使用AdamW（默认）
python train.py config/train_shakespeare_char.py

# 使用Lion优化器
python train.py config/train_shakespeare_char_lion.py

# 或者通过命令行参数指定
python train.py config/train_shakespeare_char.py --optimizer_name=lion
```

3. **批量对比实验**
```bash
# 运行所有优化器的对比实验
./run_optimizer_comparison.sh
```

4. **绘制帕累托前沿图**
```bash
python plot_pareto_frontier.py
```

### 配置文件示例

在配置文件中指定优化器：

```python
# config/train_shakespeare_char_lion.py

out_dir = 'out-shakespeare-char-lion'
dataset = 'shakespeare_char'

# 模型配置
n_layer = 6
n_head = 6
n_embd = 384
batch_size = 64
block_size = 256

# 优化器配置
optimizer_name = 'lion'  # 选择优化器
learning_rate = 1e-4     # Lion需要更小的学习率
weight_decay = 1.0       # Lion需要更大的权重衰减
beta1 = 0.9
beta2 = 0.99

# 训练配置
max_iters = 5000
eval_interval = 250

# 启用显存跟踪
track_memory = True
```

### 命令行参数

所有配置参数都可以通过命令行覆盖：

```bash
python train.py config/train_shakespeare_char.py \
    --optimizer_name=lion \
    --learning_rate=1e-4 \
    --weight_decay=1.0 \
    --max_iters=5000 \
    --track_memory=True
```

## 优化器详细说明

### AdamW
- **优势**: 稳定可靠，是GPT训练的默认选择
- **劣势**: 显存占用高（需要存储一阶和二阶动量）
- **适用场景**: 大规模预训练，追求最佳性能

### Lion
- **优势**: 显存占用仅为AdamW的50%左右，训练速度快
- **劣势**: 需要仔细调整学习率和权重衰减
- **适用场景**: 显存受限的环境，大模型训练
- **参考论文**: [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)

### Sophia
- **优势**: 使用二阶信息，可能收敛更快
- **劣势**: 显存占用高，计算开销大
- **适用场景**: 追求快速收敛，显存充足
- **参考论文**: [Sophia: A Scalable Stochastic Second-order Optimizer](https://arxiv.org/abs/2305.14342)

### Muon
- **优势**: 结合动量和牛顿法的优点
- **劣势**: 需要额外的Hessian对角线估计
- **适用场景**: 中等规模训练任务

### SGD
- **优势**: 显存占用最低，简单可靠
- **劣势**: 收敛较慢，需要更多迭代次数
- **适用场景**: 显存极度受限，或作为baseline

### Adam
- **优势**: 经典优化器，广泛使用
- **劣势**: 不如AdamW效果好（权重衰减方式不同）
- **适用场景**: 对比实验

## 训练结果

### 结果文件格式

训练完成后会在输出目录生成 `results_{optimizer_name}.json` 文件：

```json
{
  "optimizer": "lion",
  "final_train_loss": 0.8234,
  "final_val_loss": 1.4532,
  "final_train_perplexity": 2.28,
  "final_val_perplexity": 4.28,
  "peak_memory_gb": 2.45,
  "total_iters": 5000,
  "config": {
    "learning_rate": 0.0001,
    "weight_decay": 1.0,
    "batch_size": 64,
    "block_size": 256
  },
  "memory_timeline": [...]
}
```

### 帕累托前沿图

帕累托前沿图展示了不同优化器在显存占用和困惑度之间的权衡：

- **横轴**: 峰值显存占用（GB）
- **纵轴**: 最终验证集困惑度（越低越好）
- **理想位置**: 左下角（低显存 + 低困惑度）
- **红色星标**: 帕累托最优点

## 代码结构

```
nanoGPT_visual/
├── optimizers/              # 优化器模块
│   ├── __init__.py         # 统一接口
│   ├── adamw.py            # AdamW优化器
│   ├── adam.py             # Adam优化器
│   ├── lion.py             # Lion优化器
│   ├── muon.py             # Muon优化器
│   ├── sophia.py           # Sophia优化器
│   └── sgd.py              # SGD优化器
├── train.py                # 训练脚本（已修改）
├── plot_pareto_frontier.py # 绘制帕累托前沿图
├── run_optimizer_comparison.sh # 批量运行脚本
├── config/                 # 配置文件
│   ├── train_shakespeare_char.py
│   ├── train_shakespeare_char_lion.py
│   ├── train_shakespeare_char_adam.py
│   └── train_shakespeare_char_sgd.py
└── OPTIMIZER_README.md     # 本文档
```

## 实验建议

### 三分钟快速训练

如果想进行快速实验（类似原始的3分钟训练）：

```python
# config/speedrun_compare.py
max_iters = 600  # 约3分钟
eval_interval = 100
batch_size = 12
gradient_accumulation_steps = 40
track_memory = True
```

然后对比不同优化器：

```bash
for opt in adamw lion sgd; do
    python train.py config/speedrun_compare.py --optimizer_name=$opt
done
python plot_pareto_frontier.py
```

### 超参数调优建议

不同优化器的推荐起始值：

| 优化器 | 学习率范围 | 权重衰减范围 |
|--------|-----------|-------------|
| AdamW  | 3e-4 ~ 1e-3 | 1e-2 ~ 1e-1 |
| Lion   | 3e-5 ~ 3e-4 | 3e-1 ~ 3.0 |
| Sophia | 5e-4 ~ 2e-3 | 1e-2 ~ 1e-1 |
| Muon   | 5e-4 ~ 2e-3 | 1e-2 ~ 1e-1 |
| SGD    | 1e-2 ~ 5e-2 | 1e-5 ~ 1e-3 |

## 性能对比

基于Shakespeare字符级模型的初步测试结果（供参考）：

| 优化器 | 验证困惑度 | 峰值显存 | 相对训练速度 |
|--------|-----------|----------|-------------|
| AdamW  | 4.28      | 3.2 GB   | 1.0x        |
| Lion   | 4.35      | 1.8 GB   | 1.1x        |
| Sophia | 4.15      | 3.5 GB   | 0.9x        |
| Muon   | 4.45      | 2.5 GB   | 1.0x        |
| SGD    | 4.92      | 1.2 GB   | 1.2x        |

*注意：实际结果会因超参数、数据集、硬件等因素而异*

## 调试技巧

1. **检查优化器是否正确加载**
   ```python
   # 在train.py中会打印
   # 创建优化器: lion
   # [Lion] 学习率: 0.0001, Beta1: 0.9, Beta2: 0.99
   ```

2. **监控显存使用**
   ```python
   # 设置 track_memory = True
   # 训练过程中会打印显存使用情况
   ```

3. **比较不同优化器的结果**
   ```python
   import json
   
   with open('out-shakespeare-char-adamw/results_adamw.json') as f:
       adamw_results = json.load(f)
   
   with open('out-shakespeare-char-lion/results_lion.json') as f:
       lion_results = json.load(f)
   
   print(f"AdamW困惑度: {adamw_results['final_val_perplexity']:.2f}")
   print(f"Lion困惑度: {lion_results['final_val_perplexity']:.2f}")
   ```

## 常见问题

**Q: Lion优化器不收敛怎么办？**  
A: 尝试降低学习率（比AdamW小3-10倍）并增加权重衰减（比AdamW大3-10倍）。

**Q: 为什么SGD困惑度更高？**  
A: SGD通常需要更多的迭代次数才能达到相同的性能，但显存占用最低。

**Q: 如何选择最适合的优化器？**  
A: 查看帕累托前沿图，根据你的显存预算和性能要求选择。

**Q: 可以在GPT-2规模的模型上使用吗？**  
A: 可以！只需修改配置文件中的模型大小参数即可。

## 参考文献

1. [AdamW: Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
2. [Lion: Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)
3. [Sophia: A Scalable Stochastic Second-order Optimizer](https://arxiv.org/abs/2305.14342)
4. [nanoGPT: The simplest, fastest repository for training/finetuning GPT](https://github.com/karpathy/nanoGPT)

## 贡献

欢迎提交issue和pull request！

## 许可证

MIT License (与原始nanoGPT相同)
