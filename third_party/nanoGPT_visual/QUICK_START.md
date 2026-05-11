# 快速开始指南

## 升级说明

本项目已升级支持多种优化器，并添加了显存监控和困惑度统计功能。

### 主要改进

1. ✅ **支持6种优化器**: AdamW, Adam, Lion, Muon, Sophia, SGD
2. ✅ **显存监控**: 实时跟踪GPU显存使用
3. ✅ **困惑度统计**: 自动计算并保存perplexity
4. ✅ **帕累托前沿分析**: 可视化显存vs困惑度权衡

## 安装依赖

```bash
# 如果还没有安装PyTorch
pip install torch numpy transformers datasets tiktoken wandb tqdm

# 用于绘图
pip install matplotlib
```

## 三分钟快速测试

### 1. 准备数据

```bash
cd nanoGPT_visual
python data/shakespeare_char/prepare.py
```

### 2. 单个优化器测试

```bash
# 测试AdamW（默认）
python train.py config/speedrun_adamw.py

# 测试Lion（显存更低）
python train.py config/speedrun_lion.py

# 测试SGD（显存最低）
python train.py config/speedrun_sgd.py
```

### 3. 批量对比实验

```bash
# 运行所有优化器的3分钟训练
./run_speedrun_comparison.sh
```

### 4. 查看结果

```bash
# 查看训练结果
cat out-speedrun-adamw/results_adamw.json
cat out-speedrun-lion/results_lion.json
cat out-speedrun-sgd/results_sgd.json

# 生成帕累托前沿图
python plot_pareto_frontier.py
```

## 验证安装

运行测试脚本验证所有优化器都可以正常导入：

```bash
python test_optimizers.py
```

预期输出：
```
============================================================
nanoGPT 优化器模块测试
============================================================

可用的优化器: ['adamw', 'adam', 'lion', 'muon', 'sophia', 'sgd']

============================================================
测试优化器: ADAMW
============================================================
[AdamW] 衰减参数张量数: 4, 共 420 个参数
[AdamW] 非衰减参数张量数: 0, 共 0 个参数
[AdamW] 使用fused版本: False
✓ adamw 测试通过!

... (其他优化器测试)

总计: 6/6 个优化器测试通过

🎉 所有优化器测试通过！
```

## 配置文件说明

### 基础配置结构

```python
# config/my_config.py

# 输出目录
out_dir = 'out-my-experiment'

# 数据集
dataset = 'shakespeare_char'

# 模型架构
n_layer = 6
n_head = 6
n_embd = 384
batch_size = 64
block_size = 256

# 优化器选择（重要！）
optimizer_name = 'lion'  # 可选: adamw, adam, lion, muon, sophia, sgd

# 超参数
learning_rate = 1e-4
weight_decay = 1.0
max_iters = 5000

# 显存跟踪（推荐开启）
track_memory = True
```

### 不同优化器的推荐超参数

#### AdamW (默认，最稳定)
```python
optimizer_name = 'adamw'
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
```

#### Lion (显存效率高)
```python
optimizer_name = 'lion'
learning_rate = 1e-4    # 比AdamW小10倍
weight_decay = 1.0      # 比AdamW大10倍
beta1 = 0.9
beta2 = 0.99
```

#### SGD (显存最低)
```python
optimizer_name = 'sgd'
learning_rate = 1e-2    # 需要更大的学习率
weight_decay = 1e-4
momentum = 0.9
```

#### Sophia (二阶优化，可能更快收敛)
```python
optimizer_name = 'sophia'
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.965
beta2 = 0.99
```

## 训练结果文件

训练完成后会在输出目录生成 `results_{optimizer_name}.json`：

```json
{
  "optimizer": "lion",
  "final_train_loss": 0.8234,
  "final_val_loss": 1.4532,
  "final_train_perplexity": 2.28,
  "final_val_perplexity": 4.28,
  "peak_memory_gb": 2.45,
  "total_iters": 5000,
  "config": {...},
  "memory_timeline": [...]
}
```

关键指标：
- `final_val_perplexity`: 越低越好
- `peak_memory_gb`: 峰值显存占用
- `memory_timeline`: 显存使用时间线

## 帕累托前沿图解读

运行 `python plot_pareto_frontier.py` 后会生成 `pareto_frontier.png`：

```
     困惑度 ↑
         |
    高   |  AdamW●        Sophia●
         |
         |          Adam●
    中   |                    
         |     Lion●    Muon●
         |                   
    低   |              SGD●
         |________________________→ 显存占用
         低           中          高
```

- **左下角**最优（低显存+低困惑度）
- **红色星标**表示帕累托最优点
- **红色虚线**连接帕累托前沿

## 常见问题

### Q1: 如何选择优化器？

| 场景 | 推荐优化器 | 原因 |
|------|-----------|------|
| 追求最佳性能 | AdamW | 最稳定可靠 |
| 显存受限 | Lion 或 SGD | 显存占用低 |
| 快速收敛 | Sophia | 使用二阶信息 |
| 调试/实验 | SGD | 最简单 |

### Q2: Lion优化器不收敛？

Lion需要特殊的超参数设置：
- 学习率：比AdamW小3-10倍
- 权重衰减：比AdamW大3-10倍

示例：
```python
# AdamW
learning_rate = 1e-3
weight_decay = 1e-1

# Lion（对应调整）
learning_rate = 1e-4  # 小10倍
weight_decay = 1.0    # 大10倍
```

### Q3: 如何在大模型上使用？

修改配置文件中的模型大小：

```python
# GPT-2 Small (124M)
n_layer = 12
n_head = 12
n_embd = 768

# GPT-2 Medium (350M)
n_layer = 24
n_head = 16
n_embd = 1024

# GPT-2 Large (774M)
n_layer = 36
n_head = 20
n_embd = 1280
```

大模型训练时，Lion的显存优势会更明显。

### Q4: 显存监控不工作？

确保：
1. 配置文件中设置 `track_memory = True`
2. 使用CUDA设备（CPU模式下无显存统计）
3. PyTorch版本支持 `torch.cuda.memory_allocated()`

### Q5: 如何调试训练问题？

1. **检查优化器加载**：训练开始时会打印优化器信息
   ```
   创建优化器: lion
   [Lion] 学习率: 0.0001, Beta1: 0.9, Beta2: 0.99
   ```

2. **监控损失曲线**：设置 `log_interval = 1` 查看每步的损失

3. **降低模型复杂度**：先用小模型测试
   ```python
   n_layer = 4  # 从6降到4
   n_embd = 256  # 从384降到256
   ```

## 代码结构

```
nanoGPT_visual/
├── optimizers/              # 优化器模块 ⭐新增⭐
│   ├── __init__.py         # 统一接口
│   ├── adamw.py            # AdamW
│   ├── adam.py             # Adam
│   ├── lion.py             # Lion
│   ├── muon.py             # Muon
│   ├── sophia.py           # Sophia
│   └── sgd.py              # SGD
│
├── config/                  # 配置文件
│   ├── speedrun_adamw.py   # 3分钟训练-AdamW ⭐新增⭐
│   ├── speedrun_lion.py    # 3分钟训练-Lion ⭐新增⭐
│   ├── speedrun_sgd.py     # 3分钟训练-SGD ⭐新增⭐
│   └── ...
│
├── train.py                 # 训练脚本 ⭐已修改⭐
├── plot_pareto_frontier.py  # 帕累托图 ⭐新增⭐
├── test_optimizers.py       # 测试脚本 ⭐新增⭐
│
├── run_speedrun_comparison.sh  # 3分钟对比 ⭐新增⭐
├── run_optimizer_comparison.sh # 完整对比 ⭐新增⭐
│
├── OPTIMIZER_README.md      # 详细文档 ⭐新增⭐
└── QUICK_START.md          # 快速开始 ⭐新增⭐
```

## 下一步

1. **运行快速实验**
   ```bash
   ./run_speedrun_comparison.sh
   ```

2. **查看结果**
   ```bash
   python plot_pareto_frontier.py
   open pareto_frontier.png
   ```

3. **尝试不同配置**
   - 修改学习率
   - 调整模型大小
   - 更换数据集

4. **阅读详细文档**
   ```bash
   cat OPTIMIZER_README.md
   ```

## 技术支持

如有问题，请：
1. 检查训练日志输出
2. 查看 `OPTIMIZER_README.md` 详细文档
3. 运行 `test_optimizers.py` 验证安装

## 参考资源

- 原始nanoGPT: https://github.com/karpathy/nanoGPT
- Lion论文: https://arxiv.org/abs/2302.06675
- Sophia论文: https://arxiv.org/abs/2305.14342
- AdamW论文: https://arxiv.org/abs/1711.05101
