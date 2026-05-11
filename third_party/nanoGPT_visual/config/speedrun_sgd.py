# 三分钟快速训练 - SGD优化器
# SGD: 显存最低，但可能需要更多迭代

out_dir = 'out-speedrun-sgd'
eval_interval = 100
eval_iters = 20
log_interval = 10
always_save_checkpoint = False

wandb_log = False
wandb_project = 'speedrun'
wandb_run_name = 'speedrun-sgd'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 40
batch_size = 12
block_size = 256

# 较小的模型以加快训练
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# SGD优化器配置
optimizer_name = 'sgd'
learning_rate = 1e-2  # SGD需要更大的学习率
max_iters = 600  # 约3分钟
lr_decay_iters = 600
min_lr = 1e-3
weight_decay = 1e-4
momentum = 0.9

warmup_iters = 100

# 启用显存跟踪
track_memory = True

# 编译加速
compile = True
