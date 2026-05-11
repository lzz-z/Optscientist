# 三分钟快速训练 - Lion优化器
# Lion: 内存高效，学习率需要更小

out_dir = 'out-speedrun-lion'
eval_interval = 100
eval_iters = 20
log_interval = 10
always_save_checkpoint = False

wandb_log = False
wandb_project = 'speedrun'
wandb_run_name = 'speedrun-lion'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 40
batch_size = 12
block_size = 256

# 较小的模型以加快训练
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# Lion优化器配置（学习率小3-10倍，权重衰减大3-10倍）
optimizer_name = 'lion'
learning_rate = 1e-4  # 比AdamW小10倍
max_iters = 600  # 约3分钟
lr_decay_iters = 600
min_lr = 1e-5
weight_decay = 1.0  # 比AdamW大10倍
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100

# 启用显存跟踪
track_memory = True

# 编译加速
compile = True
