# 三分钟快速训练 - Muon优化器
# Muon: 结合动量和牛顿法

out_dir = 'out-speedrun-muon'
eval_interval = 100
eval_iters = 20
log_interval = 10
always_save_checkpoint = False

wandb_log = False
wandb_project = 'speedrun'
wandb_run_name = 'speedrun-muon'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 40
batch_size = 12
block_size = 256

# 较小的模型以加快训练
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# Muon optimizer config
# Muon uses orthogonalized updates (unit operator norm), so lr must be much
# larger than Adam-family optimizers. 0.02 is the value from modded-nanogpt.
optimizer_name = 'muon'
learning_rate = 0.02
max_iters = 600
lr_decay_iters = 600
min_lr = 2e-3
weight_decay = 0.0
momentum = 0.95

warmup_iters = 100

# 启用显存跟踪
track_memory = True

# 编译加速
compile = True
