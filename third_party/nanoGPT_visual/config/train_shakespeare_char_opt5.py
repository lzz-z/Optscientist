# 自动生成的训练配置: opt5
# 设计直觉: Uses sign direction with curvature-aware clipping to stabilize training with second-order information.
# !! 与 baseline 使用完全相同的训练超参数（公平对比）

out_dir = 'out-cmp-opt5'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'optimizer_search'
wandb_run_name = 'opt5'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'opt5'
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
