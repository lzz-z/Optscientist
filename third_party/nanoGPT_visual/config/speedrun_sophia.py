# 三分钟快速训练 - Sophia优化器
# Sophia: 二阶优化器，专为LLM设计

out_dir = 'out-speedrun-sophia'
eval_interval = 100
eval_iters = 20
log_interval = 10
always_save_checkpoint = False

wandb_log = False
wandb_project = 'speedrun'
wandb_run_name = 'speedrun-sophia'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 40
batch_size = 12
block_size = 256

# 较小的模型以加快训练
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# Sophia optimizer config
# rho is the Hessian lower-bound. It must match the scale of h_t = EMA(grad²).
# With grad_clip=1.0 and N=10.65M params, per-element grad ≈ 1/sqrt(N) ≈ 3e-4,
# so h_t ≈ 9e-8. The paper's rho=0.04 was designed for large batches / no
# aggressive clipping, where gradients are ~10x larger. Here we set rho to match
# the actual gradient scale so Sophia takes steps comparable to AdamW.
optimizer_name = 'sophia'
learning_rate = 1e-3
max_iters = 600
lr_decay_iters = 600
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.965
beta2 = 0.99
rho = 3e-4  # ≈ per-element gradient magnitude after clip_norm=1.0

warmup_iters = 100

# 启用显存跟踪
track_memory = True

# 编译加速
compile = True
