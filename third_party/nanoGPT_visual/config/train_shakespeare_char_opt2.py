# 自动生成的训练配置: opt2
# 设计直觉: Sophia-like curvature with agent-declared lr=3e-4
# 超参数来源: DSL hparam declarations (lr=0.0003, gamma=0.05)

out_dir = 'out-cmp-opt2'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'optimizer_search'
wandb_run_name = 'opt2'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'opt2'
learning_rate = 0.0003
max_iters = 5000
lr_decay_iters = 5000
min_lr = 2.9999999999999997e-05
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
