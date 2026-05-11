# 自动生成的训练配置: opt1
# 设计直觉: Muon orthogonal update with agent-declared lr=0.02
# 超参数来源: DSL hparam declarations (lr=0.02, beta1=0.95)

out_dir = 'out-cmp-opt1'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'optimizer_search'
wandb_run_name = 'opt1'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'opt1'
learning_rate = 0.02
max_iters = 5000
lr_decay_iters = 5000
min_lr = 0.002
weight_decay = 0.1
beta1 = 0.95
beta2 = 0.99

warmup_iters = 100
track_memory = True
