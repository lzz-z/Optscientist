# 自动生成的训练配置: normalized_gradient_preconditioning
# 设计直觉: Uses normalized gradient direction with diagonal preconditioning to stabilize training and improve generalization.

out_dir = 'out-shakespeare-char-normalized_gradient_preconditioning'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = 'normalized_gradient_preconditioning'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'normalized_gradient_preconditioning'
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
