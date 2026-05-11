# Speedrun - Adam optimizer

out_dir = 'out-speedrun-adam'
eval_interval = 100
eval_iters = 20
log_interval = 10
always_save_checkpoint = False

wandb_log = False
wandb_project = 'speedrun'
wandb_run_name = 'speedrun-adam'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 40
batch_size = 12
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'adam'
learning_rate = 1e-3
max_iters = 600
lr_decay_iters = 600
min_lr = 1e-4
weight_decay = 0.0  # vanilla Adam: no weight decay (shows Adam ≈ AdamW without regularization)
beta1 = 0.9
beta2 = 0.95

warmup_iters = 100

track_memory = True

compile = True
