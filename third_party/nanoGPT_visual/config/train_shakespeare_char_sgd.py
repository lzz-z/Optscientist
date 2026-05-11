# 使用SGD优化器训练Shakespeare字符级模型

out_dir = 'out-shakespeare-char-sgd'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt-sgd'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# baby GPT model
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# SGD优化器配置
optimizer_name = 'sgd'
learning_rate = 1e-2  # SGD需要更大的学习率
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-3
weight_decay = 1e-4
momentum = 0.9

warmup_iters = 100

# 启用显存跟踪
track_memory = True
