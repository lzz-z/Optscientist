# 使用Lion优化器训练Shakespeare字符级模型
# Lion推荐：学习率比AdamW小3-10倍，权重衰减大3-10倍

out_dir = 'out-shakespeare-char-lion'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt-lion'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# baby GPT model
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

# Lion优化器配置
optimizer_name = 'lion'
learning_rate = 1e-4  # Lion需要更小的学习率
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-5
weight_decay = 1.0  # Lion需要更大的权重衰减
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100

# 启用显存跟踪
track_memory = True
