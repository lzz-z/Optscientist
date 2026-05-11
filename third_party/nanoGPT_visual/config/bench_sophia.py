# 公平基准测试配置: sophia
# 与新设计优化器 opt1-opt5 使用完全相同的超参数

out_dir = 'out-bench-sophia'
eval_interval = 250
eval_iters = 200
log_interval = 50

always_save_checkpoint = False

wandb_log = False
dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

optimizer_name = 'sophia'
learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99

warmup_iters = 100
track_memory = True
compile = True
