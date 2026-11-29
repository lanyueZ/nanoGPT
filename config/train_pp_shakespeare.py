# two-stage GPipe, 124M
# 6 + 6 Transformer blocks, DP=1
# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py config/train_pp_shakespeare.py

out_dir = 'out-pp-shakespeare-124m'
init_from = 'scratch'
parallelism = 'pp'
pp_split_layer = 6
pp_recompute = True 

eval_only = False
eval_interval = 100000
eval_iters = 5
always_save_checkpoint = False
wandb_log = False

dataset = 'shakespeare'
batch_size = 4
gradient_accumulation_steps = 32 
block_size = 1024
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

learning_rate = 3e-4
decay_lr = False
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
max_iters = 129
benchmark_warmup_iters = 30
benchmark_iters = 100

device = 'cuda'
dtype = 'bfloat16'
backend = 'nccl'
compile = False
