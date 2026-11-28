# Two-GPU DDP baseline
# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py config/train_ddp_shakespeare.py

out_dir = 'out-ddp-shakespeare-1.31B'
init_from = 'scratch'
eval_only = False
eval_interval = 100000
eval_iters = 5
log_interval = 1
always_save_checkpoint = False

wandb_log = False
wandb_project = 'shakespeare-baselines'
wandb_run_name = 'ddp-2gpu'

dataset = 'shakespeare'
batch_size = 4
gradient_accumulation_steps = 32
block_size = 1024

n_layer = 24
n_head = 16
n_embd = 2048
dropout = 0.0
bias = False

learning_rate = 3e-4
max_iters = 129 # iter 0 ~ iter 29 for warmup, left for measurement
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = False
warmup_iters = 100
lr_decay_iters = 5000
min_lr = 1e-4

device = 'cuda'
dtype = 'bfloat16'
backend = 'nccl'
compile = False
