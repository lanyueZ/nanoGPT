# Local top-2 MoE
# the same backbone as single-124m logs
# All experts on one GPU
# python train.py config/train_moe_shakespeare.py

out_dir = 'out-moe-124m-aux'
init_from = 'scratch'
eval_only = False
dataset = 'shakespeare'
eval_interval = 100000
eval_iters = 5
log_interval = 10
always_save_checkpoint = False
wandb_log = False

n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
batch_size = 4
gradient_accumulation_steps = 32 # 131,072 tokens/update on one GPU
dropout = 0.0
bias = False
moe_num_experts = 4
moe_top_k = 2
moe_aux_loss_coef = 0.01

learning_rate = 3e-4
max_iters = 129 # 0-29 for warming up  30-129 for measurement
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
