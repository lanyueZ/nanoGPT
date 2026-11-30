# local top-2 MoE
# all experts are on one GPU
# python train.py config/train_moe_shakespeare.py
out_dir = 'out-moe-shakespeare'
init_from = 'scratch'
dataset = 'shakespeare'
eval_interval = 100000
eval_iters = 10
log_interval = 10
always_save_checkpoint = False
wandb_log = False

n_layer = 6
n_head = 6
n_embd = 384
block_size = 256
batch_size = 4
gradient_accumulation_steps = 8
dropout = 0.0
bias = False
moe_num_experts = 4
moe_top_k = 2
moe_aux_loss_coef = 0.01

learning_rate = 3e-4
max_iters = 1000
decay_lr = True
warmup_iters = 100
lr_decay_iters = 1000
min_lr = 3e-5
device = 'cuda'
dtype = 'bfloat16'
compile = False
