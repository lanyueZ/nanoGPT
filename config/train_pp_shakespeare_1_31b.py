# two-stage GPipe, 1.31b
# 12 + 12 Transformer blocks, DP=1
# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py config/train_pp_shakespeare_1_31b.py
exec(open('config/train_pp_shakespeare.py').read())
out_dir = 'out-pp-shakespeare-1.31b'
pp_split_layer = 12
n_layer = 24
n_head = 16
n_embd = 2048
