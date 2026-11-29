# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py config/train_zero2_shakespeare.py
exec(open('config/train_single_shakespeare.py').read())
zero_stage = 2
out_dir = 'out-zero2-shakespeare-124m'
wandb_run_name = 'zero2-2gpu'
