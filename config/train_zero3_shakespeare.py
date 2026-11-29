# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py config/train_zero3_shakespeare.py
exec(open('config/train_single_shakespeare.py').read())
zero_stage = 3
out_dir = 'out-zero3-shakespeare-124m'
wandb_run_name = 'zero3-2gpu'
