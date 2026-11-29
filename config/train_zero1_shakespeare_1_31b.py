# two-GPU ZeRO-1
# FP32 for parameters and AdamW states, BF16 autocast
exec(open('config/train_zero1_shakespeare.py').read())
out_dir = 'out-zero1-shakespeare-1.31b'
n_layer = 24
n_head = 16
n_embd = 2048
