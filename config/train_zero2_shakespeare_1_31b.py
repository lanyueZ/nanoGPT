# two-GPU ZeRO-2
# FP32 for parameters, gradients and AdamW states, BF16 autocast.
exec(open('config/train_zero2_shakespeare.py').read())
out_dir = 'out-zero2-shakespeare-1.31b'
n_layer = 24
n_head = 16
n_embd = 2048
