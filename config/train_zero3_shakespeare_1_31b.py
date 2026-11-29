# two-GPU ZeRO-3
# FP32 for parameter/gradient/AdamW shards, BF16 autocast.
exec(open('config/train_zero3_shakespeare.py').read())
out_dir = 'out-zero3-shakespeare-1.31b'
n_layer = 24
n_head = 16
n_embd = 2048
