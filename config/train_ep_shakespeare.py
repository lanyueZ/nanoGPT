# dropless MoE EP + Expert-DP
# torchrun --standalone --nproc_per_node=4 train.py config/train_ep_shakespeare.py
# in this example EP groups [0,1],[2,3], expert replicas [0,2],[1,3]
# Override --ep_size=4 for four-way EP (no expert replicas).
exec(open('config/train_moe_shakespeare.py').read())
parallelism = 'ep'
ep_size = 2
out_dir = 'out-ep-shakespeare'
compile = False
# gradient_accumulation_steps=32 is global, can be divided by WORLD