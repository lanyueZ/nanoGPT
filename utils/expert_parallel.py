# dropless expert parallelism for nanoGPT

# references:
# FairScale 
# https://github.com/databricks/megablocks/blob/main/megablocks/layers/all_to_all.py
# https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/utils/groups.py


from dataclasses import dataclass
import os
from pathlib import Path
import uuid
import torch
from torch import nn
import torch.distributed as dist
from model import MoE


@dataclass
class ExpertParallelGroups:
    ep_group: object
    expert_dp_group: object
    dp_group: object
    rank: int
    world_size: int
    ep_size: int
    ep_rank: int
    expert_dp_size: int
    expert_dp_rank: int


def create_expert_parallel_groups(ep_size):
    """all ranks call this once
    for example,
    W=4, EP=2, EP=[0,1],[2,3], Expert-DP=[0,2],[1,3], DP=WORLD, where the number denotes the global rank_index
    """
    
    world_size, rank = dist.get_world_size(), dist.get_rank()
    assert ep_size > 0 and world_size % ep_size == 0
    ep_group = expert_dp_group = None
    for start in range(0, world_size, ep_size):
        ranks = list(range(start, start + ep_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            ep_group = group
    for owner in range(ep_size):
        ranks = list(range(owner, world_size, ep_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            expert_dp_group = group
    return ExpertParallelGroups(
        ep_group, expert_dp_group, dist.group.WORLD, rank, world_size,
        ep_size, rank % ep_size, world_size // ep_size, rank // ep_size)


class AllToAll(torch.autograd.Function):
    """variable-length A2A"""

    @staticmethod
    def forward(ctx, inputs, send_splits, recv_splits, group):
        ctx.send_splits, ctx.recv_splits, ctx.group = send_splits, recv_splits, group
        # inputs: [sum(send_splits), C] output: [sum(recv_splits), C]
        output = inputs.new_empty((sum(recv_splits),) + inputs.shape[1:])
        dist.all_to_all_single(output, inputs.contiguous(), recv_splits, send_splits, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # reverse the forward exchange 
        grad_input = grad_output.new_empty((sum(ctx.send_splits),) + grad_output.shape[1:])
        dist.all_to_all_single(grad_input, grad_output.contiguous(),
                               ctx.send_splits, ctx.recv_splits, group=ctx.group)
        return grad_input, None, None, None


class ExpertParallelMoE(MoE):
    def __init__(self, local_moe, groups):
        nn.Module.__init__(self)
        self.groups = groups
        self.num_experts, self.top_k = local_moe.num_experts, local_moe.top_k
        self.num_local_experts = self.num_experts // groups.ep_size
        self.gate = local_moe.gate
        start = groups.ep_rank * self.num_local_experts
        # allocate global ids
        self.experts = nn.ModuleDict({str(i): local_moe.experts[i] for i in range(start, start + self.num_local_experts)})
        for parameter in self.experts.parameters():
            parameter.expert_parallel = True

    def forward(self, x, token_mask=None):
        # N=B*T, C=hidden size, E=total experts, K=experts selected per token.
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])                    # [N,C]
        probs, weights, selected = self.route(tokens)        # [N,E], [N,K], [N,K]
        expert_ids = selected.reshape(-1)                   # [N*K]
        # repeat each token index for K times
        token_ids = torch.arange(tokens.size(0), device=x.device).repeat_interleave(self.top_k)
        
        owners = expert_ids // self.num_local_experts # map each expert index to its owner rank within the EP group
        # group assignments 
        order = owners.argsort(stable=True)
        send_counts = torch.bincount(owners, minlength=self.groups.ep_size)
        recv_counts = torch.empty_like(send_counts)
        
        dist.all_to_all_single(recv_counts, send_counts, group=self.groups.ep_group)

        # AllToAll API needs Python lists
        send_splits, recv_splits = send_counts.tolist(), recv_counts.tolist()
        sent_ids = expert_ids[order].contiguous()
        received_ids = sent_ids.new_empty(sum(recv_splits))
        # exchange expert indexes 
        dist.all_to_all_single(received_ids, sent_ids, recv_splits, send_splits, group=self.groups.ep_group)
        received = AllToAll.apply(tokens[token_ids[order]], send_splits, recv_splits, self.groups.ep_group)     # [received assignments,C]

        compute_dtype = (torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else received.dtype)
        
        # keep the dispatch graph 
        expert_output = received.to(compute_dtype) * 0
        for expert_id, expert in self.experts.items():
            ids = torch.where(received_ids == int(expert_id))[0]
            values = expert(received[ids])
            expert_output = expert_output.index_add(0, ids, values.to(expert_output.dtype))
        # return results to token sources in the original send-buffer order
        returned = AllToAll.apply(expert_output, recv_splits, send_splits, self.groups.ep_group) # [N*K,C]
        # [N,K] -> [N*K,C].
        weighted = returned * weights.reshape(-1)[order, None].to(returned.dtype)
        # [N*K,C] -> [N,C].
        output = torch.zeros_like(tokens).index_add(0, token_ids[order], weighted.to(tokens.dtype))
        return output.reshape(shape), self.load_balance_loss(probs, selected, token_mask)


def convert_to_expert_parallel(model, groups):
    assert model.config.moe_num_experts > 0 and model.config.moe_num_experts % groups.ep_size == 0

    model._ep_num_params = model.get_num_params(non_embedding=False)
    model._ep_expert_params = sum(p.numel() for block in model.transformer.h for p in block.mlp.experts.parameters())
    for block in model.transformer.h:
        block.mlp = ExpertParallelMoE(block.mlp, groups)
   
    for parameter in model.parameters():
        group = groups.expert_dp_group if getattr(parameter, 'expert_parallel', False) else groups.dp_group
        dist.broadcast(parameter.data, src=dist.get_global_rank(group, 0), group=group)
    return model


@torch.no_grad()
def synchronize_gradients(model, groups):
    """before unscale/clipping, called only ONCE after all accumulated backwards .

    a local expert already contains SUM over its EP input ranks
    and needs SUM only across its Expert-DP replicas
    """
    for parameter in model.parameters():
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        group = groups.expert_dp_group if getattr(parameter, 'expert_parallel', False) else groups.dp_group
        dist.all_reduce(parameter.grad, group=group)
        # shared and expert gradients now hold W ranks' contributions so need average over W
        parameter.grad.div_(groups.world_size)


@torch.no_grad()
def clip_grad_norm_(model, max_norm, groups):
    """count shared parameters once
    each unique expert once
    tied wte/head parameters once
    """
    norm_sq = next(model.parameters()).new_zeros((), dtype=torch.float32)
    for parameter in model.parameters():
        expert = getattr(parameter, 'expert_parallel', False)
        count = groups.expert_dp_rank == 0 if expert else groups.rank == 0
        if count and parameter.grad is not None:
            norm_sq.add_(parameter.grad.float().square().sum())
    dist.all_reduce(norm_sq, group=groups.dp_group)
    norm = norm_sq.sqrt()
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(coefficient)
    return norm


@torch.no_grad()
def gradients_finite(model, groups):
    finite = torch.ones((), device=next(model.parameters()).device, dtype=torch.int32)
    for parameter in model.parameters():
        if parameter.grad is not None:
            finite.mul_(torch.isfinite(parameter.grad).all().to(torch.int32))
    dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=groups.dp_group)
    return bool(finite.item())


def step_optimizer(optimizer, scaler, finite):
    """ step optimizer according to the flag of finite
    """
    if finite:
        scaler.step(optimizer)
        scaler.update()
    elif scaler.is_enabled():
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        state = scaler.state_dict()
        state['_growth_tracker'] = 0
        scaler.load_state_dict(state)


def rng_state():
    # save the random sequence positions used by data sampling and dropout
    return {'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu())


def save_checkpoint(out_dir, model, optimizer, scaler, groups, metadata, extra_state=None):
    
    generation = [f'ep-step{metadata["iter_num"]:08d}-{uuid.uuid4().hex}' if groups.rank == 0 else None]
    dist.broadcast_object_list(generation, src=0, group=groups.dp_group)
    shard_dir = Path(out_dir) / generation[0]
    shard_dir.mkdir(parents=True, exist_ok=True)# an incomplete save cannot overwrite the previous one
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'scaler': scaler.state_dict(), 'rng': rng_state(), 'extra': extra_state}
    path = shard_dir / f'rank{groups.rank}.pt'
    torch.save(payload, str(path) + '.tmp')
    os.replace(str(path) + '.tmp', path)

    # save ckpt.pt only after every rank has finished writing the shard
    dist.barrier(group=groups.dp_group)
    if groups.rank == 0:
        # shared metadata points to per-rank payload files
        manifest = {**metadata, 'ep_checkpoint': 1, 'world_size': groups.world_size, 'ep_size': groups.ep_size, 'shard_dir': generation[0]}
        torch.save(manifest, shard_dir / 'manifest.pt')
        path = Path(out_dir) / 'ckpt.pt'
        torch.save(manifest, str(path) + '.tmp')
        os.replace(str(path) + '.tmp', path)
    dist.barrier(group=groups.dp_group)


def load_checkpoint(out_dir, manifest, model, optimizer, scaler, groups):
    assert (manifest.get('ep_checkpoint') == 1 and manifest['world_size'] == groups.world_size and manifest['ep_size'] == groups.ep_size), "EP resume requires the same world_size and ep_size as the checkpoint"
    path = Path(out_dir) / manifest['shard_dir'] / f'rank{groups.rank}.pt'
    payload = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    model.load_state_dict(payload['model'])
    optimizer.load_state_dict(payload['optimizer'])
    scaler.load_state_dict(payload['scaler'])
    return payload
