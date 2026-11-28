import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def make_sharded_parameter(weight):
    parameter = nn.Parameter(weight.detach().clone().contiguous())
    parameter.tp_sharded = True
    return parameter


class ColumnParallelLinear(nn.Module):
    """shard output features"""

    class _Copy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, group):
            ctx.group = group
            return x

        @staticmethod
        def backward(ctx, grad_output):
            grad = grad_output.contiguous().clone()
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
            return grad, None

    def __init__(self, local_weight, group):
        super().__init__()
        self.group = group
        self.weight = make_sharded_parameter(local_weight)

    def forward(self, x):
        x = self._Copy.apply(x, self.group)
        return F.linear(x, self.weight)


class RowParallelLinear(nn.Module):
    """shard input features"""

    class _Reduce(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, group):
            output = x.contiguous().clone()
            dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
            return output

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output, None

    def __init__(self, local_weight, group):
        super().__init__()
        self.group = group
        self.weight = make_sharded_parameter(local_weight)

    def forward(self, x):
        local_output = F.linear(x, self.weight)
        return self._Reduce.apply(local_output, self.group)


def shard(weight, dim, group):
    """get this rank's chunk"""
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    assert weight.size(dim) % size == 0
    return weight.detach().chunk(size, dim=dim)[rank]


def convert_to_tp(model, group):
    """convert attention and MLP projections to tensor parallelism version"""
    size = dist.get_world_size(group)
    assert not model.config.bias and model.config.dropout == 0.0
    assert model.config.n_head % size == 0

    for block in model.transformer.h:
        # shard Q, K and V separately, then pack
        attn = block.attn
        assert isinstance(attn.c_attn, nn.Linear), 'Convert the model to TP only once'
        qkv = torch.cat([
            shard(w, 0, group)
            for w in attn.c_attn.weight.detach().chunk(3, dim=0)
        ], dim=0)
        attn.c_attn = ColumnParallelLinear(qkv, group)
        attn.c_proj = RowParallelLinear(shard(attn.c_proj.weight, 1, group), group)
        attn.n_head //= size

        mlp = block.mlp
        mlp.c_fc = ColumnParallelLinear(shard(mlp.c_fc.weight, 0, group), group)
        mlp.c_proj = RowParallelLinear(shard(mlp.c_proj.weight, 1, group), group)

    assert model.transformer.wte.weight is model.lm_head.weight

    return model


@torch.no_grad()
def clip_grad_norm_tp_(model, max_norm, group):
    """clip by the logical model's L2 norm"""
    rank = dist.get_rank(group)
    parameters = [p for p in model.parameters() if p.grad is not None]

    device = next(model.parameters()).device
    squared_norm = torch.zeros((), device=device, dtype=torch.float32)

    for parameter in parameters:
        sharded = getattr(parameter, "tp_sharded", False)

        # count each shard, but only count replicated parameters on rank 0
        if sharded or rank == 0:
            local_norm = torch.linalg.vector_norm(parameter.grad.detach(), ord=2, dtype=torch.float32,)
            squared_norm.add_(local_norm.square())

    dist.all_reduce(squared_norm, op=dist.ReduceOp.SUM, group=group)

    total_norm = squared_norm.sqrt()
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
   
    for parameter in parameters:
        parameter.grad.mul_(coefficient)

    return total_norm
