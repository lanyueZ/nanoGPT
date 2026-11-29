# ZeRO-3 for nanoGPT

# Forward: gather -> compute -> release full parameters, only save activations 
# Backward: gather weights needed for dX -> compute -> reduce-scatter dW/db
# Update: AdamW updates local shards, the next forward gathers the new values

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from utils.zero import Zero1Optimizer, reduce_scatter_gradient


class ShardedParameter:
    """shard the parameters. persistent storage contains only this rank's slice"""

    def __init__(self, param, rank, world_size, bucket_size):
        self.shape = param.shape
        self.numel = param.numel()
        self.rank = rank
        self.world_size = world_size
        self.shard_size = (self.numel + world_size - 1) // world_size
        self.chunk_size = min(self.shard_size, max(1, bucket_size // world_size))
        # require padding the last shard with zeros
        full = param.new_zeros(self.shard_size * world_size)
        full[:self.numel].copy_(param.data.view(-1))
        dist.broadcast(full, src=0)
        start = rank * self.shard_size
        # clone() releases the full allocation instead of retaining it via a view
        param.data = full[start:start + self.shard_size].clone()
        self.shard = param
        self.shard.grad = torch.zeros_like(param)

    @torch.no_grad()
    def gather(self):
        full = self.shard.new_empty(self.shard_size * self.world_size)
        dist.all_gather_into_tensor(full, self.shard)
        return full[:self.numel].view(self.shape)

    @torch.no_grad()
    def reduce_gradient(self, grad):
        # add each operator's contribution to the local accumulated gradient
        # in particular, the tied embedding receives contributions from two uses
        grad = grad.to(self.shard.dtype).contiguous().view(-1)
        reduce_scatter_gradient(grad, self, accumulate=True)


class LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, weight_part, bias_part):
        compute_dtype = x.dtype
        if torch.is_autocast_enabled(x.device.type):
            compute_dtype = torch.get_autocast_dtype(x.device.type)
        inputs = x.to(compute_dtype)
        full_weight = weight_part.gather().to(compute_dtype)
        full_bias = bias_part.gather().to(compute_dtype) if bias_part else None
        ctx.weight_part, ctx.bias_part = weight_part, bias_part
        ctx.input_dtype = x.dtype
        # save only activations and the local shard
        ctx.save_for_backward(inputs, weight)
        return F.linear(inputs, full_weight, full_bias)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, _ = ctx.saved_tensors
        grad_output = grad_output.to(inputs.dtype)
        grad_input = None
        if ctx.needs_input_grad[0]:
            full_weight = ctx.weight_part.gather().to(inputs.dtype)
            grad_input = (grad_output @ full_weight).to(ctx.input_dtype)
            del full_weight
        # flatten the batch/sequence dimensions
        dy = grad_output.reshape(-1, grad_output.size(-1))
        x = inputs.reshape(-1, inputs.size(-1))
        ctx.weight_part.reduce_gradient(dy.t() @ x)
        if ctx.bias_part:
            ctx.bias_part.reduce_gradient(dy.sum(dim=0))
        # parameter gradients were already reduced and added to shard.grad
        # returning them again would make autograd accumulate them a second time
        return grad_input, None, None, None, None


class EmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, weight, partition):
        ctx.partition = partition
        ctx.save_for_backward(indices, weight)
        return F.embedding(indices, partition.gather())

    @staticmethod
    def backward(ctx, grad_output):
        indices, _ = ctx.saved_tensors
        # each token adds its gradient to the corresponding vocabulary row
        # repeated tokens must add the same row
        grad = grad_output.new_zeros(ctx.partition.shape)
        grad.index_add_(0, indices.reshape(-1), grad_output.reshape(-1, grad.size(1)))
        ctx.partition.reduce_gradient(grad)
        return None, None, None


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, weight_part, bias_part, eps):
        full_weight = weight_part.gather()
        full_bias = bias_part.gather() if bias_part else None
        # nanoGPT residuals and LayerNorm use FP32 with BF16 autocast
        inputs = x.to(full_weight.dtype)
        output, mean, rstd = torch.native_layer_norm(
            inputs, weight_part.shape, full_weight, full_bias, eps)
        ctx.weight_part, ctx.bias_part = weight_part, bias_part
        ctx.input_dtype = x.dtype
        ctx.save_for_backward(inputs, mean, rstd, weight)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        inputs, mean, rstd, _ = ctx.saved_tensors
        weight = ctx.weight_part.gather()
        bias = ctx.bias_part.gather() if ctx.bias_part else None
        # reuse LayerNorm's backward kernel and saved statistics
        # the parameter is gathered again.
        dx, dw, db = torch.ops.aten.native_layer_norm_backward(grad_output.to(inputs.dtype), inputs, ctx.weight_part.shape, mean, rstd, weight, bias, [ctx.needs_input_grad[0], True, bias is not None])
        ctx.weight_part.reduce_gradient(dw)
        if ctx.bias_part:
            ctx.bias_part.reduce_gradient(db)
        if dx is not None:
            dx = dx.to(ctx.input_dtype)
        return dx, None, None, None, None, None


class ShardedLinear(nn.Module):
    def __init__(self, module, partitions):
        super().__init__()
        self.in_features, self.out_features = module.in_features, module.out_features
        self.weight_part = partitions[id(module.weight)]
        self.bias_part = partitions[id(module.bias)] if module.bias is not None else None
        self.weight = module.weight
        self.bias = module.bias

    def forward(self, x):
        return LinearFunction.apply(x, self.weight, self.bias, self.weight_part, self.bias_part)


class ShardedEmbedding(nn.Module):
    def __init__(self, module, partitions):
        super().__init__()
        self.num_embeddings, self.embedding_dim = module.num_embeddings, module.embedding_dim
        self.partition = partitions[id(module.weight)]
        self.weight = module.weight

    def forward(self, indices):
        return EmbeddingFunction.apply(indices, self.weight, self.partition)


class ShardedLayerNorm(nn.Module):
    def __init__(self, module, partitions):
        super().__init__()
        self.weight_part = partitions[id(module.weight)]
        self.bias_part = partitions[id(module.bias)] if module.bias is not None else None
        self.weight = module.weight
        self.bias = module.bias

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.weight_part, self.bias_part, 1e-5)


class Zero3Optimizer(Zero1Optimizer):
    """shard parameters, accumulated gradients, and AdamW states per parameter"""

    def __init__(self, model, param_groups, bucket_size=16 * 1024 * 1024, **kwargs):
        from model import LayerNorm

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.partitions = []
        partitions = {}
        local_groups = []
        # parameter counting and decay grouping happen before shapes change
        model._zero3_num_params = (model.get_num_params(False), model.transformer.wpe.weight.numel())
        for group in param_groups:
            local_params = []
            for param in group['params']:
                partition = ShardedParameter(param, self.rank, self.world_size, bucket_size)
                self.partitions.append(partition)
                partitions[id(param)] = partition
                local_params.append(param)
            if local_params:
                local_groups.append({**group, 'params': local_params})

        # preserve module paths and Parameter identities including weight tying
        wrappers = {nn.Linear: ShardedLinear, nn.Embedding: ShardedEmbedding, LayerNorm: ShardedLayerNorm}
        for name, module in list(model.named_modules()):
            wrapper = wrappers.get(type(module))
            if wrapper:
                parent_name, _, child_name = name.rpartition('.')
                parent = model.get_submodule(parent_name)
                setattr(parent, child_name, wrapper(module, partitions))
        self.optimizer = torch.optim.AdamW(local_groups, **kwargs)
        self.param_groups = self.optimizer.param_groups

    def prepare_gradients(self):
        # each operator reduces its gradient during backward and adds the local slice to shard.grad
        # these local sums persist until the optimizer update
        # no persistent full-model gradient buffer is allocated
        pass

    def reduce_gradients(self):
        # each custom backward already reduced and accumulated its gradients
        pass

    def step(self):
        # unlike ZeRO-1/2, do not replicate updated parameters after the update
        # because the next operator gathers them on demand and releases them after use
        return self.optimizer.step()

    def zero_grad(self, set_to_none=True):
        for partition in self.partitions:
            partition.shard.grad.zero_()
