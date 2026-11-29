# ZeRO-1
# sharded AdamW states, replicated parameters and gradients

import torch
import torch.distributed as dist


class ParameterPartition:
    """store in flat parameters and shard for one optimizer group"""

    def __init__(self, params, rank, world_size, bucket_size):
        self.params = list(params)
        self.rank = rank
        self.world_size = world_size
        self.numel = sum(p.numel() for p in self.params)
        self.shard_size = (self.numel + world_size - 1) // world_size
        self.chunk_size = min(self.shard_size, max(1, bucket_size // world_size))
        self.data = self.params[0].new_zeros(self.shard_size * world_size)
        self.offsets = []
        offset = 0
        for p in self.params:
            self.offsets.append(offset)
            view = self.data[offset:offset + p.numel()].view_as(p) # recover the shape
            view.copy_(p.data)
            p.data = view
            offset += p.numel()
        dist.broadcast(self.data, src=0)
        start = rank * self.shard_size
        self.shard = torch.nn.Parameter(self.data[start:start + self.shard_size])

    def chunks(self):
        for offset in range(0, self.shard_size, self.chunk_size):
            yield offset, min(self.chunk_size, self.shard_size - offset)

    @torch.no_grad()
    def gather_parameters(self):
        buffer = self.data.new_empty(self.chunk_size * self.world_size)
        for offset, size in self.chunks():
            output = buffer[:size * self.world_size]
            dist.all_gather_into_tensor(output, self.shard[offset:offset + size])
            for rank, values in enumerate(output.view(self.world_size, size)):
                start = rank * self.shard_size + offset
                self.data[start:start + size].copy_(values)


class GradientBuffer:
   
    def __init__(self, partition):
        self.partition = partition
        self.data = torch.zeros_like(partition.data)

    def prepare_gradients(self):
        partition = self.partition
        for p, offset in zip(partition.params, partition.offsets):
            p.grad = self.data[offset:offset + p.numel()].view_as(p)

    @torch.no_grad()
    def reduce_gradients(self):
        # pack corresponding pieces of all rank shards into a buffer
        partition = self.partition
        buffer = self.data.new_empty(partition.chunk_size * partition.world_size)
        local_start = partition.rank * partition.shard_size
        for offset, size in partition.chunks():
            packed = buffer[:size * partition.world_size].view(partition.world_size, size)
            for rank in range(partition.world_size):
                start = rank * partition.shard_size + offset
                packed[rank].copy_(self.data[start:start + size])
            output = self.data[local_start + offset:local_start + offset + size]
            dist.reduce_scatter_tensor(output, packed.view(-1))
            output.div_(partition.world_size)
        partition.shard.grad = self.data[local_start:local_start + partition.shard_size]

    def zero_grad(self, set_to_none=True):
        self.partition.shard.grad = None
        self.data.zero_()
        if set_to_none:
            for p in self.partition.params:
                p.grad = None


class Zero1Optimizer:
    """Separate gradient communication from local updates for later ZeRO stages."""

    def __init__(self, param_groups, bucket_size=16 * 1024 * 1024, **kwargs):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.partitions = []
        self.grad_buffers = []
        local_groups = []
        for group in param_groups:
            params = list(group['params'])
            if not params:
                continue
            partition = ParameterPartition(params, self.rank, self.world_size, bucket_size)
            self.partitions.append(partition)
            self.grad_buffers.append(GradientBuffer(partition))
            local_groups.append({**group, 'params': [partition.shard]})
        self.optimizer = torch.optim.AdamW(local_groups, **kwargs)
        self.param_groups = self.optimizer.param_groups

    def prepare_gradients(self):
        for buffer in self.grad_buffers:
            buffer.prepare_gradients()

    def reduce_gradients(self):
        for buffer in self.grad_buffers:
            buffer.reduce_gradients()

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm):
        grads = [partition.shard.grad for partition in self.partitions]
        norm_sq = sum(g.norm(2).square() for g in grads)
        dist.all_reduce(norm_sq)
        norm = norm_sq.sqrt()
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for grad in grads:
            grad.mul_(scale)
        return norm

    def step(self):
        loss = self.optimizer.step()
        for partition in self.partitions:
            partition.gather_parameters()
        return loss

    def zero_grad(self, set_to_none=True):
        for buffer in self.grad_buffers:
            buffer.zero_grad(set_to_none)

    def state_dict(self):
        return {'world_size': self.world_size, 'optimizer': self.optimizer.state_dict()}

    def load_state_dict(self, state):
        assert state['world_size'] == self.world_size
        self.optimizer.load_state_dict(state['optimizer'])
        self.param_groups = self.optimizer.param_groups
