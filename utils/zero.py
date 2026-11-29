# ZeRO-1/2: sharded AdamW states, optional gradient sharding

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


@torch.no_grad()
def reduce_scatter_gradient(grad, partition, offset=0, accumulate=False):
    """calculate the average of a flat gradient and scatter into the owning rank's optimizer shard"""
    # offset/end are positions in the full flat parameter group, not in grad.
    end = offset + grad.numel()
    starts, counts = [], []
    for rank in range(partition.world_size):
        shard_start = rank * partition.shard_size
        shard_end = shard_start + partition.shard_size
        overlap_start = max(offset, shard_start)
        overlap_end = min(end, shard_end)
        starts.append(overlap_start)
        counts.append(max(0, overlap_end - overlap_start))

    max_count = max(counts)
    chunk_size = min(partition.chunk_size, max_count)
    send_buffer = grad.new_empty(partition.world_size * chunk_size)
    # reduce_scatter overwrites its output; it does not add to existing values.
    # ZeRO-1 reduces after all microbatches, so it can replace the local gradient.
    # ZeRO-2 reduces during each backward. Receive into a temporary buffer first,
    # then add this microbatch's averaged shard to partition.shard.grad below.
    recv_buffer = grad.new_empty(chunk_size) if accumulate else None
    for chunk in range(0, max_count, chunk_size):
        size = min(chunk_size, max_count - chunk)
        send = send_buffer[:partition.world_size * size].view(partition.world_size, size)
        send.zero_()
        for rank in range(partition.world_size):
            remaining = counts[rank] - chunk
            count = max(0, min(size, remaining))
            if count:
                grad_start = starts[rank] - offset + chunk
                send[rank, :count].copy_(grad[grad_start:grad_start + count])

        # every rank participates
        local_start = starts[partition.rank] - partition.rank * partition.shard_size + chunk
        if accumulate:
            # Keep earlier microbatch sums in partition.shard.grad untouched.
            output = recv_buffer[:size]
        else:
            output = partition.shard.grad[local_start:local_start + size]
        dist.reduce_scatter_tensor(output, send.view(-1))
        output.div_(partition.world_size)

        if accumulate:
            remaining = counts[partition.rank] - chunk
            count = max(0, min(size, remaining))
            if count:
                # Accumulated gradients += this microbatch's averaged gradients.
                partition.shard.grad[local_start:local_start + count].add_(output[:count])


class GradientBuffer:
    """full gradient storage for ZeRO-1 microbatch accumulation."""

    def __init__(self, partition):
        self.partition = partition
        self.data = torch.zeros_like(partition.data)

    def prepare_gradients(self):
        partition = self.partition
        for p, offset in zip(partition.params, partition.offsets):
            p.grad = self.data[offset:offset + p.numel()].view_as(p)

    @torch.no_grad()
    def reduce_gradients(self):
        # when all microbatches are already accumulated
        partition = self.partition
        local_start = partition.rank * partition.shard_size
        partition.shard.grad = self.data[local_start:local_start + partition.shard_size]
        reduce_scatter_gradient(self.data, partition)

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

    def unscale_gradients_(self, scaler):
        if not scaler.is_enabled():
            return
        scaler.unscale_(self)
        # Each rank owns different gradients, so only one rank may detect overflow.
        # Share GradScaler's flags before step(): all ranks must either update and
        # all-gather parameters, or all skip. update() then adjusts scales equally.
        for found_inf in scaler._found_inf_per_device(self).values():
            dist.all_reduce(found_inf, op=dist.ReduceOp.MAX)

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


class Zero2Optimizer(Zero1Optimizer):
    """Reduce each ready parameter during backward and accumulate only local gradients"""

    def __init__(self, param_groups, bucket_size=16 * 1024 * 1024, **kwargs):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.partitions = []
        self.hooks = []
        local_groups = []
        for group in param_groups:
            params = list(group['params'])
            if not params:
                continue
            partition = ParameterPartition(params, self.rank, self.world_size, bucket_size)
            self.partitions.append(partition)
            partition.shard.grad = torch.zeros_like(partition.shard)
            local_groups.append({**group, 'params': [partition.shard]})
            for p, offset in zip(partition.params, partition.offsets):
                hook = lambda p, part=partition, start=offset: self.reduce_gradient(p, part, start)
                self.hooks.append(p.register_post_accumulate_grad_hook(hook))
        self.optimizer = torch.optim.AdamW(local_groups, **kwargs)
        self.param_groups = self.optimizer.param_groups

    def prepare_gradients(self):
        # local shard gradients already exist
        # hooks do not need a full buffer.
        pass

    def reduce_gradients(self):
        # every parameter was reduced and accumulated by its backward hook.
        pass

    @torch.no_grad()
    def reduce_gradient(self, p, partition, offset):
        # add this microbatch's contribution
        reduce_scatter_gradient(p.grad.view(-1), partition, offset, accumulate=True)
        # then release its full parameter grad
        p.grad = None

    def zero_grad(self, set_to_none=True):
        for partition in self.partitions:
            partition.shard.grad.zero_()
            if set_to_none:
                for p in partition.params:
                    p.grad = None

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
