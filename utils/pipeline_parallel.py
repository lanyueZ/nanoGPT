# two-stage GPipe (all-forward-all-backward)
# reference: https://github.com/huggingface/picotron_tutorial/blob/master/step7_pipeline_parallel_afab/pipeline_parallel.py

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from contextlib import nullcontext
from model import GPT


def pipeline_communicate(stage, operation, tensor=None, shape=None, dtype=None):
    """handles point-to-point communication between pipeline stages for forward and backward passes"""
    # stage supplies the rank/group metadata that the tutorial obtains from the global process_group_manager
    if operation == 'recv_forward':
        if stage.is_first_stage:
            return None
        tensor = torch.empty(shape, dtype=dtype, device=stage.tied_weight.device)
        src = stage.rank - 1
    elif operation == 'send_forward':
        if stage.is_last_stage:
            return None
        dest = stage.rank + 1
    elif operation == 'recv_backward':
        if stage.is_last_stage:
            return None
        tensor = torch.empty(shape, dtype=dtype, device=stage.tied_weight.device)
        src = stage.rank + 1
    elif operation == 'send_backward':
        if stage.is_first_stage:
            return None
        dest = stage.rank - 1

    # Determine if this is a send operation and set peer rank
    is_send = operation.startswith('send')
    peer = dest if is_send else src
    peer = dist.get_global_rank(stage.group, peer) if stage.group is not None else peer
    op = dist.P2POp(dist.isend if is_send else dist.irecv, tensor, peer, stage.group)

    # Execute communication operation and wait for completion
    [req.wait() for req in dist.batch_isend_irecv([op])]
    
    # Return received tensor for receive operations, None for send operations
    return None if is_send else tensor

class PipelineParallel(nn.Module):

    def __init__(self, model, group=None, split_layer=0, recompute=False):
        super().__init__()
        self.group = group
        self.rank = dist.get_rank(group)
        self.is_first_stage = self.rank == 0
        self.is_last_stage = self.rank == 1
        self.config = model.config
        self.recompute = recompute
        self.logical_num_params = model.get_num_params()
        self.split_layer = split_layer or self.config.n_layer // 2

        self.transformer = nn.ModuleDict()
        if self.is_first_stage:
            self.transformer.update({k: model.transformer[k] for k in ('wte', 'wpe', 'drop')})
        layer_distribution = self.distribute_layers(self.config.n_layer)
        # keep global block indices 
        self.transformer['h'] = nn.ModuleDict({str(i): model.transformer.h[i] for i in layer_distribution})
        if self.is_last_stage:
            self.transformer['ln_f'] = model.transformer.ln_f
            self.lm_head = model.lm_head

    @property
    def tied_weight(self):
        return self.transformer.wte.weight if self.is_first_stage else self.lm_head.weight

    def distribute_layers(self, num_layers):
        # two-stage version of the tutorial's layer allocation
        start, end = (0, self.split_layer) if self.is_first_stage else (self.split_layer, num_layers)
        return list(range(start, end))

    def _forward(self, input_ids, hidden_states, targets):
        x = hidden_states if hidden_states is not None else input_ids
        if self.is_first_stage:
            pos = torch.arange(x.size(1), device=x.device)
            x = self.transformer.drop(self.transformer.wte(x) + self.transformer.wpe(pos))
        for block in self.transformer.h.values():
            x = block(x)
        if self.is_last_stage:
            x = self.transformer.ln_f(x)
            logits = self.lm_head(x)
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return x

    def forward(self, input_ids=None, hidden_states=None, targets=None):
        if self.recompute and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, input_ids, hidden_states, targets, use_reentrant=False)
        return self._forward(input_ids, hidden_states, targets)

    def backward(self, input_tensor, output_tensor, output_tensor_grad):
        # bridge autograd across the P2P boundary
        if input_tensor is not None:
            input_tensor.retain_grad()
        # torch.autograd.backward will automatically accumulates gradients in the leaves (cf: https://pytorch.org/docs/stable/generated/torch.autograd.backward.html)
        torch.autograd.backward(output_tensor, grad_tensors=output_tensor_grad, retain_graph=False, create_graph=False)
        return input_tensor.grad if input_tensor is not None else None

    
    configure_optimizers = GPT.configure_optimizers

    @torch.no_grad()
    def sync_tied_weights(self):
        src = dist.get_global_rank(self.group, 0) if self.group is not None else 0
        dist.broadcast(self.tied_weight, src=src, group=self.group)

    @torch.no_grad()
    def sync_tied_gradients(self):
        # embedding and head contribute to the same parameter, so we use sum
        dist.all_reduce(self.tied_weight.grad, op=dist.ReduceOp.SUM, group=self.group)



def train_step_pipeline_afab(stage, get_batch, num_microbatches, batch_size, block_size, autocast_context=nullcontext, forward_only=False):
    """run one GPipe batch"""
    input_tensors, output_tensors = [], []
    shape = (batch_size, block_size, stage.config.n_embd)
    activation_dtype = stage.tied_weight.dtype
    last_loss = None

    # All forward passes
    for _ in range(num_microbatches):
        if stage.is_first_stage:
            x, targets = get_batch()
            input_tensor = None
        else:
            targets = pipeline_communicate(stage, 'recv_forward', shape=(batch_size, block_size), dtype=torch.long)
            input_tensor = pipeline_communicate(stage, 'recv_forward', shape=shape, dtype=activation_dtype)
            input_tensor.requires_grad_(not forward_only)
            x = None

        with autocast_context():
            output_tensor = stage(input_ids=x, hidden_states=input_tensor, targets=targets)
        if stage.is_first_stage:
            pipeline_communicate(stage, 'send_forward', tensor=targets)
            pipeline_communicate(stage, 'send_forward', tensor=output_tensor)
        else:
            last_loss = output_tensor.detach()
            if not forward_only:
                output_tensor = output_tensor / num_microbatches
        if not forward_only:
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)

    # All backward passes
    for _ in range(0 if forward_only else num_microbatches):
        output_grad = pipeline_communicate(stage, 'recv_backward',
            shape=shape, dtype=activation_dtype)
        input_tensor, output_tensor = input_tensors.pop(0), output_tensors.pop(0)
        input_grad = stage.backward(input_tensor, output_tensor, output_grad)
        pipeline_communicate(stage, 'send_backward', tensor=input_grad)
    return last_loss


@torch.no_grad()
def clip_grad_norm_pp_(stage, max_norm):
    """logical-model L2 clipping"""
    parameters = [p for p in stage.parameters() if p.grad is not None]
    squared_norm = torch.zeros((), device=stage.tied_weight.device, dtype=torch.float32)
    for parameter in parameters:
        if stage.is_last_stage and parameter is stage.tied_weight:
            continue
        local_norm = torch.linalg.vector_norm(parameter.grad.detach(), ord=2, dtype=torch.float32)
        squared_norm.add_(local_norm.square())
    dist.all_reduce(squared_norm, op=dist.ReduceOp.SUM, group=stage.group)
    total_norm = squared_norm.sqrt()
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for parameter in parameters:
        parameter.grad.mul_(coefficient)
    return total_norm
