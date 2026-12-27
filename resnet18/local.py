"""CIFAR ResNet-18 with explicit local KP updates and shared batch budget."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from neuron_games.budget import SharedBudget


def build(classes):
    net = resnet18(weights=None, num_classes=classes)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    nn.init.kaiming_normal_(net.conv1.weight, mode='fan_out', nonlinearity='relu')
    net.maxpool = nn.Identity()
    return net.cuda()


@torch.no_grad()
def count(net):
    """Dense direct MACs for one image, including projection convolutions."""
    costs = {}
    def record(m, inputs, output):
        costs[m] = output.numel()*m.weight[0].numel()
    hooks = [m.register_forward_hook(record) for m in net.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        net.eval()
        net(net.fc.weight.new_zeros(1,3,32,32))
        assert len(costs) == (53 if hasattr(net,'features') else 21)
        return sum(costs.values()), costs[net.conv1]
    finally:
        for hook in hooks:
            hook.remove()
        net.train()


class Local:
    def __init__(self, net, seed, symmetric=False, cache_dtype='fp32'):
        if cache_dtype not in ('fp32','fp16'):
            raise ValueError(cache_dtype)
        if cache_dtype=='fp16' and hasattr(net,'features'):
            raise ValueError('FP16 saved inputs are only validated for ResNet')
        self.cache_dtype = cache_dtype
        self.net = net
        if not hasattr(net,'features'):
            self.blocks = [b for stage in (net.layer1, net.layer2, net.layer3, net.layer4)
                           for b in stage]
        self.sites = {m:i for i,m in enumerate(m for m in net.modules()
                                               if isinstance(m, nn.Conv2d))}
        self.budget = SharedBudget(seed)
        # PR #9 assumes six sites. Its demand is the mean of identical
        # shared actions, so only the per-site state needs resizing.
        n = len(self.sites)
        self.budget.values = np.tile(self.budget.values[0], (n,1))
        self.budget.trend = np.zeros(n)
        self.budget.probes = [None]*n
        gen = torch.Generator().manual_seed(7919+seed)
        self.feedback = {}
        for m in [*self.sites, net.fc]:
            if m is net.conv1:
                continue
            w = m.weight.detach()
            self.feedback[m] = (w.clone() if symmetric else
                ((torch.rand(w.shape,generator=gen)*2-1)/math.sqrt(w[0].numel())).to(w))

    def forward_pair(self, x, conv, bn, retained=None):
        z = conv(x)
        bn.num_batches_tracked.add_(1)
        # Match torch.nn.BatchNorm2d's backend selection on CUDA.
        out, mean, inv, reserve, backend = torch.ops.aten._batch_norm_impl_index(
            z,bn.weight,bn.bias,bn.running_mean,bn.running_var,True,bn.momentum,bn.eps,True)
        # Only the private local update cache changes precision.
        if self.cache_dtype=='fp16':
            z = z.half()
        if retained is not None:
            x = retained
            z = z[:len(x)].clone()
        return out, (x,conv,bn,z,mean,inv,reserve,backend)

    def update_pair(self, signal, cache):
        x,conv,bn,z,mean,inv,reserve,backend = cache
        n = len(signal)
        if self.cache_dtype=='fp16':
            z = z[:n].float()
        # Backend reserve space belongs to the exact forward batch.
        if n == len(z) and hasattr(self.net,'features'):
            g,bn.weight.grad,bn.bias.grad = torch.ops.aten._batch_norm_impl_index_backward(
                backend,z,signal,bn.weight,bn.running_mean,bn.running_var,mean,inv,
                True,bn.eps,[True,True,True],reserve)
        else:
            g,bn.weight.grad,bn.bias.grad = torch.ops.aten.native_batch_norm_backward(
                signal,z[:n],bn.weight,bn.running_mean,bn.running_var,mean,inv,True,bn.eps,
                [True,True,True])
        self.budget.observe(self.sites[conv],g)
        conv.weight.grad = torch.nn.grad.conv2d_weight(
            x[:n],conv.weight.shape,g,conv.stride,conv.padding,groups=conv.groups)
        if conv in self.feedback:
            return torch.nn.grad.conv2d_input(x[:n].shape,self.feedback[conv],g,
                                              conv.stride,conv.padding,groups=conv.groups)

    @torch.no_grad()
    def gradients(self, x, labels, force=None, *, retain=None):
        net = self.net
        def save(t):
            return None if retain is None else t[:retain].clone()
        v,stem = self.forward_pair(x,net.conv1,net.bn1,save(x))
        v = v.relu_()
        kept = save(v)
        history = []
        for b in self.blocks:
            h,first = self.forward_pair(v,b.conv1,b.bn1,kept)
            h.relu_()
            z,second = self.forward_pair(h,b.conv2,b.bn2,save(h))
            skip,proj = (v,None) if b.downsample is None else self.forward_pair(v,*b.downsample,kept)
            v = z.add_(skip).relu_()
            kept = save(v)
            history.append((first,second,proj,v if kept is None else kept))
        if retain is not None:
            del h,z,skip
        features = v.mean((2,3))
        logits = net.fc(features)
        n = retain or force or self.budget.choose()
        err = (logits[:n].softmax(1)-F.one_hot(labels[:n],logits.size(1)))/n
        net.fc.weight.grad = err.T @ features[:n]
        net.fc.bias.grad = err.sum(0)
        signal = (err @ self.feedback[net.fc])[:,:,None,None].expand_as(v[:n])/16
        if hasattr(self,'commit_head'):
            self.commit_head()
        while history:
            first,second,proj,out = history.pop()
            g = torch.ops.aten.threshold_backward(signal,out[:n],0)
            side = g if proj is None else self.update_pair(g,proj)
            main = self.update_pair(g,second)
            main = torch.ops.aten.threshold_backward(main,second[0][:n],0)
            signal = self.update_pair(main,first).add_(side)
        self.update_pair(torch.ops.aten.threshold_backward(signal,first[0][:n],0),stem)
        self.budget.steps += 1
        return logits,n


class Retained(Local):
    """Choose eligible rows after each nine-batch backward window."""
    def __init__(self,net,seed):
        super().__init__(net,seed)
        # Mask the infeasible action before sampling. Keep the original
        # reward, price, exploration RNG and 20-site aggregation.
        self.budget.values[:,2] = -np.inf
        self.budget.action = 1
        self.next_rows = 96

    def gradients(self,x,labels):
        assert len(x)==128 and self.next_rows in (64,96)
        result = super().gradients(x,labels,retain=self.next_rows)
        # All signal probes from this step now exist, and the optimizer
        # has not yet run. No choice is made inside the next forward.
        if self.budget.steps % 9 == 0:
            self.next_rows = self.budget.choose()
        return result


@torch.no_grad()
def step(opt, weights, local, lr):
    # Match PR #9's decoupled KP decay on both arms. With plain momentum
    # SGD the optimizer delta is exactly -lr * updated momentum buffer.
    torch._foreach_mul_(weights, 1-.0001)
    opt.step()
    if local:
        feedback = list(local.feedback.values())
        torch._foreach_mul_(feedback,1-.0001)
        torch._foreach_add_(feedback,[opt.state[w]['momentum_buffer'] for w in weights],alpha=-lr)
