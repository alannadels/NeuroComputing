"""H2. Full KP credit transport with stochastic local plasticity only."""
from types import SimpleNamespace

import torch
from torch import nn
from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.models import vgg
from ng_v1_frozen.operators import Affine
from .kp_clocks import update


def admission(score):
    """Smallest p bounding the rescaled score by max(score, RMS)."""
    scale = score.square().mean().sqrt()
    return (score / torch.where(scale > 0, scale, torch.ones_like(scale))).clamp_max_(1.)


def proposal_size(x, drive, bias):
    # Exact for linear outer products. For convolution this ignores spatial
    # cancellation and patch overlap. The common 1/B in drive cancels in p.
    pre = torch.linalg.vector_norm(x.flatten(1), dim=1)
    post = torch.linalg.vector_norm(drive.flatten(1), dim=1)
    if bias:
        pre = (pre.square() + (x[0].numel()//x.size(1))).sqrt()
    return pre*post


class Plasticity:
    """Local view for the frozen affine dW operator. Transport is separate."""
    feedback = {}

    def __init__(self):
        self.controller = self

    def observe(self, site, drive):
        pass


class SplitAffine(Affine):
    def learn(self, signal, batch):
        rule = batch.game
        layer = self.layer
        x = batch.saved.pop()
        assert len(signal) == len(x) == batch.n
        if rule.capture:
            rule.drives.append(signal.clone())
        score = proposal_size(x, signal, layer.bias is not None)
        p = admission(score)
        if rule.force_full:
            p = torch.ones_like(p)
        u = torch.rand(p.shape, generator=rule.draw, device=p.device)
        take = u < p
        ids = torch.nonzero(take).flatten()
        k = len(ids)
        rule.counts.append(k)
        rule.stats.extend((score, u, p))
        rule.extra += x.numel()+signal.numel()+3*len(x)
        if k:
            # Keep the original 1/B normalization. Never divide by k again.
            pre = x if k == len(x) else x.index_select(0,ids)
            msg = signal if k == len(x) else signal.index_select(0,ids)
            if k != len(x) or not rule.force_full:
                prob = p if k == len(x) else p.index_select(0,ids)
                msg = msg / prob.view(k,*([1]*(signal.ndim-1)))
                rule.extra += msg.numel()
            local = SimpleNamespace(game=rule.local,saved=[pre])
            Affine.learn(self,msg,local)
        else:
            # A zero gradient still steps the original momentum and KP clocks.
            layer.weight.grad = torch.zeros_like(layer.weight)
            if layer.bias is not None:
                layer.bias.grad = torch.zeros_like(layer.bias)
        if self.transport:
            fb = rule.feedback[layer.weight]
            if self.probe:
                return nn.grad.conv2d_input(x.shape,fb,signal,layer.stride,layer.padding,
                                            layer.dilation,layer.groups)
            return signal @ fb


class SplitKP(NeuronGames):
    def __init__(self,net,opt,seed,*,force_full=False,capture=False):
        blocks = vgg(net)
        blocks.ops = tuple(SplitAffine(op.layer,first=not op.transport)
                           if isinstance(op,Affine) else op for op in blocks.ops)
        super().__init__(net,blocks,seed,controller=self,feedback='kp',decay=.0001)
        self.opt = opt
        self.force_full = force_full
        self.capture = capture
        self.draw = torch.Generator(device=next(net.parameters()).device).manual_seed(seed+32719)
        self.local = Plasticity()
        self.extra = 0
        self.ledger = []
        self.counts, self.stats, self.drives = [], [], []

    def rows(self,b):
        self.counts.clear()
        self.stats.clear()
        self.drives.clear()
        return b

    def finish(self,n,b):
        assert n==b
        self.ledger.append(self.counts[::-1])

    @torch.no_grad()
    def train_step(self,x,y):
        self.opt.zero_grad(set_to_none=True)
        logits,_ = self.gradients(x,y)
        update(self.opt,list(self.feedback),self.feedback,self.decay,self.decay)
        return logits


@torch.no_grad()
def weight_costs(net):
    costs=[]
    def hook(layer,args,out):
        costs.append(out.numel()*layer.weight[0].numel())
    hooks=[m.register_forward_hook(hook) for m in net if isinstance(m,(nn.Conv2d,nn.Linear))]
    try:
        net.eval()(next(net.parameters()).new_zeros(1,3,32,32))
    finally:
        for hook in hooks:
            hook.remove()
        net.train()
    return costs

