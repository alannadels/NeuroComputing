"""Experimental controller for VGG8B. No classifier or predictor in the forward pass.
Extra MACs use the same affine conventions as the runner plus diagnostic dots.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ng_v1_frozen.operators import Affine


class Prediction:
    def __init__(self, game, arm, seed):
        assert arm in ("replace", "hybrid", "sparse")
        self.arm, self.extra, self.counts, self.replay = arm, 0, [], None
        self.heads = {}
        self.total = self.omitted = self.probes = 0
        self.relative = 1.
        self.pending = []
        ops = [op for op in game.rule.blocks.operators() if isinstance(op, Affine)]
        assert len(ops)==8
        self.rng = torch.Generator(device=ops[0].layer.weight.device).manual_seed(seed+8732)
        self.classes = ops[-1].layer.out_features
        self.m = None
        if arm == "replace":
            for op in ops[1:]:
                del game.rule.feedback[op.layer.weight]
                op.learn = lambda signal,batch,op=op: self.replace(op,signal,batch)
            game.weights = list(game.rule.feedback)
        else:
            op = ops[3]
            assert op.layer.kernel_size==(3,3) and op.layer.stride==(1,1)
            self.m = op.layer.weight.new_zeros(op.layer.in_channels,op.layer.out_channels,1,1)
            op.learn = lambda signal,batch: self.audit(op,signal,batch)

    def begin(self,y):
        self.y = y

    def stats(self):
        return dict(audit_rows=sum(self.counts),eligible_rows=self.total,
                    audit_rate=sum(self.counts)/max(1,self.total),
                    residual_ratio=self.relative if self.arm=="hybrid" else None,
                    omitted_macs=self.omitted,extra_macs=self.extra,
                    predictor_macs=self.probes,heads=len(self.heads))

    def account(self, saved, paid):
        self.omitted += saved
        self.probes += paid
        self.extra += paid - saved

    def replace(self,op,signal,batch):
        # Skip all feedback products. Train each learning-only local classifier
        # by manual SGD on retained normalized activations and the same labels.
        x = batch.saved[-1]
        propagated = Affine.learn(op,signal,batch)
        assert propagated is None
        batch.n = n = batch.game.controller.sizes[op.source]
        x = x[:n]
        saved = n*signal[0].numel()*op.layer.weight[0].numel()
        if x.ndim==4:
            h,w = x.size(2)//2,x.size(3)//2
            f = F.avg_pool2d(x,(h,w)).flatten(1)
        else:
            f = x
        d = f.size(1)
        if op not in self.heads:
            a = torch.randn(self.classes,d,device=x.device,dtype=x.dtype,generator=self.rng)
            self.heads[op] = F.normalize(a,dim=1)
        a = self.heads[op]
        length = f.norm(dim=1,keepdim=True).clamp_min_(1e-5)
        z = f/length
        error = (z @ a.T).softmax(1)
        error.scatter_add_(1,self.y[:n,None],-torch.ones_like(error[:,:1]))
        error.div_(n)
        # Learned readout maps signed final-layer error into local coordinates.
        # The head uses labels for its own fit, and no B or teacher gradients.
        dz = (batch.error[:n] @ a) * (len(batch.error)/n)
        a.addmm_(error.T,z,alpha=-1.)
        df = (dz-z*(dz*z).sum(dim=1,keepdim=True))/length
        self.account(saved,3*n*d*self.classes + 4*n*d)
        if x.ndim==2:
            return df
        return (df.view(n,-1,2,1,2,1)/(h*w)).expand(-1,-1,-1,h,-1,w).reshape_as(x)

    def audit(self,op,signal,batch):
        # Run ordinary weight gradient on the full retained prefix. Only dX
        # transport is sparse. Rescale the incoming drive to the source mean.
        x = batch.saved.pop()
        layer = op.layer
        args = layer.stride,layer.padding,layer.dilation,layer.groups
        batch.game.controller.observe(op,signal)
        layer.weight.grad = nn.grad.conv2d_weight(x,layer.weight.shape,signal,*args)
        if layer.bias is not None:
            layer.bias.grad = signal.sum((0,2,3))
        batch.n = n = batch.game.controller.sizes[op.source]
        if self.replay is not None:
            k = int(self.replay[len(self.counts)])
        else:
            p = min(1.,max(.25,.65*math.sqrt(self.relative)))
            k = max(1,min(n,round(n*p)))
        assert 1<=k<=n
        self.counts.append(k)
        self.total += n
        idx = torch.randperm(n,device=signal.device,generator=self.rng)[:k]
        src = signal[:n]
        sub = src.index_select(0,idx)
        b = batch.game.feedback[layer.weight]
        target = nn.grad.conv2d_input((k,*x.shape[1:]),b,sub,*args)
        saved = (n-k)*signal[0].numel()*layer.weight[0].numel()
        if self.arm=="sparse":
            est = target.new_zeros((n,*target.shape[1:]))
            est.index_copy_(0,idx,target)
            self.account(saved,0)
            return est.mul_(len(signal)/k)
        # 1x1 learned map of downstream signed messages. Predictions precede
        # randomized teacher observations. Only sampled rows train the map.
        est = F.conv2d(src,self.m)
        residual = target-est.index_select(0,idx)
        est.index_copy_(0,idx,target+(n/k-1)*residual)
        grad = nn.grad.conv2d_weight(sub,self.m.shape,residual)
        power = sub.square().sum()
        self.m.add_(grad*(.8/power.clamp_min(1e-20)))
        self.pending.append(torch.stack([residual.square().sum(),target.square().sum()]))
        if len(self.pending)==32:
            r,t = torch.stack(self.pending).sum(0).tolist()
            self.relative = .8*self.relative+.2*(r/max(1e-20,t))
            self.pending.clear()
        self.account(saved,(n+k)*signal[0].numel()*x.shape[1]+sub.numel()+2*target.numel()+self.m.numel())
        return est.mul_(len(signal)/n) if len(signal)!=n else est


def attach(game,arm,seed):
    return Prediction(game,arm,seed)
