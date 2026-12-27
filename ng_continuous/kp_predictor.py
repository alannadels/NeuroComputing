"""Network-wide learned feedback and paired zero-predictor control for VGG8B.

Every hidden population is a player. Feedback masks are independent conditional
on past estimates. Periodic full verification estimates the squared discrepancy
after applying eligibility (including the retained gates and BN reductions).
"""
import copy
import numpy as np
import torch
from torch import nn
from ng_v1_frozen.operators import Affine
from .kp_boundary_pilot import Prediction as LocalHeads

BUDGET = .90    # fraction of retained dX MACs for the verification requests
FLOOR = .05
INTERVAL = 32
LAYERS = 7

def prices(risk,cost,budget=BUDGET,floor=FLOOR):
    """Dual solution on the support floor <= p <= 1, normalized internally."""
    risk=np.asarray(risk,dtype=np.float64)
    cost=np.asarray(cost,dtype=np.float64)
    if not (np.isfinite(risk).all() and np.min(risk)>=0 and np.min(cost)>0):
        raise FloatingPointError("invalid residual risks / costs")
    if not floor<=budget<=1:
        raise ValueError("unattainable budget")
    if risk.max()==0:
        return np.full_like(risk,floor),0.
    ratio=risk/cost
    # Solve for the shadow price in the actual units of R and c.
    lo=0.
    hi=ratio.max()/(floor*floor)
    for _ in range(56):
        mid=(lo+hi)/2
        p=np.clip(np.sqrt(ratio/mid),floor,1.)
        if p@cost>budget*cost.sum():
            lo=mid
        else:
            hi=mid
    return np.clip(np.sqrt(ratio/hi),floor,1.),float(hi)


def weight_grad(layer,x,drive):
    if isinstance(layer,nn.Conv2d):
        return nn.grad.conv2d_weight(x,layer.weight.shape,drive,layer.stride,layer.padding,layer.dilation,layer.groups)
    return drive.T@x


def risk_probe(previous,between,batch,residual,rng):
    # A Rademacher probe has E||sum_j s_j E_j^T r_j||^2 =
    # sum_j ||E_j^T r_j||^2. In particular, a shared BN reduction is included.
    local=copy.copy(batch)
    local.saved=batch.saved.copy()
    signs=residual.new_empty((len(residual),)+(1,)*(residual.ndim-1))
    signs.bernoulli_(.5,generator=rng).mul_(2.).sub_(1.)
    drive=residual*signs
    for op in reversed(between):
        drive=op.learn(drive,local)
    x=local.saved.pop()
    # The ordinary reverse call immediately following this probe recomputes
    # the actual BN parameter gradients. Never alter saved forward tensors.
    g=weight_grad(previous.layer,x,drive)
    return g.square().sum(),drive.numel()*previous.layer.weight[0].numel()+g.numel()+residual.numel()


class AllFeedback:
    def __init__(self,game,arm,seed):
        self.sparse=arm=="sparse"
        self.extra=self.paid=self.omitted=self.probe_cost=0
        self.counts=[]
        self.replay=None
        self.risk=None
        self.prices=[]
        self.p=np.ones(LAYERS)
        self.units=np.zeros(LAYERS)
        self.nsum=np.zeros(LAYERS,dtype=np.int64)
        self.ksum=self.nsum.copy()
        self.hist=[]
        self.maps={}
        self.game=game
        previous=None
        between=[]
        self.edges=[]
        for op in game.rule.blocks.ops:
            if not isinstance(op,Affine):
                between.append(op)
                continue
            if previous is not None:
                i=len(self.edges)
                self.edges.append((previous,tuple(between),op))
                op.learn=lambda signal,batch,i=i:self.learn(i,signal,batch)
            previous=op
            between=[]
        assert len(self.edges)==LAYERS and len(game.rule.feedback)==LAYERS
        dev=previous.layer.weight.device
        self.draw=np.random.default_rng(seed+82107)
        self.rng=torch.Generator(device=dev).manual_seed(seed+52371)
        self.probe_rng=torch.Generator(device=dev).manual_seed(seed+9381)

    def begin(self,y):
        # For replay, read the already committed nested retention sizes for
        # this batch. These are known before any new labels or logits.
        ctrl=self.game.ctrl
        sizes=ctrl.replay[ctrl.i]
        n=np.asarray([sizes[op.source] for _,_,op in self.edges],dtype=np.int64)
        j=len(self.counts)
        self.calibrate=j%INTERVAL==0
        if self.replay is not None:
            row=self.replay[j]
            self.current=np.asarray(row[LAYERS:],dtype=np.float64)
        else:
            if self.sparse:
                raise RuntimeError("Sparse verification must replay a predictor policy")
            self.current=np.ones(LAYERS) if self.calibrate else self.p
        # A binomial count and a uniform subset of this size are exactly
        # independent Bernoulli(p) draws, including the possibility k=0.
        self.k=self.draw.binomial(n,self.current)
        if self.replay is not None:
            assert self.k.tolist()==row[:LAYERS]
        self.counts.append(self.k.tolist()+self.current.tolist())
        self.nsum+=n
        self.ksum+=self.k
        self.observations=[None]*LAYERS
        self.lengths=n

    def learn(self,i,signal,batch):
        previous,between,op=self.edges[i]
        x=batch.saved.pop()
        layer=op.layer
        if op.probe:
            batch.game.controller.observe(op,signal)
        layer.weight.grad=weight_grad(layer,x,signal)
        if layer.bias is not None:
            layer.bias.grad=signal.sum((0,2,3)) if x.ndim==4 else signal.sum(0)
        batch.n=n=int(self.lengths[i])
        assert n==batch.game.controller.sizes[op.source]
        k=int(self.k[i])
        p=float(self.current[i])
        assert 0<=k<=n and 0<p<=1
        h=x[:n].flatten(1)
        unit=signal[0].numel()*layer.weight[0].numel()
        self.units[i]=unit
        saved=(n-k)*unit
        self.omitted+=saved
        self.extra-=saved
        paid=0
        # The signed prediction is based only on the retained local feature,
        # current global residual and the history in the learned map.
        if self.sparse:
            est=torch.zeros_like(h)
        else:
            e=batch.error[:n]*len(batch.error)
            if i not in self.maps:
                self.maps[i]=e.new_zeros(e.size(1),h.size(1))
            a=self.maps[i]
            gate=1+h/(1+h.abs())
            est=(e@a)*gate/n
            paid+=n*a.numel()+2*h.numel()
        if k:
            idx=None if k==n else torch.randperm(n,device=x.device,generator=self.rng)[:k]
            msg=signal[:n] if idx is None else signal[:n].index_select(0,idx)
            b=batch.game.feedback[layer.weight]
            if isinstance(layer,nn.Conv2d):
                target=nn.grad.conv2d_input((k,*x.shape[1:]),b,msg,layer.stride,layer.padding,layer.dilation,layer.groups).flatten(1)
            else:
                target=msg@b
            target=target*(len(signal)/n) if len(signal)!=n else target
            if self.sparse:
                audited=target/p
            else:
                predicted=est if idx is None else est.index_select(0,idx)
                delta=target-predicted
                audited=target if p==1. else predicted+delta/p
                if self.calibrate:
                    assert idx is None and p==1.
                    r,fee=risk_probe(previous,between,batch,delta.view_as(x[:n]),self.probe_rng)
                    self.observations[i]=r
                    self.probe_cost+=fee
                    paid+=fee
                # Normalized least mean squares. Train only after producing
                # the current predictions and only with verified targets.
                ee=e if idx is None else e.index_select(0,idx)
                phi=gate if idx is None else gate.index_select(0,idx)
                alpha=(.125*n)/ee.square().sum().clamp_min(.05)
                a.addmm_(ee.T,delta*phi*alpha)
                paid+=k*a.numel()+2*delta.numel()+ee.numel()
            if idx is None:
                est=audited
            else:
                est.index_copy_(0,idx,audited)
        self.paid+=paid
        self.extra+=paid
        if i==0 and self.calibrate and not self.sparse:
            observed=torch.stack(self.observations).double().cpu().numpy()
            self.risk=observed if self.risk is None else .8*self.risk+.2*observed
            cost=self.units*self.lengths
            self.p,price=prices(self.risk,cost)
            self.prices.append(price)
            self.hist.append(dict(step=len(self.counts),risk=self.risk.tolist(),c=cost.tolist(),
                                  p=self.p.tolist(),price=price))
        return est.view_as(x[:n])

    def stats(self):
        return dict(audit_rows=self.ksum.tolist(),eligible_rows=self.nsum.tolist(),
            audit_rate=(self.ksum/self.nsum).tolist(),verification_mac_share=float(self.ksum@self.units/(self.nsum@self.units)),
            omitted_macs=int(self.omitted),predictor_and_probe_macs=int(self.paid),risk_probe_macs=int(self.probe_cost),
            extra_macs=int(self.extra),layers=LAYERS,updates=len(self.prices),last=self.hist[-1] if self.hist else None)


def attach(game,arm,seed):
    return LocalHeads(game,arm,seed) if arm=="replace" else AllFeedback(game,arm,seed)

