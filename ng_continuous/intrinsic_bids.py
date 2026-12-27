"""Causal, local moment estimates for both plasticity and eligibility bids."""
import math
import numpy as np
import torch
from ng_v1_frozen.lab_policy import StageAffine
from ng_v1_frozen.marginal import retained_bytes
from .v3_policy import Game, ProbeAffine, WINDOW, COORDS

def marginal(k,b,drift,noise):
    # Benefit of one more row, assuming independent fixed contributions.
    if noise==0:
        return 0.
    q=drift*k+noise
    return ((drift+noise/b)/q)*((drift+noise/b)/(q+drift))*noise

def allocate(stats,cost,storage,b,limits):
    """Greedy feasible moves. A tied suffix can buy one row as a group.
    Prices are per unit of the two normalized capacities. No global optimum
    is claimed for the two-resource integer problem.
    """
    cap,mem=limits
    n=len(stats)
    k=[min(b,2)]*n+[b]
    left=float(cap-cost@k)
    free=float(mem-storage@k)
    if left<0 or free<0:
        raise ValueError("resource limit cannot cover the minimum trace counts")
    price=cost/cap+storage/mem
    while True:
        best=None
        for j in range(n):
            if k[j]==k[j+1]:
                continue
            c=m=u=p=0.
            for i in range(j,-1,-1):
                if k[i]!=k[j]:
                    break
                c+=cost[i]
                m+=storage[i]
                if c>left or m>free:
                    break
                u+=marginal(k[i],b,*stats[i])
                p+=price[i]
                candidate=(u/p,j,i,c,m)
                if best is None or candidate>best:
                    best=candidate
        if best is None:
            break
        _,j,i,c,m=best
        left-=c
        free-=m
        for h in range(i,j+1):
            k[h]+=1
    assert cost@k<=cap and storage@k<=mem and np.min(np.diff(k))>=0
    return k

class LocalMoments(Game):
    def __init__(self,net,costs,sites,opt,reference,seed,active):
        memory=retained_bytes(net)
        super().__init__(costs,memory,sites,seed)
        self.opt=opt
        self.reference=reference
        self.active=active
        self.stats=None
        self.raw=None
        if reference is None:
            assert active
            self.unit=np.array([.417*costs.sum(),.42*memory.sum()])
        else:
            a=np.asarray(reference)
            self.unit=np.array([a.sum(0)@v for v in (costs,memory)])/a[:,-1].sum()
        self.index=np.arange(len(sites))
        self.probe_count=0

    def rows(self,b):
        if self.active:
            if b not in self.cache:
                # Before the first observation use equal per-row variance.
                stats=self.stats if self.stats is not None else np.tile([0.,1.],(len(self.index),1))
                self.cache[b]=allocate(stats,self.costs,self.memory,b,self.unit*b)
            self.sizes=self.cache[b]
        else:
            self.sizes=self.reference[self.i]
        self.log.append(self.sizes)
        self.probing=self.i%WINDOW==0 and self.sizes[0]>1
        return self.sizes[-1]

    def sample(self,op,x,drive):
        if op.stage==len(self.index): # full classifier
            return
        w=op.layer.weight
        assert w.ndim==4 and w.shape[2:]==(3,3)
        ix=int(self.rng.integers(64))
        oc,ic=(table[ix] for table in self.tables[op])
        dy,dx=map(int,self.rng.integers(-1,2,size=2))
        h,t=x.shape[-2:]
        pre=x[:,:,max(0,dy):h+min(0,dy),max(0,dx):t+min(0,dx)]
        post=drive[:,:,max(0,-dy):h+min(0,-dy),max(0,-dx):t+min(0,-dx)]
        k=len(x)
        u=pre.index_select(1,ic)*post.index_select(1,oc)
        self.dots+=u.numel()+2*k*COORDS+3*COORDS
        var,mean=torch.var_mean(u.sum((2,3))*k,dim=0,unbiased=True)
        buf=self.opt.state[w].get("momentum_buffer")
        if buf is not None:
            mean=mean-(1-self.opt.param_groups[0]["momentum"])*buf[oc,ic,dy+1,dx+1]
        # E||mean-h||^2 = A + V/k in the independent contribution model.
        v=var.mean()
        self.samples.append((op.stage,torch.stack((mean.square().mean()-v/k,v))*w.numel()))

    def finish(self,n,b):
        self.i+=1
        if not self.probing:
            return
        assert len(self.samples)==len(self.index)
        x=torch.stack([z for i,z in sorted(self.samples,key=lambda p:p[0])]).cpu().double().numpy()
        self.samples.clear()
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite innovation estimate")
        self.raw=x if self.raw is None else .92*self.raw+.08*x
        self.stats=np.maximum(0.,self.raw)
        self.cache.clear()
        self.probe_count+=1

def install(game,opt,schedule,seed,active):
    sites=[]
    for i,op in enumerate(game.rule.blocks.ops):
        if isinstance(op,StageAffine) and op.probe:
            probe=ProbeAffine(op.layer,first=not op.transport)
            probe.stage,probe.source=op.stage,op.source
            ops=list(game.rule.blocks.ops)
            ops[i]=probe
            game.rule.blocks.ops=tuple(ops)
            sites.append(probe)
    assert len(sites)==len(game.costs)-1
    game.sites=game.rule.sites=sites
    game.ctrl=game.rule.controller=LocalMoments(game.rule.model,game.costs,sites,opt,schedule,seed,active)
    return game.ctrl

