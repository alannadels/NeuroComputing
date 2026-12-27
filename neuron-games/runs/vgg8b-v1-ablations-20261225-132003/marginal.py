"""Marginal utility allocation. All observations come from the learning phase."""
import math
import numpy as np
import torch
from .lab_policy import Learning


def nested_response(amplitude, tau, price, batch):
    """Maximize sum A*(1-exp(-k/tau))-price*k with increasing k, then round up."""
    a,t,p = (np.asarray(x,dtype=float) for x in (amplitude,tau,price))
    if batch<1 or not (a.shape==t.shape==p.shape and a.ndim==1 and len(a)):
        raise ValueError("bad budget or shapes")
    if not all(np.isfinite(x).all() and (x>0).all() for x in (a,t,p)):
        raise ValueError("expected finite positive inputs")

    def root(i,j):
        if j==i+1:
            return min(batch,max(1.,t[i]*math.log(a[i]/(t[i]*p[i]))))
        # Pooled marginal utility decreases strictly, even with unequal scales.
        group=list(zip(a[i:j]/t[i:j],t[i:j]))
        cost=p[i:j].sum()
        def benefit(x):
            return sum(g*math.exp(-x/s) for g,s in group)
        if benefit(1)<=cost:
            return 1.
        if benefit(batch)>=cost:
            return batch
        lo,hi=1.,float(batch)
        for _ in range(36):
            mid=(lo+hi)/2
            if benefit(mid)>cost:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2

    blocks=[]
    for j in range(1,len(a)+1):
        i=j-1
        value=root(i,j)
        while blocks and blocks[-1][2]>value:
            i=blocks.pop()[0]
            value=root(i,j)
        blocks.append((i,j,value))
    return [math.ceil(v-1e-9) for i,j,v in blocks for _ in range(j-i)]


@torch.no_grad()
def retained_bytes(net):
    """Per-row tensors retained by Batch.keep, gate masks and pooling indices."""
    costs=[]
    head=False
    x=next(net.parameters()).new_zeros(1,3,32,32)
    training=net.training
    net.eval()
    try:
        for m in net:
            if isinstance(m,torch.nn.Conv2d):
                costs.append(0)
            if isinstance(m,torch.nn.Linear) and not head:
                costs.append(0)
                head=True
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear,torch.nn.BatchNorm2d,torch.nn.BatchNorm1d)):
                costs[-1]+=x.numel()*x.element_size()
            x=m(x)
            if isinstance(m,torch.nn.ReLU):
                costs[-1]+=x.numel()
            if isinstance(m,torch.nn.MaxPool2d):
                costs[-1]+=8*x.numel()
    finally:
        net.train(training)
    return np.array(costs,dtype=float)


class Marginal:
    """Estimate sample demand from the dispersion of per-example teaching RMS.

    tau is the estimated sample size for 10% relative standard error of mean
    RMS, plus one. A is relative signal strength versus a slow moving reference.
    These are proxies for marginal learning value, not measured validation gains.
    """
    def __init__(self,costs,memory,window=9):
        self.c=costs/costs.mean()
        self.m=memory/memory.mean()
        assert self.c.shape==self.m.shape
        self.price=np.array([.075,.075])
        self.a=np.ones_like(self.c)
        self.tau=None
        self.ref=None
        self.window=window
        self.log=[]
        self.dots=self.i=0
        self.probes={}
        self.demand=np.zeros(2)
        self.cached=None

    def rows(self,batch):
        if self.cached!=batch:
            if self.tau is None:
                self.tau=np.full_like(self.c,batch/4)
            p=(self.price[0]*self.c+self.price[1]*self.m)/batch
            # Value the full available batch at A, including short final batches.
            amplitude=self.a/(-np.expm1(-batch/self.tau))
            self.sizes=nested_response(amplitude,self.tau,p,batch)
            self.cached=batch
        self.log.append(self.sizes)
        return self.sizes[-1]

    def measure(self,stage,drive):
        # Stop gradients and undo mean-loss scaling before comparing across k.
        rms=drive.square().flatten(1).mean(1).clamp_min(1e-24).sqrt()*len(drive)
        self.dots+=drive.numel()
        self.probes[stage]=torch.stack((rms.mean(),rms.var(unbiased=False)))

    def observe(self,site,drive):
        if (self.i+1)%self.window==0:
            self.measure(site.stage,drive[:,::8,::2,::2])

    def finish(self,rows,batch):
        self.i+=1
        self.demand+=np.array([self.c@self.sizes/self.c.sum(),self.m@self.sizes/self.m.sum()])/batch

    def reward(self,opt,out,y,sites):
        if self.i%self.window:
            return
        n=self.sizes[-1]
        err=out[:n].softmax(1)
        err.scatter_add_(1,y[:n,None],-torch.ones_like(err[:,:1]))
        self.measure(len(self.c)-1,err/n)
        mean,var=torch.stack([self.probes[i] for i in range(len(self.c))]).cpu().double().numpy().T
        self.probes.clear()
        if not np.isfinite(mean+var).all():
            raise FloatingPointError("invalid teaching statistics")
        if self.ref is None:
            self.ref=mean.copy()
        self.a=.9*self.a+.1*np.clip(mean/self.ref,.5,2.)
        self.ref+=.02*(mean-self.ref)
        # A single retained row cannot estimate dispersion.
        tau=1+100*var/mean**2
        observed=np.asarray(self.sizes)>1
        self.tau[observed]+=.08*(tau[observed]-self.tau[observed])
        self.price+=.05*(.01+.10*(self.demand/self.window)**2-self.price)
        self.demand.fill(0)
        self.cached=None

    def metrics(self):
        return dict(tau=self.tau.tolist(),amplitude=self.a.tolist(),prices=self.price.tolist())


def make_game(net,seed,cfg,opt,steps):
    game=Learning(net,"vgg",seed,cfg,opt,None)
    memory=retained_bytes(net)
    if cfg["mode"]=="marginal":
        game.ctrl=game.rule.controller=Marginal(game.costs,memory)
    else:
        game.ctrl.start=cfg["shared"]*steps
    game.memory=memory
    return game

