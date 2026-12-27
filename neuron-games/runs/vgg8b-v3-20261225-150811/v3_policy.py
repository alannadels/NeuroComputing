"""Allocation from sampled local update vectors. No epoch, phase or class labels."""
import math
import numpy as np
import torch
from ng_v1_frozen.lab_policy import StageAffine

WINDOW=36
COORDS=32
# Single common operating point near the cost of the frozen batch-32 reference.
WORK=.417
STORAGE=.45


def pooled(a,p):
    """Minimize sum(a/k+p*k) with nondecreasing k before box constraints."""
    blocks=[]
    for i,(value,price) in enumerate(zip(a,p)):
        j=i
        while blocks and blocks[-1][2]*price>value*blocks[-1][3]:
            j,_,v,q=blocks.pop()
            value+=v
            price+=q
        blocks.append((j,i,value,price))
    return np.array([math.sqrt(v/q) for i,j,v,q in blocks for _ in range(j-i+1)])


def allocate(a,c,m,b,work=WORK,storage=STORAGE):
    """Continuous pooled response, then feasible integer rounding and local fill.

    c,m are positive per-row costs. Use a two-row minimum for estimating variance.
    Very short batches use the smallest feasible budget instead of overspending
    an infeasible cap. The experiment's shortest batch is eight.
    """
    a=np.array(a,dtype=float)
    c=np.asarray(c,dtype=float)
    m=np.asarray(m,dtype=float)
    if b<1 or not all(np.isfinite(x).all() and (x>0).all() for x in (a,c,m)):
        raise ValueError("invalid resource model")
    low=min(2,b)
    c=c/(c.sum()*max(low,b*work))
    m=m/(m.sum()*max(low,b*storage))
    # Solve money split by bisection. Common price scale is homogeneous
    # before clipping. Repair rounding against both hard constraints.
    left,right=0.,1.
    for _ in range(12):
        split=(left+right)/2
        price=(1-split)*c+split*m
        v=pooled(a,price)
        z=np.clip(v/max(v@c,v@m),low,b)
        if z@m>z@c:
            left=split
        else:
            right=split
    k=np.floor(z+1e-9).astype(int)
    def feasible(x):
        return x@c<=1+1e-12 and x@m<=1+1e-12
    while not feasible(k):
        i=min((j for j in range(len(k)) if k[j]>(k[j-1] if j else low)),
              key=lambda j:a[j]/(k[j]*(k[j]-1)*price[j]))
        k[i]-=1
    # Feasible marginal benefit per unit cost. A tied block can grow
    # from its right edge. The integer solution is approximate.
    while True:
        room_c=1-k@c+1e-12
        room_m=1-k@m+1e-12
        options=[j for j in range(len(k)) if k[j]<(k[j+1] if j+1<len(k) else b)
                 and c[j]<=room_c and m[j]<=room_m]
        if not options:
            break
        i=max(options,key=lambda j:a[j]/(k[j]*(k[j]+1)*price[j]))
        k[i]+=1
    assert feasible(k) and np.all(np.diff(k)>=0)
    return k.tolist()


class ProbeAffine(StageAffine):
    def learn(self,signal,batch):
        ctrl=batch.game.controller
        if ctrl.probing:
            ctrl.sample(self,batch.saved[-1],signal)
        return super().learn(signal,batch)


class Game:
    def __init__(self,costs,memory,sites,seed):
        self.costs,self.memory=costs,memory
        self.rng=np.random.default_rng(33301+seed)
        self.stage_n=len(costs)
        self.value=np.ones(self.stage_n)
        self.base=None
        self.cache={}
        self.log=[]
        self.dots=0
        self.i=0
        self.samples=[]
        self.tables={}
        # Pre-sample an independent bank of weight coordinates per affine.
        # Convolution kernel offset is shared across the bank entry, varied at each probe.
        for op in sites:
            w=op.layer.weight
            if w.ndim==4:
                assert op.layer.stride==(1,1) and op.layer.dilation==(1,1)
                assert w.shape[2:]==(3,3) and op.layer.padding==(1,1) and op.layer.groups==1
            bank=[]
            for d in w.shape[:2]:
                bank.append(torch.as_tensor(self.rng.integers(d,size=(64,COORDS)),device=w.device))
            self.tables[op]=bank

    def rows(self,b):
        if b not in self.cache:
            self.cache[b]=allocate(self.value,self.costs,self.memory,b)
        self.sizes=self.cache[b]
        self.log.append(self.sizes)
        self.probing=(self.i%WINDOW==0 and self.sizes[0]>=2)
        return self.sizes[-1]

    def observe(self,op,drive):
        pass

    def sample(self,op,x,drive):
        idx=int(self.rng.integers(64))
        oc,ic=(t[idx] for t in self.tables[op])
        if x.ndim==4:
            dy,dx=map(int,self.rng.integers(-1,2,size=2))
            h,w=x.shape[-2:]
            pre=x[:,:,max(0,dy):h+min(0,dy),max(0,dx):w+min(0,dx)]
            post=drive[:,:,max(0,-dy):h-max(0,dy),max(0,-dx):w-max(0,dx)]
            u=pre.index_select(1,ic)*post.index_select(1,oc)
            self.dots+=u.numel()
            u=u.sum((2,3))
        else:
            u=x.index_select(1,ic)*drive.index_select(1,oc)
            self.dots+=u.numel()
        # Undo the mean-loss normalization of the participating examples.
        var,avg=torch.var_mean(u*len(x),dim=0,unbiased=True)
        scale=op.layer.weight.numel()
        moment=torch.stack((var.mean(),avg.square().mean()))*scale
        self.samples.append((op.stage,moment))

    def finish(self,n,b):
        self.i+=1
        if not self.probing:
            return
        arr=torch.stack([u for j,u in self.samples]).cpu().double().numpy()
        stats=np.zeros((self.stage_n,2))
        for (j,_),v in zip(self.samples,arr):
            stats[j]+=v
        self.samples.clear()
        if not np.isfinite(stats).all():
            raise FloatingPointError("invalid update probe")
        # Normalize variance with an EMA of projected squared update norm.
        # A small floor limits domination by rare tiny coordinates.
        self.base=stats.copy() if self.base is None else .92*self.base+.08*stats
        variance,power=self.base.T
        ratio=variance/np.maximum(power+.01*variance,1e-24)
        self.value=np.clip(ratio/max(ratio.mean(),1e-16),.05,20.)
        self.cache.clear()

    def reward(self,*unused):
        pass


def attach(game,seed):
    sites=[]
    layers=[]
    for op in game.rule.blocks.ops:
        if isinstance(op,StageAffine):
            replacement=ProbeAffine(op.layer,first=not op.transport)
            replacement.stage,replacement.source=op.stage,op.source
            op=replacement
            sites.append(op)
        layers.append(op)
    assert len(sites)==8
    game.rule.blocks.ops=tuple(layers)
    game.sites=game.rule.sites=[op for op in sites if op.probe]
    game.ctrl=game.rule.controller=Game(game.costs,game.memory,sites,seed)

