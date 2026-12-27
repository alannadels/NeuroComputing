"""Local trace admission inside KP learning. No shared capacity or replay table."""
import math
import numpy as np
import torch
from ng_v1_frozen.engine import NeuronGames, Batch
from ng_v1_frozen.lab_policy import layout,StageAffine
from ng_v1_frozen.marginal import retained_bytes
from .kp_clocks import update

INTERVAL=36
WIDTH=32
RHO=.92

def probability(b,individual,aggregate,cost,unit):
    # Minimize the local proxy J(p)= (1/p-1)*individual/(B*aggregate)
    # + p*cost/unit. No evidence of a scale => ordinary KP.
    if aggregate==0:
        return 1.
    return min(1.,math.sqrt(unit*individual/(b*cost*aggregate)))

class Evidence:
    def __init__(self,cost,unit):
        self.cost=cost
        self.unit=unit
        self.moments=None
        self.sample=[]
    def demand(self,b):
        if self.moments is None:
            return 1.
        return probability(b,*self.moments,self.cost,self.unit)
    def record(self,pair):
        self.moments=pair if self.moments is None else RHO*self.moments+(1-RHO)*pair

class PlasticAffine(StageAffine):
    """The standard retained affine operator with sparse local statistics."""
    def prepare(self,rng):
        w=self.layer.weight
        self.lookup=[torch.as_tensor(rng.integers(dim,size=(64,WIDTH)),device=w.device)
                     for dim in w.shape[:2]]

    def learn(self,signal,batch):
        rule=batch.game
        if rule.step_no%INTERVAL==0:
            x=batch.saved[-1]
            w=self.layer.weight
            bank=int(rule.rng.integers(64))
            oc,ic=(t[bank] for t in self.lookup)
            k=len(x)
            assert k==len(signal)
            if x.ndim==4:
                assert w.shape[2:]==(3,3) and self.layer.stride==(1,1) and self.layer.padding==(1,1)
                dy,dx=map(int,rule.rng.integers(-1,2,size=2))
                h,s=x.shape[-2:]
                pre=x[:,:,max(0,dy):h+min(0,dy),max(0,dx):s+min(0,dx)]
                post=signal[:,:,max(0,-dy):h+min(0,-dy),max(0,-dx):s+min(0,-dx)]
                products=pre.index_select(1,ic)*post.index_select(1,oc)
                obs=products.sum((2,3))
                idx=(oc,ic,1+dy,1+dx)
            else:
                products=obs=x.index_select(1,ic)*signal.index_select(1,oc)
                idx=(oc,ic)
            rule.probe_macs+=products.numel()+3*k*WIDTH+2*WIDTH
            # Signed observations on a common set of weight coordinates.
            residual=k*obs
            buf=rule.opt.state[w].get("momentum_buffer")
            if buf is not None:
                residual=residual-(1-rule.opt.param_groups[0]["momentum"])*buf[idx]
            stats=torch.stack((residual.square().mean(),residual.mean(0).square().mean()))*w.numel()
            rule.groups[self.stage].sample.append(stats)
        if self.transport and rule.sizes[self.source]==0:
            # Last active affine. Compute its dW as usual, and omit its dX.
            w=self.layer.weight
            saved=rule.feedback.pop(w)
            try:
                return super().learn(signal,batch)
            finally:
                rule.feedback[w]=saved
        return super().learn(signal,batch)

class LocalKP(NeuronGames):
    def __init__(self,net,opt,seed,forward_macs,decay=.0001):
        blocks,self.costs=layout(net,"vgg")
        self.memory=retained_bytes(net)
        self.rng=np.random.default_rng(seed+9351)
        layers=[]
        for op in blocks.ops:
            if isinstance(op,StageAffine):
                a=PlasticAffine(op.layer,first=not op.transport)
                a.stage,a.source=op.stage,op.source
                a.prepare(self.rng)
                op=a
            layers.append(op)
        blocks.ops=tuple(layers)
        # Self satisfies the frozen engine's rows/observe/finish protocol.
        # No separate controller, decision model or global allocation policy.
        super().__init__(net,blocks,seed,controller=self,feedback="kp",decay=decay)
        self.opt=opt
        self.weights=list(self.feedback)
        self.unit=forward_macs/len(self.costs)
        self.groups=[Evidence(c,self.unit) for c in self.costs]
        self.step_no=self.probe_macs=0
        self.ledger=[]
        self.requested=[]
        self.records=[]
        self.cache={}
        self.draw=np.random.default_rng(seed+32719)
        self.probabilities=[]

    def rows(self,b):
        if b not in self.cache:
            self.cache[b]=np.array([g.demand(b) for g in self.groups])
        p=self.cache[b]
        # Common uniforms couple layers, independent across examples. The
        # loader already shuffles examples uniformly. Prefixes correspond to
        # assigning the sorted uniforms to that random order.
        u=self.draw.random(b)
        local=(u[:,None]<p).sum(0)
        self.sizes=np.maximum.accumulate(local).tolist()
        self.probabilities.append(p)
        self.requested.append(local)
        self.ledger.append(self.sizes)
        return self.sizes[-1]

    def observe(self,site,drive):
        pass

    def finish(self,n,b):
        if self.step_no%INTERVAL==0 and n:
            active=[g for g in self.groups if g.sample]
            latest=torch.stack([sum(g.sample) for g in active]).cpu().double().numpy()
            if not np.isfinite(latest).all():
                raise FloatingPointError("nonfinite local innovation")
            for group,pair in zip(active,latest):
                group.record(pair)
                group.sample.clear()
            self.records.append([self.step_no+1]+np.stack([g.moments if g.moments is not None else [0.,0.] for g in self.groups]).flatten().tolist())
            self.cache.clear()
        self.step_no+=1

    @torch.no_grad()
    def train_step(self,x,y):
        self.opt.zero_grad(set_to_none=True)
        n=self.rows(len(x))
        batch=Batch(self,n)
        logits=self.blocks.forward(x,batch)
        if n:
            batch.error=(logits[:n].softmax(1)-torch.nn.functional.one_hot(y[:n],logits.size(1)))/n
            msg=batch.error
            for op in reversed(self.blocks.ops):
                msg=op.learn(msg,batch)
                if msg is None:
                    break
            if self.sizes[0]:
                assert not batch.saved
        self.finish(n,len(y))
        if n:
            # Conditional mean on retained rows as in the frozen operators.
            # No optimizer step, decay or KP movement on inactive parameters.
            active={w:self.feedback[w] for w in self.weights if w.grad is not None}
            update(self.opt,list(active),active,self.decay,self.decay)
        return logits

