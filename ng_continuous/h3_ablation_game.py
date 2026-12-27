"""Locked ablations of compact H3 on VGG8B. The full classifier stays active."""
import torch
from torch.nn import functional as F
from ng_v1_frozen.engine import Batch
from .h3_compact import CompactPath
from .kp_clocks import update

METHODS=('dense_kp','fixed_sym','fixed_kp','random_kp','h3_sym','h3_kp')
FORWARD=949364736
DENSE=2*FORWARD-3538944
TRUNK=1890975744
HEAD=4214784
assert TRUNK+HEAD==DENSE


def fixed_count(n):
    """Nearest integer to 13/32, chosen before the sweep. 3 of 8 on short tails."""
    return (13*n+16)//32


def macs(method,n,k):
    # Same operation-count convention as the frozen H3 report.
    extra=(4099*n if method.startswith('h3_') else 0)
    if method!='dense_kp':
        extra+=2048*k
    return n*(FORWARD+HEAD)+k*TRUNK+extra,extra


class Uniform:
    """Uniform subsample without replacement at the donor's exact per-step k."""
    def __init__(self,counts):
        self.counts=counts
        self.i=0
        self.p=None
        self.audit=False

    def run(self,x,s,rng):
        n=len(x)
        k=self.counts[self.i]
        self.i+=1
        if not 0<=k<=n:
            raise ValueError((self.i,k,n))
        ids=torch.randperm(n,device=x.device,generator=rng)[:k].sort().values
        # A common n/k weighting is the inverse inclusion probability.
        selected=s.index_select(0,ids)
        if k:
            selected.mul_(n/k)
        if self.audit:
            self.p=x.new_full((n,),k/n)
        return ids,selected


class MatrixGame(CompactPath):
    def __init__(self,net,seed,method,donor=None):
        assert method in METHODS
        super().__init__(net,seed,q=3,fast=method.startswith('h3_'))
        self.method=method
        self.weights=list(self.feedback)
        assert len(self.weights)==7
        self.sym=method.endswith('_sym')
        if self.sym:
            # Use the live forward weight in the transpose operation. The
            # optimizer must never apply the KP update to this alias.
            self.feedback={w:w for w in self.weights}
        self.mirrored={} if self.sym else self.feedback
        self.ranges={n:torch.arange(n,device='cuda') for n in (32,8)}
        if method=='random_kp':
            self.fast=True
            self.rng.manual_seed(seed+81571)
            self.uniform=Uniform(donor)
            self.selectors={32:self.uniform,8:self.uniform}

    def gradients(self,x,labels):
        if self.method=='dense_kp':
            self.counts.append(len(x))
            return self.dense(x,labels)
        if self.method.startswith('fixed_'):
            return self.fixed(x,labels)
        return super().gradients(x,labels)

    def classifier(self,b,x,labels):
        for op in self.head:
            x=op.forward(x,b)
        return self.head_backward(b,x,labels)

    def head_backward(self,b,logits,labels):
        signal=b.error=(logits.softmax(1)-F.one_hot(labels,logits.size(1)))/len(labels)
        for op in reversed(self.head):
            signal=op.learn(signal,b)
        return logits,signal

    @torch.no_grad()
    def dense(self,x,labels):
        from .h2_shared import WholeBatch
        n=len(x)
        b=WholeBatch(self,n)
        logits,signal=self.head_backward(b,self.encode(b,x),labels)
        self.decode(b,signal,self.ranges[n],n)
        assert not b.saved
        return logits,n

    @torch.no_grad()
    def fixed(self,x,labels):
        # The prefix is random in data space since the batch is shuffled.
        # Known participation permits retaining only that prefix for learning.
        n=len(x)
        k=fixed_count(n)
        b=Batch(self,k)
        for conv,bn,pool in self.groups:
            x=F.relu(bn.forward(conv.forward(x,b),b))
            if pool is not None:
                x=pool.forward(x,b)
                hw,idx=b.saved.pop()
                assert hw==(x.size(2)*2,x.size(3)*2)
                b.saved.append(self.cuda.pack(x[:k],idx))
                del idx
        b.n=n
        logits,signal=self.classifier(b,x,labels)
        del x
        self.counts.append(k)
        b.n=k
        # Full head signal up to the same boundary as H3; no extra local
        # normalization when transporting this shared sample through the trunk.
        signal=signal[:k]*(n/k)
        self.decode(b,signal,self.ranges[n][:k],k)
        assert not b.saved
        return logits,n

    def advance(self,opt):
        update(opt,self.weights,self.mirrored,.0001,.0001)

