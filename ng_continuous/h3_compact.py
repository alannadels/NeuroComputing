"""Execution-only H3 variants for the FP32, NCHW VGG8B experiment."""
import torch
from torch.nn import functional as F
from ng_v1_frozen.operators import Affine, Normalize, Gate, MaxPool
from .h2_shared import SharedPath, WholeBatch, select_rows
from .h2 import proposal_size
from .h3_power import power_admission
from .h3_compact_cuda import Kernels, Selector


class CompactPath(SharedPath):
    def __init__(self,net,seed=7,*,q=2,compact=True,fast=True):
        super().__init__(net,seed)
        self.q,self.compact,self.fast=q,compact,fast
        self.cuda=Kernels()
        self.selectors={n:Selector(self.cuda,n,q) for n in (32,8)} if fast else {}
        ops=iter(self.trunk)
        self.groups=[]
        for pooled in (False,True,False,True,True,True):
            conv,norm,gate=next(ops),next(ops),next(ops)
            assert isinstance(conv,Affine) and isinstance(norm,Normalize)
            assert isinstance(gate,Gate) and not gate.six
            pool=next(ops) if pooled else None
            if pooled:
                assert isinstance(pool,MaxPool)
                m=pool.layer
                assert (m.kernel_size,m.stride,m.padding,m.dilation,m.ceil_mode)==(2,2,0,1,False)
            self.groups.append((conv,norm,pool))
        assert not list(ops)
        self.capture=False

    def encode(self,b,x):
        # The numerical forward uses the original operators and ReLU. Encode
        # the saved state only. The classifier and final flatten are unchanged.
        for conv,bn,pool in self.groups:
            x=F.relu(bn.forward(conv.forward(x,b),b))
            if pool is not None:
                x=pool.forward(x,b)
                hw,idx=b.saved.pop()
                assert hw==(x.size(2)*2,x.size(3)*2)
                b.saved.append(self.cuda.pack(x,idx))
                del idx
        for op in self.head:
            x=op.forward(x,b)
        return x

    def decode(self,b,signal,ids,n):
        all_rows=len(ids)==n
        activation=None
        for conv,bn,pool in reversed(self.groups):
            if pool is not None:
                signal=self.cuda.expand(signal,b.saved.pop(),ids)
            else:
                # For a non-pooled ReLU its output is exactly the next
                # affine input. Reuse its selected rows as the threshold mask.
                signal=torch.ops.aten.threshold_backward(signal,activation,0.)
                activation=None
            if not all_rows:
                b.saved[-1]=select_rows(b.saved[-1],ids)
            signal=bn.learn(signal,b)
            if not all_rows:
                b.saved[-1]=b.saved[-1].index_select(0,ids)
            if conv is self.groups[1][0] or conv is self.groups[3][0]:
                activation=b.saved[-1]
            signal=conv.learn(signal,b)

    @torch.no_grad()
    def gradients(self,x,labels):
        n=len(x)
        if x.dtype!=torch.float32 or not x.is_cuda or not x.is_contiguous() or x.shape[1:]!=(3,32,32):
            raise ValueError("Expected contiguous FP32 CUDA CIFAR inputs")
        batch=WholeBatch(self,n)
        logits=self.encode(batch,x) if self.compact else self.blocks.forward(x,batch)
        signal=batch.error=(logits.softmax(1)-F.one_hot(labels,logits.size(1)))/n
        for op in reversed(self.head):
            if op is self.head[1]:
                features=batch.saved[-1]
            signal=op.learn(signal,batch)
        if self.fast and n in self.selectors:
            sel=self.selectors[n]
            ids,signal=sel.run(features,signal,self.rng)
            p=sel.p
        else:
            p=power_admission(proposal_size(features,signal,False),self.q)
            ids=(torch.rand(n,device=p.device,generator=self.rng)<p).nonzero().flatten()
            signal=signal.index_select(0,ids)/p.index_select(0,ids).view(-1,1,1,1)
        k=len(ids)
        if self.capture:
            self.sample=(ids.clone(),p.clone(),signal.clone())
        self.counts.append(k)
        if not k:
            for op in self.trunk:
                if hasattr(op,'layer'):
                    for w in op.layer.parameters():
                        w.grad=torch.zeros_like(w)
            return logits,n
        batch.n=k
        if self.compact:
            self.decode(batch,signal,ids,n)
        else:
            for op in reversed(self.trunk):
                batch.saved[-1]=select_rows(batch.saved[-1],ids)
                signal=op.learn(signal,batch)
        assert not batch.saved
        return logits,n

