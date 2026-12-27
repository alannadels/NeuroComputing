"""VGG8B execution-only H3 ablation and energy-priced learning rule.

The dense classifier uses the frozen universal operators in a CUDA graph.
Both types of KP feedback, weights and BN buffers have stable storage across
SGD steps. Reattach the classifier gradients after zero_grad(set_to_none=True).
Only the adaptive path needs to read the count back from the GPU.
"""
from pathlib import Path
import json

import torch
from torch.nn import functional as F

from ng_v1_frozen.engine import Batch
from .h2_shared import WholeBatch
from .h2 import proposal_size
from .h3_ablation_game import MatrixGame, fixed_count
from .h3_power import power_admission
from .h3_price import admission, load_price


class HeadGraph:
    """One static graph for the full head, its credit, and optional sampling."""
    @torch.no_grad()
    def __init__(self, game, n, fixed, price):
        self.n = n
        self.x = torch.zeros((n,512,2,2),device='cuda')
        self.labels = torch.zeros(n,device='cuda',dtype=torch.long)
        self.u = self.x.new_zeros(n)
        self.ids = torch.arange(n,device='cuda')
        self.out = torch.empty_like(self.x)
        self.count = torch.empty((),device='cuda',dtype=torch.int32)
        self.host = torch.empty((),pin_memory=True,dtype=torch.int32)
        self.fixed = fixed
        self.params = [w for op in game.head if hasattr(op,'layer') for w in op.layer.parameters()]
        buffers = [(v,v.clone()) for op in game.head if hasattr(op,'layer') for v in op.layer.buffers()]
        def work():
            b = WholeBatch(game,n)
            z = self.x
            for op in game.head:
                z = op.forward(z,b)
            self.logits = z
            target = torch.zeros_like(z).scatter_(1,self.labels[:,None],1.)
            signal = b.error = (z.softmax(1)-target)/n
            for op in reversed(game.head):
                signal = op.learn(signal,b)
            assert not b.saved
            if fixed:
                k = fixed_count(n)
                self.selected = signal[:k]*(n/k)
            else:
                bid = proposal_size(self.x,signal,False)
                self.p = power_admission(bid,3) if price is None else admission(bid,price)
                game.cuda.launch('admit',n,self.p,self.u,signal,self.ids,self.out,self.count,n,2048)
                self.host.copy_(self.count,non_blocking=True)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                work()
        torch.cuda.current_stream().wait_stream(st)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=st):
            work()
        self.grads = [w.grad for w in self.params]
        for w in self.params:
            w.grad = None
        # The 3 warmup calls must leave no trace in the training state.
        for v,old in buffers:
            v.copy_(old)

    def run(self,x,labels,rng):
        self.x.copy_(x)
        self.labels.copy_(labels)
        if not self.fixed:
            torch.rand(self.n,out=self.u,generator=rng)
        self.graph.replay()
        for w,g in zip(self.params,self.grads):
            w.grad = g
        if self.fixed:
            return self.logits,self.ids[:len(self.selected)],self.selected
        torch.cuda.current_stream().synchronize()
        k = self.host.item()
        return self.logits,self.ids[:k],self.out[:k]


class Efficient(MatrixGame):
    def __init__(self,model,seed,arm,price_file=None,*,fuse=False):
        super().__init__(model,seed,'dense_kp')
        if arm not in ('fixed_fast','fast','priced'):
            raise ValueError(arm)
        self.method = arm
        self.prefix = arm=='fixed_fast'
        self.price = load_price(price_file) if arm=='priced' else None
        self.graph = HeadGraph(self,32,self.prefix,self.price)
        self.fuse = fuse and not self.prefix
        if self.fuse:
            self.init_fused()

    def init_fused(self):
        raise NotImplementedError

    @torch.no_grad()
    def gradients(self,x,labels):
        n = len(x)
        if n not in (32,8) or not (x.is_cuda and x.is_contiguous() and x.shape[1:]==(3,32,32) and x.dtype==torch.float32):
            raise ValueError('expected a contiguous 32 or 8 image FP32 VGG8B batch')
        if n!=32 and self.prefix:
            return self.fixed(x,labels)
        b = Batch(self,fixed_count(n)) if self.prefix else WholeBatch(self,n)
        for conv,bn,pool in self.groups:
            x = F.relu(bn.forward(conv.forward(x,b),b))
            if pool is not None:
                x = pool.forward(x,b)
                _,idx = b.saved.pop()
                b.saved.append(self.cuda.pack(x[:b.n],idx))
                del idx
        if n==32:
            logits,ids,msg = self.graph.run(x,labels,self.rng)
            if self.capture and not self.prefix:
                self.sample = (ids.clone(),self.graph.p.clone(),msg.clone())
        else:
            # One eight-example tail per epoch. No second persistent graph.
            logits,msg = self.classifier(b,x,labels)
            score = proposal_size(x,msg,False)
            p = power_admission(score,3) if self.price is None else admission(score,self.price)
            ids = (torch.rand(n,device=x.device,generator=self.rng)<p).nonzero().flatten()
            msg = msg.index_select(0,ids)/p.index_select(0,ids)[:,None,None,None]
            if self.capture:
                self.sample = (ids.clone(),p.clone(),msg.clone())
        del x
        k = b.n = len(ids)
        self.counts.append(k)
        if not k:
            for op in self.trunk:
                if hasattr(op,'layer'):
                    for w in op.layer.parameters():
                        w.grad = torch.zeros_like(w)
        else:
            self.decode(b,msg,ids,k if self.prefix else n)
            assert not b.saved
        return logits,n


def make_game(model,seed,arm,price_file=None):
    return Efficient(model,seed,arm,price_file)
