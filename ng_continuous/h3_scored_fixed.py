"""Fixed-count H3. Keep the KP score, replace Bernoulli sampling with PPS.

The number of trunk rows is known on the host, but their identities are
learned after the full classifier. This is an ablation, not a new budget for H3.
"""
import torch
from torch.nn import functional as F
from .h2 import proposal_size
from .h2_shared import WholeBatch
from .h3_ablation_game import MatrixGame, fixed_count


class Sampler:
    def __init__(self,n,device):
        self.n,self.k = n,fixed_count(n)
        self.noise = torch.zeros(n+1,dtype=torch.float64,device=device)
        # If the largest j rows saturate, the other rows receive k-j seats.
        self.room = torch.arange(self.k-n+1,self.k+1,device=device,dtype=torch.float64)
        self.units = torch.arange(self.k,device=device,dtype=torch.float64)
        self.errors = torch.zeros((),device=device,dtype=torch.int64)

    def draw(self,rng):
        torch.rand(self.n+1,out=self.noise,generator=rng)

    def select(self,scores):
        n,k = self.n,self.k
        r = scores.double()
        # Solve sum min(1, alpha*r_i) = k. The maximum ratio over all
        # possible saturated prefixes gives the exact solution. Sum the
        # remaining scores from smallest to largest to avoid cancellation.
        sorted_r = r.sort().values
        remaining = sorted_r.cumsum(0).clamp_min_(1e-200)
        alpha = (self.room/remaining).amax()
        positive = r>0
        count = positive.sum()
        fill = (k-count).double()/(n-count).clamp_min(1)
        p = torch.where(count<=k,torch.where(positive,1.,fill),(r*alpha).clamp_max_(1.))
        # Randomized systematic sampling in FP64. Intervals of length p_i
        # contain at most one point from the common randomly shifted lattice.
        order = self.noise[:n].argsort()
        cdf = p.index_select(0,order).cumsum(0)
        cdf[-1:].fill_(float(k))
        points = (self.units + self.noise[n]).clamp_max_(k-1.e-13)
        pos = torch.searchsorted(cdf,points,right=True)
        ids = order.index_select(0,pos).sort().values
        # Record bad draws on device. No per-batch host read or synchronization.
        valid = ((ids[1:]>ids[:-1]).all() & (p.index_select(0,ids)>0).all()
                 & ((p.sum()-k).abs()<1.e-9) & torch.isfinite(scores).all())
        self.errors.add_(~valid)
        return ids,p.float()


class ScoredHead:
    @torch.no_grad()
    def __init__(self,game):
        self.x = torch.zeros((32,512,2,2),device='cuda')
        self.labels = torch.zeros(32,dtype=torch.long,device='cuda')
        self.sampler = Sampler(32,self.x.device)
        self.params = [w for op in game.head if hasattr(op,'layer') for w in op.layer.parameters()]
        buffers = [(v,v.clone()) for op in game.head if hasattr(op,'layer') for v in op.layer.buffers()]

        def work():
            b = WholeBatch(game,32)
            z = self.x
            for op in game.head:
                z = op.forward(z,b)
            self.logits = z
            target = torch.zeros_like(z).scatter_(1,self.labels[:,None],1.)
            msg = b.error = (z.softmax(1)-target)/32
            for op in reversed(game.head):
                msg = op.learn(msg,b)
            assert not b.saved
            scores = proposal_size(self.x,msg,False)
            self.ids,self.p = self.sampler.select(scores)
            self.msg = msg.index_select(0,self.ids)/self.p.index_select(0,self.ids)[:,None,None,None]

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
        for v,old in buffers:
            v.copy_(old)
        self.sampler.errors.zero_()

    def run(self,x,y,rng):
        self.x.copy_(x)
        self.labels.copy_(y)
        self.sampler.draw(rng)
        self.graph.replay()
        for w,g in zip(self.params,self.grads):
            w.grad = g
        return self.logits,self.ids,self.msg,self.p


class ScoredFixed(MatrixGame):
    def __init__(self,model,seed):
        super().__init__(model,seed,'dense_kp')
        self.method = 'scored_fixed'
        self.graph = ScoredHead(self)
        self.tail = Sampler(8,self.graph.x.device)

    def check(self):
        errors = int((self.graph.sampler.errors+self.tail.errors).item())
        if errors:
            raise AssertionError(f'{errors} invalid sampling steps')
        return errors

    @torch.no_grad()
    def gradients(self,x,labels):
        n = len(x)
        if n not in (32,8) or x.shape[1:]!=(3,32,32) or x.dtype!=torch.float32 or not (x.is_contiguous() and x.is_cuda):
            raise ValueError('Expected a contiguous CUDA FP32 VGG8B batch')
        b = WholeBatch(self,n)
        for conv,bn,pool in self.groups:
            x = F.relu(bn.forward(conv.forward(x,b),b))
            if pool is not None:
                x = pool.forward(x,b)
                _,idx = b.saved.pop()
                b.saved.append(self.cuda.pack(x,idx))
                del idx
        if n==32:
            logits,ids,msg,p = self.graph.run(x,labels,self.rng)
        else:
            logits,msg = self.classifier(b,x,labels)
            self.tail.draw(self.rng)
            ids,p = self.tail.select(proposal_size(x,msg,False))
            msg = msg.index_select(0,ids)/p.index_select(0,ids)[:,None,None,None]
        del x
        if self.capture:
            self.sample = (ids.clone(),p.clone(),msg.clone())
        b.n = len(ids)
        self.counts.append(b.n)
        self.decode(b,msg,ids,n)
        assert not b.saved
        return logits,n

