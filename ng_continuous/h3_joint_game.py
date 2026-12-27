"""One local joint update on the VGG8B classifier-to-convolution boundary.

X are input features, A the saved pre-BN affine activations, D the incoming
message at A, M = D B the original KP return. Subscript c centers over rows.
The identity D A_c^T = M X_c^T holds for exact adjoints (including biases).
Only activations and messages enter the consistency update.
"""
import torch
from torch.nn import functional as F
from .h2_shared import WholeBatch
from .h3_ablation_game import MatrixGame
from .h3_power import power_admission
from .h2 import proposal_size

ARMS=('joint','admission','feedback')
KEYS=('mean_uncertainty','mean_p','mean_h3_p','mask_flip_rate','weighted_error')


def safe(x):
    return torch.where(x>0,x,torch.ones_like(x))


def local_step(x,a,d,m,arm):
    """One coordinate step. Freeze scores and normalizers at the pre-step signals."""
    xc=x-x.mean(0,keepdim=True)
    ac=a-a.mean(0,keepdim=True)
    target=d@ac.T
    err=m@xc.T-target
    err2=err.square().sum(1)
    z=err2+target.square().sum(1)
    uncertainty=err2/safe(z)
    r=proposal_size(x,m,False)
    scaled=r/safe(r.amax())
    tau=scaled.pow(3).mean().pow(1./3)
    ratio=scaled/safe(tau)
    old=ratio.clamp_max(1.)
    p=old if arm=='feedback' else (ratio/(1.+uncertainty).sqrt()).clamp_max(1.)
    # The current message is left unchanged. This factor updates the next
    # feedback state by -D^T factor. B is never read in forward orientation.
    factor=None
    if arm!='admission':
        weights=torch.where(z>0,p/safe(z),torch.zeros_like(p))
        bound=xc.square().sum()*(weights*d.square().sum(1)).sum()
        coeff=weights/safe(bound)
        factor=(err*coeff[:,None])@xc
    return p,old,uncertainty,factor


class JointSelector:
    """Single graph replay, exact row count on host, one inverse weighting."""
    def __init__(self,cu,n,back,arm):
        self.x=torch.zeros(n,2048,device=back.device)
        self.a=torch.zeros(n,1024,device=back.device)
        self.d=torch.zeros_like(self.a)
        self.m=torch.zeros_like(self.x)
        self.u=self.x.new_zeros(n)
        self.ids=torch.empty(n,device=back.device,dtype=torch.long)
        self.y=torch.empty_like(self.x)
        self.count=torch.empty((),device=back.device,dtype=torch.int32)
        self.host=torch.empty((),dtype=torch.int32,pin_memory=True)
        self.totals=self.x.new_zeros(len(KEYS))

        def work():
            self.p,old,uncertainty,factor=local_step(self.x,self.a,self.d,self.m,arm)
            cu.launch('admit',n,self.p,self.u,self.m,self.ids,self.y,self.count,n,2048)
            if factor is not None:
                back.addmm_(self.d.T,factor,alpha=-1.)
            changed=((self.u<self.p)!=(self.u<old)).float()
            self.totals.add_(torch.stack([uncertainty.sum(),self.p.sum(),old.sum(),changed.sum(),
                                           (uncertainty*self.p).sum()]))
            self.host.copy_(self.count,non_blocking=True)

        # All operands are zero during warmup, including the update to B.
        old_back=back.clone()
        st=torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                work()
        torch.cuda.current_stream().wait_stream(st)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=st):
            work()
        assert torch.equal(back,old_back)
        self.totals.zero_()

    def run(self,x,a,d,m,rng):
        n=len(x)
        self.x.copy_(x)
        self.a.copy_(a)
        self.d.copy_(d)
        self.m.copy_(m.reshape(n,-1))
        torch.rand(n,out=self.u,generator=rng)
        self.graph.replay()
        torch.cuda.current_stream().synchronize()
        k=self.host.item()
        return self.ids[:k],self.y[:k].view(k,512,2,2)


class JointGame(MatrixGame):
    def __init__(self,net,seed,method,donor=None):
        assert method in ARMS
        super().__init__(net,seed,'dense_kp')
        self.method=method
        self.boundary=self.head[1].layer.weight
        assert self.boundary.shape==(1024,2048)
        self.joint_back=self.feedback[self.boundary]
        self.selectors={n:JointSelector(self.cuda,n,self.joint_back,method) for n in (32,8)}

    @torch.no_grad()
    def gradients(self,x,labels):
        n=len(x)
        b=WholeBatch(self,n)
        logits=self.encode(b,x)
        signal=b.error=(logits.softmax(1)-F.one_hot(labels,logits.size(1)))/n
        for op in reversed(self.head):
            if op is self.head[2]:
                a=b.saved[-1][0]  # input to classifier batch norm
            if op is self.head[1]:
                h=b.saved[-1]
                d=signal
            signal=op.learn(signal,b)
        selector=self.selectors[n]
        ids,signal=selector.run(h,a,d,signal,self.rng)
        k=len(ids)
        self.counts.append(k)
        if self.capture:
            self.sample=(ids.clone(),selector.p.clone(),signal.clone())
        if not k:
            for op in self.trunk:
                if hasattr(op,'layer'):
                    for w in op.layer.parameters():
                        w.grad=torch.zeros_like(w)
            return logits,n
        b.n=k
        self.decode(b,signal,ids,n)
        assert not b.saved
        return logits,n

    def diagnostics(self,n):
        values=sum(t.totals for t in self.selectors.values())/n
        assert torch.isfinite(values).all()
        for t in self.selectors.values():
            t.totals.zero_()
        return dict(zip(KEYS,values.tolist()))

