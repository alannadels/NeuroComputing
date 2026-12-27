"""Intrinsic plasticity. All changes are to local convolutional weight updates."""
import torch
import numpy as np
from ng_v1_frozen.lab_policy import Learning
from .kp_clocks import update

def gains(f,stats=None,b=32):
    f=np.asarray(f,dtype=float)
    if stats is None:
        return f
    drift,noise=stats.T
    # (A+V/B)/(A+V/k). If both are zero fall back to k/B.
    return f+(1-f)*drift/np.maximum(drift+noise/(b*f),1.e-30)

@torch.no_grad()
def apply_gain(opt,weights,feedback,conv,gain,kind,decay):
    """Modify only the fresh dW and the incoming velocity, never dX.
    Existing SGD multiplies the velocity by beta and adds the gradient.
    """
    beta=opt.param_groups[0]['momentum']
    if kind!='base':
        a=list(map(float,gain))
        torch._foreach_mul_([w.grad for w in conv],a)
        if kind!='scale' and "momentum_buffer" in opt.state[conv[0]]:
            buffers=[opt.state[w]["momentum_buffer"] for w in conv]
            torch._foreach_mul_(buffers,[(1-(1-beta)*v)/beta for v in a])
    update(opt,weights,feedback,decay,decay)

class Intrinsic:
    def __init__(self,net,opt,c,schedule,external=None):
        self.opt=opt
        self.decay=c["decay"]
        self.kind=c["arm"].split("_",1)[1]
        assert self.kind in ("base","scale","memory","trust","game","replay","allocation")
        self.dense=c["arm"].startswith("bp_")
        self.external=external
        self.net=net
        self.weights=[m.weight for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))][1:]
        self.conv=[m.weight for m in net.modules() if isinstance(m,torch.nn.Conv2d)]
        self.feedback={}
        self.ledger=[]
        self.probes=None
        self.i=0
        self.prior=schedule
        self.game=None
        if not self.dense:
            self.game=Learning(net,"vgg",c["seed"],c,opt,schedule)
            if self.game.rule.mode=="kp":
                self.feedback=self.game.rule.feedback
            if self.kind in ("game","trust"):
                from .intrinsic_bids import install
                self.probes=install(self.game,opt,schedule,c["seed"],self.kind=="game")
        self.history=[]

    def step(self,x,y):
        self.opt.zero_grad(set_to_none=True)
        stats=self.probes.stats if self.probes else None
        b=len(y)
        if self.dense:
            logits=self.net(x)
            torch.nn.functional.cross_entropy(logits,y).backward()
            rows=self.prior[self.i]
        else:
            logits,n=self.game.rule.gradients(x,y)
            assert n==b
            rows=self.game.ctrl.sizes
        f=np.asarray(rows[:-1],dtype=float)/b
        if self.external is not None:
            a=self.external[self.i]
        elif self.kind in ("base","allocation"):
            a=np.ones_like(f)
        else:
            a=gains(f,stats,b)
        self.ledger.append(rows)
        self.history.append(a)
        self.i+=1
        apply_gain(self.opt,self.weights,self.feedback,self.conv,a,
                   "base" if self.kind=="allocation" else self.kind,self.decay)
        return logits.detach()

    def extras(self):
        return self.probes.dots if self.probes else 0

