"""Controlled Kolen–Pollack experiments on the frozen learning operators."""
import math
import numpy as np
import torch
from ng_v1_frozen.lab_policy import Learning

D=1e-4
N=45000
CLOCK_ARMS=("kp","align","weight","both","adaptive","initial","bp","bp_norm","sym","sym_norm","dense","dense_norm")
PREDICTORS=("hybrid","sparse","replace")

def decay(n):
    return -math.expm1(math.log1p(-D)*n/128)

def rates(arm,n):
    return (decay(n) if arm in ("weight","both","bp_norm","sym_norm","dense_norm") else D,
            decay(n) if arm in ("align","both","adaptive","initial","dense_norm") else D)

@torch.no_grad()
def update(opt,weights,feedback,dw,db):
    # All tensors in forward orientation. Use W_old before the optimizer changes it.
    # B' - W' = (1-db)(B-W) even when forward decay differs.
    if feedback:
        backs=list(feedback.values())
        torch._foreach_mul_(backs,1-db)
        if db!=dw:
            torch._foreach_add_(backs,list(feedback),alpha=db-dw)
    torch._foreach_mul_(weights,1-dw)
    opt.step()
    if feedback:
        torch._foreach_add_(backs,[opt.state[w]["momentum_buffer"] for w in feedback],
                            alpha=-opt.param_groups[0]["lr"])

class Experiment:
    def __init__(self,net,opt,c,schedule,replay=None):
        self.arm=c["arm"]
        assert self.arm in CLOCK_ARMS+PREDICTORS
        self.opt=opt
        self.pred=None
        self.game=None
        self.net=net
        self.weights=[m.weight for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))][1:]
        self.feedback={}
        if not self.arm.startswith("bp"):
            game=Learning(net,"vgg",c["seed"],c,opt,schedule)
            self.game=game
            if self.arm in PREDICTORS:
                from . import kp_predictor
                self.pred=kp_predictor.attach(game,self.arm,c["seed"])
                if replay is not None:
                    self.pred.replay=replay
            if game.rule.mode=="kp":
                self.feedback=game.rule.feedback
        self.caps=np.zeros(len(self.feedback),dtype=int)
        self.factors=np.ones(len(self.feedback))
        self.probes=0
        self.examples=0
        self.next_check=0
        self.expected=1.

    @torch.no_grad()
    def cap(self):
        # Full norms, no stored duplicate parameters. Engineering intervention uses W.
        for i,(w,b) in enumerate(self.feedback.items()):
            v=b-w
            r=float(v.norm()/w.norm().clamp_min(1e-12))
            self.probes+=2*w.numel()
            if r>1:
                b.copy_(w).add_(v,alpha=1/r)
                self.caps[i]+=1
                self.factors[i]/=r
                self.probes+=w.numel()
        self.next_check+=4096

    def step(self,x,y):
        self.opt.zero_grad(set_to_none=True)
        if self.arm=="adaptive" and self.examples>=self.next_check or self.arm=="initial" and not self.examples:
            self.cap()
        if self.game is None:
            out=self.net(x)
            torch.nn.functional.cross_entropy(out,y).backward()
        else:
            if self.pred is not None:
                self.pred.begin(y)
            out,n=self.game.rule.gradients(x,y)
            assert n==len(y)
        dw,db=rates(self.arm,len(y))
        update(self.opt,self.weights,self.feedback,dw,db)
        self.expected*=1-db
        self.examples+=len(y)
        return out.detach()

    @torch.no_grad()
    def metrics(self):
        info={}
        if self.feedback:
            info["mismatch"]=[float((b-w).norm()/w.norm().clamp_min(1e-12)) for w,b in self.feedback.items()]
            info["weight_cos"]=[float(torch.cosine_similarity(b.flatten(),w.flatten(),dim=0)) for w,b in self.feedback.items()]
            info["caps"]=self.caps.tolist()
            info["expected_contraction"]=(self.factors*self.expected).tolist()
        if self.pred is not None:
            info["predictor"]=self.pred.stats()
        return info

    def extras(self):
        return self.probes+(self.pred.extra if self.pred is not None else 0)

