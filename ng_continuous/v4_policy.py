"""Randomized learning credit and endogenous backward work for the frozen KP operators."""
import math
import numpy as np
import torch
from .v3_policy import Game, ProbeAffine, StageAffine, allocate, WORK, WINDOW, STORAGE

# No epoch input. Time is counted in optimizer updates.
OBSERVE=12
ACT=WINDOW-OBSERVE
ARMS=("v4","no_demand","no_credit","no_competition")


class Market(Game):
    def __init__(self,costs,memory,sites,seed,arm):
        super().__init__(costs,memory,sites,seed)
        assert arm in ARMS
        self.arm=arm
        self.actor=np.random.default_rng(46103+seed)
        self.bid=np.zeros(self.stage_n)
        self.shift=0.
        self.demand=WORK
        self.losses=[]
        self.history=[]
        self.predict=None
        self.noise=None
        self.nominal=None
        self.c=self.costs/self.costs.sum()
        self.m=self.memory/self.memory.sum()

    def policy(self,b,action=0):
        # Increase one bid while re-solving all nested counts under shared limits.
        # A global action instead varies total demand. No competing bids in
        # the static-profile ablation: every layer follows one common scale.
        work=self.demand
        a=self.value*np.exp(self.bid)
        if self.j<0:
            if self.arm!='no_demand':
                work*=math.exp(.16*action)
        else:
            a[self.j]*=math.exp(.85*action)
        work=min(1.,work)
        if self.arm=="no_competition":
            base=self.static
            factor=min(work/(base@self.c),STORAGE/(base@self.m))
            k=np.floor(base*b*factor+1e-9).clip(min(2,b),b).astype(int)
            while k@self.c>b*work+1e-9 or k@self.m>b*STORAGE+1e-9:
                choices=[i for i in range(len(k)) if k[i]>(k[i-1] if i else min(2,b))]
                if not choices:
                    break
                # Remove from the largest absolute rounding excess.
                k[max(choices,key=lambda i:k[i]-base[i]*b*work/WORK)]-=1
            return k.tolist()
        return allocate(a,self.costs,self.memory,b,work,STORAGE)

    def begin(self,b):
        if self.nominal is None:
            self.nominal=b
            self.static=np.asarray(allocate(np.ones_like(self.c),self.costs,self.memory,b))/b
        self.cache.clear()
        self.j=-1
        local=self.actor.random()>.33
        order=self.actor.permutation(self.stage_n)
        if local:
            # Only probe bids that can change the integer allocation.
            for i in order:
                self.j=int(i)
                if self.arm=="no_competition":
                    break
                low,high=self.policy(b,-1),self.policy(b,1)
                if high[self.j]>low[self.j]:
                    break
        self.low=np.array(self.policy(b,-1))
        self.high=np.array(self.policy(b,1))
        self.sign=int(self.actor.choice([-1,1]))
        self.cache[b,True]=(self.high if self.sign==1 else self.low).tolist()
        self.guess=self.predict

    def rows(self,b):
        phase=self.i%WINDOW
        if phase==0:
            self.begin(b)
        active=phase<ACT
        key=b,active
        if key not in self.cache:
            self.cache[key]=self.policy(b,self.sign if active else 0)
        self.sizes=self.cache[key]
        self.log.append(self.sizes)
        self.probing=phase==WINDOW-1 and self.sizes[0]>=2
        return self.sizes[-1]

    @torch.no_grad()
    def reward(self,opt,out,y,sites):
        # Game.finish has already incremented i. Logits precede the optimizer step.
        phase=(self.i-1)%WINDOW
        if phase<ACT:
            return
        self.losses.append(torch.nn.functional.cross_entropy(out,y))
        if phase!=WINDOW-1:
            return
        loss=torch.stack(self.losses).mean().item()
        self.losses.clear()
        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite observation")
        err=0. if self.guess is None else self.guess-loss
        scale=max(self.noise or 0.,.02*loss,.001)
        # Randomized plus-minus contrast with pre-action baseline. The raw
        # estimate is logged separately from the robust, normalized actor step.
        contrast=2*self.sign*err
        delta=self.high-self.low
        effort=float(delta@(self.c+.25*self.m)/self.nominal)
        reward=float(np.clip(contrast/scale,-3.,3.)-.35*effort)
        if self.guess is not None and self.arm!="no_credit":
            if self.j<0 and self.arm!='no_demand':
                self.shift=float(np.clip(.98*self.shift+.018*reward,-.24,.24))
            elif self.j>=0 and delta[self.j]>0:
                self.bid[self.j]=np.clip(.97*self.bid[self.j]+.055*reward,-.85,.85)
        self.predict=loss if self.guess is None else self.guess-.25*err
        self.noise=.1*loss if self.noise is None else .9*self.noise+.1*abs(err)
        # Scale requested work with projected sampling uncertainty per row.
        # WORK sets the operating point, not the realized allocation.
        variance,power=self.base.T
        relative=variance/np.maximum(power+.01*variance,1e-24)
        uncertainty=float(np.mean(relative/np.array(self.sizes)))
        previous=self.demand
        if self.arm!="no_demand":
            goal=WORK*math.sqrt(max(uncertainty,.01))*math.exp(self.shift)
            self.demand=.9*self.demand+.1*float(np.clip(goal,2/self.nominal,1.))
        self.history.append(dict(step=self.i,agent=self.j,sign=self.sign,
            low=self.low.tolist(),high=self.high.tolist(),request=previous,
            next_request=self.demand,uncertainty=uncertainty,loss=loss,
            prediction=self.guess,loss_contrast=contrast,effort=effort,
            signal=reward,shift=self.shift,bid=self.bid.tolist()))


def attach(game,seed,arm):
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
    game.ctrl=game.rule.controller=Market(game.costs,game.memory,sites,seed,arm)

