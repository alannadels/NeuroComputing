"""H1-A. Estimate participation from confidence in new KP plasticity."""
import numpy as np
import torch
from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.lab_policy import layout, StageAffine
from ng_v1_frozen.marginal import retained_bytes
from .emergent import LocalKP, INTERVAL, RHO

WIDTH = 2048


def probability(b, signal, noise):
    """Full-batch confidence, applied once as admission, never as gain."""
    if signal <= 0:
        return 0.
    return b*signal/(b*signal + noise)


def pair_stats(a, b, ka, kb):
    # With independent mean errors of variance N/k and common innovation,
    # these estimate its squared norm and the effective per-row noise.
    return torch.stack(((a*b).mean(), (a-b).square().mean()/(1/ka+1/kb)))


class Evidence:
    def __init__(self):
        self.moments = None
        self.missed = 0
        self.sample = []

    def demand(self, b):
        if self.moments is None:
            return 1.
        p = probability(b, *self.moments)
        # After an unobserved pair, decay confidence toward the cold prior.
        return 1 - RHO**self.missed*(1-p)

    def record(self, pair):
        if pair is None:
            self.missed += 1
            return
        self.missed = 0
        # Keep negative observations in the signed moving average.
        self.moments = pair if self.moments is None else RHO*self.moments+(1-RHO)*pair


class PairedAffine(StageAffine):
    previous = None

    def learn(self, signal, batch):
        rule = batch.game
        w = self.layer.weight
        if self.transport and rule.sizes[self.source] == 0:
            saved = rule.feedback.pop(w)
            try:
                dx = super().learn(signal,batch)
            finally:
                rule.feedback[w] = saved
        else:
            dx = super().learn(signal,batch)
        phase = rule.step_no % INTERVAL
        if phase == 0:
            # Measure the actual retained KP mean, including all BN effects.
            idx = torch.as_tensor(rule.rng.integers(w.numel(),size=WIDTH),device=w.device)
            g = w.grad.flatten().index_select(0,idx)
            buf = rule.opt.state[w].get('momentum_buffer')
            h = 0. if buf is None else (1-rule.beta)*buf.flatten().index_select(0,idx)
            self.previous = (rule.step_no, idx, g-h, h, len(signal))
            rule.probe_macs += WIDTH
        elif phase == 1 and self.previous is not None:
            step, idx, a, h, k = self.previous
            self.previous = None
            if step == rule.step_no-1:
                b = w.grad.flatten().index_select(0,idx)-h
                pair = pair_stats(a,b,k,len(signal))*w.numel()
                rule.groups[self.stage].sample.append(pair)
                rule.probe_macs += 2*WIDTH+3
        return dx


class PredictiveKP(LocalKP):
    """Keep the same local optimizer, forward operators and row sampler."""
    def __init__(self,net,opt,seed,decay=.0001):
        blocks,self.costs=layout(net,"vgg")
        self.memory=retained_bytes(net)
        self.rng=np.random.default_rng(seed+9351)
        layers=[]
        for op in blocks.ops:
            if isinstance(op,StageAffine):
                a=PairedAffine(op.layer,first=not op.transport)
                a.stage,a.source=op.stage,op.source
                op=a
            layers.append(op)
        blocks.ops=tuple(layers)
        # Self satisfies the frozen engine's rows/observe/finish protocol.
        # No separate controller, decision model or global allocation policy.
        NeuronGames.__init__(self,net,blocks,seed,controller=self,feedback="kp",decay=decay)
        self.opt=opt
        self.weights=list(self.feedback)
        self.beta=opt.param_groups[0]['momentum']
        self.groups=[Evidence() for _ in self.costs]
        self.step_no=self.probe_macs=0
        self.ledger=[]
        self.requested=[]
        self.records=[]
        self.cache={}
        self.draw=np.random.default_rng(seed+32719)
        self.probabilities=[]

    def finish(self,n,b):
        if self.step_no % INTERVAL == 1:
            active = [g for g in self.groups if g.sample]
            values = {}
            if active:
                stats = torch.stack([sum(g.sample) for g in active]).cpu().double().numpy()
                if not np.isfinite(stats).all():
                    raise FloatingPointError("nonfinite H1-A evidence")
                values = dict(zip(active,stats))
            row = [self.step_no+1]
            for g in self.groups:
                pair = values.get(g)
                g.record(pair)
                g.sample.clear()
                row.extend([*(g.moments if g.moments is not None else (0.,0.)), g.missed, *(pair if pair is not None else (0.,0.))])
            self.records.append(row)
            self.cache.clear()
        self.step_no += 1

