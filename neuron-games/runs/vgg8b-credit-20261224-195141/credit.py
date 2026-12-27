"""Post-forward credit for a sequential CNN. No extra model forward or classifier at inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .engine import NeuronGames
from .models import vgg
from .operators import Affine
from .matched import CappedBeta, Replay

ARMS = {"B_direct":"direct", "C_similarity":"similarity", "D_mixed":"mixed",
        "E_hybrid":"mixed", "F_local":"local", "G_adaptive":"local"}


def unit(x):
    return F.normalize(x, dim=1, eps=1e-6)


def similarity(rep, target):
    """d ||ZZ' - T||_F^2 / (2n^2) wrt rep, Z = row-normalized centered features."""
    u = rep - rep.mean(1, keepdim=True)
    length = u.norm(dim=1,keepdim=True).clamp_min(1e-6)
    z = u/length
    grad = ((z @ z.T - target) @ z) * (2/len(rep)**2)
    grad = (grad - z*(z*grad).sum(1,keepdim=True))/length
    return grad-grad.mean(1,keepdim=True)


class LocalCredit:
    def __init__(self, mode, classes, seed):
        self.mode, self.classes = mode, classes
        self.gen = torch.Generator().manual_seed(10007+seed)
        self.codes = {}
        self.extra = 0
        self.omitted = 0

    def project(self, site, x, batch):
        # x is the retained input to the *next* affine layer, after any pooling.
        n = len(x)
        if x.ndim == 4:
            h,w = x.shape[-2:]
            assert h % 2 == 0 and w % 2 == 0
            rep = F.avg_pool2d(x,(h//2,w//2)).flatten(1)
        else:
            rep = x
        d = rep.shape[1]
        if self.mode != "direct":
            grad = similarity(rep, batch.target)
            self.extra += 2*n*n*d
            # Keep per-example signal magnitude comparable across hidden widths.
            sim = unit(grad) * (.5/n)
            if self.mode == "similarity":
                drive = sim
        if self.mode != "similarity":
            if site not in self.codes:
                codes = torch.randn(self.classes,d,generator=self.gen)
                self.codes[site] = unit(codes).to(x)
            code = self.codes[site]
            error = batch.error
            if self.mode == "local":
                # Fixed class readout in learning only. Mix local and global residuals.
                prediction = (rep @ code.T).softmax(1)
                error = .5*(error+(prediction-batch.labels)/n)
                self.extra += n*d*self.classes
            direct = error @ code
            self.extra += n*d*self.classes
            drive = direct if self.mode == "direct" else .5*(direct + sim)
        if x.ndim == 2:
            return drive
        h2,w2 = h//2,w//2
        grid = drive.reshape(n,-1,2,1,2,1)/(h2*w2)
        return grid.expand(-1,-1,-1,h2,-1,w2).reshape_as(x)


class Boundary(Affine):
    """Update this weight normally, then independently teach the previous population."""
    def learn(self, signal, batch):
        x = batch.saved[-1]
        assert self.layer.weight not in batch.game.feedback
        super().learn(signal, batch)
        cost = signal.numel()*self.layer.weight[0].numel()
        batch.game.credit.omitted += cost
        return batch.game.credit.project(self, x, batch)


class LocalGame(NeuronGames):
    def __init__(self, model, seed, controller, arm):
        blocks = vgg(model)
        layers = [op for op in blocks.ops if isinstance(op,Affine)]
        if len(layers) != 8:
            raise ValueError("expected VGG8B")
        cuts = {2,4} if arm == "E_hybrid" else set(range(2,9))
        blocks.ops = tuple(Boundary(op.layer,first=True) if op in layers and
                           layers.index(op)+1 in cuts else op for op in blocks.ops)
        # Initialize in original order for paired, identical surviving KP kernels.
        super().__init__(model,vgg(model),seed,controller=controller)
        self.blocks = blocks
        for index in sorted(cuts):
            del self.feedback[layers[index-1].layer.weight]
        self.credit = LocalCredit(ARMS[arm], model[-1].out_features,seed)
        self.decayed = [op.layer.weight for op in layers[1:]]

    def prepare_credit(self, batch, labels):
        batch.labels = labels
        if self.credit.mode != "direct":
            ids = labels.argmax(1)
            batch.target = (ids[:,None] == ids[None,:]).to(batch.error)

    @torch.no_grad()
    def step(self, optimizer, x, labels):
        # All arms mirror the baseline's plain momentum SGD and decoupled decay,
        # including weights whose feedback has been removed.
        optimizer.zero_grad(set_to_none=True)
        result = self.gradients(x,labels)
        torch._foreach_mul_(self.decayed,1-self.decay)
        optimizer.step()
        for w,b in self.feedback.items():
            b.mul_(1-self.decay).add_(optimizer.state[w]["momentum_buffer"],
                                      alpha=-optimizer.param_groups[0]["lr"])
        return result


class CreditExperiment:
    def __init__(self, arm, sizes):
        self.arm, self.mode, self.sizes = arm, ARMS[arm], sizes

    def build(self, net, seed):
        ctrl = CappedBeta(seed) if self.arm=="G_adaptive" else Replay(self.sizes)
        self.rule = LocalGame(net,seed,ctrl,self.arm)
        return self.rule

    def metrics(self):
        c = self.rule.controller
        return c.metrics() | dict(price=c.price,updates=c.updates) if self.arm=="G_adaptive" else dict(replayed_steps=c.index)

    def accounting(self, row, batch, steps):
        credit = self.rule.credit
        denom = batch*steps*1e6
        row.update(omitted_mmac=credit.omitted/denom, modulation_mmac=credit.extra/denom)
        row["mmac"] += (credit.extra-credit.omitted)/denom
        credit.omitted = credit.extra = 0

