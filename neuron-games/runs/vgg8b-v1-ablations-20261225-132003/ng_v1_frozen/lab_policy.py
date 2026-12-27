"""Layer budgets and reward ablations shared across CIFAR models."""
import math
import numpy as np
import torch
from . import NeuronGames, resnet, vgg
from .operators import Affine, Sequence
from .nested import NestedPolicy
from .matched import CappedBeta


class StageAffine(Affine):
    def forward(self,x,batch):
        batch.n = batch.game.controller.sizes[self.stage]
        return super().forward(x,batch)

    def feedback_drive(self,signal,batch):
        batch.n = batch.game.controller.sizes[self.source]
        return signal[:batch.n]

    def learn(self,signal,batch):
        dx = super().learn(signal,batch)
        if dx is not None and len(dx)!=len(signal):
            dx.mul_(len(signal)/len(dx))
        return dx


def layout(net, arch):
    # One allocation per VGG conv or residual stage. Both sides of a residual
    # merge use the same rows. Projection and main input share a source stage.
    if arch=="vgg":
        groups = {}
        for m in net:
            if isinstance(m,torch.nn.Conv2d):
                groups[m] = (len(groups),max(0,len(groups)-1))
        depth = len(groups)
        for i,m in enumerate(m for m in net if isinstance(m,torch.nn.Linear)):
            groups[m] = (depth,depth if i else depth-1)
        root = vgg(net)
    else:
        depth = 4
        groups = {net.conv1:(0,0),net.fc:(4,3)}
        for g,stage in enumerate([net.layer1,net.layer2,net.layer3,net.layer4]):
            for block in stage:
                src = g-1 if block.downsample is not None else g
                groups[block.conv1] = (g,src)
                groups[block.conv2] = (g,g)
                if block.downsample is not None:
                    groups[block.downsample[0]] = (g,src)
        root = resnet(net)
    def bind(op):
        if isinstance(op,Sequence):
            op.ops = tuple(bind(child) for child in op.ops)
        elif isinstance(op,Affine):
            op = StageAffine(op.layer,first=not op.transport)
            op.stage,op.source = groups[op.layer]
        return op
    bind(root)
    costs = np.zeros(depth+1)
    def count(m,inputs,out):
        dst,src = groups[m]
        work = out.numel()*m.weight[0].numel()
        costs[dst] += work
        if m != next(iter(groups)):
            costs[src] += work
    handles = [m.register_forward_hook(count) for m in groups]
    with torch.no_grad():
        net.eval()(next(net.parameters()).new_zeros(1,3,32,32))
    net.train()
    for h in handles:
        h.remove()
    return root,costs


class RewardPolicy(NestedPolicy):
    def __init__(self,seed,costs):
        super().__init__(seed,costs)
        self.scale = costs/costs.mean()
        self.theta = np.zeros(len(costs))
        self.ratios = np.full(len(costs),.6875)
        self.baseline = np.zeros(len(costs))
        self.demand = np.zeros(len(costs))

    def update(self,reward,ratios):
        demand = np.average(ratios,weights=self.scale)
        self.demand[:] = ratios
        self._credit(reward[::-1],demand)
        self.price = .95*self.price+.05*(.002+.024*demand**2)
        self.updates += 1
        self._choose()


class Online:
    def __init__(self,seed,costs,kind,warm_steps,replay=None):
        self.top = CappedBeta(seed)
        self.policy = RewardPolicy(seed+103,costs[:-1])
        self.depth = len(costs)-1
        self.kind,self.start,self.replay = kind,warm_steps,replay
        self.i = 0
        self.log = []
        self.prev = None
        self.trend = 0.
        self.samples = []
        self.dots = 0
        self.top_sites = []

    def rows(self,batch):
        if self.replay is not None:
            self.sizes = self.replay[self.i]
        else:
            k = self.top.rows(batch)
            if self.i < self.start or self.kind=="shared":
                self.sizes = [k]*(self.depth+1)
            else:
                self.sizes = [math.ceil(v*k) for v in self.policy.ratios]+[k]
        assert len(self.sizes)==self.depth+1 and 1<=self.sizes[0]<=self.sizes[-1]<=batch
        self.log.append(self.sizes)
        return self.sizes[-1]

    def observe(self,site,drive):
        if self.replay is None:
            if site not in self.top_sites:
                self.top_sites.append(site)
            self.top.observe(site,drive)

    def finish(self,rows,batch):
        if self.replay is None:
            self.top.finish(rows,batch)
        self.i += 1

    @torch.no_grad()
    def reward(self,opt,out,y,sites):
        if self.replay is not None or self.i<=self.start or self.kind=="shared":
            return
        if self.i%3 == 0:
            stats = []
            for op in sites:
                w = op.layer.weight
                g = w.grad.flatten()
                if self.kind=="power":
                    # top.previous stores site signal powers on every ninth step
                    continue
                if self.kind in ("direction","combined"):
                    m = opt.state[w]["momentum_buffer"].flatten()
                    stats.append(torch.dot(g,m)/(g.norm()*m.norm()).clamp_min(1e-12))
                    self.dots += 3*g.numel()
            if self.kind in ("loss","combined"):
                stats.append(torch.nn.functional.cross_entropy(out,y))
            if stats:
                self.samples.append(torch.stack(stats))
        if self.i%9:
            return
        if self.kind=="power":
            values = self.top.previous
            groups = [op.stage for op in self.top_sites]
        else:
            values = torch.stack(self.samples).mean(0).cpu().numpy()
            self.samples.clear()
            groups = [op.stage for op in sites]
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite reward")
        if self.prev is None:
            self.policy._choose()
        else:
            if self.kind in ("direction","combined"):
                # The old SGD step is -lr*m, so a positive cosine means agreement.
                direction = np.array([np.mean([v for v,g in zip(values,groups) if g==j])
                                      for j in range(self.depth)])
            if self.kind in ("loss","combined"):
                gain = np.clip(self.prev[-1]-values[-1],-.3,.3)
            if self.kind=="power":
                delta = np.clip(self.prev-values,-.3,.3)
                reward = np.array([np.mean([v for v,g in zip(delta,groups) if g==j])
                                   for j in range(self.depth)])
            elif self.kind=="direction":
                reward = direction
            elif self.kind=="loss":
                reward = np.full(self.depth,gain)
            else:
                reward = .5*(direction+gain)
            ratios = np.mean(self.log[-9:],axis=0)[:-1]/len(y)
            self.policy.update(reward-self.trend,ratios)
            self.trend += .08*(reward-self.trend)
        self.prev = values


class Learning:
    def __init__(self,net,arch,seed,cfg,opt,replay):
        blocks,self.costs = layout(net,arch)
        self.ctrl = Online(seed,self.costs,cfg["reward"],cfg["shared"]*351,replay)
        self.cfg = cfg
        self.rule = NeuronGames(net,blocks,seed,controller=self.ctrl,
                                feedback="symmetric" if cfg["mode"]=="sym" else "kp")
        self.weights = list(self.rule.feedback)
        self.opt = opt
        self.sites = self.rule.sites
        # Probe order is determined by the reverse operators, including shortcuts.
        self.ctrl.top_sites = []
        with torch.no_grad():
            if self.rule.mode=="kp":
                for w,b in self.rule.feedback.items():
                    if cfg["init"]=="matched":
                        b.mul_(w.norm()/b.norm().clamp_min(1e-12))
                    if cfg["init"]=="sign":
                        b.abs_().mul_(w.sign())

    @torch.no_grad()
    def step(self,x,y):
        opt = self.opt
        opt.zero_grad(set_to_none=True)
        logits,n = self.rule.gradients(x,y)
        self.ctrl.reward(opt,logits,y,self.sites)
        if self.cfg["scale"]:
            for op in self.sites:
                op.layer.weight.grad.mul_(math.sqrt(self.ctrl.sizes[op.stage]/n))
        torch._foreach_mul_(self.weights,1-self.cfg["decay"])
        opt.step()
        if self.rule.mode=="kp":
            feedback = list(self.rule.feedback.values())
            torch._foreach_mul_(feedback,1-self.cfg["decay"])
            torch._foreach_add_(feedback,[opt.state[w]["momentum_buffer"] for w in self.weights],
                                alpha=-opt.param_groups[0]["lr"])
        return logits

