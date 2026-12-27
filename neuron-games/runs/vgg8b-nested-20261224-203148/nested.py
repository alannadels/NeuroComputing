"""Nested prefixes for VGG8B. Full forward computation, no removed KP edges."""
import math
import numpy as np
import torch
from . import NeuronGames, vgg
from .operators import Sequence, Affine
from .controller import Controller

FRACTIONS = {"B_75":.75, "C_62":.625, "D_50":.5, "E_37":.375}


def isotonic(values):
    """Euclidean projection onto nondecreasing coordinates by pooling adjacent violators."""
    groups = []
    for v in values:
        groups.append((v,1))
        while len(groups)>1 and groups[-2][0]>groups[-1][0]:
            b,j = groups.pop()
            a,i = groups.pop()
            groups.append(((a*i+b*j)/(i+j),i+j))
    return np.array([v for v,k in groups for _ in range(k)])


class NestedPolicy(Controller):
    """Six independent Beta proposals jointly projected onto a nested prefix."""
    def __init__(self, seed, costs):
        super().__init__(seed)
        self.scale = np.array(costs[:6],dtype=float)
        self.scale /= self.scale.mean()
        self.theta = np.zeros(6)
        self.ratios = np.full(6,.6875)
        self.baseline = np.zeros(6)
        self.demand = np.zeros(6)

    @property
    def mean(self):
        return 1/(1+np.exp(-self.theta))

    def record(self, sizes, batch):
        self.demand += np.array(sizes[:6])/batch/9
        # Controller measures sites in reverse (output-to-input) order.
        super().finish(float(np.dot(self.scale,sizes[:6])/self.scale.sum()),batch)
        if self.steps%9 == 0:
            self.demand.fill(0)

    def _credit(self, reward, demand):
        # Each population receives its own progress minus marginal work.
        utility = reward[::-1] - self.price*self.scale*self.demand
        self.theta = np.clip(self.theta+self.rate*self.score*(utility-self.baseline),-5,5)
        self.baseline += .08*(utility-self.baseline)

    def _choose(self):
        mu = self.mean
        a,b = self.concentration*mu,self.concentration*(1-mu)
        draw = self.rng.beta(a,b)
        pa,pb = torch.special.digamma(torch.from_numpy(np.stack([a,b]))).numpy()
        self.score = self.concentration*mu*(1-mu)*(
            np.log(np.maximum(draw,1e-300))-np.log(np.maximum(1-draw,1e-300))-pa+pb)
        self.ratios = .375+.625*isotonic(draw)


class Allocation:
    def __init__(self, name, top, seed, costs, replay=None):
        self.name,self.top,self.replay = name,top,replay
        self.index = 0
        self.log = []
        self.policy = NestedPolicy(seed,costs) if name=="F_learned" else None

    def rows(self,batch):
        n = self.top[self.index]
        if self.replay is not None:
            v = tuple(self.replay[self.index])
        elif self.policy is not None:
            v = tuple(math.ceil(n*f) for f in self.policy.ratios)+(n,n)
        else:
            early = math.ceil(n*FRACTIONS[self.name]) if self.name in FRACTIONS else n
            v = (early,)*3+(n,)*5
        assert len(v)==8 and 1<=v[0] and tuple(sorted(v))==v and v[-1]==n<=batch
        self.sizes = v
        return n

    def observe(self,site,drive):
        if self.policy is not None:
            self.policy.observe(site,drive)

    def finish(self,rows,batch):
        if self.policy is not None:
            self.policy.record(self.sizes,batch)
        self.log.append(self.sizes)
        self.index += 1


class NestedAffine(Affine):
    def __init__(self, layer, index):
        super().__init__(layer,first=index==0)
        self.index = index

    def forward(self,x,batch):
        batch.n = batch.game.controller.sizes[self.index]
        return super().forward(x,batch)

    def feedback_drive(self, signal, batch):
        # Weight and BN reductions were at k_l. Restore a mean over k_(l-1)
        # *before* the next population's reductions. No dropped-row convolution.
        k = batch.game.controller.sizes[self.index-1]
        batch.n = k
        return signal[:k]

    def learn(self, signal, batch):
        drive = super().learn(signal, batch)
        if drive is not None and len(drive) != len(signal):
            drive.mul_(len(signal)/len(drive))
        return drive


def blocks(net):
    ops = []
    i = 0
    for op in vgg(net).ops:
        if isinstance(op,Affine):
            op = NestedAffine(op.layer,i)
            i += 1
        ops.append(op)
    assert i==8
    return Sequence(*ops)


def layer_costs(net):
    # Direct MACs per example from the actual model's output shapes.
    costs = []
    def count(layer, inputs, out):
        costs.append(out.numel()*layer.weight[0].numel())
    handles = [m.register_forward_hook(count) for m in net if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d))]
    training = net.training
    try:
        with torch.no_grad():
            net.eval()(next(net.parameters()).new_zeros((1,3,32,32)))
    finally:
        for handle in handles:
            handle.remove()
        net.train(training)
    return costs


class Nested:
    def __init__(self,name,top,replay=None):
        self.mode,self.top,self.replay = name,top,replay

    def build(self,net,seed):
        costs = layer_costs(net)
        self.forward = sum(costs)
        self.work = np.array([a+b for a,b in zip(costs,costs[1:]+[0])])
        self.ctrl = Allocation(self.mode,self.top,seed,self.work,self.replay)
        symmetric = self.mode=="G_symmetric"
        self.game = NeuronGames(net,blocks(net),seed,controller=self.ctrl,
                                feedback="symmetric" if symmetric else "kp")
        return self

    def step(self,opt,x,y):
        if self.game.mode=="kp":
            return self.game.step(opt,x,y)
        opt.zero_grad(set_to_none=True)
        result = self.game.gradients(x,y)
        with torch.no_grad():
            torch._foreach_mul_(list(self.game.feedback),1-self.game.decay)
        opt.step()
        return result

    def metrics(self):
        p = self.ctrl.policy
        return {} if p is None else dict(price=p.price,updates=p.updates,theta=p.theta.tolist())

    def accounting(self,row,batch,steps):
        s = np.asarray(self.ctrl.log)
        assert s.shape==(steps,8)
        means = s.mean(axis=0)
        row.update(layer_rows=means.tolist(),layer_schedule=s.tolist(),
                   mmac=(self.forward+self.work@means/batch)/1e6)
        self.ctrl.log.clear()


