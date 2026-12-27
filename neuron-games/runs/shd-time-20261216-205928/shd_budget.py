"""SHD adaptation of CIFAR SharedBudget. One hidden layer, no diversity."""
import math
from types import MethodType
import numpy as np
import torch
from torch.nn import functional as F


class SignalBudget:
    sizes = (64,96,128)

    def __init__(self,seed):
        self.rng = np.random.default_rng(809+seed)
        self.values = np.array([-.04,-.02,.025])
        self.price = .012
        self.cost = np.array([.5,.75,1.])
        self.trend = 0.
        self.steps = 0
        self.counts = [0,0,0]
        self.used = self.seen = 0

    def choose(self):
        if self.steps%9==0:
            if self.steps:
                power = self.probes.item()/3
                if self.steps>=18:
                    reward = np.clip(self.previous-power,-.3,.3)-self.trend
                    self.trend += .08*reward
                    self.values[self.action] += .045*(reward-self.values[self.action])
                    self.price = .95*self.price+.05*(.002+.024*self.cost[self.action]**2)
                self.previous = power
            utility = self.values-self.price*self.cost+np.array([-.003,0.,0.])
            self.action = int((utility+.009*self.rng.gumbel(size=3)).argmax())
        return self.sizes[self.action]

    def observe(self,mod,batch):
        if self.steps%3==2:
            sample = mod[::4,::2,::4]*len(mod)
            power = sample.square().mean().clamp_min(1e-24).log()
            self.probes = power if self.steps%9==2 else self.probes+power
        self.seen += batch
        self.used += len(mod)
        self.counts[self.action] += 1
        self.steps += 1


@torch.no_grad()
def local(self,x,y):
    logits,features,hist = self(x,record_voltage=True)
    # Preflight uses 16 examples and must not consume a controller decision.
    active = len(x)>=64 and self.controller is not None
    n = min(len(x),self.controller.choose()) if active else len(x)
    err = (logits[:n].softmax(1)-F.one_hot(y[:n],logits.size(1)))/n
    self.output.weight.grad = err.T@features[:n]
    signal = (err@self.feedback)/math.sqrt(x.size(1))
    previous = torch.stack([h[0] for h in hist],1)[:n]
    z = torch.stack([h[1] for h in hist],1)[:n]
    if self.trace_matrix is None:
        t = torch.arange(x.size(1),device=x.device)
        lag = t[:,None]-t[None,:]
        self.trace_matrix = self.decay**lag.clamp_min(0).to(x.dtype)*(lag>=0)
    pre = self.trace_matrix@torch.cat((x[:n],previous),dim=-1)
    mod = signal[:,None,:]/(1+z.abs()).square()
    if active:
        self.controller.observe(mod,len(x))
    grad = mod.flatten(0,1).T@pre.flatten(0,1)
    self.input.weight.grad,self.recurrent.weight.grad = grad.split([x.size(-1),z.size(-1)],dim=1)
    return logits


def attach(net,seed,learn):
    net.controller = SignalBudget(seed) if learn else None
    net.trace_matrix = None
    net.local_gradients = MethodType(local,net)


def check():
    from train import RecurrentLIF
    torch.manual_seed(3)
    net = RecurrentLIF(7,3,8).double()
    x,y = torch.randn(128,15,7,dtype=torch.double),torch.arange(128)%3
    full = net(x)[0]
    for n in SignalBudget.sizes:
        RecurrentLIF.local_gradients(net,x[:n],y[:n])
        expected = [p.grad.clone() for p in net.parameters()]
        attach(net,1,True)
        net.controller.action = SignalBudget.sizes.index(n)
        net.controller.steps = 1
        torch.testing.assert_close(net.local_gradients(x,y),full)
        for p,g in zip(net.parameters(),expected):
            torch.testing.assert_close(p.grad,g,atol=1e-10,rtol=1e-9)
    print('All three sample budgets match sequential prefix gradients',flush=True)


if __name__=='__main__':
    import sys
    from pathlib import Path
    import pynvml
    from compare_snn import prepare,run
    torch.set_num_threads(4)
    check()
    pynvml.nvmlInit()
    try:
        splits = prepare(Path(sys.argv[1]),'SHD')
        for seed in (1,2,3):
            for mode in (('learned','full') if seed%2 else ('full','learned')):
                run('SHD',seed,mode,splits,Path.cwd(),screen=dict(epochs=50,budget=mode))
    finally:
        pynvml.nvmlShutdown()
    print('COMPLETE',flush=True)
