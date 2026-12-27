"""Temporal sample budget for SHD, with the original full forward pass."""
import math
from types import MethodType
import torch
from torch.nn import functional as F
from shd_budget import SignalBudget


class TemporalBudget(SignalBudget):
    sizes = (50,75,100)

    def observe_time(self,signal,steps,n):
        # Probe the same full-sequence sites regardless of the current action.
        super().observe(signal,len(signal))
        self.seen += len(signal)*(steps-1)
        self.used += len(signal)*(n-1)


@torch.no_grad()
def local(self,x,y):
    logits,features,hist = self(x,record_voltage=True)
    b,t,_ = x.shape
    c = self.controller
    active = b!=16  # compare_snn's 16-example preflight
    n = c.choose() if active else t
    err = (logits.softmax(1)-F.one_hot(y,logits.size(1)))/b
    self.output.weight.grad = err.T@features
    signal = (err@self.feedback)/math.sqrt(t)
    previous = torch.stack([h[0] for h in hist],1)
    z = torch.stack([h[1] for h in hist],1)
    if self.trace_matrix is None:
        idx = torch.arange(t,device=x.device)
        lag = idx[:,None]-idx[None,:]
        self.trace_matrix = self.decay**lag.clamp_min(0).to(x.dtype)*(lag>=0)
        # Each four-batch cycle covers each position equally for either budget.
        self.masks = {(k,p):idx[(idx+p)%4 < k//25] for k in (50,75) for p in range(4)}
    decay = self.trace_matrix
    if active and c.steps%3==2:
        # Parent observe() samples every second timestep.
        mod = signal[:,None,:]/(1+z.abs()).square()
        c.observe_time(mod,t,n)
    elif active:
        c.observe_time(signal[:,None,:],t,n)
    if n<t:
        ids = self.masks[n,(c.steps-1)%4]
        decay = decay.index_select(0,ids)
        z = z.index_select(1,ids)
    # Retain the entire causal history feeding each selected trace.
    pre = decay@torch.cat((x,previous),dim=-1)
    mod = signal[:,None,:]/(1+z.abs()).square()
    grad = mod.flatten(0,1).T@pre.flatten(0,1)
    if n<t:
        grad.mul_(t/n)
    self.input.weight.grad,self.recurrent.weight.grad = grad.split([x.size(-1),z.size(-1)],dim=1)
    return logits


def attach(net,seed):
    net.controller = TemporalBudget(seed)
    net.trace_matrix = None
    net.local_gradients = MethodType(local,net)


def check():
    from train import RecurrentLIF
    torch.manual_seed(9)
    net = RecurrentLIF(7,3,8).double()
    x,y = torch.randn(8,100,7,dtype=torch.double),torch.arange(8)%3
    expected = net.local_gradients(x,y)
    grads = [p.grad.clone() for p in net.parameters()]
    for action in range(3):
        attach(net,1)
        c = net.controller
        c.action,c.steps = action,1
        total = [torch.zeros_like(g) for g in grads]
        for _ in range(4):
            torch.testing.assert_close(net.local_gradients(x,y),expected)
            for s,p in zip(total,net.parameters()):
                s.add_(p.grad/4)
        assert c.used==4*len(x)*c.sizes[action] and c.seen==4*len(x)*100
        for s,g in zip(total,grads):
            torch.testing.assert_close(s,g,rtol=1e-9,atol=1e-10)
    print('Passed full-forward and four-phase gradient checks',flush=True)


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
            for mode in (('temporal','full') if seed%2 else ('full','temporal')):
                run('SHD',seed,mode,splits,Path.cwd(),screen=dict(epochs=50,budget=mode))
    finally:
        pynvml.nvmlShutdown()
    print('COMPLETE',flush=True)
