"""SHD three-factor diversity screen. No test-set scoring."""
import math
from types import MethodType
import torch
from torch.nn import functional as F


def operators(x, decay):
    t = torch.arange(x.shape[1],device=x.device)
    lag = t[:,None]-t[None,:]
    a = math.exp(-1/5)
    k = lag.clamp_min(0).to(x.dtype)
    smooth = (1-a)*a**k*((lag>=0)&(lag<25))
    return decay**k*(lag>=0), smooth.T@smooth


def diversity_grad(feature,z,hard,pre,smooth_gram):
    # Gradient of positive mean off-diagonal similarity (loss convention).
    n = z.size(-1)
    scale = 2/(n*(n-1))
    if feature == 'spike':
        other = hard.sum(-1,keepdim=True)-hard
        return scale*(smooth_gram@other)/(1+z.abs()).square()
    if feature == 'plasticity_signature':
        # Both sets of incoming synapses share the same membrane sensitivity.
        norm2 = pre.square().sum(-1,keepdim=True)
        inv = (1+z.abs()).reciprocal()
        h = inv.square()
        return scale*norm2*(h.sum(-1,keepdim=True)-h)*(-2*z.sign()*inv**3)
    raise ValueError(feature)


@torch.no_grad()
def local(self,x,y):
    logits,features,hist = self(x,record_voltage=True)
    err = (logits.softmax(1)-F.one_hot(y,logits.size(1)))/len(y)
    self.output.weight.grad = err.T@features
    signal = (err@self.feedback)/math.sqrt(x.size(1))
    previous,z,hard = (torch.stack(ts,dim=1) for ts in zip(*hist))
    # Multiplying by the causal decay matrix evaluates the same eligibility
    # recurrence as train.py across all timesteps in one operation.
    if self.ops is None:
        self.ops = operators(x,self.decay)
    decay,smooth_gram = self.ops
    pre = decay@torch.cat((x,previous),dim=-1)
    mod = signal[:,None,:]/(1+z.abs()).square()
    if self.beta:
        mod.add_(diversity_grad(self.feature,z,hard,pre,smooth_gram),alpha=self.beta)
    grad = mod.flatten(0,1).T@pre.flatten(0,1)
    self.input.weight.grad,self.recurrent.weight.grad = grad.split([x.size(-1),z.size(-1)],dim=1)
    return logits


def attach(net,feature,beta):
    net.feature,net.beta,net.ops = feature,beta,None
    net.local_gradients = MethodType(local,net)


def check():
    from train import RecurrentLIF
    torch.manual_seed(7)
    net = RecurrentLIF(7,3,8).double()
    x = torch.randn(4,32,7,dtype=torch.double)
    y = torch.arange(4)%3
    ref = net.local_gradients(x,y)
    grads = [p.grad.clone() for p in net.parameters()]
    attach(net,'none',0.)
    torch.testing.assert_close(net.local_gradients(x,y),ref)
    for p,g in zip(net.parameters(),grads):
        torch.testing.assert_close(p.grad,g,rtol=1e-9,atol=1e-10)
    z = torch.randn(4,32,8,dtype=torch.double,requires_grad=True)
    hard = (z>=0).double()
    _,gram = operators(x,net.decay)
    for kind in ('spike','plasticity_signature'):
        if kind=='spike':
            soft = z/(1+z.abs())
            rows = hard+(soft-soft.detach())
            t = torch.arange(32)
            lag = t[:,None]-t[None,:]
            rows = ((1-math.exp(-.2))*torch.exp(-lag.double().clamp_min(0)/5)
                    *((lag>=0)&(lag<25)))@rows
        else:
            rows = x.norm(dim=-1,keepdim=True)/(1+z.abs()).square()
        rows = rows.flatten(0,1)
        k = rows.T@rows
        grad, = torch.autograd.grad((k.sum()-k.trace())/56,z)
        torch.testing.assert_close(diversity_grad(kind,z,hard,x,gram),grad)
    print('Passed original three-factor and both diversity gradient checks',flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    import pynvml
    from compare_snn import prepare,run
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--epochs',type=int,default=45)
    p.add_argument('--seed',type=int,default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    check()
    pynvml.nvmlInit()
    try:
        splits = prepare(args.data,'SHD')[:2]
        for feature,beta in [('none',0.),('spike',.003),('plasticity_signature',1e-6)]:
            run('SHD',args.seed,feature,splits,Path.cwd(),
                screen=dict(feature=feature,beta=beta,epochs=args.epochs))
    finally:
        pynvml.nvmlShutdown()
