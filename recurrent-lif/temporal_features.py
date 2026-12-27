"""WISDM ablations using only the original watch gyroscope windows."""
import torch
from torch import nn
from train import RecurrentLIF


def transform(x, xv, variant):
    if variant not in ('normalized','conv','rawconv'):
        raise ValueError(variant)
    if variant=='rawconv':
        return x,xv
    def normalize(a):
        # Remove window offsets and compress large movements without using labels.
        a=a-a.mean(1,keepdim=True)
        scale=a.square().mean((1,2),keepdim=True).sqrt().clamp_min(.002)
        return torch.asinh(a/scale)
    return normalize(x),normalize(xv)


class MotionLIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv1d(3,48,9,padding=4,bias=False),nn.BatchNorm1d(48),nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(48,96,7,padding=3,bias=False),nn.BatchNorm1d(96),nn.ReLU(),
            nn.AvgPool1d(4))
        self.core=RecurrentLIF(96,18)

    def forward(self,x,**kw):
        return self.core(self.encoder(x.transpose(1,2)).transpose(1,2),**kw)


def augment(x):
    """Vary motion amplitude and speed without requiring new sensors or labels."""
    n,t,_=x.shape
    rand=lambda: torch.rand(n,1,1,device=x.device)
    scale=torch.exp(-2.5+3*rand())
    speed=.75+.5*rand()
    time=torch.arange(t,device=x.device).view(1,t,1)*speed+rand()*t
    lo=time.floor().long()
    mix=time-lo
    a=x.gather(1,(lo%t).expand_as(x))
    b=x.gather(1,((lo+1)%t).expand_as(x))
    return torch.lerp(a,b,mix)*scale
