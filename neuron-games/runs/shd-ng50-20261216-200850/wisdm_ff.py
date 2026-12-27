"""IJCAI NSA-inspired WISDM feedforward LIF screen on local windows."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pynvml
import torch
from torch import nn
from data import wisdm
from energy import PowerEnergy


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return (z >= 0).float()

    @staticmethod
    def backward(ctx, g):
        z, = ctx.saved_tensors
        return g * (.6 - z.abs()).relu() / .36


class FeedforwardLIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a,b) for a,b in
                                    [(3,128),(128,256),(256,256)])
        self.head = nn.Linear(256,18)

    def forward(self,x):
        x = x.transpose(0,1).contiguous()
        for layer in self.layers:
            v = 0.
            spikes = []
            for drive in layer(x).unbind():
                v = .9*v + drive
                s = Spike.apply(v-.5)
                spikes.append(s)
                v = v*(1.-s)
            x = torch.stack(spikes)
        return self.head(x.mean(0))


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    splits = wisdm(args.data)
    x,y,_ = splits[0]
    if args.split == 'window':
        order = torch.from_numpy(np.random.RandomState(42).permutation(len(y)).astype(np.int64))
        n = (len(y)+4)//5
        valid,train = order[:n],order[n:]
        x = (x-x.mean((0,1)))/x.std((0,1),unbiased=False).clamp_min(1e-6)
    else:
        train,valid = splits[0][2],splits[1][2]
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.save((train,valid),out/'indices.pt')
    config = dict(vars(args),n_train=len(train),n_valid=len(valid),widths=[128,256,256],
                  batch=256,lr=.003,threshold=.5,decay=.9,triangle=.6,clip=1.,
                  energy='training and validation, 20 Hz NVML board power')
    (out/'config.json').write_text(json.dumps(config,default=str,indent=2))
    print(config,flush=True)
    x,y,train,valid = [t.cuda() for t in (x,y,train,valid)]
    model = FeedforwardLIF().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0.)
    schedule = torch.optim.lr_scheduler.StepLR(opt,10,gamma=.8)
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    best = -1
    try:
        torch.cuda.synchronize()
        initial = meter.read()
        start = time.perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train()
            hits = 0
            for ids in train[torch.randperm(len(train),device='cuda')].split(256):
                opt.zero_grad(set_to_none=True)
                logits = model(x[ids])
                nn.functional.cross_entropy(logits,y[ids]).backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                hits += (logits.detach().argmax(1)==y[ids]).sum()
            schedule.step()
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(x[i]).argmax(1) for i in valid.split(256)])
                acc = (pred==y[valid]).float().mean().item()
            if acc>best:
                best = acc
                torch.save(model.state_dict(),out/'best.pt')
            if epoch%10 == 0:
                torch.save(model.state_dict(),out/f'epoch-{epoch}.pt')
            row = dict(epoch=epoch,train=hits.item()/len(train),heldout=acc,best=best,
                       joules=meter.read()-initial,seconds=time.perf_counter()-start)
            with (out/'epochs.jsonl').open('a') as log:
                print(json.dumps(row),file=log)
            print(row,flush=True)
    finally:
        meter.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--split',choices=['window','subject'],default='window')
    pynvml.nvmlInit()
    try:
        run(p.parse_args())
    finally:
        pynvml.nvmlShutdown()
