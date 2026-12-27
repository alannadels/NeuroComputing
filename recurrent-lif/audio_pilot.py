"""Validation-only SHD/SSC screen. Use the existing SHD split and official SSC splits."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
import pynvml
from bptt_screen import ROOT
from energy import PowerEnergy


def audio_data(task):
    if task == 'SHD':
        for x, y, ids in torch.load(ROOT/'SHD.pt', weights_only=True):
            yield x[ids].reshape(len(ids), 100, 70, 10).sum(-1, dtype=torch.uint8), y[ids]
        return
    import h5py
    for part in ('train', 'valid'):
        src = ROOT.parents[1]/'data'/'SSC'/f'ssc_{part}.h5'
        cache = ROOT/f'ssc_{part}_100x70.pt'
        if not cache.exists():
            with h5py.File(src) as f:
                y = np.asarray(f['labels'], dtype=np.int64)
                x = np.zeros((len(y),100,70), dtype=np.uint8)
                for i in range(0,len(y),512):
                    times = f['spikes/times'][i:i+512]
                    units = f['spikes/units'][i:i+512]
                    for j,(t,u) in enumerate(zip(times,units),i):
                        keep = (t>=0)&(t<1)&(u<700)
                        bins = (t[keep].astype(np.float64)*100).astype(int)
                        idx = np.unique(bins*700+u[keep].astype(int))
                        np.add.at(x[j], (idx//700, (idx%700)//10), 1)
                torch.save((torch.from_numpy(x),torch.from_numpy(y)),cache)
        yield torch.load(cache,weights_only=True)


class AudioLIF(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(n,128,bias=False) for n in (70,128,128))
        self.head = nn.Linear(128,classes)

    def forward(self,x):
        for layer in self.layers:
            drive = layer(x)
            v = torch.zeros_like(drive[:,0])
            spikes = []
            for current in drive.unbind(1):
                v = .9753*v + current
                z = v-1
                hard = (z>=0).to(v.dtype)
                v = v-hard
                soft = z/(1+z.abs())
                spikes.append(hard+.15*(soft-soft.detach()))
            x = torch.stack(spikes,1)
        return self.head(x.sum(1)/10)


def train(task,seed,epochs):
    torch.manual_seed(seed)
    (x,y),(xv,yv) = [(a.cuda().float(),b.cuda()) for a,b in audio_data(task)]
    model = AudioLIF(20 if task=='SHD' else 35).cuda()
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    out = ROOT/f'{task}_fc3_{seed}_{time.time_ns()}'
    out.mkdir()
    print(out, x.shape, xv.shape,flush=True)
    best,energy,seconds = -1,0.,0.
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        for epoch in range(1,epochs+1):
            model.train()
            torch.cuda.synchronize()
            start = meter.read()
            t = time.perf_counter()
            hits = 0
            for ix in torch.randperm(len(y),device='cuda').split(128):
                opt.zero_grad(set_to_none=True)
                logits = model(x[ix])
                nn.functional.cross_entropy(logits,y[ix]).backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                hits += (logits.detach().argmax(1)==y[ix]).sum()
            torch.cuda.synchronize()
            seconds += time.perf_counter()-t
            energy += meter.read()-start
            model.eval()
            with torch.no_grad():
                val = (torch.cat([model(b) for b in xv.split(256)]).argmax(1)==yv).float().mean().item()
            if val>best:
                best = val
                torch.save(model.state_dict(),out/'best.pt')
            row = dict(epoch=epoch,train=hits.item()/len(y),val=val,best=best,joules=energy,seconds=seconds)
            with (out/'history.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
            print(task,seed,row,flush=True)
    finally:
        meter.close()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=['SHD','SSC'])
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--seed',type=int,default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    pynvml.nvmlInit()
    try:
        train(args.task,args.seed,args.epochs)
    finally:
        pynvml.nvmlShutdown()
