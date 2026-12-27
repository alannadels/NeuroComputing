"""Paired CIFAR-10 screen using PR #9's six-site learning rule."""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

import pynvml
import torch
from torch import nn
from energy import PowerEnergy

repo = Path(__file__).resolve().parents[2]/'NeuroComputing-cifar-clean'
sys.path.insert(0, str(repo))
from neuron_games.data import Prep, build_loaders
from neuron_games.learning import NeuronGames


def compact():
    layers = []
    c, side, macs = 3, 32, 0
    for out in (96, 192, 384):
        for k in (3, 1):
            layers.extend([nn.Conv2d(c, out, k, padding=k//2, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU()])
            macs += side**2*c*out*k*k
            c = out
        layers.append(nn.MaxPool2d(2))
        side //= 2
    layers.extend([nn.Flatten(), nn.Linear(c*side**2, 10)])
    return nn.Sequential(*layers), macs + c*side**2*10


def run(arm, seed, epochs):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    device = torch.device('cuda')
    model, forward = compact()
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
    rule = NeuronGames(model, seed) if arm=='ng' else None
    loaders = build_loaders('cifar10', str(repo/'data/raw'), seed, False, True)
    prep = Prep('cifar10', device, True, seed)
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        for epoch in range(epochs):
            opt.param_groups[0]['lr'] = .05*(1+math.cos(math.pi*epoch/epochs))
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = meter.read()
            rows = seen = 0
            for x,y in loaders['train']:
                x,y = prep(x.cuda(), True), y.cuda()
                if rule:
                    logits,n = rule.step(opt,x,y)
                else:
                    opt.zero_grad(set_to_none=True)
                    logits,n = model(x),len(y)
                    nn.functional.cross_entropy(logits,y).backward()
                    opt.step()
                rows += n
                seen += len(y)
            torch.cuda.synchronize()
            joules = meter.read()-start
            peak = torch.cuda.max_memory_allocated()/2**20
            model.eval()
            with torch.no_grad():
                hits = sum((model(prep(x.cuda(),False)).argmax(1)==y.cuda()).sum()
                           for x,y in loaders['val'])
            print(json.dumps(dict(seed=seed, arm=arm, epoch=epoch+1, joules=joules,
                                  peak_mib=peak, validation=hits.item()/len(loaders['val'].dataset),
                                  rows=rows, seen=seen,
                                  macs=forward+rows/seen*(2*forward-32**2*3*96*9))),flush=True)
    finally:
        meter.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=1)
    args = parser.parse_args()
    pynvml.nvmlInit()
    try:
        for arm in ('bp','ng'):
            run(arm,args.seed,args.epochs)
    finally:
        pynvml.nvmlShutdown()
