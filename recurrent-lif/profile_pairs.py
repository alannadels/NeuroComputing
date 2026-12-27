"""Short paired CUDA screens. No test-set selection or historical log edits."""
import argparse
import gc
import json
import math
from types import MethodType
from pathlib import Path

import pynvml
import torch
from torch.nn import functional as F

from compare_snn import LocalFF, prepare
from data import shd_file
from energy import PowerEnergy
from shd_budget import attach
from train import RecurrentLIF


@torch.no_grad()
def reverse_trace(self, x, y):
    logits, features, history = self(x, record_voltage=True)
    err = (logits.softmax(1)-F.one_hot(y, logits.size(1)))/len(y)
    self.output.weight.grad = err.T @ features
    steps = x.size(1)
    signal = (err @ self.feedback)/math.sqrt(steps)
    z = torch.stack([h[1] for h in history], 1)
    mod = signal[:, None, :]/(1+z.abs()).square()
    if self.trace_matrix is None:
        t = torch.arange(steps, device=x.device)
        lag = t[:,None]-t[None,:]
        self.trace_matrix = self.decay**lag.clamp_min(0).to(x.dtype)*(lag>=0)
    # M.T @ (D @ X) == (D.T @ M).T @ X. Avoid the wide concatenation.
    adj = (self.trace_matrix.T @ mod).flatten(0,1).T
    self.input.weight.grad = adj @ x.flatten(0,1)
    previous = torch.stack([h[0] for h in history],1)
    self.recurrent.weight.grad = adj @ previous.flatten(0,1)
    return logits


def verify_reverse():
    torch.manual_seed(1)
    model = RecurrentLIF(700,20).cuda()
    attach(model, 1, False)
    x = (torch.rand(128,100,700,device='cuda')<.02).float()
    y = torch.arange(128,device='cuda')%20
    ref = model.local_gradients(x,y)
    grads = [p.grad.clone() for p in model.parameters()]
    torch.testing.assert_close(reverse_trace(model,x,y), ref)
    for p, g in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad,g,atol=1e-6,rtol=1e-4)


def speech(root):
    # Keep the full rasters compressed as uint8 until batching.
    for part in ('train', 'valid'):
        x, y = shd_file(root/f'ssc_{part}.h5')
        assert 0 <= y.min() and y.max() < 35
        yield x.cuda(), y.cuda(), torch.arange(len(y), device='cuda')


@torch.no_grad()
def align(net):
    # Diagnostic upper bound on feedback alignment. Requires weight transport.
    b = net.head.weight
    for i in (2, 1, 0):
        b = F.normalize(b, dim=1)
        getattr(net, f'feedback{i}').copy_(b)
        if i:
            b = b @ net.layers[i].weight


def screen(task, splits, rule, epochs, seed):
    gc.collect()
    torch.cuda.empty_cache()
    ff = task == 'WISDM'
    batch = 256 if ff else 128
    torch.manual_seed(seed)
    net = (LocalFF() if ff else RecurrentLIF(700, 35 if task=='SSC' else 20)).cuda()
    if ff:
        net.parallel = True
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=0.)
        schedule = torch.optim.lr_scheduler.StepLR(opt, 10, gamma=.8)
    else:
        attach(net, seed, False)
        if rule == 'reverse':
            net.local_gradients = MethodType(reverse_trace, net)
        opt = torch.optim.Adam(net.parameters(), lr=.001)
    def predict(x):
        return net(x) if ff else net(x, surrogate_gain=.15)[0]
    x, y, train = splits[0]
    a, b, valid = splits[1]
    gen = torch.Generator().manual_seed(seed+1)
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        torch.cuda.synchronize()
        start = meter.read()
        for epoch in range(1, epochs+1):
            net.train()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            order = train[torch.randperm(len(train), generator=gen).cuda()]
            for ids in order.split(batch):
                opt.zero_grad(set_to_none=True)
                xb, yb = x[ids].float(), y[ids]
                if rule == 'bptt':
                    F.cross_entropy(predict(xb), yb).backward()
                else:
                    if rule == 'aligned':
                        align(net)
                    net.local_gradients(xb, yb)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            if ff:
                schedule.step()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            net.eval()
            with torch.no_grad():
                pred = torch.cat([predict(a[k].float()).argmax(1) for k in valid.split(batch)])
                acc = (pred == b[valid]).float().mean().item()
            print(json.dumps(dict(task=task, rule=rule, seed=seed, epoch=epoch,
                                  validation=acc, peak_mib=peak/2**20, base_mib=base/2**20,
                                  joules=meter.read()-start)), flush=True)
    finally:
        meter.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['SHD','WISDM','SSC'])
    p.add_argument('--data', type=Path, default=Path('C:/Temp/neuro-shubh-2d8ffa5-audit/neuron-games/data/raw'))
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--reverse-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(4)
    pynvml.nvmlInit()
    try:
        splits = (list(speech(Path(__file__).resolve().parents[1]/'neuron-games/data/SSC'))
                  if args.task=='SSC' else prepare(args.data, args.task))
        if args.task != 'WISDM':
            verify_reverse()
        elif args.reverse_only:
            p.error('reverse trace requires SHD or SSC')
        rules = ['bptt','ng', 'aligned' if args.task=='WISDM' else 'reverse']
        for rule in (['reverse'] if args.reverse_only else rules):
            screen(args.task, splits, rule, args.epochs, args.seed)
    finally:
        pynvml.nvmlShutdown()
