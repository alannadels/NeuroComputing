"""Validate CPU/GPU agreement, then profile packing with identical selected rows."""
import gc
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pynvml
import torch

from ng_v1_frozen.cifar10_four import ref, PowerEnergy
from .h2_energy import load_data
from .h3_efficiency import Efficient
from . import h3_efficiency_test as checks
from .h3_packed import Packed
from .kp_clocks import update


@torch.no_grad()
def check(root,data):
    def create(model,seed,arm,path,*,fuse):
        return Packed(model,seed,arm,path)
    out = []
    with patch.object(checks,'Efficient',create):
        for arm in ('fast','priced'):
            result = checks.trajectory(arm,root,data,True)
            out.append(result)
            print('Exact packed',result,flush=True)
    (root/'packed_verified.json').write_text(json.dumps(out,indent=2))


@torch.no_grad()
def measure(root,data,mode,stage):
    torch.manual_seed(7)
    model = ref.build_vgg8b(3,32,10).cuda().train()
    cls = Packed if mode=='packed' else Efficient
    path = root/'s7_priced'
    if stage=='final':
        model.load_state_dict(torch.load(path/'final.pt',map_location='cpu',weights_only=True))
    g = cls(model,7,'priced',root/'price.json')
    if stage=='final':
        state = torch.load(path/'learning_state.pt',map_location='cpu',weights_only=True)
        for name,w in model.named_parameters():
            if w in g.mirrored:
                g.mirrored[w].copy_(state['feedback'][name])
        del state
    opt = torch.optim.SGD(model.parameters(),lr=0.,momentum=.9)
    def step(i):
        opt.zero_grad(set_to_none=True)
        x,y = data[i%len(data)]
        g.gradients(x,y)
        update(opt,g.weights,g.feedback,0.,0.)
    prior = data[0][0].clone()
    steps,warm = 512,256
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        for i in range(warm):
            step(i)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = meter.read()
        t = time.perf_counter()
        for i in range(warm,warm+steps):
            step(i)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        energy = meter.read()-base
        peak = torch.cuda.max_memory_allocated()/2**20
    finally:
        meter.close()
    assert torch.equal(prior,data[0][0])
    counts = g.counts[warm:]
    return dict(mode=mode,stage=stage,rows=float(np.mean(counts)),ms=elapsed*1000/steps,
                joules=energy/steps,mib=peak,steps=steps),counts


if __name__=='__main__':
    root = Path(sys.argv[1])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    data = load_data()
    check(root,data)
    torch.backends.cudnn.deterministic=False
    results = []
    pynvml.nvmlInit()
    try:
        for stage in ('initial','final'):
            refcounts = None
            for variant in ('graph','packed','packed','graph'):
                gc.collect()
                torch.cuda.empty_cache()
                row,counts = measure(root,data,variant,stage)
                if refcounts is None:
                    refcounts=counts
                assert refcounts==counts
                results.append(row)
                print(row,flush=True)
                (root/'packing_bench.json').write_text(json.dumps(results,indent=2))
    finally:
        pynvml.nvmlShutdown()

