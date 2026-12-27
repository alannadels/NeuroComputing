"""Isolated VGG8B filter-gradient benchmark. Synthetic tensors, no training."""
import json
import statistics
import time
import torch
import torch.nn.functional as F
import pynvml
from energy import PowerEnergy


def native(x,signal):
    return torch.nn.grad.conv2d_weight(x,(signal.size(1),x.size(1),3,3),signal,padding=1)


def patches(x,signal):
    # Columns are local receptive fields. Spatial sites have no time ordering.
    cols = F.unfold(x,3,padding=1)
    grad = torch.bmm(signal.flatten(2),cols.transpose(1,2)).sum(0)
    return grad.reshape(signal.size(1),x.size(1),3,3)


@torch.no_grad()
def bench(meter):
    torch.manual_seed(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [(3,128,32),(128,256,32),(256,256,16),(256,512,16),
              (512,512,8),(512,512,4)]
    for n in (64,96,128):
        data = [(torch.randn(n,c,s,s,device='cuda'),torch.randn(n,k,s,s,device='cuda'))
                for c,k,s in shapes]
        errors = []
        for x,y in data:
            ref = native(x,y)
            errors.append(((patches(x,y)-ref).norm()/ref.norm()).item())
        assert max(errors)<1e-4,errors
        for fn in (native,patches,patches,native):
            for x,y in data:
                fn(x,y)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            energy = meter.read()
            reps = 0
            while time.perf_counter()-start < 1.5:
                for x,y in data:
                    fn(x,y)
                torch.cuda.synchronize()
                reps += 1
            elapsed = time.perf_counter()-start
            print(json.dumps(dict(n=n,method=fn.__name__,reps=reps,
                  ms=elapsed*1000/reps,joules=(meter.read()-energy)/reps,
                  extra_mib=(torch.cuda.max_memory_allocated()-base)/2**20,
                  max_relative_error=max(errors))),flush=True)


if __name__ == '__main__':
    pynvml.nvmlInit()
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        bench(meter)
    finally:
        meter.close()
        pynvml.nvmlShutdown()
