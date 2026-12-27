"""Calibrate energy per participating example without using labels for tuning.

The forced counts here are instruments for calibration only. Each row follows
the same backward route. Online training never rounds or restricts k.
"""
from pathlib import Path
import json, time, sys
import numpy as np
import pynvml
import torch
from ng_v1_frozen.cifar10_four import ref, PowerEnergy
from .h3_ablation_game import MatrixGame
from .h2_energy import load_data
from .kp_clocks import update


class Force:
    def __init__(self, selector):
        self.sel = selector
        self.p = selector.p
        self.order = (torch.arange(32, device='cuda') * 13) % 32

    def set_count(self, k):
        self.k = k
        self.sel.u.copy_((self.order >= k).float())

    def run(self, x, s, rng):
        a = self.sel
        a.x.copy_(x)
        a.s.copy_(s.view(32, -1))
        # Replay the real scoring, scaling, compaction and count readout.
        # Draw but discard random uniforms so k is under experimental control.
        torch.rand(32, device=x.device, generator=rng)
        a.graph.replay()
        torch.cuda.current_stream().synchronize()
        k = a.host.item()
        if k != self.k:
            raise RuntimeError((self.k, k))
        return a.ids[:k], a.y[:k].view(k,512,2,2)


@torch.no_grad()
def profile(root):
    root.mkdir(parents=True,exist_ok=True)
    data = load_data()
    torch.manual_seed(7)
    model = ref.build_vgg8b(3,32,10).cuda().train()
    game = MatrixGame(model, 7, 'h3_kp')
    force = Force(game.selectors[32])
    game.selectors[32] = force
    fixed = MatrixGame(model, 7, 'fixed_kp')
    opt = torch.optim.SGD(model.parameters(),lr=0.,momentum=.9)
    def step(g, i):
        opt.zero_grad(set_to_none=True)
        g.gradients(*data[i % len(data)])
        update(opt,g.weights,g.feedback,0.,0.)
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    n = 384
    results = []
    sweep = [0, 4, 8, 12, 13, 16, 20, 24, 28, 32, 'fixed']
    try:
        for order in (sweep, sweep[::-1]):
            for k in order:
                if k != 'fixed':
                    force.set_count(k)
                g = fixed if k == 'fixed' else game
                for i in range(96):
                    step(g,i)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                e0 = meter.read()
                t0 = time.perf_counter()
                for i in range(n):
                    step(g,i)
                torch.cuda.synchronize()
                ms = (time.perf_counter()-t0)*1000/n
                joules = (meter.read()-e0)/n
                row = dict(k=k, steps=n, ms=ms, joules=joules,
                           mib=torch.cuda.max_memory_allocated()/2**20)
                print(row,flush=True)
                results.append(row)
                (root/'profile_windows.json').write_text(json.dumps(results,indent=2))
    finally:
        meter.close()
    means = {str(k):{key:np.mean([a[key] for a in results if a['k']==k]).item()
                     for key in ('joules','ms','mib')} for k in sweep}
    (root/'profile.json').write_text(json.dumps(dict(batch=32,means=means,windows=results),indent=2))
    print('PROFILE', means,flush=True)

if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        profile(Path(sys.argv[1]))
    finally:
        pynvml.nvmlShutdown()

