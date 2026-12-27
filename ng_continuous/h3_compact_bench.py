"""Matched, fixed-weight q=3 execution microbenchmark. No checkpoint updates."""
from pathlib import Path
import gc,json,time,sys
import torch
import pynvml
import numpy as np
from functools import partial
from unittest.mock import patch
from ng_v1_frozen.cifar10_four import ref,PowerEnergy
from .h2_energy import load_data
from .h3_power import preflight,REFERENCE,h2_shared,power_admission
from .h3_compact import CompactPath,SharedPath
from .kp_clocks import update

@torch.no_grad()
def bench(root):
    preflight()
    data=load_data()
    net=ref.build_vgg8b(3,32,10).cuda().train()
    net.load_state_dict(torch.load(REFERENCE/'final.pt',weights_only=True,map_location='cuda'))
    base=torch.load(REFERENCE/'learning_state.pt',weights_only=True,map_location='cpu')
    q=3
    args=dict(original=None,selection=(False,True),storage=(True,False),both=(True,True))
    warm,steps=128,384
    results={key:[] for key in args}
    refk=None
    for order in [list(args),list(args)[::-1]]:
        for key in order:
            cfg=args[key]
            gc.collect()
            torch.cuda.empty_cache()
            game=SharedPath(net) if cfg is None else CompactPath(net,q=q,compact=cfg[0],fast=cfg[1])
            game.feedback={w:base['feedback'][name].cuda() for name,w in net.named_parameters() if name in base['feedback']}
            game.rng.manual_seed(871)
            opt=torch.optim.SGD(net.parameters(),lr=0.,momentum=.9)
            weights=list(game.feedback)
            def step(i):
                x,y=data[i%len(data)]
                opt.zero_grad(set_to_none=True)
                game.gradients(x,y)
                update(opt,weights,game.feedback,0.,0.)
            meter=PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
            with patch.object(h2_shared,'admission',partial(power_admission,q=q)):
                for i in range(warm):
                    step(i)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                before=time.perf_counter()
                for i in range(warm,warm+steps):
                    step(i)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-before
                energy=meter.read()-start
                peak=torch.cuda.max_memory_allocated()/2**20
            meter.close()
            if refk is None:refk=game.counts
            assert game.counts==refk
            record=dict(ms=elapsed*1000/steps,joule=energy/steps,mib=peak,rows=float(np.mean(game.counts[warm:])))
            results[key].append(record)
            print('WINDOW',key,record,flush=True)
            opt.zero_grad(set_to_none=True)
            del game,opt,weights,step
    means={k:{m:float(np.mean([a[m] for a in v])) for m in v[0]} for k,v in results.items()}
    print('MEANS',means)
    root.mkdir(exist_ok=True,parents=True)
    (root/'bench.json').write_text(json.dumps(dict(q=q,warmup=warm,steps=steps,windows=results,means=means),indent=2))
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        bench(Path(sys.argv[1]))
    finally:
        pynvml.nvmlShutdown()

