"""Phase peaks and matched-budget FP32 screen on real CIFAR batches."""
import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
import torch
import run
from local import Local, build, count, step
from immediate import Immediate


def setup(classes,arm,seed):
    torch.manual_seed(seed)
    net = build(classes)
    opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    weights = [m.weight for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))
               and m is not net.conv1]
    rule = None if arm=='bp' else (Local(net,seed) if arm=='ng' else Immediate(net,seed,opt))
    return net,opt,weights,rule


def update(state,x,y,n,record=None):
    net,opt,weights,rule = state
    opt.zero_grad(set_to_none=True)
    if record:
        torch.cuda.reset_peak_memory_stats()
        hook = net.fc.register_forward_hook(lambda *_:record('forward'))
    if rule:
        logits,_ = rule.gradients(x,y,force=n)
    else:
        logits = net(x)
        torch.nn.functional.cross_entropy(logits,y).backward()
    if record:
        hook.remove()
        record('backward_with_updates' if isinstance(rule,Immediate) else 'backward')
    if not isinstance(rule,Immediate):
        step(opt,weights,rule,opt.param_groups[0]['lr'])
        if record:
            record('optimizer')
    return logits.detach()


def verify(classes):
    a,b = [setup(classes,arm,7) for arm in ('ng','immediate')]
    for i,n in enumerate((128,64,96,128)):
        x = torch.randn(128,3,32,32,device='cuda')
        y = torch.arange(128,device='cuda')%classes
        for state in (a,b):
            state[1].param_groups[0]['lr'] = .1/(i+1)
        def check(u,v):
            torch.testing.assert_close(u,v,rtol=0,atol=0)
        check(update(a,x,y,n),update(b,x,y,n))
        for p,q in zip(a[0].parameters(),b[0].parameters()):
            check(p,q)
            assert q.grad is None
            check(a[1].state[p]['momentum_buffer'],b[1].state[q]['momentum_buffer'])
        for u,v in zip(a[3].feedback.values(),b[3].feedback.values()):
            check(u,v)
        for u,v in zip(a[0].buffers(),b[0].buffers()):
            check(u,v)
    print(classes,'bitwise FP32 checks passed',flush=True)


def screen(ds,arm,seed,out):
    gc.collect()
    torch.cuda.empty_cache()
    state = setup(int(ds[5:]),arm,seed)
    net,opt,weights,rule = state
    f,first = count(net)
    loaders = run.build_loaders(ds,run.clean/'data/raw',seed)
    x,y = run.images(loaders['train'],True)
    ids,valid = [torch.tensor(loaders[k].dataset.indices,device='cuda') for k in ('train','val')]
    prep = run.Prep(ds,torch.device('cuda'),True,seed)
    gen = torch.Generator().manual_seed(seed+1)
    order = ids[torch.randperm(len(ids),generator=gen).cuda()][:44928]
    # A real controller trajectory repeated identically for the two NG arms.
    filename = run.root/'neuron-games/runs/resnet18-20261221-211832'/f'{ds}-{seed}-ng'/'epochs.jsonl'
    plans = [json.loads(line)['sizes'] for line in filename.read_text().splitlines()]
    plan = plans[len(plans)//2] if rule else [128]*351
    assert len(plan)==351
    if rule:
        choose = rule.budget.choose
        def replay():
            choose()
            n = plan[rule.budget.steps%351]
            rule.budget.action = (64,96,128).index(n)
            return n
        rule.budget.choose = replay
    meter = run.PowerEnergy(run.pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = meter.read()
        for k in order.split(128):
            update(state,prep(x[k].float()/255,True),y[k],None)
        torch.cuda.synchronize()
        energy = meter.read()-start
        peak = torch.cuda.max_memory_allocated()/2**20
    finally:
        meter.close()
    val = run.evaluate(net,prep,x,y,valid)
    net.train()
    result = dict(dataset=ds,arm=arm,seed=seed,energy_j=energy,peak_mib=peak,
                  mmac=(f+(2*f-first)*sum(plan)/len(plan)/128)/1e6,validation=val,phases={})
    # No synchronization hooks inside the energy measurement.
    for n in ([64,96,128] if rule else [128]):
        phases = {}
        def record(name):
            torch.cuda.synchronize()
            phases[name] = round(torch.cuda.max_memory_allocated()/2**20,2)
            torch.cuda.reset_peak_memory_stats()
        batch = order[:128]
        update(state,prep(x[batch].float()/255,True),y[batch],n,record)
        result['phases'][n] = phases
    print(json.dumps(result),flush=True)
    (out/f'{ds}-{seed}-{arm}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--verify-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.verify_only:
        torch.use_deterministic_algorithms(True)
        for classes in (10,100):
            verify(classes)
        raise SystemExit(0)
    # Isolate deterministic cuBLAS workspace allocations from peak measurement.
    subprocess.run([sys.executable,__file__,str(args.out),'--verify-only'],
                   env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),check=True)
    args.out.mkdir(exist_ok=True,parents=True)
    run.pynvml.nvmlInit()
    try:
        for ds in ('cifar10','cifar100'):
            for arm in ('bp','ng','immediate'):
                screen(ds,arm,1,args.out)
    finally:
        run.pynvml.nvmlShutdown()
