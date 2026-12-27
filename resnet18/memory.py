"""ResNet-only cache experiment. Run from NeuroComputing with the project venv."""
import argparse
import gc
from pathlib import Path
import torch
import run
from local import Local, build, step


def Compact(net,seed):
    return Local(net,seed,cache_dtype='fp16')


def profile(cls,classes):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(1)
    net = build(classes)
    opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    local = cls(net,1) if cls else None
    weights = [m.weight for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))
               and m is not net.conv1]
    x = torch.randn(128,3,32,32,device='cuda')
    y = torch.arange(128,device='cuda')%classes
    def train(n):
        if local:
            local.gradients(x,y,force=n)
        else:
            torch.nn.functional.cross_entropy(net(x),y).backward()
        step(opt,weights,local,.1)
    train(128)
    for n in ([64,96,128] if cls else [128]):
        opt.zero_grad(set_to_none=True)
        marks = []
        def record(*args):
            marks.append([round(fn()/2**20,1) for fn in
                          (torch.cuda.memory_allocated,torch.cuda.max_memory_allocated)])
        hook = net.fc.register_forward_hook(record)
        torch.cuda.reset_peak_memory_stats()
        record()
        train(n)
        record()
        hook.remove()
        print(classes,cls.__name__ if cls else 'BP',n,'start/head/end [live,peak] MiB',marks,flush=True)


def compare(classes):
    torch.manual_seed(8)
    net = build(classes)
    x = torch.randn(128,3,32,32,device='cuda')
    y = torch.arange(128,device='cuda')%classes
    a,b = Local(net,3),Compact(net,3)
    for n in (64,96,128):
        ref,_ = a.gradients(x,y,force=n)
        grads = [p.grad.clone() for p in net.parameters()]
        net.zero_grad(set_to_none=True)
        actual,_ = b.gradients(x,y,force=n)
        torch.testing.assert_close(ref,actual,rtol=0,atol=0)
        errors = torch.stack([(p.grad-g).norm()/g.norm().clamp_min(1e-9)
                              for p,g in zip(net.parameters(),grads)])
        print(classes,n,'max relative gradient error',errors.max().item(),flush=True)
        assert errors.max()<.01


def benchmark(out):
    """Reuse the original runner, keeping the learned controller active."""
    from memory_report import report
    out.mkdir(parents=True,exist_ok=True)
    report(out)
    run.pynvml.nvmlInit()
    try:
        for seed in (1,2,3):
            for ds,epochs in (('cifar10',50),('cifar100',200)):
                order = ('bp','ng','compact') if seed==1 else (
                    ('compact','bp','ng') if seed==2 else ('ng','compact','bp'))
                for name in order:
                    folder = out/f'{ds}-{seed}-{name}'
                    if (folder/'results.json').exists():
                        continue
                    run.run(folder,ds,'bp' if name=='bp' else 'ng',seed,epochs,
                            ng_cache_dtype='fp16' if name=='compact' else 'fp32')
                    report(out)
    finally:
        run.pynvml.nvmlShutdown()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.benchmark:
        benchmark(args.benchmark)
        raise SystemExit(0)
    for c in (10,100):
        compare(c)
        for rule in (None,Local,Compact):
            profile(rule,c)
