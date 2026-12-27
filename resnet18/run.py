"""Run from this checkout with neuron-games/.venv/Scripts/python.exe."""
import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

import pynvml
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
clean = root.parent/'NeuroComputing-cifar-clean'
sys.path[:0] = [str(clean), str(root/'recurrent-lif')]
from neuron_games.data import build_loaders, Prep
from energy import PowerEnergy
from local import Local, build, count, step


def check():
    torch.manual_seed(17)
    for classes in (10,100):
        net = build(classes)
        x = torch.randn(16,3,32,32,device='cuda')
        y = torch.arange(16,device='cuda')%classes
        ref = net(x)
        F.cross_entropy(ref,y).backward()
        grads = {k:p.grad.clone() for k,p in net.named_parameters()}
        net.zero_grad(set_to_none=True)
        rule = Local(net,1,symmetric=True)
        logits,_ = rule.gradients(x,y,force=16)
        torch.testing.assert_close(logits,ref.detach(),atol=1e-4,rtol=1e-4)
        for k,p in net.named_parameters():
            rel = (p.grad-grads[k]).norm()/grads[k].norm().clamp_min(1e-8)
            assert rel < .001, (k,rel.item())
        print('Symmetric gradient check passed', classes, count(net), flush=True)
        rule = Local(net,1)
        x = torch.randn(128,3,32,32,device='cuda')
        opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
        for n in (64,96,128):
            opt.zero_grad(set_to_none=True)
            rule.gradients(x,y.repeat(8),force=n)
            assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
            step(opt,[m.weight for m in rule.feedback],rule,.1)
        assert all(v is not None for v in rule.budget.probes)
        print('KP update checks passed',classes,flush=True)


def images(loader, subset):
    ds = loader.dataset.dataset if subset else loader.dataset
    x = torch.from_numpy(ds.data).permute(0,3,1,2).contiguous().cuda()
    y = torch.tensor(ds.targets,device='cuda')
    return x,y


@torch.no_grad()
def evaluate(net, prep, x, y, ids):
    net.eval()
    hits = sum((net(prep(x[i].float()/255,False)).argmax(1)==y[i]).sum()
               for i in ids.split(256))
    return hits.item()/len(ids)


def run(folder, dataset, arm, seed, epochs, ng_cache_dtype='fp32'):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    classes = int(dataset[5:])
    net = build(classes)
    forward,first = count(net)
    initial = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                     for p in net.parameters())).hexdigest()
    opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    if arm=='retained':
        from local import Retained
        assert ng_cache_dtype=='fp32'
        local = Retained(net,seed)
    elif arm in ('ng','bp'):
        local = Local(net,seed,cache_dtype=ng_cache_dtype) if arm=='ng' else None
    else:
        raise ValueError(arm)
    weights = [m.weight for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))
               and m is not net.conv1]
    if local:
        assert list(map(id,weights)) == [id(m.weight) for m in local.feedback]
    loaders = build_loaders(dataset, clean/'data/raw', seed)
    x,y = images(loaders['train'],True)
    train,valid = [torch.tensor(loaders[k].dataset.indices,device='cuda') for k in ('train','val')]
    gen = torch.Generator().manual_seed(seed+1)
    prep = Prep(dataset,torch.device('cuda'),True,seed)
    config = dict(architecture=type(net).__name__,dataset=dataset,arm=arm,seed=seed,epochs=epochs,initial=initial,
                  ng_cache_dtype=local.cache_dtype if local else None,
                  forward_macs=forward,first_macs=first,batch=128,lr=.1,momentum=.9,
                  decay=.0001,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    if arm=='retained':
        config.update(eligible_rows=[64,96],initial_rows=96,decision='previous_backward',window=9)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    print('START',config,flush=True)
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    rows = []
    try:
        for epoch in range(epochs):
            lr = .05*(1+math.cos(math.pi*epoch/epochs))
            opt.param_groups[0]['lr'] = lr
            net.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = meter.read()
            sizes = []
            order = train[torch.randperm(len(train),generator=gen).cuda()][:44928]
            for ids in order.split(128):
                xb,yb = prep(x[ids].float()/255,True),y[ids]
                opt.zero_grad(set_to_none=True)
                if local:
                    logits,n = local.gradients(xb,yb)
                else:
                    logits,n = net(xb),128
                    F.cross_entropy(logits,yb).backward()
                step(opt,weights,local,lr)
                sizes.append(n)
            torch.cuda.synchronize()
            joules = meter.read()-start
            peak = torch.cuda.max_memory_allocated()/2**20
            assert torch.isfinite(logits).all() and joules>0
            val = evaluate(net,prep,x,y,valid)
            row = dict(epoch=epoch+1,validation=val,train_energy_j=joules,
                       train_peak_mem_mib=peak,train_macs_per_image=forward+
                       (2*forward-first)*mean(sizes)/128)
            rows.append(row)
            with (folder/'epochs.jsonl').open('a') as f:
                print(json.dumps(dict(row,sizes=sizes)),file=f)
            print(dataset,arm,seed,row,flush=True)
    finally:
        meter.close()
    tx,ty = images(loaders['test'],False)
    test = evaluate(net,prep,tx,ty,torch.arange(len(ty),device='cuda'))
    result = dict(config,test=test,kj=sum(r['train_energy_j'] for r in rows)/1000,
                  peak_mib=max(r['train_peak_mem_mib'] for r in rows),
                  mmac=mean(r['train_macs_per_image'] for r in rows)/1e6)
    torch.save(net.state_dict(),folder/'final.pt')
    (folder/'results.json').write_text(json.dumps(result,indent=2))
    print('FINAL',result,flush=True)


def summary(out):
    for dataset in ('cifar10','cifar100'):
        pairs = []
        for seed in (1,2,3):
            files = [out/f'{dataset}-{seed}-{a}'/'results.json' for a in ('bp','ng')]
            if all(f.exists() for f in files):
                b,n = [json.loads(f.read_text()) for f in files]
                assert b['initial']==n['initial'] and b['epochs']==n['epochs']
                pairs.append((b,n))
        if pairs:
            b,n = [{k:mean(r[k] for r in arm) for k in ('test','kj','mmac','peak_mib')}
                   for arm in zip(*pairs)]
            print(dataset,len(pairs),'paired seeds',b,n,'gain pp',100*(n['test']-b['test']),
                  'savings %',{k:100*(1-n[k]/b[k]) for k in ('kj','mmac','peak_mib')},flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','queue','summary'])
    p.add_argument('--mobile',action='store_true')
    p.add_argument('--ng-cache-dtype',choices=['fp32','fp16'],default='fp32')
    p.add_argument('--out',type=Path,default=root/'neuron-games/runs/resnet18-paired-v1')
    args = p.parse_args()
    if args.ng_cache_dtype=='fp16':
        if args.mobile:
            p.error('--ng-cache-dtype fp16 currently supports ResNet-18 only')
        if args.out == root/'neuron-games/runs/resnet18-paired-v1':
            args.out = root/'neuron-games/runs/resnet18-fp16-cache-v1'
    if args.mobile:
        from mobile import MobileLocal as Local, build
        if args.out == root/'neuron-games/runs/resnet18-paired-v1':
            args.out = root/'neuron-games/runs/mobilenetv2-paired-v1'
    torch.set_num_threads(4)
    if args.mode=='summary':
        summary(args.out)
    else:
        check()
        if args.mode=='queue':
            pynvml.nvmlInit()
            try:
                for seed in (1,2,3):
                    for ds,epochs in [('cifar10',50),('cifar100',200)]:
                        for arm in (('bp','ng') if seed!=2 else ('ng','bp')):
                            folder = args.out/f'{ds}-{seed}-{arm}'
                            if not (folder/'results.json').exists():
                                run(folder,ds,arm,seed,epochs,args.ng_cache_dtype)
                            elif arm=='ng' and json.loads((folder/'results.json').read_text()).get(
                                    'ng_cache_dtype','fp32') != args.ng_cache_dtype:
                                raise ValueError('Existing NG run has a different cache dtype')
                        summary(args.out)
            finally:
                pynvml.nvmlShutdown()
