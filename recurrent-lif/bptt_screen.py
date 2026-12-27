"""Validation-only BPTT experiments. Input splits contain no test indices."""
import argparse, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from train import RecurrentLIF
from energy import PowerEnergy
import pynvml

ROOT=Path(__file__).resolve().parents[1]/'neuron-games/runs/bptt_diagnosis'
def run(ds, seed, epochs, variant, gain, lr, meter):
    data=torch.load(ROOT/(ds+'.pt'),map_location='cpu',weights_only=True)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed+1)
    def part(split):
        x,y,ids=split
        return x[ids].cuda().float(),y[ids].cuda()
    x,y=part(data[0])
    xv,yv=part(data[1])
    if variant not in ('stable','aug'):
        from temporal_features import transform
        x,xv=transform(x,xv,variant)
    if variant in ('conv','rawconv','aug'):
        from temporal_features import MotionLIF
        model=MotionLIF().cuda()
    else:
        model=RecurrentLIF(x.size(-1),20 if ds=='SHD' else 18).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    dest=ROOT/f'{ds}_{variant}_{seed}_{epochs}_{gain}_{lr}'
    dest.mkdir(exist_ok=False)
    best=-1
    def read():
        torch.cuda.synchronize()
        return meter.read()
    total=0
    for epoch in range(1,epochs+1):
        model.train()
        start=read()
        correct=0
        norms=[]
        for ix in torch.randperm(len(y),generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            xb=x[ix]
            if variant=='aug':
                from temporal_features import augment
                xb=augment(xb)
            logits,_,_=model(xb,surrogate_gain=gain)
            loss=F.cross_entropy(logits,y[ix])
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            opt.step()
            correct+=(logits.detach().argmax(1)==y[ix]).sum()
        total+=read()-start
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(b)[0] for b in xv.split(128)])
            val=(pred.argmax(1)==yv).float().mean().item()
        g=torch.stack(norms)
        assert g.isfinite().all()
        if val>best:
            best=val
            torch.save(model.state_dict(),dest/'best.pt')
        row=dict(epoch=epoch,train=correct.item()/len(y),val=val,best=best,joules=total,grad_max=g.max().item(),clipped=(g>1).float().mean().item())
        with (dest/'history.jsonl').open('a') as f:print(json.dumps(row),file=f)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            print(ds,variant,seed,epoch,*(round(row[k],4) for k in ('train','val','best','joules','grad_max','clipped')),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jobs',nargs='+',help='dataset:variant:epochs:seed')
    p.add_argument('--gain',type=float,default=.15)
    p.add_argument('--lr',type=float,default=.001)
    args=p.parse_args()
    torch.set_num_threads(4)
    pynvml.nvmlInit()
    meter=PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        for spec in args.jobs:
            ds,variant,epochs,seed=spec.split(':')
            run(ds,int(seed),int(epochs),variant,args.gain,args.lr,meter)
    finally:
        meter.close()
        pynvml.nvmlShutdown()
