"""Is a previously observed output residual informative about within-batch update variability?
No optimizer steps. Conditional finite-population variances of projected dense KP contributions.
"""
from pathlib import Path
import math,csv,sys,json
import numpy as np
import torch
from .mechanism_audit import ROOT,Learning,study

B=32
K=12
N=32
WIDTH=256

def contribution(op,signal,batch,idx):
    # Affine.learn is called with dense BN-corrected drive and retained presynaptic inputs.
    pre=batch.saved[-1]
    oc,ic,dy,dx=idx
    p=torch.nn.functional.pad(pre,(1,1,1,1))
    u=p.unfold(2,3,1).unfold(3,3,1)[:,ic,:,:,dy,dx].transpose(0,1)
    return (u*signal[:,oc]).flatten(2).sum(2)*B


def score(logits,y):
    return (logits.softmax(1)-torch.nn.functional.one_hot(y,10)).norm(dim=1)


def calc(u,key):
    var=u.var(0,unbiased=True).sum().item()
    group=u[key.argsort()]
    l,h=group.chunk(2)
    return [var*(1/K-1/B),h.var(0,unbiased=True).sum().item(),l.var(0,unbiased=True).sum().item()]


def risk(v,n):
    return .25*((1/n-2/B)*v[...,1]+(1/(K-n)-2/B)*v[...,2])


@torch.no_grad()
def run(dest):
    torch.manual_seed(7)
    cfg=json.loads((ROOT/"config.json").read_text())
    net=study.ref.build_vgg8b(3,32,10)
    control=Learning(net,"vgg",7,cfg,None,[])
    delta=[b-w for w,b in control.rule.feedback.items()]
    ds=study.ref.build_loaders("cifar10",study.ref.CIFAR/"data/raw",7)["train"].dataset
    rng=np.random.default_rng(203)
    ix=rng.choice(ds.indices,N*B,replace=False)
    x=torch.from_numpy(ds.dataset.data[ix]).permute(0,3,1,2).contiguous()
    y=torch.tensor(np.asarray(ds.dataset.targets)[ix])
    old_prep=study.ref.Prep("CIFAR10",torch.device("cpu"),True,775)
    new_prep=study.ref.Prep("CIFAR10",torch.device("cpu"),True,776)
    old_x=old_prep(x.float()/255,True)
    new_x=new_prep(x.float()/255,True)
    prior_order=torch.tensor(np.concatenate([rng.permutation(np.arange(i,i+N*B//2)) for i in (0,N*B//2)]))
    values={}
    for i,op in enumerate(control.sites):
        idx=tuple(torch.tensor(rng.integers(d,size=WIDTH)) for d in op.layer.weight.shape)
        def wrapper(sig,batch,op=op,idx=idx,i=i,base=op.learn):
            u=contribution(op,sig,batch,idx)
            ret=base(sig,batch)
            diff=(u.mean(0)-op.layer.weight.grad[idx]).norm()
            assert diff<.0002*op.layer.weight.grad[idx].norm()+1e-7
            values[i]=u.double()
            return ret
        op.learn=wrapper
    lines=[]
    for state in ["init","final"]:
        if state=="final":
            net.load_state_dict(torch.load(ROOT/"final.pt",weights_only=True,map_location="cpu"))
            for (w,b),d in zip(control.rule.feedback.items(),delta):
                b.copy_(w+d*(1-cfg["decay"])**(50*1407))
        net.train()
        prior=torch.empty(len(y))
        for rows in prior_order.split(B):
            prior[rows]=score(net(old_x[rows]),y[rows])
        records={k:[] for k in ("prior_view","current_view","perfect_norm")}
        for r in torch.arange(N*B).split(B):
            control.ctrl.replay.append([B]*7)
            logits,_=control.rule.gradients(new_x[r],y[r])
            for key in records:
                records[key].append([calc(u,prior[r] if key=="prior_view" else score(logits,y[r]) if key=="current_view" else u.norm(dim=1)) for i,u in sorted(values.items())])
        for key,blocks in records.items():
            train,test=np.split(np.array(blocks),2)
            # Equal layer importance. Choose one shared high-stratum count on the first half.
            hv,lv=(train.sum(0)[:,1:]/train.sum(0)[:,:1]).mean(0)
            optimum=K*math.sqrt(hv)/(math.sqrt(hv)+math.sqrt(lv))
            n=min({max(1,min(K-1,z)) for z in [math.floor(optimum),math.ceil(optimum)]},
                  key=lambda z:hv/z+lv/(K-z))
            gains=100*(1-risk(test,n).sum(0)/test[:,:,0].sum(0))
            print(state,key,"high count",n,"gains",np.round(gains,2),"macro",gains.mean(),flush=True)
            for i,v in enumerate(gains):
                lines.append(dict(state=state,score=key,layer=i+1,high_count=n,variance_reduction_pct=float(v)))
    with (dest/"prior_signal.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=lines[0])
        w.writeheader()
        w.writerows(lines)

if __name__=="__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

