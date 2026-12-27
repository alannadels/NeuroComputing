"""Frozen-state test of a single boundary between conv4 and conv5. No parameter updates.
Every arm gets the native 32-row forward. Permute complete examples to make a contiguous
learning prefix and undo the permutation when checking logits. Use the same affines.
"""
from pathlib import Path
import sys,json,csv
import numpy as np
import torch
from .mechanism_audit import ROOT,Learning,study,Normalize
from .prior_signal_audit import score,B,K
N=24
R=8


@torch.no_grad()
def run(dest):
    torch.manual_seed(7)
    cfg=json.loads((ROOT/"config.json").read_text())
    net=study.ref.build_vgg8b(3,32,10)
    control=Learning(net,"vgg",7,cfg,None,[])
    delta=[b-w for w,b in control.rule.feedback.items()]
    ds=study.ref.build_loaders("cifar10",study.ref.CIFAR/"data/raw",7)["train"].dataset
    rng=np.random.default_rng(974)
    ix=rng.choice(np.setdiff1d(ds.indices,np.random.default_rng(203).choice(ds.indices,32*B,replace=False)),N*B,replace=False)
    x=torch.from_numpy(ds.dataset.data[ix]).permute(0,3,1,2).contiguous()
    y=torch.tensor(np.asarray(ds.dataset.targets)[ix])
    old_prep=study.ref.Prep("CIFAR10",torch.device("cpu"),True,825)
    new_prep=study.ref.Prep("CIFAR10",torch.device("cpu"),True,826)
    old_x=old_prep(x.float()/255,True)
    new_x=new_prep(x.float()/255,True)
    prior_order=torch.tensor(np.concatenate([rng.permutation(np.arange(i,i+N*B//2)) for i in (0,N*B//2)]))

    net.load_state_dict(torch.load(ROOT/"final.pt",weights_only=True,map_location="cpu"))
    for (w,b),d in zip(control.rule.feedback.items(),delta):
        b.copy_(w+d*(1-cfg["decay"])**(50*1407))
    net.train()
    prior=torch.empty(len(y))
    for r in prior_order.split(B):
        prior[r]=score(net(old_x[r]),y[r])
    # Each group receives total mass 1/2. The upstream signal after the cut is
    # normalized by 1/K in StageAffine. Convert to the actual row weights.
    boundary=control.sites[4]
    before=boundary.learn
    weights=None
    def cut(signal,batch):
        dx=before(signal,batch)
        if weights is not None:
            dx.mul_(K*weights)
        return dx
    boundary.learn=cut
    # Weighted prefix BN subtracts weighted means while preserving the full
    # forward normalization statistics. Incoming adjoints already include weights.
    for op in [o for o in control.rule.blocks.operators() if isinstance(o,Normalize)][:4]:
        def bn(signal,batch,op=op,old=op.learn):
            if weights is None:
                return old(signal,batch)
            a,mean,inv=batch.saved.pop()
            z=(a-mean[None,:,None,None])*inv[None,:,None,None]
            bn=op.layer
            bn.bias.grad=signal.sum((0,2,3))
            bn.weight.grad=(z*signal).sum((0,2,3))
            scale=weights/(z.size(2)*z.size(3))
            return (signal-scale*(bn.bias.grad[None,:,None,None]+z*bn.weight.grad[None,:,None,None]))*(inv*bn.weight)[None,:,None,None]
        op.learn=bn
    records=[]
    for batch,ids in enumerate(torch.arange(N*B).split(B)):
        weights=None
        control.ctrl.replay.append([B]*7)
        logits,_=control.rule.gradients(new_x[ids],y[ids])
        target=[s.layer.weight.grad.clone() for s in control.sites[:4]]
        error=score(logits,y[ids])
        for rep in range(R):
            perm=rng.permutation(B)
            for label in ("uniform","history","current"):
                if label=="uniform":
                    order=perm
                    weights=None
                else:
                    key=prior[ids] if label=="history" else error
                    high=key.argsort().numpy()[B//2:]
                    flags=np.isin(perm,high)
                    n=9 if label=="history" else 10
                    pick=np.r_[perm[flags][:n],perm[~flags][:K-n]]
                    order=np.r_[pick,perm[~np.isin(perm,pick)]]
                    weights=torch.tensor([.5/n]*n+[.5/(K-n)]*(K-n)).view(-1,1,1,1)
                control.ctrl.replay.append([K]*4+[B]*3)
                sel=ids[order]
                z,_=control.rule.gradients(new_x[sel],y[sel])
                rel=(z-logits[order]).norm()/logits.norm()
                assert rel<1e-4,rel
                for i,t in enumerate(target):
                    g=control.sites[i].layer.weight.grad
                    records.append(dict(batch=batch,rep=rep,mode=label,layer=i+1,
                                 squared_error=float((g-t).square().sum()),norm2=float(t.square().sum()),
                                 cosine=float(torch.nn.functional.cosine_similarity(t.reshape(-1),g.reshape(-1),dim=0)),
                                 logit_relative_error=rel.item()))
        if (batch+1)%6==0:
            print("batches",batch+1,flush=True)
    with (dest/"chain.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for label in ("uniform","history","current"):
        z=[r for r in records if r["mode"]==label]
        print(label,[(round(sum(q["squared_error"] for q in z if q["layer"]==j)/sum(q["norm2"] for q in z if q["layer"]==j),3),round(np.mean([q["cosine"] for q in z if q["layer"]==j]),3)) for j in range(1,5)])
    print("max logit relative error",max(r["logit_relative_error"] for r in records))


if __name__=="__main__":
    torch.set_num_threads(5)
    run(Path(sys.argv[1]))

