"""One-cut finite-population audit. No optimization, no validation/test scoring.
Run from NeuroComputing with neuron-games/.venv/Scripts/python.exe -B -m ng_continuous.mechanism_audit OUTPUT.
"""
from pathlib import Path
import itertools, math, json, sys, csv
import numpy as np
import torch
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import Learning
from ng_v1_frozen.operators import Normalize
ROOT=Path("neuron-games/runs/vgg8b-v4-20261225-160221")/"v4"


def decompose(t,h):
    # t: per-example projected direct contribution [coordinates, B].
    # h: per-pair interaction from the two BN means [coordinates, B, B].
    B=t.shape[1]
    h=(h+h.transpose(1,2))*.5
    diag=h.diagonal(dim1=1,dim2=2).clone()
    h.diagonal(dim1=1,dim2=2).zero_()
    row=h.sum(2)/(B-1)
    grand=row.mean(1,keepdim=True)
    inf=(B-1)/(B-2)*(row-grand)
    deg=h-grand[:,:,None]-inf[:,:,None]-inf[:,None,:]
    deg.diagonal(dim1=1,dim2=2).zero_()
    pair2=deg.square().sum((1,2))/(B*(B-1))
    target=t.mean(1)-diag.mean(1)/B-(1-1/B)*grand[:,0]
    def moments(k,corrected):
        alpha=1/B if corrected else 1/k
        bias=(1/B-alpha)*(diag.mean(1)-grand[:,0])
        lin=t-alpha*diag-2*(1-alpha)*inf
        var=lin.var(1,unbiased=True)*(B-k)/(B*k)
        var+=pair2*(1-alpha)**2*(B-k)*(B-k-1)/((B-2)*(B-3)*math.comb(k,2))
        return bias,var
    return target,moments


def self_test():
    # Verify the formulas by enumerating every subset and comparing against
    # actual PyTorch native BN backward with saved full-batch moments.
    B=7
    rng=torch.Generator().manual_seed(934)
    x,d,e=[torch.randn(B,4,3,3,generator=rng,dtype=torch.double) for _ in range(3)]
    mean=x.mean((0,2,3))
    inv=(x.var((0,2,3),unbiased=False)+1e-5).rsqrt()
    z=(x-mean[None,:,None,None])*inv[None,:,None,None]
    e=e*inv[None,:,None,None]
    t=(e*d).sum((2,3)).T
    h=e.sum((2,3)).T[:,:,None]*d.mean((2,3)).T[:,None,:]+(e*z).sum((2,3)).T[:,:,None]*(z*d).mean((2,3)).T[:,None,:]
    target,f=decompose(t,h)
    for k in range(2,B+1):
        for correct in (False,True):
            estimates=[]
            for rows in itertools.combinations(range(B),k):
                a=list(rows)
                q=d[a].mean((2,3),keepdim=True)
                r=(d[a]*z[a]).mean((2,3),keepdim=True)
                c=(B-k)/(B*(k-1)) if correct else 0.
                m=q.mean(0)
                n=r.mean(0)
                dx=d[a]-m-c*(m-q)-z[a]*(n+c*(n-r))
                if not correct:
                    v=torch.ops.aten.native_batch_norm_backward(d[a],x[a],torch.ones_like(inv),None,None,mean,inv,True,1e-5,[True,False,False])[0]
                    torch.testing.assert_close(dx*inv[None,:,None,None],v)
                estimates.append((e[a]*dx).sum((0,2,3))/k)
            estimates=torch.stack(estimates)
            bias,var=f(k,correct)
            torch.testing.assert_close(estimates.mean(0)-target,bias,atol=1e-10,rtol=1e-10)
            torch.testing.assert_close(estimates.var(0,unbiased=False),var,atol=1e-10,rtol=1e-10)
    print("All 7-row subset and native BN checks passed",flush=True)


@torch.no_grad()
def project(pre,signal,saved,bn,indices):
    x,mean,inv=saved
    B=len(x)
    oc,ic,dy,dx=indices
    z=((x[:,oc]-mean[oc][None,:,None,None])*inv[oc][None,:,None,None]).flatten(2)
    d=(signal[:,oc]*B).flatten(2)
    padded=torch.nn.functional.pad(pre,(1,1,1,1))
    # Unfold is a view. Access only the requested kernel coordinates.
    e=padded.unfold(2,3,1).unfold(3,3,1)[:,ic,:,:,dy,dx].transpose(0,1)
    e=e.flatten(2)*(bn.weight[oc]*inv[oc])[None,:,None]
    def reduce(x):
        return x.sum(2,dtype=torch.double).T
    t=reduce(e*d)
    h=(reduce(e)[:,:,None]*reduce(d)[:,None,:]+reduce(e*z)[:,:,None]*reduce(z*d)[:,None,:])/d.shape[-1]
    return decompose(t,h)


@torch.no_grad()
def check(root):
    s=np.load(ROOT/"schedule.npy")
    sfull=s.reshape(50,-1,7)[:,:-1].reshape(-1,7)
    cfg=json.loads((ROOT/"config.json").read_text())
    torch.manual_seed(7)
    net=study.ref.build_vgg8b(3,32,10)
    control=Learning(net,"vgg",7,cfg,None,[])
    initdiff=[b-w for w,b in control.rule.feedback.items()]
    data=study.ref.build_loaders('cifar10',study.ref.CIFAR/'data/raw',7)['train'].dataset
    prep=study.ref.Prep('CIFAR10',torch.device('cpu'),True,71)
    rng=np.random.default_rng(37)
    batches=[]
    for ix in rng.choice(data.indices,(8,32),replace=False):
        xb=prep(torch.from_numpy(data.dataset.data[ix]).permute(0,3,1,2).contiguous().float()/255,True)
        batches.append((xb,torch.tensor(np.asarray(data.dataset.targets)[ix])))
    cuts={}
    # Instrument a private in-memory model only.
    for i,op in enumerate(o for o in control.rule.blocks.operators() if isinstance(o,Normalize) and isinstance(o.layer,torch.nn.BatchNorm2d)):
        conv=control.sites[i].layer
        idx=tuple(torch.tensor(rng.integers(d,size=256)) for d in conv.weight.shape)
        def capture(sig,batch,op=op,i=i,idx=idx,learn=op.learn):
            cuts[i]=idx,project(batch.saved[-2],sig,batch.saved[-1],op.layer,idx)
            return learn(sig,batch)
        op.learn=capture
    results=[]
    for stage in ("initial","final"):
        if stage=="final":
            net.load_state_dict(torch.load(ROOT/"final.pt",weights_only=True,map_location="cpu"))
            for (w,b),delta in zip(control.rule.feedback.items(),initdiff):
                b.copy_(w+delta*(1-cfg["decay"])**len(s))
        for batch,(x,y) in enumerate(batches):
            control.ctrl.replay.append([32]*7)
            control.rule.gradients(x,y)
            for i in range(6):
                idx,(target,f)=cuts[i]
                layer=control.sites[i].layer
                # Check that the projected formula recovers actual dense KP gradients.
                observed=layer.weight.grad[idx].double()
                rel=(observed-target).norm()/target.norm().clamp_min(1e-24)
                assert rel<.0002,(stage,batch,i,rel.item())
                hist=np.bincount(sfull[:,i],minlength=33)
                for policy in ("k12","observed"):
                    probs=hist/hist.sum() if policy=="observed" else np.eye(33)[12]
                    values=np.zeros(3)
                    for k in np.flatnonzero(probs):
                        b,v=f(int(k),False)
                        _,vc=f(int(k),True)
                        values+=probs[k]*np.array([b.square().sum().item(),v.sum().item(),vc.sum().item()])
                    results.append(dict(stage=stage,batch=batch,layer=i+1,policy=policy,
                        bias2=values[0],variance=values[1],corrected_mse=values[2],
                        target2=target.square().sum().item(),dense_check=rel.item()))
        print("Completed",stage,flush=True)
    with (root/"one_cut.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    for stage in ("initial","final"):
        for policy in ("k12","observed"):
            for i in range(1,7):
                subset=[r for r in results if (r["stage"],r["policy"],r["layer"])==(stage,policy,i)]
                bias,var,corr,tar=[sum(r[name] for r in subset) for name in ("bias2","variance","corrected_mse","target2")]
                if bias+var>0:
                    print(stage,policy,i,"bias2_pct %.5f mse_change_pct %+.5f rel_mse %.3f"%(100*bias/(bias+var),100*(corr/(bias+var)-1),(bias+var)/tar))
    print("max dense rel disagreement",max(r["dense_check"] for r in results))


if __name__=="__main__":
    torch.set_num_threads(4)
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=True,parents=True)
    self_test()
    check(dest)

