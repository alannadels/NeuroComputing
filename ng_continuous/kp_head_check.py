"""Frozen last-layer thought experiment. No optimizer, parameter writes or model selection."""
from pathlib import Path
import sys, math, json, hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .kp_trial import PRIOR,ref

SEED=417
PAIRS=48
B=32
GROUPS=16
ETA=.05

def loss(z,y):
    return F.cross_entropy(z.reshape(-1,10),y.repeat(z.numel()//(len(y)*10)),reduction='none').reshape(*z.shape[:-1]).mean(-1)

def per_pair(x,y,z,xx,yy,zz):
    # All inputs and logits are double here. Plain SGD innovation, no carried
    # momentum, regularization, bias or changes to the rest of the network.
    error=(z.softmax(1)-F.one_hot(y,10))/len(y)
    delta=-ETA*error.T@x
    d=delta.reshape(10,GROUPS,-1).permute(1,2,0)
    v=torch.einsum("bgi,gic->gbc",x.reshape(B,GROUPS,-1),d)
    u=torch.einsum("bgi,gic->gbc",xx.reshape(B,GROUPS,-1),d)
    torch.testing.assert_close(v.sum(0),x@delta.T)
    torch.testing.assert_close(u.sum(0),xx@delta.T)
    gram=v.flatten(1)@v.flatten(1).T
    b=gram.diag()
    mod=torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-30)
    a=torch.ones_like(b)
    for _ in range(300):
        a=(a+(b-gram@a)/mod).clamp(0,1)
    d2=d.square().sum((1,2))
    scalar=((d2@a.square())/d2.sum().clamp_min(1e-30)).sqrt()
    # Evaluate exactly in logit space on the disjoint batch, including all pairs.
    i,j=torch.triu_indices(GROUPS,GROUPS,offset=1)
    origin=loss(zz,yy)
    singles=loss(zz+u,yy)
    joint=loss(zz+u[i]+u[j],yy)
    truth=singles[i]+singles[j]-joint-origin
    pred=-gram[i,j]
    alone=torch.cat((origin-singles[i],origin-singles[j]))
    partner=torch.cat((singles[j]-joint,singles[i]-joint))
    direct=loss(zz+u.sum(0),yy)
    coordinated=loss(zz+torch.einsum("g,gbc->bc",a,u),yy)
    reduced=loss(zz+scalar*u.sum(0),yy)
    return dict(origin=float(origin),ordinary=float(direct),game=float(coordinated),matched=float(reduced),
                gain=float(a.mean()),gain_sd=float(a.std()),scalar=float(scalar),
                flip_count=int((alone*partner<0).sum()),useful_alone=int((alone>0).sum()),
                stable_error=float(((a+(b-gram@a)/mod).clamp(0,1)-a).abs().max())),pred,truth

@torch.no_grad()
def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    net=ref.build_vgg8b(3,32,10)
    net.load_state_dict(torch.load(PRIOR/"final.pt",map_location="cpu",weights_only=True))
    net.eval()
    assert isinstance(net[-1],torch.nn.Linear)
    torso=net[:-1]
    def fingerprint():
        return hashlib.sha256(b"".join(p.numpy().tobytes() for p in net.state_dict().values())).hexdigest()
    start=fingerprint()
    ds=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"].dataset
    rng=np.random.default_rng(SEED)
    ix=rng.choice(ds.indices,2*B*PAIRS,replace=False)
    x=torch.from_numpy(ds.dataset.data[ix]).permute(0,3,1,2).contiguous()
    y=torch.tensor(np.array(ds.dataset.targets)[ix])
    prep=ref.Prep("CIFAR10",torch.device("cpu"),True,SEED)
    perm=torch.randperm(net[-1].in_features)
    stats=[]
    pp=[]
    tt=[]
    for j in range(PAIRS):
        s=slice(2*j*B,2*(j+1)*B)
        allfeatures=torso(prep(x[s].float()/255,True))
        z=net[-1](allfeatures).double()
        features=allfeatures[:,perm].double()
        a,p,t=per_pair(features[:B],y[s][:B],z[:B],features[B:],y[s][B:],z[B:])
        pp.append(p)
        tt.append(t)
        stats.append(a)
        if (j+1)%12==0:
            print('frozen pairs',j+1,flush=True)
    assert fingerprint()==start
    arrays={k:np.array([s[k] for s in stats]) for k in stats[0]}
    p=torch.stack(pp).numpy()
    t=torch.stack(tt).numpy()
    boot=rng.integers(PAIRS,size=(10000,PAIRS))
    def compare(name):
        diff=arrays[name]-arrays['game']
        return dict(reference=name,mean_improvement_nats=diff.mean(),wins=int((diff>0).sum()),
                    paired_bootstrap_95=np.quantile(diff[boot].mean(1),[.025,.975]).tolist())
    sign=p*t>0
    summary=dict(checkpoint=str(PRIOR/'final.pt'),state_sha256=start,group_seed=SEED,pairs=PAIRS,
            batch=B,groups=GROUPS,eta=ETA,mean={k:float(v.mean()) for k,v in arrays.items()},
            max_projected_residual=float(arrays['stable_error'].max()),
            comparisons=[compare(z) for z in ('origin','ordinary','matched')],
            count=t.size,negative_truth=float((t<0).mean()),negative_prediction=float((p<0).mean()),
            sign_accuracy=float(sign.mean()),balanced_sign_accuracy=float(.5*(sign[t<0].mean()+sign[t>0].mean())),
            fraction_flips=float(arrays['flip_count'].sum()/(2*t.size)),
            median_within_batch_corr=float(np.median([np.corrcoef(a,b)[0,1] for a,b in zip(p,t)])))
    np.savez(dest/'head_interactions.npz',training_ids=ix,groups=perm.numpy(),predicted=p,actual=t,**arrays)
    (dest/'head_interactions.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=="__main__":
    main(Path(sys.argv[1]))

