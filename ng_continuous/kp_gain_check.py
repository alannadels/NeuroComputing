"""Assess how much scope there is for a population-specific gain at fixed weights.
Equal numbers of disjoint batches fit and evaluate every gain, then swap halves.
The dense KP target is diagnostics only. No model or optimizer updates.
"""
from pathlib import Path
import os, sys, json
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from .kp_trial import PRIOR,ref,config
from ng_v1_frozen.lab_policy import Learning

@torch.no_grad()
def measure(dest,initial=False):
    torch.set_num_threads(3)
    N,R,B=48,4,32
    seed=6391
    rng=np.random.default_rng(seed)
    ds=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"].dataset
    unused=np.setdiff1d(ds.indices,np.load(dest/"balance.npz")["indices"])
    ix=rng.choice(unused,N*B,replace=False)
    x=torch.from_numpy(ds.dataset.data[ix]).permute(0,3,1,2).contiguous()
    y=torch.tensor(np.asarray(ds.dataset.targets)[ix])
    x=ref.Prep("CIFAR10",torch.device("cpu"),True,seed)(x.float()/255,True)
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10)
    queue=[]
    game=Learning(net,"vgg",7,config("kp_fixed",32,7),None,queue)
    delta=[b-w for w,b in game.rule.feedback.items()]
    if not initial:
        net.load_state_dict(torch.load(PRIOR/"final.pt",map_location="cpu",weights_only=True))
        for (w,b),gap in zip(game.rule.feedback.items(),delta):
            b.copy_(w+gap*(1-.0001)**(50*1407))
    stem="shrinkage_initial" if initial else "shrinkage"
    net.train()
    schedule=np.load(PRIOR/"schedule.npy")
    profile=schedule[schedule[:,-1]==B]
    selected=profile[rng.integers(0,len(profile),(N,R))]
    dims=[op.layer.weight.size(0) for op in game.sites]
    z=[np.empty((N,R,d,4)) for d in dims]
    def grads():
        return [op.layer.weight.grad.flatten(1).clone() for op in game.sites]
    for j,ids in enumerate(torch.arange(len(x)).split(B)):
        queue.append([B]*7)
        game.rule.gradients(x[ids],y[ids])
        target=grads()
        sample=[]
        for r in range(R):
            order=ids[torch.tensor(rng.permutation(B))]
            queue.append(selected[j,r].tolist())
            game.rule.gradients(x[order],y[order])
            sample.append(grads())
        for l,t in enumerate(target):
            for r,s in enumerate(sample):
                u=s[l]
                z[l][j,r]=torch.stack([t.square().sum(1),u.square().sum(1),(u*t).sum(1),
                    (u*sample[(r+1)%R][l]).sum(1)],dim=1).numpy()
        if (j+1)%12==0:
            print("frozen batches",j+1,flush=True)
    np.savez(dest/(stem+".npz"),ix=ix,rows=selected,**{f"conv{i+1}":v for i,v in enumerate(z)})
    labels=['unit','sqrt_fraction','fraction','global','layer','channel','repeat_layer','repeat_channel']
    errs={k:np.zeros((N,6)) for k in labels}
    gains=[]
    for train,test in [(slice(0,N//2),slice(N//2,N)),(slice(N//2,N),slice(0,N//2))]:
        fit=[v[train].sum((0,1)) for v in z]
        global_gain=np.clip(sum(v[:,2].sum()/v[:,0].sum() for v in fit)/
                            sum(v[:,1].sum()/v[:,0].sum() for v in fit),0,1)
        cell=dict(global_gain=float(global_gain),layer=[],repeat_layer=[])
        for l,v in enumerate(fit):
            t,g,c,d=z[l][test].transpose(3,0,1,2)
            f=selected[test,:,l,None]/B
            values=dict(unit=1.,sqrt_fraction=np.sqrt(f),fraction=f,**{'global':global_gain})
            for col,kind in [(2,''),(3,'repeat_')]:
                values[kind+'layer']=np.clip(v[:,col].sum()/v[:,1].sum(),0,1)
                values[kind+'channel']=np.clip(v[:,col]/np.maximum(v[:,1],1e-30),0,1)
                cell[kind+'layer'].append(float(values[kind+'layer']))
            for key,a in values.items():
                errs[key][test,l]=(t+a*a*g-2*a*c).sum((1,2))
        gains.append(cell)
    den=np.stack([v[:,:,:,0].sum((1,2)) for v in z],1)
    boot=rng.integers(0,N,(3000,N))
    def score(v):
        return (v[boot].sum(1)/den[boot].sum(1)).mean(1)
    table={}
    for key,v in errs.items():
        perlayer=v.sum(0)/den.sum(0)
        table[key]=dict(relative_mse=float(perlayer.mean()),per_layer=perlayer.tolist(),
                        paired_diff_v_global=np.quantile(score(v)-score(errs['global']),[.025,.975]).tolist())
    out=dict(batches=N,draws=R,batch=B,seed=seed,checkpoint="initial" if initial else str(PRIOR/'final.pt'),folds=gains,results=table)
    (dest/(stem+".json")).write_text(json.dumps(out,indent=2))
    print(json.dumps(out))

if __name__=="__main__":
    measure(Path(sys.argv[1]),"--initial" in sys.argv)

