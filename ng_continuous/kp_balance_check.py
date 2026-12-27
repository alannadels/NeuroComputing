"""One frozen-state test of a local, one-step calibration payoff, training split only."""
import sys,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import torch,json
import numpy as np
from .kp_trial import PRIOR,ref,config,readrows
from ng_v1_frozen.lab_policy import Learning

N=32
PAIRS=32
DRAWS=4
SEED=41358

def weights(error,k):
    # One centered step on 0.5||sum w_i e_i - mean(e)||^2, initialized at 1/k.
    # Result is expressed as a multiplier on the existing 1/k batch average.
    if k==len(error):
        return error.new_ones(k)
    center=error[:k].mean(0)
    x=error[:k]-center
    r=error.mean(0)-center
    g=k*(x@r)
    # Bound the Lipschitz step using trace and keep each multiplier in [0,2].
    return 1+g/torch.maximum(x.square().sum(),g.abs().max()).clamp_min(1e-20)

def summarize(a,rng):
    # axes batch,draw,layer,measure. All matched on checkpoint and images.
    a=np.array(a).mean(1)
    def agg(z):
        pooled=z.mean(-3)
        den=pooled[...,0]
        return pooled[...,1:5]/den[...,None]
    base=agg(a)
    boot=agg(a[rng.integers(0,PAIRS,size=(5000,PAIRS))]).mean(1)
    diff=1-boot[:,1]/boot[:,0]
    return dict(measures=["uniform","calibrated","same_norm_uniform","shuffled"],layers=base.tolist(),
        mean_relative_squared_error=base.mean(0).tolist(),
        cosine=a[:,:,5:9].mean((0,1)).tolist(),
        mean_proxy_error=a[:,:,9:11].mean((0,1)).tolist(),
        mean_weight_sd=float(a[:,:,11].mean()),
        better_batches=int((a[:,:,2].sum(1)<a[:,:,1].sum(1)).sum()),
        relative_reduction=1-base[:,1].mean()/base[:,0].mean(),
        bootstrap_95=np.quantile(diff,[.025,.975]).tolist())

@torch.no_grad()
def main(dest):
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10)
    queue=[]
    game=Learning(net,"vgg",7,config("kp_fixed",32,7),None,queue)
    delta=[b-w for w,b in game.rule.feedback.items()]
    net.load_state_dict(torch.load(PRIOR/"final.pt",weights_only=True,map_location="cpu"))
    for (w,b),gap in zip(game.rule.feedback.items(),delta):
        b.copy_(w+gap*(1-.0001)**(50*1407))
    net.train()
    ds=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"].dataset
    rng=np.random.default_rng(SEED)
    ix=rng.choice(ds.indices,PAIRS*N,replace=False)
    x=torch.from_numpy(ds.dataset.data[ix]).permute(0,3,1,2).contiguous()
    y=torch.tensor(np.array(ds.dataset.targets)[ix])
    prep=ref.Prep("CIFAR10",torch.device("cpu"),True,SEED)
    x=prep(x.float()/255,True)
    schedule=np.load(PRIOR/"schedule.npy")
    profile=schedule[schedule[:,-1]==N]
    selections=profile[rng.integers(0,len(profile),size=(PAIRS,DRAWS))]
    slots={}
    recording=False
    for op in game.sites:
        def capture(signal,batch,op=op,old=op.learn):
            if recording:
                slots[op.stage]=(batch.saved[-1],signal,batch.error)
            return old(signal,batch)
        op.learn=capture
    data=[]
    for j,ids in enumerate(torch.arange(len(x)).split(N)):
        recording=False
        queue.append([N]*7)
        game.rule.gradients(x[ids],y[ids])
        reference=[op.layer.weight.grad.clone() for op in game.sites]
        recording=True
        block=[]
        for draw in range(DRAWS):
            order=ids[torch.tensor(rng.permutation(N))]
            queue.append(selections[j,draw].tolist())
            game.rule.gradients(x[order],y[order])
            cell=[]
            for l,(op,t) in enumerate(zip(game.sites,reference)):
                pre,m,err=slots[l]
                k=len(pre)
                err=err*N
                a=weights(err,k)
                assert abs(a.mean().item()-1)<1e-4 and a.min()>-1e-5 and a.max()<=2.0001
                def update(row):
                    return torch.nn.grad.conv2d_weight(pre,op.layer.weight.shape,m*row[:,None,None,None],padding=1)
                raw=op.layer.weight.grad
                g=update(a)
                scaled=raw*(g.norm()/raw.norm().clamp_min(1e-20))
                shuffled=update(a[rng.permutation(k)])
                candidates=[raw,g,scaled,shuffled]
                def proxy(v):
                    return float(((v[:,None]*err[:k]).mean(0)-err.mean(0)).square().sum())
                before,after=proxy(torch.ones_like(a)),proxy(a)
                assert after<=before+1e-6
                cell.append([float(t.square().sum())]+[float((z-t).square().sum()) for z in candidates]+
                    [float(torch.cosine_similarity(t.flatten(),z.flatten(),dim=0)) for z in candidates]+
                    [before,after,float(a.std())])
            slots.clear()
            block.append(cell)
        data.append(block)
        if (j+1)%4==0:
            print("batch",j+1,flush=True)
    result=summarize(data,rng)
    result.update(batch=N,draws=DRAWS,batches=PAIRS,seed=SEED,checkpoint=str(PRIOR/"final.pt"))
    np.savez(dest/"balance.npz",rows=selections,metrics=np.asarray(data),indices=ix)
    (dest/"balance.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=="__main__":
    main(Path(sys.argv[1]))

