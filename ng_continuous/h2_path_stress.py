"""Check a single shared path on H1-A step 45 and on a larger set of H2 batches."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from .h1_gain_audit import A, B, setup, verify
from .h1_spike_audit import contrast
from .h2_shared import SharedPath
from .h2_energy import state
from ng_v1_frozen.cifar10_four import ref, images


@torch.no_grad()
def stress(path):
    verify()
    rule,x,y,order,prep=setup()
    schedule=np.load(A/"schedule.npy")
    def replay(n):
        rule.sizes=schedule[rule.step_no].tolist()
        return rule.sizes[-1]
    rule.rows=replay
    for i,ids in enumerate(order[:45*B].split(B),1):
        xx,yy=prep(x[ids].float()/255,True),y[ids]
        if i==45:
            break
        rule.train_step(xx,yy)
    info=contrast(rule,xx,yy,int(schedule[44,0]))
    game=SharedPath(rule.model)
    game.feedback=rule.feedback
    probes=[]
    for _ in range(128):
        game.gradients(xx,yy)
        probes.append([game.counts[-1],float(game.sites[0].layer.weight.grad.norm())])
    print("step 45, full / recorded prefix",info["full"][0],info["prefix"][0],
          "shared k and norm, min / median / max", np.percentile(probes,[0,50,100],axis=0))
    del rule,game,x,y
    loader=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"]
    x,y=images(loader.dataset.dataset)
    ids=torch.tensor(loader.dataset.indices,device="cuda")
    perm=torch.randperm(len(ids),generator=torch.Generator().manual_seed(796))
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,802)
    net,feedback=state("final")
    game=SharedPath(net)
    game.feedback=feedback
    result=[]
    for b in ids[perm].split(32):
        xx,yy=prep(x[b].float()/255,True),y[b]
        game.mode="dense"
        refout=game.gradients(xx,yy)[0]
        g=[s.layer.weight.grad for s in game.sites]
        game.mode="shared"
        out=game.gradients(xx,yy)[0]
        assert torch.equal(out,refout)
        ratios=torch.stack([op.layer.weight.grad.norm()/v.norm() for op,v in zip(game.sites,g)])
        result.append([len(b),game.counts[-1],*ratios.cpu().tolist()])
    z=np.asarray(result)[:-1]
    assert np.isfinite(z).all()
    print("final 1406 complete batches k",np.percentile(z[:,1],[0,1,50,99,100]),z[:,1].mean(),
          "k<=3",int((z[:,1]<=3).sum()),"worst relative norm by conv",z[:,2:].max(0))
    (path/"stress.json").write_text(json.dumps(dict(reference=info,samples=probes,final=result)))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    stress(Path(sys.argv[1]))

