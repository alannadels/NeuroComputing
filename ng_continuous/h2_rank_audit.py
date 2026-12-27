"""At the same realized k and inclusion weights, what is gained by ranking with KP?"""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from ng_v1_frozen.engine import Batch
from .h2 import admission, proposal_size
from .h2_shared import SharedPath, select_rows
from .h2_energy import state, load_data, verify


@torch.no_grad()
def rank(path):
    verify()
    data=load_data()
    for name in ("initial","final"):
        net,feedback=state(name)
        for symmetric in (False,True):
            game=SharedPath(net)
            game.feedback={v:v for v in feedback} if symmetric else feedback
            game.mode="dense"
            draw=torch.Generator(device="cuda").manual_seed(369)
            result=[]
            for i,(x,y) in enumerate(data):
                logits=game.gradients(x,y)[0]
                target=[s.layer.weight.grad.flatten() for s in game.sites]
                batch=Batch(game,len(x))
                check=game.blocks.forward(x,batch)
                torch.testing.assert_close(logits,check)
                m=batch.error=(check.softmax(1)-torch.nn.functional.one_hot(y,check.size(1)))/len(x)
                err=m.norm(dim=1)
                for op in reversed(game.head):
                    if op is game.head[1]:
                        features=batch.saved[-1]
                    m=op.learn(m,batch)
                proxy=proposal_size(features,m,False)
                ps=admission(proxy).sort(descending=True).values
                assert (ps>0).all()
                ranks={label:score.argsort(descending=True) for label,score in dict(
                    product=proxy,credit=m.flatten(1).norm(dim=1),features=features.norm(dim=1),error=err).items()}
                for rep in range(3):
                    take=torch.nonzero(torch.rand(ps.shape,device=x.device,generator=draw)<ps).flatten()
                    ranks["shuffle"]=torch.randperm(len(x),device=x.device,generator=draw)
                    for mode,idx in ranks.items():
                        ids=idx[take]
                        k=len(ids)
                        sample=Batch(game,k)
                        sample.saved=[select_rows(t,ids) for t in batch.saved]
                        msg=m.index_select(0,ids)/ps[take].view(-1,1,1,1)
                        for op in reversed(game.trunk):
                            msg=op.learn(msg,sample)
                        grads=[s.layer.weight.grad.flatten() for s in game.sites]
                        metrics=torch.stack([torch.stack([(g-t)@(g-t),t@t]) for g,t in zip(grads,target)])
                        assert torch.isfinite(metrics).all()
                        result.append(dict(i=i,rep=rep,mode=mode,k=k,metrics=metrics.cpu().tolist()))
            label="symmetric" if symmetric else "kp"
            (path/f"rank_{name}_{label}.json").write_text(json.dumps(result))
            for mode in ranks:
                e,t=np.array([r['metrics'] for r in result if r["mode"]==mode]).sum(0).T
                print(name,label,mode,round(np.mean(e/t),5),round(e.sum()/t.sum(),5),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    rank(Path(sys.argv[1]))

