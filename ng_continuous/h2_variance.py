"""Post-run check of H2 against uniform admission with matching expected counts."""
import json
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from ng_v1_frozen.cifar10_four import ref, images
from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.models import vgg
from ng_v1_frozen.operators import Affine
from .h2 import admission, proposal_size
from .v1_ablations import verify


class Measure(Affine):
    def learn(self,signal,batch):
        x = batch.saved[-1]
        m = self.layer
        p = admission(proposal_size(x,signal,m.bias is not None)).double()
        # Only the diagnostic computes exact individual weight contributions.
        if self.probe:
            assert m.groups==1
            a = F.unfold(x,m.kernel_size,m.dilation,m.padding,m.stride)
            g = torch.bmm(signal.flatten(2),a.transpose(1,2))
        else:
            g = torch.bmm(signal.unsqueeze(2),x.unsqueeze(1))
        size2 = torch.linalg.vector_norm(g.flatten(1),dim=1).double().square()
        if m.bias is not None:
            size2 += signal.reshape(len(x),m.out_channels if self.probe else m.out_features,-1).sum(-1).double().square().sum(1)
        assert torch.all(size2[p==0]==0)
        def variance(prob):
            safe = torch.where(prob==0,1.,prob)
            return ((1/safe-1)*size2).sum()
        batch.game.results.append(torch.stack([p.mean(),variance(p),variance(p.mean())]))
        return super().learn(signal,batch)


class Dense:
    def rows(self,b):
        return b
    def observe(self,*args):
        pass
    def finish(self,*args):
        pass


@torch.no_grad()
def compare(folder):
    verify()
    trial=folder/"b32_s7_h2"
    torch.manual_seed(7)
    model=ref.build_vgg8b(3,32,10).cuda().train()
    blocks=vgg(model)
    blocks.ops=tuple(Measure(op.layer,first=not op.transport) if isinstance(op,Affine) else op for op in blocks.ops)
    game=NeuronGames(model,blocks,seed=7,controller=Dense(),feedback="kp")
    delta={w:t-w for w,t in game.feedback.items()}
    loader=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"]
    x,y=images(loader.dataset.dataset)
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,413)
    ids=torch.tensor(loader.dataset.indices,device="cuda")
    sample=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(417))[:32*32]]
    data=[(prep(x[b].float()/255,True),y[b]) for b in sample.split(32)]
    results={}
    for name in ["initial","final"]:
        if name=="final":
            model.load_state_dict(torch.load(trial/"final.pt",map_location="cuda",weights_only=True))
            for w,t in game.feedback.items():
                t.copy_(w).add_(delta[w],alpha=(1-.0001)**70350)
        records=[]
        for a,b in data:
            game.results=[]
            game.gradients(a,b)
            records.append(torch.stack(game.results[::-1]))
        z=torch.stack(records).cpu()
        assert torch.isfinite(z).all() and z.shape==(32,8,3)
        total=z.sum(0)
        ratio=total[:,1]/total[:,2]
        assert torch.isfinite(ratio).all()
        results[name]=dict(ratio=ratio.tolist(),mean_p=z[:,:,0].mean(0).tolist(),
            pooled=float(total[:,1].sum()/total[:,2].sum()),wins=(z[:,:,1]<z[:,:,2]).sum(0).tolist(),
            values=z.tolist())
        print(name, "variance ratios",ratio.tolist(),"pooled",results[name]["pooled"])
    (folder/"variance.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    compare(Path(sys.argv[1]))

