"""Within-state RTX 5080 energy decomposition. No learning or checkpoint edits."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import pynvml as nv
from ng_v1_frozen.cifar10_four import ref, images
from ng_v1_frozen.engine import NeuronGames
from ng_v1_frozen.lab_policy import layout
from ng_v1_frozen.models import vgg
from ng_v1_frozen.operators import Affine
from .h2 import SplitKP, Plasticity, weight_costs
from .kp_clocks import update
from .v1_ablations import verify
from .h2_shared import SharedPath

SOURCE=Path('neuron-games/runs/vgg8b-h2-20261226-1302/b32_s7_h2')
B,N,WARM,STEPS=32,64,128,384
ARMS=["dense","H2","local_prefix","shared","path_prefix","fixed"]
FIXED=Path('neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head')


class ReplayAffine(Affine):
    """Dense transport, contiguous dW at exactly H2's per-layer counts, no selection."""
    def learn(self,signal,batch):
        rule=batch.game
        x=batch.saved.pop()
        k=rule.ks[self.idx]
        if k:
            Affine.learn(self,signal[:k],SimpleNamespace(game=rule.local,saved=[x[:k]]))
        else:
            for w in self.layer.parameters():
                w.grad=torch.zeros_like(w)
        if self.transport:
            l=self.layer
            fb=rule.feedback[l.weight]
            if self.probe:
                return torch.nn.grad.conv2d_input(x.shape,fb,signal,l.stride,l.padding,l.dilation,l.groups)
            return signal@fb


class Base:
    def observe(self,*args):
        pass
    def rows(self,n):
        return n
    def finish(self,*args):
        pass


def build(name,net):
    if name=="H2":
        return SplitKP(net,None,7)
    if name=="shared":
        return SharedPath(net,7)
    blocks=layout(net,'vgg')[0] if name in ('path_prefix','fixed') else vgg(net)
    if name=="local_prefix":
        j=0
        ops=[]
        for op in blocks.ops:
            if isinstance(op,Affine):
                op=ReplayAffine(op.layer,first=not op.transport)
                op.idx=j
                j+=1
            ops.append(op)
        blocks.ops=tuple(ops)
    game=NeuronGames(net,blocks,7,controller=Base())
    game.local=Plasticity()
    return game


def load_data():
    loader=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",7)["train"]
    x,y=images(loader.dataset.dataset)
    ids=torch.tensor(loader.dataset.indices,device="cuda")
    perm=torch.randperm(len(ids),generator=torch.Generator().manual_seed(401))
    chosen=ids[perm[:N*B]]
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,408)
    return [(prep(x[i].float()/255,True),y[i]) for i in chosen.split(B)]


def state(which):
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10).cuda().train()
    old=build("dense",net)
    if which=="final":
        delta={w:t-w for w,t in old.feedback.items()}
        net.load_state_dict(torch.load(SOURCE/"final.pt",map_location="cuda",weights_only=True))
        for w,t in old.feedback.items():
            t.copy_(w).add_(delta[w],alpha=(1-.0001)**70350)
    return net,old.feedback


@torch.no_grad()
def compare(rules,data):
    dense=rules['dense']
    shared=rules['shared']
    local=rules['H2']
    rows=[]
    def grads(rule):
        return [op.layer.weight.grad.flatten() for op in rule.sites]
    for i,(x,y) in enumerate(data):
        refout=dense.gradients(x,y)[0]
        target=grads(dense)
        if i==0:
            allg=[v.grad for v in dense.model.parameters()]
            shared.mode="full_check"
            torch.testing.assert_close(shared.gradients(x,y)[0],refout)
            for src,w in zip(allg,dense.model.parameters()):
                torch.testing.assert_close(src,w.grad)
        rng=shared.rng.get_state()
        for mode in ["shared","uniform","H2"]:
            game=local if mode=="H2" else shared
            if game is shared:
                game.rng.set_state(rng)
                game.mode=mode
            torch.testing.assert_close(game.gradients(x,y)[0],refout)
            g=grads(game)
            norms=torch.stack([torch.stack([a@a,b@b,(a-b)@(a-b),a@b]) for a,b in zip(g,target)])
            assert torch.isfinite(norms).all()
            rows.append(dict(i=i,mode=mode,k=game.counts[-1] if game is shared else game.ledger[-1],
                             norm2=norms.cpu().tolist()))
    shared.mode="shared"
    return rows


@torch.no_grad()
def measure(dest,which,data,device):
    net,feedback=state(which)
    weights=list(feedback)
    costs=np.array(weight_costs(net))
    opt=torch.optim.SGD(net.parameters(),lr=0.,momentum=.9)
    rules={k:build(k,net) for k in ARMS}
    for r in rules.values():
        r.feedback=feedback
    refweights=[v.clone() for v in net.parameters()]
    probes=compare(rules,data)
    (dest/(which+'_probe.json')).write_text(json.dumps(probes))
    local=rules["H2"]
    path=rules["shared"]
    local.draw.manual_seed(837)
    path.rng.manual_seed(837)
    local.ledger.clear()
    path.counts.clear()
    # Replay lists are measured-work controls only. They do not set the
    # count for shared or H2. Those methods recalculate every probability.
    for step in range(WARM+STEPS):
        x,y=data[step%N]
        local.gradients(x,y)
        path.gradients(x,y)
    lk=local.ledger.copy()
    pk=path.counts.copy()
    assert min(pk)>0
    fixed=np.load(FIXED/"schedule.npy")
    fixed=fixed[fixed[:,-1]==B]
    fixed=fixed[np.linspace(0,len(fixed)-1,WARM+STEPS,dtype=int)].tolist()
    def once(name,step):
        r=rules[name]
        if name=="path_prefix":
            r.controller.sizes=[pk[step]]*6+[B]
        elif name=="fixed":
            r.controller.sizes=fixed[step]
        elif name=="local_prefix":
            r.ks=lk[step]
        opt.zero_grad(set_to_none=True)
        r.gradients(*data[step%N])
        update(opt,weights,feedback,0.,0.)

    # Warm up every shape before measuring. Reverse order on the second pass.
    for name in ARMS:
        for i in range(N):
            once(name,i)
    for rep,order in enumerate((ARMS,ARMS[::-1])):
        for name in order:
            local.draw.manual_seed(837)
            path.rng.manual_seed(837)
            local.ledger.clear()
            path.counts.clear()
            for i in range(WARM):
                once(name,i)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            p0=nv.nvmlDeviceGetTotalEnergyConsumption(device)
            t0=time.perf_counter()
            for i in range(WARM,WARM+STEPS):
                once(name,i)
            torch.cuda.synchronize()
            dt=time.perf_counter()-t0
            joules=(nv.nvmlDeviceGetTotalEnergyConsumption(device)-p0)/1000
            assert joules>0 and dt>0
            if name=="H2":
                assert local.ledger==lk
            if name=="shared":
                assert path.counts==pk
            info=dict(state=which,arm=name,rep=rep,j=joules/STEPS,ms=1000*dt/STEPS,w=joules/dt,
                      weight_fraction=float(np.mean(np.asarray(lk[WARM:])@costs/(B*costs.sum()))),
                      path_fraction=float(np.mean(pk[WARM:])/B),min_path=min(pk[WARM:]),max_path=max(pk[WARM:]))
            print(which,name,rep,round(info["j"],3),"J",round(info["ms"],3),"ms",
                  "K",round(info["path_fraction"]*B,2),flush=True)
            with (dest/'timing.jsonl').open("a") as f:
                print(json.dumps(info),file=f)
    for v,w in zip(net.parameters(),refweights):
        assert torch.equal(v,w)


if __name__=="__main__":
    verify()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=False)
    nv.nvmlInit()
    try:
        data=load_data()
        device=nv.nvmlDeviceGetHandleByIndex(0)
        for which in ("initial","final"):
            measure(dest,which,data,device)
    finally:
        nv.nvmlShutdown()

