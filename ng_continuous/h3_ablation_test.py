"""Isolation tests for every sparse arm and both batch sizes used by the sampler."""
from copy import deepcopy
import sys
from pathlib import Path
import torch

from .h3_ablation_game import MatrixGame, METHODS, macs, fixed_count
from .h3_compact import CompactPath
from .h3_compact_test import match
from .h2_energy import load_data
from .h3_power import preflight
from .kp_clocks import update
from .v1_ablations import save, digest
from ng_v1_frozen.cifar10_four import ref


class Forced:
    def __init__(self):
        self.p=None

    def run(self,x,s,rng):
        n=len(x)
        return self.ids,s[self.ids]*(n/len(self.ids)) if len(self.ids) else s[:0]


def verify_arm(method,data):
    torch.manual_seed(7)
    model=ref.build_vgg8b(3,32,10).cuda().train()
    sizes=[13,3,0,1,32,8]
    a=MatrixGame(model,7,method,sizes)
    b=CompactPath(deepcopy(model),7,q=3,compact=False,fast=False)
    if a.sym:
        b.feedback={w:w for w in b.feedback}
    if method=='random_kp':
        a.uniform.audit=True
        a.capture=True
        rng=torch.Generator(device='cuda').manual_seed(7+81571)
    force=Forced()
    if not method.startswith('h3_'):
        b.fast=True
        b.selectors={n:force for n in (32,8)}
    opts=[torch.optim.SGD(g.model.parameters(),lr=.1,momentum=.9) for g in (a,b)]
    for i,n in enumerate((32,8,32,8,32,8)):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        x,y=[t[:n] for t in data[i]]
        if method=='random_kp':
            force.ids=torch.randperm(n,device='cuda',generator=rng)[:sizes[i]].sort().values
        elif not method.startswith('h3_'):
            force.ids=torch.arange(fixed_count(n) if method.startswith('fixed_') else n,device='cuda')
        out,_=a.gradients(x,y)
        expected,_=b.gradients(x,y)
        match(out,expected,'logits')
        assert a.counts==b.counts
        if method=='random_kp':
            match(a.sample[0],force.ids,'draws')
        for (name,p),q in zip(model.named_parameters(),b.model.parameters()):
            match(p.grad,q.grad,name)
        a.advance(opts[0])
        update(opts[1],list(b.feedback),{} if a.sym else b.feedback,.0001,.0001)
        for (name,p),q in zip(model.state_dict().items(),b.model.state_dict().values()):
            match(p,q,name)
        for p,q in zip(a.feedback.values(),b.feedback.values()):
            match(p,q,'reverse weight')
        if a.sym:
            assert not a.mirrored and all(w is v for w,v in a.feedback.items())
    print('PASS',method,a.counts,flush=True)
    return a.counts


def test_all(out):
    preflight()
    torch.backends.cudnn.deterministic=True
    data=load_data()
    checks={name:verify_arm(name,data) for name in METHODS}
    assert checks['fixed_kp']==checks['fixed_sym']
    save(out/'checks.json',dict(counts=checks,game=digest(Path(__file__).with_name('h3_ablation_game.py')),
                                 gradients='equal',classifier='full',parameters=23))

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    test_all(Path(sys.argv[1]))

