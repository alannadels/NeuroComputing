"""Unit checks and GPU trajectory equivalence for H3 pricing and execution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from ng_v1_frozen.cifar10_four import ref
from .h2_energy import load_data
from .h3_efficiency import Efficient
from .h3_price import admission, load_price
from .h3_power import power_admission
from .h3_ablation_game import MatrixGame
from .h3_compact_test import match


def check_price(gamma):
    for n in [8,32]:
        for r in [torch.zeros(n),torch.ones(n),torch.eye(n)[0],
                  torch.arange(n).float(),torch.logspace(-10,10,n)]:
            p = admission(r,gamma)
            old = power_admission(r,3)
            match(old,admission(r,0.),'zero curvature')
            assert bool(((p>=0)&(p<=old)&(p<=1)&torch.isfinite(p)).all())
            assert torch.equal(p>0,r>0)
            if r.max()>0:
                u = r.double()/r.double().pow(3).mean().pow(1./3)
                share = 1+gamma*(1-u.clamp_max(1).mean())
                torch.testing.assert_close(p,(u/share.sqrt()).clamp_max(1).float())
                torch.testing.assert_close(admission(r*2,gamma),p)
            else:
                assert p.sum()==0
    print('PASS price oracle, support, bounds, scale, gamma=0 and sparse tails',flush=True)


@torch.no_grad()
def trajectory(arm,root,data,fuse):
    torch.manual_seed(7)
    model = ref.build_vgg8b(3,32,10).cuda().train()
    original = MatrixGame(model,7,'fixed_kp' if arm=='fixed_fast' else 'h3_kp')
    new = Efficient(deepcopy(model),7,arm,root/'price.json',fuse=fuse)
    if arm=='priced':
        original.fast = False
    for a,b in zip(original.model.state_dict().values(),new.model.state_dict().values()):
        match(a,b,'init')
    opts = [torch.optim.SGD(g.model.parameters(),lr=.1,momentum=.9) for g in (original,new)]
    original.capture = new.capture = True
    for i,n in enumerate([32,32,8,32,8,32,32,32,32,32,32,8]):
        x,y = [v[:n] for v in data[i]]
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if arm=='priced':
            with patch('ng_continuous.h3_compact.power_admission',lambda s,q:admission(s,new.price)):
                out,_ = original.gradients(x,y)
        else:
            out,_ = original.gradients(x,y)
        fast,_ = new.gradients(x,y)
        match(out,fast,'logits')
        if arm!='fixed_fast':
            for a,b,name in zip(original.sample,new.sample,['ids','p','message']):
                match(a,b,name)
            match(original.rng.get_state(),new.rng.get_state(),'RNG')
        assert new.counts==original.counts
        for (name,a),b in zip(model.named_parameters(),new.model.parameters()):
            match(a.grad,b.grad,name+'.grad')
        for g,opt in zip((original,new),opts):
            g.advance(opt)
        for (name,a),b in zip(model.state_dict().items(),new.model.state_dict().values()):
            match(a,b,name)
        for a,b in zip(model.parameters(),new.model.parameters()):
            match(opts[0].state[a]['momentum_buffer'],opts[1].state[b]['momentum_buffer'],'momentum')
        for a,b in zip(original.feedback.values(),new.feedback.values()):
            match(a,b,'feedback')
    return dict(arm=arm,fused=fuse,counts=new.counts,parameters=len(list(model.parameters())),
                feedback=len(new.feedback),exact=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    check_price(load_price(root/'price.json'))
    data = load_data()
    checks = []
    fused = '--fused' in sys.argv[2:]
    for arm in ['fixed_fast','fast','priced']:
        check = trajectory(arm,root,data,fused)
        checks.append(check)
        print('PASS',check,flush=True)
    (root/('verified_fused.json' if fused else 'verified.json')).write_text(json.dumps(checks,indent=2))

