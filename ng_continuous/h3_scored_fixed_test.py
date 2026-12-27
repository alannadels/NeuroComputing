"""Test systematic fixed-count H3 against the independent NumPy diagnostic."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import numpy as np
import torch

from ng_v1_frozen.cifar10_four import ref
from .h2 import proposal_size
from .h2_energy import load_data
from .h3_ablation_game import MatrixGame,fixed_count
from .h3_compact_test import match
from .h3_efficiency_probe import inclusion,systematic,test_sampler
from .h3_scored_fixed import Sampler,ScoredFixed
from .v1_ablations import digest


def oracle(r,noise):
    k = fixed_count(len(r))
    p = inclusion(r.double().cpu().numpy(),k)
    u = noise.cpu().numpy()
    ids = systematic(p,u[:-1].argsort(),u[-1])
    return torch.tensor(ids,device=r.device),torch.tensor(p,device=r.device,dtype=r.dtype)


def test_gpu():
    torch.manual_seed(7)
    trials = 0
    for n in (32,8):
        draw = Sampler(n,'cuda')
        rng = torch.Generator(device='cuda').manual_seed(4127)
        for i in range(128):
            r = torch.rand(n,device='cuda')**(i%15+1)
            if i<n+1:
                r[i:]=0
            if i==n+1:
                r.fill_(1)
            if i==n+2:
                r = torch.logspace(-20,15,n,device='cuda')
            draw.draw(rng)
            ids,p = draw.select(r)
            expected,q = oracle(r,draw.noise)
            match(ids,expected,'subset')
            torch.testing.assert_close(p,q,rtol=1.e-6,atol=1.e-12)
            trials+=1
        assert not draw.errors.item()
    return trials


class Reference:
    def run(self,x,s,rng):
        u = torch.rand(len(x)+1,device=x.device,generator=rng,dtype=torch.float64)
        ids,self.p = oracle(proposal_size(x,s,False),u)
        return ids,s.index_select(0,ids)/self.p[ids,None,None,None]


@torch.no_grad()
def trajectory():
    data = load_data()
    torch.manual_seed(7)
    model = ref.build_vgg8b(3,32,10).cuda().train()
    orig = MatrixGame(model,7,'h3_kp')
    orig.selectors = {n:Reference() for n in (32,8)}
    new = ScoredFixed(deepcopy(model),7)
    orig.capture = new.capture = True
    opts = [torch.optim.SGD(g.model.parameters(),lr=.1,momentum=.9) for g in (orig,new)]
    for a,b in zip(model.state_dict().values(),new.model.state_dict().values()):
        match(a,b,'initial state')
    for i,n in enumerate((32,32,8,32,8,32,32,32,32,32,32,8)):
        x,y = [v[:n] for v in data[i]]
        for o in opts:
            o.zero_grad(set_to_none=True)
        z,_ = orig.gradients(x,y)
        t,_ = new.gradients(x,y)
        match(z,t,'logits')
        for a,b,name in zip(orig.sample,new.sample,('ids','p','weighted messages')):
            match(a,b,name)
        assert orig.counts==new.counts and new.counts[-1]==fixed_count(n)
        match(orig.rng.get_state(),new.rng.get_state(),'generator')
        for (name,a),b in zip(model.named_parameters(),new.model.parameters()):
            match(a.grad,b.grad,name+'.grad')
        for g,o in zip((orig,new),opts):
            g.advance(o)
        for (name,a),b in zip(model.state_dict().items(),new.model.state_dict().values()):
            match(a,b,name)
        for a,b in zip(model.parameters(),new.model.parameters()):
            match(opts[0].state[a]['momentum_buffer'],opts[1].state[b]['momentum_buffer'],'SGD')
        for a,b in zip(orig.feedback.values(),new.feedback.values()):
            match(a,b,'KP')
    return dict(exact=True,steps=len(new.counts),counts=new.counts,parameters=len(list(model.parameters())),
                feedback=len(new.feedback),errors=new.check())


if __name__=='__main__':
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    test_sampler()
    checks = test_gpu()
    print('PASS GPU sampler',checks,flush=True)
    details = trajectory()
    details.update(gpu_sampler_cases=checks,source=digest(Path(__file__).with_name('h3_scored_fixed.py')))
    print(details,flush=True)
    (root/'verified.json').write_text(json.dumps(details,indent=2))

