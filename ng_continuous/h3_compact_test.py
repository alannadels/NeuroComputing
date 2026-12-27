"""Verify both H3 paths on the same batches. Run with python -m ng_continuous.h3_compact_test."""
from copy import deepcopy
from unittest.mock import patch

import torch

from ng_v1_frozen.cifar10_four import ref
from .h2 import proposal_size
from .h2_energy import load_data
from .h2_shared import SharedPath
from .h3_compact import CompactPath
from .h3_compact_cuda import Kernels, Selector
from .h3_power import power_admission, h2_shared, preflight
from .kp_clocks import update


def match(a,b,key):
    if not torch.equal(a,b):
        raise AssertionError((key,a.shape,(a-b).abs().max().item(),(a-b).abs().count_nonzero().item()))


def check_trajectory(data,q):
    torch.manual_seed(7)
    model=ref.build_vgg8b(3,32,10).cuda().train()
    orig=SharedPath(model)
    opt=CompactPath(deepcopy(model),q=q)
    opt.capture=True
    opts=[torch.optim.SGD(g.model.parameters(),lr=.1,momentum=.9) for g in [orig,opt]]
    for i,n in enumerate([32,32,8,32,8,32,32,32,32,32,32,8]):
        x,y=[v[:n] for v in data[i]]
        for optimizer in opts:
            optimizer.zero_grad(set_to_none=True)
        prob=None
        def getp(a):
            nonlocal prob
            prob=power_admission(a,q)
            return prob
        gen=torch.Generator(device='cuda')
        gen.set_state(orig.rng.get_state())
        with patch.object(h2_shared,'admission',getp):
            refout,_=orig.gradients(x,y)
        out,_=opt.gradients(x,y)
        match(refout,out,'logits')
        chosen=(torch.rand(n,device='cuda',generator=gen)<prob).nonzero().flatten()
        match(chosen,opt.sample[0],'ids')
        match(prob,opt.sample[1],'probs')
        match(orig.rng.get_state(),opt.rng.get_state(),'generator')
        assert orig.counts==opt.counts
        for (name,a),b in zip(model.named_parameters(),opt.model.parameters()):
            match(a.grad,b.grad,name+'.grad')
        for g,o in zip([orig,opt],opts):
            update(o,list(g.feedback),g.feedback,.0001,.0001)
        for (name,a),b in zip(model.state_dict().items(),opt.model.state_dict().values()):
            match(a,b,name)
        for a,b in zip(model.parameters(),opt.model.parameters()):
            match(opts[0].state[a]['momentum_buffer'],opts[1].state[b]['momentum_buffer'],'momentum')
        for a,b in zip(orig.feedback.values(),opt.feedback.values()):
            match(a,b,'kp')
    print('EXACT q',q,'steps',orig.counts,'parameters',len(list(model.parameters())))


def check_kernels():
    cu=Kernels()
    torch.manual_seed(7)
    for n in [32,8]:
        for q in [2,3]:
            sel=Selector(cu,n,q)
            rng=torch.Generator(device="cuda").manual_seed(7)
            for i in range(15):
                x=torch.randn(n,2048,device="cuda")
                s=torch.randn(n,512,2,2,device="cuda")
                x.mul_(torch.rand(n,1,device='cuda'))
                if i==0:
                    x.zero_()
                elif i==1:
                    x.fill_(1.)
                    s.fill_(1.)
                elif i==2:
                    x[:-1].zero_()
                ids,y=sel.run(x,s,rng)
                p=power_admission(proposal_size(x,s,False),q)
                match(sel.p,p,'probability')
                match(ids,(sel.u<p).nonzero().flatten(),'compact indices')
                expected=s.index_select(0,ids)/p[ids,None,None,None]
                match(y,expected,'scaled signal')
                if i<3:
                    assert len(ids)==(0,n,1)[i]
            print('PASS selection',n,q)
    for w in (32,16,8,4):
        # Integer values give exact ties and fully inactive windows.
        x=torch.randint(-2,3,(32,33,w,w),device='cuda').float()
        y,idx=torch.nn.functional.max_pool2d(x.relu(),2,2,return_indices=True)
        route=cu.pack(y,idx)
        for k in (1,17,32):
            ids=torch.randperm(32,device='cuda')[:k]
            dy=torch.randn_like(y[:k])
            truth=torch.zeros_like(x[:k])
            truth.flatten(2).scatter_add_(2,idx[ids].flatten(2),dy.flatten(2))
            truth.mul_(x[ids]>0)
            match(truth,cu.expand(dy,route,ids),'unpool')
        print('PASS pool',w)


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    preflight()
    torch.manual_seed(7)
    # Tests only. Isolate variation in the default GPU reduction order.
    torch.backends.cudnn.deterministic=True
    data=load_data()
    for q in (2,3):
        check_trajectory(data,q)
    check_kernels()


if __name__=='__main__':
    main()

