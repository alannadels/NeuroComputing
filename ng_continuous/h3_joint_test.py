"""Local derivation, deterministic comparison and baseline equivalence tests."""
import sys
from pathlib import Path
import torch
from .h3_power import power_admission
from .h2 import proposal_size
from .h3_joint_game import JointGame, local_step, ARMS
from .h3_ablation_game import MatrixGame
from .h3_ablation_train import STEPS
from .h3_joint_train import epoch_macs
from .h2_energy import load_data
from .h3_compact_cuda import Kernels
from .h3_joint_game import JointSelector
from .v1_ablations import verify,save
from ng_v1_frozen.cifar10_four import ref


def algebra():
    torch.manual_seed(497)
    for n in (8,32):
        rand=lambda *s:torch.randn(*s,dtype=torch.float64)
        x,w,b,d=rand(n,96),rand(40,96),rand(40,96),rand(n,40)
        a=x@w.T+rand(1,40)
        m=d@b
        r=proposal_size(x,m,False)
        tau=r.pow(3).mean().pow(1/3)
        xc=x-x.mean(0)
        ac=a-a.mean(0)
        err=d@(b-w)@xc.T
        z=err.square().sum(1)+(d@ac.T).square().sum(1)
        p,old,u,factor=local_step(x,a,d,m,'joint')
        torch.testing.assert_close(old,power_admission(r,3))
        torch.testing.assert_close(u,err.square().sum(1)/z)
        assert (p<=old+1e-13).all() and (p>0).all()
        # Check the constrained minimizer separately from the programmed objective.
        grid=torch.linspace(.001,1.,1000,dtype=x.dtype)
        def loss(v):
            return r[:,None]**2*(1/v-1)+tau**2*v*(1+u[:,None])
        assert (loss(p[:,None]).flatten()<=loss(grid).amin(1)+1e-9).all()
        probe=b.clone().requires_grad_()
        weights=p/z
        trial=d@probe@xc.T-d@ac.T
        grad,=torch.autograd.grad(0.5*(weights*trial.square().sum(1)).sum(),probe)
        L=xc.square().sum()*(weights*d.square().sum(1)).sum()
        torch.testing.assert_close(grad/L,d.T@factor)
        new=b-d.T@factor
        assert (new-w).norm()<(b-w).norm()
        assert ((d@(new-w)@xc.T).square().sum(1)*weights).sum()<(err.square().sum(1)*weights).sum()
        for arm in ARMS:
            p0,old0,u0,step=local_step(x,a,d,d@w,arm)
            torch.testing.assert_close(p0,old0)
            assert u0.abs().max()<1e-22
            if step is not None: assert step.norm()<1e-10
        p,_,u,f=local_step(x*0,a*0,d*0,m*0,'joint')
        assert not (p.any() or u.any() or f.any())
        print('PASS analytic and null checks',n,flush=True)
    print('MAC estimate at 40% participation',epoch_macs('joint',18000)[0]*50/1e15)


def selector_check():
    cu=Kernels()
    rng=torch.Generator(device='cuda').manual_seed(500)
    rand=lambda *s:torch.randn(*s,device='cuda')
    for n in (32,8):
        for arm in ARMS:
            b=rand(1024,2048)/50
            w=rand(1024,2048)/50
            sampler=JointSelector(cu,n,b,arm)
            for i in range(5):
                x=rand(n,2048)
                d=rand(n,1024)
                if i==0:d.zero_()
                a=x@w.T
                m=d@b
                p,_,_,factor=local_step(x,a,d,m,arm)
                expected=b.clone()
                if factor is not None: expected.addmm_(d.T,factor,alpha=-1.)
                ids,y=sampler.run(x,a,d,m,rng)
                torch.testing.assert_close(p,sampler.p)
                assert torch.equal(ids,(sampler.u<p).nonzero().flatten())
                torch.testing.assert_close(y.flatten(1),m[ids]/p[ids,None])
                torch.testing.assert_close(b,expected)
            print('PASS GPU selector',n,arm,flush=True)


def step_check():
    from copy import deepcopy
    torch.manual_seed(7)
    data=load_data()
    for arm in ARMS:
        base=ref.build_vgg8b(3,32,10).cuda().train()
        g=JointGame(base,7,arm)
        refgame=MatrixGame(deepcopy(base),7,'h3_kp')
        g.capture=refgame.capture=True
        opts=[torch.optim.SGD(model.parameters(),lr=.1,momentum=.9) for model in (base,refgame.model)]
        for i,n in enumerate((32,8,32,32)):
            x,y=(t[:n] for t in data[i])
            opts[0].zero_grad(set_to_none=True)
            old=(g.joint_back-g.boundary.detach()).norm()
            out,_=g.gradients(x,y)
            if i==0:
                expected,_=refgame.gradients(x,y)
                assert torch.equal(out,expected)
                for l,r in zip(list(base.parameters())[-5:],list(refgame.model.parameters())[-5:]):
                    torch.testing.assert_close(l.grad,r.grad)
                if arm=='feedback':
                    assert torch.equal(g.sample[0],refgame.sample[0])
                    for a,b in zip(base.parameters(),refgame.model.parameters()):
                        torch.testing.assert_close(a.grad,b.grad)
            assert all(torch.isfinite(v.grad).all() for v in base.parameters())
            g.advance(opts[0])
            assert (g.joint_back-g.boundary.detach()).norm()<=old*(.9999+2e-6)
        print('PASS trajectory',arm,g.counts,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    verify()
    algebra()
    if '--cpu' not in sys.argv:
        torch.backends.cudnn.deterministic=True
        selector_check()
        step_check()
        save(Path(sys.argv[1])/'checks.json',dict(algebra=True,selector=True,first_logits=True,
                       finite_gradients=True,contraction=True,arms=ARMS))

