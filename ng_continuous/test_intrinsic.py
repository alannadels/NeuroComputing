import torch,unittest
import numpy as np
from .intrinsic import Intrinsic, apply_gain, gains
from .intrinsic_trial import config,ref,schedule
from ng_v1_frozen.lab_policy import Learning

def make(arm,s,original=False):
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10)
    c=config('sym_exact' if arm.startswith('sym') else 'kp_exact',32,7)
    c['arm']=arm
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    return Learning(net,'vgg',7,c,opt,s) if original else Intrinsic(net,opt,c,s)

class Checks(unittest.TestCase):
    def test_full(self):
        s=[[6]*7]*3
        baseline=make("kp_base",s,True)
        a=make("kp_memory",s)
        b=make("kp_scale",s)
        for i in range(3):
            x=torch.randn(6,3,32,32)
            y=torch.arange(6)
            out=baseline.step(x,y)
            for model in (a,b):
                torch.testing.assert_close(model.step(x,y),out)
                for w,v in zip(model.net.parameters(),baseline.opt.param_groups[0]["params"]):
                    torch.testing.assert_close(w,v)
                for w,v in zip(model.feedback.values(),baseline.rule.feedback.values()):
                    torch.testing.assert_close(w,v)
    def test_momentum(self):
        for kind in ("scale","memory"):
            w=torch.nn.Parameter(torch.ones(1,dtype=torch.double))
            b=w.detach().clone()*3
            v=0.
            opt=torch.optim.SGD([w],lr=.1,momentum=.9)
            for f,g in [(.375,2.),(.2,-3.),(1.,4.),(.5,-1.)]:
                before=w.item()
                gap=b.item()-before
                w.grad=torch.full_like(w,g)
                apply_gain(opt,[w],{w:b},[w],[f],kind,.0001)
                v=(.9 if kind=="scale" else 1-.1*f)*v+f*g
                self.assertAlmostEqual(w.item(),.9999*before-.1*v)
                self.assertAlmostEqual(b.item()-w.item(),.9999*gap)
    def test_forward(self):
        s=[[2,2,3,4,4,5,6]]
        x=torch.randn(6,3,32,32)
        y=torch.arange(6)
        kp=make("kp_memory",s)
        out=kp.step(x,y)
        for arm in ["sym_memory","bp_memory","kp_scale"]:
            torch.testing.assert_close(out,make(arm,s).step(x,y))
        self.assertTrue(np.allclose(kp.history[0],np.asarray(s[0][:-1])/6))
    def test_utility(self):
        from .intrinsic_bids import marginal,allocate
        A,V,B=3.,1.5,32
        for k in range(2,32):
            def utility(k): return k*(A+V/B)**2/(k*A+V)
            self.assertAlmostEqual(utility(k+1)-utility(k),marginal(k,B,A,V))
        c=np.array([5.,6.,8.,2.])
        m=np.array([1.,9.,3.,1.])
        for b in (8,32,64,80,128):
            caps=(b*c.sum()*.45,b*m.sum()*.47)
            q=allocate(np.array([[2.,7.],[3.,3.],[4.,2.]]),c,m,b,caps)
            self.assertTrue(c@q<=caps[0] and m@q<=caps[1] and q[-1]==b)
    def test_bids(self):
        a=schedule(32,1)[:37].tolist()
        x=torch.randn(32,3,32,32)
        y=torch.arange(32)%10
        for arm in ("kp_trust","kp_game","sym_game"):
            m=make(arm,a)
            for step in range(2):
                previous=m.probes.stats
                z=m.step(x,y)
                self.assertTrue(torch.isfinite(z).all())
                self.assertTrue(np.allclose(m.history[-1],gains(np.array(m.ledger[-1][:-1])/32,previous,32)))
                self.assertTrue(m.extras()>0)
            m.probes.i=36
            m.step(x,y)
            self.assertEqual(m.probes.probe_count,2)
            self.assertTrue(np.isfinite(m.probes.stats).all())
    def test_grad_probe(self):
        from .intrinsic_bids import COORDS
        from unittest.mock import Mock
        model=make("kp_trust",[[6]*7])
        p=model.probes
        op=model.game.sites[0]
        x=torch.randn(6,3,5,5)
        y=torch.randn(6,128,5,5)/6
        p.rng=Mock()
        p.rng.integers.side_effect=[5,(1,-1)]
        p.sample(op,x,y)
        o,i=[x[5] for x in p.tables[op]]
        true=torch.stack([torch.nn.grad.conv2d_weight(x[j:j+1],op.layer.weight.shape,6*y[j:j+1],padding=1)[o,i,2,0] for j in range(6)])
        v=true.var(0).mean()
        torch.testing.assert_close(p.samples[0][1],torch.stack([true.mean(0).square().mean()-v/6,v])*op.layer.weight.numel())

    def test_gain(self):
        np.testing.assert_allclose(gains([1,.4,.4],np.array([[1.,2.],[0.,4.],[6.,0.]])),[1,.4,1])

if __name__=="__main__":
    torch.set_num_threads(3)
    unittest.main()

