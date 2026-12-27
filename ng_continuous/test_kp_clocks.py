"""CPU regression tests for all clock and teacher paths."""
import math, unittest
import torch
import numpy as np
from .kp_trial import config, schedule, ref
from .kp_clocks import Experiment, update, rates, decay, D
from ng_v1_frozen.lab_policy import Learning

def make(arm="kp",rows=None):
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10)
    cfg=config(arm,32,7)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    return Experiment(net,opt,cfg,rows or [[2,3,3,4,4,4,6]]*3)

class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.x=torch.randn(6,3,32,32)
        self.y=torch.arange(6)

    def test_step_clock(self):
        for b in (32,64,80,128):
            n,t=divmod(45000,b)
            self.assertAlmostEqual((1-decay(b))**n*(1-decay(t)),(1-D)**(45000/128),places=12)
            a=schedule(b,2)
            self.assertTrue((np.diff(a,axis=1)>=0).all())
            self.assertEqual(a[:,-1].sum(),90000)
            self.assertEqual(a[-1,-1],45000%b)
        for arm in ("kp","weight","align","both"):
            w=torch.nn.Parameter(torch.randn(5,dtype=torch.float64))
            f=torch.randn_like(w)
            opt=torch.optim.SGD([w],lr=.1,momentum=.9)
            for n in (32,32,8):
                dw,db=rates(arm,n)
                before=w.detach().clone()
                gap=f-before
                w.grad=torch.randn_like(w)
                update(opt,[w],{w:f},dw,db)
                torch.testing.assert_close(f-w,(1-db)*gap,rtol=0,atol=1e-14)
                torch.testing.assert_close(w,(1-dw)*before-.1*opt.state[w]["momentum_buffer"])

    def test_legacy(self):
        a=make()
        torch.manual_seed(7)
        net=ref.build_vgg8b(3,32,10)
        opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
        b=Learning(net,"vgg",7,config("kp_exact",32,7),opt,[[2,3,3,4,4,4,6]]*3)
        for _ in range(2):
            torch.testing.assert_close(a.step(self.x,self.y),b.step(self.x,self.y))
            for w,v in zip(a.net.parameters(),net.parameters()):
                torch.testing.assert_close(w,v)
            for w,v in zip(a.feedback.values(),b.rule.feedback.values()):
                torch.testing.assert_close(w,v)

    def test_predictor(self):
        refcase=make()
        base=refcase.step(self.x,self.y)
        for arm in ("hybrid","sparse","replace"):
            case=make(arm)
            if arm=="sparse":
                case.pred.replay=history
            if arm=="replace":
                self.assertEqual(len(case.feedback),0)
            out=case.step(self.x,self.y)
            torch.testing.assert_close(base,out)
            for w,v in zip(case.net.parameters(),refcase.net.parameters()):
                self.assertTrue(torch.isfinite(w.grad).all())
                if arm!="replace":
                    torch.testing.assert_close(w.grad,v.grad,rtol=2e-4,atol=1e-6)
            if arm=="replace":
                self.assertEqual(len(case.pred.heads),7)
            if arm=="hybrid":
                self.assertEqual(len(case.pred.maps),7)
                self.assertEqual(len(case.pred.prices),1)
                self.assertTrue((case.pred.risk>=0).all())
                self.assertEqual(case.pred.ksum.tolist(),[2,3,3,4,4,4,6])
            self.assertTrue(torch.isfinite(case.step(self.x,self.y)).all())
            if arm=="hybrid":
                history=case.pred.counts
            elif arm=="sparse":
                self.assertEqual(history,case.pred.counts)

    def test_price(self):
        from .kp_predictor import prices
        r=np.array([.01,.3,1.,.5,.5,.4,.1])
        c=np.array([2.,1.,1.,1.,2.,3.,4.])
        p,l=prices(r,c,.71)
        self.assertAlmostEqual(p@c,.71*c.sum(),places=9)
        np.testing.assert_allclose(p,np.clip(np.sqrt(r/(l*c)),.05,1.))

    def test_multiple_audits(self):
        from .kp_predictor import INTERVAL
        x=make("hybrid",[[2,3,3,4,4,4,6]]*(INTERVAL+1))
        for j in range(INTERVAL+1):
            outputs=x.step(self.x,self.y)
            self.assertTrue(torch.isfinite(outputs).all())
        self.assertEqual(len(x.pred.prices),2)
        self.assertEqual(len(x.pred.counts),INTERVAL+1)
        self.assertTrue(all(torch.isfinite(v).all() for v in x.pred.maps.values()))

    def test_residual(self):
        # Enumerate single-row audit choices, with a nonzero predictor.
        m=torch.randn(7,4,5)
        p=torch.randn_like(m)
        corrected=[]
        for j in range(7):
            est=p.clone()
            est[j]+=7*(m[j]-p[j])
            corrected.append(est)
        torch.testing.assert_close(torch.stack(corrected).mean(0),m)

if __name__=="__main__":
    torch.set_num_threads(3)
    unittest.main()

