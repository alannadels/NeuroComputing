import unittest

import torch
from ng_v1_frozen.lab_policy import Learning
from .h2 import SplitKP, admission, proposal_size, weight_costs
from .test_emergent import setup


class TestSplit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.x=torch.randn(8,3,32,32)
        self.y=torch.arange(8)
        self.net,opt=setup()
        self.game=SplitKP(self.net,opt,7,force_full=True,capture=True)

    def test_full(self):
        net,opt=setup()
        cfg=dict(mode="current",init="independent",reward="power",shared=0,scale=False,decay=.0001)
        ref=Learning(net,"vgg",7,cfg,opt,[[8]*7]*2)
        self.assertEqual(sum(weight_costs(net)),949364736)
        for _ in range(2):
            torch.testing.assert_close(self.game.train_step(self.x,self.y),ref.step(self.x,self.y))
            for w,v in zip(self.net.parameters(),net.parameters()):
                torch.testing.assert_close(w,v)
            for w,v in zip(self.game.feedback.values(),ref.rule.feedback.values()):
                torch.testing.assert_close(w,v)

    def test_full_transport(self):
        net,opt=setup()
        other=SplitKP(net,opt,7,capture=True)
        x=self.x.clone()
        x[-1]*=5
        a=self.game.gradients(x,self.y)[0]
        b=other.gradients(x,self.y)[0]
        torch.testing.assert_close(a,b)
        self.assertEqual(len(other.drives),8)
        for g,t in zip(other.drives,self.game.drives):
            torch.testing.assert_close(g,t)
        self.assertTrue(any(k<8 for k in other.ledger[0]))
        self.assertTrue(any(not torch.equal(v.grad,w.grad) for v,w in zip(self.net.parameters(),net.parameters())))
        for u,v in zip(self.net,net):
            if isinstance(u,torch.nn.BatchNorm2d):
                torch.testing.assert_close(u.weight.grad,v.weight.grad)

    def test_zero_and_uniform(self):
        torch.testing.assert_close(admission(torch.zeros(3)),torch.zeros(3))
        torch.testing.assert_close(admission(torch.ones(3)),torch.ones(3))
        torch.testing.assert_close(admission(torch.tensor([9.,0.,0.])),torch.tensor([1.,0.,0.]))
        self.assertEqual(admission(torch.tensor([0.2])).item(),1.)

    def test_expected_update(self):
        x=torch.randn(5,17)
        g=torch.randn(5,4)
        p=admission(proposal_size(x,g,False))
        avg=torch.zeros(4,17)
        for i in range(32):
            z=torch.tensor([(i>>j)&1 for j in range(5)],dtype=torch.bool)
            prob=torch.where(z,p,1-p).prod()
            avg+=prob*((g[z]/p[z,None]).T@x[z])
        torch.testing.assert_close(avg,g.T@x)


if __name__=='__main__':
    torch.set_num_threads(3)
    unittest.main()

