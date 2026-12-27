import unittest
import torch
import numpy as np
from .h1a import PredictiveKP as LocalKP, probability, pair_stats, Evidence, INTERVAL
from .emergent_trial import ref
from ng_v1_frozen.lab_policy import Learning

def setup():
    torch.manual_seed(7)
    net=ref.build_vgg8b(3,32,10)
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
    return net,opt

class Check(unittest.TestCase):
    def setUp(self):
        self.x=torch.randn(8,3,32,32)
        self.y=torch.arange(8)
        self.net,opt=setup()
        self.rule=LocalKP(self.net,opt,7)
    def test_rule(self):
        self.assertEqual(probability(32,0,1),0.)
        self.assertEqual(probability(32,1,0),1.)
        self.assertEqual(probability(32,0,0),0.)
        p=probability(32,.1,10)
        self.assertAlmostEqual(p,.32/1.32)
        self.assertAlmostEqual(p,probability(32,10,1000))
        self.assertGreater(p,probability(8,.1,10))
        self.assertGreater(p,probability(32,.1,20))
    def test_pair_stats(self):
        x=torch.tensor([1.,1.,-1.,-1.])
        y=torch.tensor([1.,-1.,1.,-1.])
        torch.testing.assert_close(pair_stats(x,y,4,4),torch.tensor([0.,4.]))
        torch.testing.assert_close(pair_stats(x+2,y+2,4,4),torch.tensor([4.,4.]))
        self.assertLess(pair_stats(x,-x,1,1)[0],0.)
    def test_reentry(self):
        g=Evidence()
        g.record(np.array([-1.,2.]))
        self.assertEqual(g.demand(32),0)
        g.record(None)
        self.assertGreater(g.demand(32),0)
        g.record(np.array([20.,3.]))
        self.assertGreater(g.demand(32),0)
    def test_causal(self):
        for _ in range(2):
            self.rule.train_step(self.x,self.y)
        np.testing.assert_equal(np.array(self.rule.probabilities),np.ones((2,7)))
        expected=[probability(8,*g.moments) for g in self.rule.groups]
        self.rule.train_step(self.x,self.y)
        np.testing.assert_allclose(self.rule.probabilities[-1],expected)
    def test_equal_full(self):
        net,opt=setup()
        baseline=Learning(net,"vgg",7,dict(mode="current",init="independent",reward="power",shared=0,scale=False,decay=.0001),opt,[[8]*7]*2)
        for _ in range(2):
            self.rule.cache[8]=np.ones(7)
            torch.testing.assert_close(self.rule.train_step(self.x,self.y),baseline.step(self.x,self.y))
            for w,v in zip(self.net.parameters(),net.parameters()):
                torch.testing.assert_close(w,v)
            for w,t in zip(self.rule.feedback.values(),baseline.rule.feedback.values()):
                torch.testing.assert_close(w,t)
    def test_zero(self):
        self.rule.cache[8]=np.zeros(7)
        net,_=setup()
        net.train()
        torch.testing.assert_close(self.rule.train_step(self.x,self.y),net(self.x))
        for w,v in zip(self.net.parameters(),net.parameters()):
            torch.testing.assert_close(w,v)
        self.rule.cache[8]=np.ones(7)
        self.rule.train_step(self.x,self.y)
        self.assertTrue(all(w.grad is not None for w in self.net.parameters()))
    def test_one_and_cut(self):
        class Fake:
            def random(self,n):
                return np.arange(n)/n
        self.rule.draw=Fake()
        self.rule.cache[8]=np.array([0,0,.1,.1,0,.4,.1])
        net,_=setup()
        net.train()
        torch.testing.assert_close(self.rule.train_step(self.x,self.y),net(self.x))
        self.assertEqual(self.rule.sizes,[0,0,1,1,1,4,4])
        self.assertTrue(all(np.isfinite(self.rule.probabilities[0])))
        self.assertIsNone(self.rule.sites[1].layer.weight.grad)
        self.assertIsNotNone(self.rule.sites[2].layer.weight.grad)
        self.rule.train_step(self.x,self.y)
        self.assertTrue(all(torch.isfinite(w).all() for w in self.net.parameters()))
    def test_short_and_nesting(self):
        for _ in range(4):
            self.rule.train_step(self.x,self.y)
        self.assertEqual(len(self.rule.records),1)
        self.assertTrue(np.isfinite(self.rule.records).all())
        self.assertTrue(np.array_equal(np.maximum.accumulate(self.rule.requested,axis=1),self.rule.ledger))

if __name__=='__main__':
    torch.set_num_threads(3)
    unittest.main()

