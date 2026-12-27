import unittest
import torch
import numpy as np
from .emergent import LocalKP,probability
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
        self.rule=LocalKP(self.net,opt,7,949364736)
    def test_rule(self):
        self.assertLess(probability(32,1,1,1,1),probability(32,4,1,1,1))
        self.assertLess(probability(32,1,1,2,1),probability(32,1,1,1,1))
        self.assertEqual(probability(32,32,1,1,1),1)
        self.assertEqual(probability(32,1,1,1,1),np.sqrt(1/32))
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
        self.assertTrue(all(np.isfinite(self.rule.records[0])))
        self.assertIsNone(self.rule.sites[1].layer.weight.grad)
        self.assertIsNotNone(self.rule.sites[2].layer.weight.grad)
        self.rule.train_step(self.x,self.y)
        self.assertTrue(all(torch.isfinite(w).all() for w in self.net.parameters()))
    def test_short_and_nesting(self):
        for _ in range(4):
            self.rule.train_step(self.x,self.y)
        self.assertTrue(np.array_equal(np.maximum.accumulate(self.rule.requested,axis=1),self.rule.ledger))

if __name__=='__main__':
    torch.set_num_threads(3)
    unittest.main()

