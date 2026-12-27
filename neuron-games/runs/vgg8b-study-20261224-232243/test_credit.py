import unittest
from unittest.mock import patch
import torch
from . import references as ref
from .credit import LocalGame, ARMS, similarity, unit, CreditExperiment
from .matched import Replay
from .cifar10_four import macs


class CreditTests(unittest.TestCase):
    def test_similarity(self):
        x = torch.randn(8,20,dtype=torch.double,requires_grad=True)
        ids = torch.arange(8)%3
        target = (ids[:,None]==ids[None,:]).double()
        z = unit(x-x.mean(1,keepdim=True))
        loss = (z@z.T-target).square().sum()/(2*len(x)**2)
        torch.testing.assert_close(similarity(x,target),torch.autograd.grad(loss,x)[0])

    def test_credit(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.randn(16,3,32,32,device=device)
        y = torch.arange(16,device=device)%10
        for arm in ARMS:
            net = ref.build_vgg8b(3,32,10,1. if device=="cuda" else .125).to(device)
            experiment = CreditExperiment(arm,[10]*20)
            game = experiment.build(net,4)
            if device=="cuda":
                f, first = macs(net)
                net.train()
            state = {k:v.clone() for k,v in net.named_buffers()}
            with torch.no_grad():
                expected = net(x)
            stats = [v.clone() for v in net.buffers()]
            for k,v in net.named_buffers():
                v.copy_(state[k])
            opt = torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
            with patch.object(torch.nn.grad,"conv2d_input",wraps=torch.nn.grad.conv2d_input) as feedback:
                out,n = game.step(opt,x,y)
                self.assertEqual(feedback.call_count,3 if arm=="E_hybrid" else 0)
            self.assertEqual(n,10)
            self.assertEqual(len(game.feedback),5 if arm=="E_hybrid" else 0)
            torch.testing.assert_close(out,expected,atol=0,rtol=0)
            for a,b in zip(net.buffers(),stats):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.norm().item(),0.)
            if device=="cuda":
                self.assertEqual(game.credit.omitted, n*(603979776 if arm=="E_hybrid" else f-first))
            for _ in range(18):
                out,n = game.step(opt,x,y)
                self.assertTrue(torch.isfinite(out).all())
            if arm=="G_adaptive":
                self.assertEqual(game.controller.updates,1)

