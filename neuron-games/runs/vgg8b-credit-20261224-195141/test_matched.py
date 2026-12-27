import copy
import unittest
import torch
from torch.nn import functional as F
from . import references as ref
from .matched import Control, Replay, Pair, CappedBeta, dense_mmac


class TestControls(unittest.TestCase):
    def test_steps(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        x = torch.randn(8,3,32,32,dtype=torch.double)
        y = torch.arange(8)
        for mode in ("small","masked","symmetric"):
            net = ref.build_vgg8b(3,32,10,.125).double()
            other = copy.deepcopy(net)
            opts = [torch.optim.SGD(m.parameters(),lr=.1,momentum=.9) for m in (net,other)]
            sizes = [8,8] if mode=="symmetric" else [5,7]
            game = Pair(mode,sizes).build(net,4)
            for n in sizes:
                logits,k = game.step(opts[0],x,y)
                opts[1].zero_grad(set_to_none=True)
                out = other(x[:n] if mode=="small" else x)
                F.cross_entropy(out[:n],y[:n]).backward()
                with torch.no_grad():
                    for m in list(other)[1:]:
                        if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)):
                            m.weight.mul_(.9999)
                opts[1].step()
                self.assertEqual(k,n)
                torch.testing.assert_close(logits,out)
                for a,b in zip(net.parameters(),other.parameters()):
                    torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-7)
            self.assertEqual(game.ctrl.index,2)

    def test_cap(self):
        c = CappedBeta(4)
        for i in range(900):
            n = c.rows(128)
            self.assertTrue(64<=n<=96)
            c.observe(0,torch.ones(n,2,3)/n)
            c.finish(n,128)
        self.assertEqual(c.updates,99)
        for mode, macs in (("kp",195),("symmetric",195),("small",145),("masked",290)):
            self.assertAlmostEqual(dense_mmac(mode,100,10,.5)*1e6,macs)

