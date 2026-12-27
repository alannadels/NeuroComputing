import unittest
from unittest.mock import patch
import torch
import numpy as np
from . import references as ref
from . import NeuronGames,vgg
from .engine import Batch
from .matched import Replay
from .nested import Nested, Allocation, layer_costs, isotonic


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = ref.build_vgg8b(3,32,10).to(self.device)
        self.x = torch.randn(16,3,32,32,device=self.device)
        self.y = torch.arange(16,device=self.device)%10

    def test_equal(self):
        base = NeuronGames(self.net,vgg(self.net),4,controller=Replay([12]))
        pair = Nested("A",[12])
        pair.build(self.net,4)
        logits,n = base.gradients(self.x,self.y)
        grads = [p.grad.clone() for p in self.net.parameters()]
        self.net.zero_grad(set_to_none=True)
        actual,used = pair.game.gradients(self.x,self.y)
        torch.testing.assert_close(logits,actual)
        for p,g in zip(self.net.parameters(),grads):
            torch.testing.assert_close(p.grad,g,atol=3e-5,rtol=.001)
        row = {}
        pair.accounting(row,16,1)
        f = layer_costs(self.net)
        self.assertEqual(row["mmac"],(sum(f)+.75*(2*sum(f)-f[0]))/1e6)

    def test_float32(self):
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            self.compare_dense(True)

    def test_nested_feedback(self):
        self.compare_dense(False)

    def compare_dense(self,strict):
        # Independent dense reference sends all available rows before truncating
        # and normalizing, unlike the optimized path.
        profile = [4,5,6,7,8,9,12,12]
        pair = Nested("ref",[12],[profile])
        pair.build(self.net,4)
        fn = torch.nn.grad.conv2d_input
        messages = []
        def record(shape,weight,signal,*args):
            messages.append(len(signal))
            return fn(shape,weight,signal,*args)
        with patch.object(torch.nn.grad,"conv2d_input",record):
            logits,_ = pair.game.gradients(self.x,self.y)
        self.assertEqual(messages,[8,7,6,5,4])
        grads = [p.grad.clone() for p in self.net.parameters()]
        self.net.zero_grad(set_to_none=True)
        other = Nested("ref",[12],[profile])
        other.build(self.net,4)
        game = other.game
        game.controller.rows(16)
        batch = Batch(game,12)
        with torch.no_grad():
            actual = game.blocks.forward(self.x,batch)
            torch.testing.assert_close(actual,logits)
            sig = (actual[:12].softmax(1)-torch.nn.functional.one_hot(self.y[:12],10))/12
            from .operators import Affine
            for op in reversed(game.blocks.ops):
                if isinstance(op,Affine):
                    pre = batch.saved[-1]
                    self.assertEqual(len(pre),profile[op.index])
                    self.assertEqual(pre.untyped_storage().nbytes(),pre.numel()*pre.element_size())
                    full = Affine(op.layer,first=op.index==0).learn(sig,batch)
                    if op.index:
                        k = profile[op.index-1]
                        sig = full[:k]*(len(full)/k)
                        batch.n = k
                else:
                    sig = op.learn(sig,batch)
        errors, cosines = [], []
        for p,g in zip(self.net.parameters(),grads):
            a,b = p.grad.flatten().double(),g.flatten().double()
            errors.append(float((a-b).norm()/a.norm()))
            cosines.append(float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
        print("strict",strict,"max relative L2",max(errors),"min cosine",min(cosines))
        self.assertLess(max(errors),1e-4 if strict else .003)
        self.assertGreater(min(cosines),.99999)

    def test_replay(self):
        top = [12]*27
        opt = torch.optim.SGD(self.net.parameters(),lr=.01,momentum=.9)
        pair = Nested("F_learned",top)
        pair.build(self.net,4)
        for i in range(27):
            logits,n = pair.step(opt,self.x,self.y)
            self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(pair.ctrl.policy.updates,2)
        self.assertEqual(len(pair.ctrl.policy.previous),6)
        self.assertFalse(np.all(pair.ctrl.policy.theta==0))
        sym = Nested("G_symmetric",top,pair.ctrl.log)
        sym.build(self.net,4)
        for i in range(27):
            sym.step(opt,self.x,self.y)
        self.assertEqual(sym.ctrl.log,pair.ctrl.log)
        self.assertTrue(all(w is b for w,b in sym.game.feedback.items()))
        np.testing.assert_allclose(isotonic([.5,.1,.7,.3]),[.3,.3,.5,.5])

