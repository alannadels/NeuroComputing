import math
import unittest
import torch
from torch import nn
from torch.nn import functional as F
import ng_continuous as ng
from . import references as ref
from .operators import Sequence, Affine, Mean
from .engine import Batch

torch.set_num_threads(2)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_policy(self):
        a, b = ng.Controller(3), ng.Controller(3)
        draws = []
        for i in range(54):
            size = [17, 33, 64, 128, 256, 1][i % 6]
            for c in (a, b):
                n = c.rows(size)
                self.assertEqual(n, max(1, math.ceil(c.ratio * size)))
                c.observe(0, torch.full((n, 3, 5), (1 + i/50)/n))
                c.finish(n, size)
            self.assertEqual(a.ratio, b.ratio)
            if (i+1) % 9 == 0:
                draws.append(a.ratio)
        self.assertEqual(len(set(draws)), 6)
        self.assertEqual(a.updates, 5)
        self.assertNotEqual(a.mean, .75)

    def test_storage(self):
        for make, layout, x in [
            (lambda: ref.build_vgg8b(3,32,10,.125), ng.vgg, torch.randn(7,3,32,32)),
            (lambda: ref.RecurrentLIF(5,3,8), ng.recurrent, torch.randn(7,6,5))]:
            net = make()
            game = ng.NeuronGames(net, layout(net))
            batch = Batch(game, 3)
            with torch.no_grad():
                out = game.blocks.forward(x, batch)
            self.assertEqual(len(out), 7)
            for item in batch.saved:
                for tensor in item if isinstance(item, tuple) else (item,):
                    if torch.is_tensor(tensor) and tensor.ndim > 1:
                        self.assertEqual(len(tensor), 3)
                        self.assertEqual(tensor.untyped_storage().nbytes(),
                                         tensor.numel()*tensor.element_size())

    def test_snn_reference(self):
        for net, layout, x in [
            (ref.RecurrentLIF(5,3,8), ng.recurrent, torch.randn(7,6,5)),
            (ref.LocalFF(), ng.feedforward, torch.randn(7,6,3))]:
            if layout is ng.recurrent:
                net, x = net.double(), x.double()
            y = torch.arange(7) % 3
            expected = net.local_gradients(x[:4], y[:4])
            grads = [p.grad.clone() for p in net.parameters()]
            net.zero_grad(set_to_none=True)
            game = ng.NeuronGames(net, layout(net), feedback="direct",
                                  controller=ng.Controller(0, fixed=.5))
            out, n = game.gradients(x, y)
            self.assertEqual(n, 4)
            torch.testing.assert_close(out[:n], expected)
            for p, g in zip(net.parameters(), grads):
                torch.testing.assert_close(p.grad, g, atol=1e-6 if x.dtype == torch.float32 else 1e-9, rtol=1e-6)

    def test_cnn_symmetric(self):
        for net, layout in [(ref.build_vgg8b(3,32,10,.125), ng.vgg),
                            (ref.mobile.Mobile(10), ng.mobile)]:
            net = net.double()
            x, y = torch.randn(3,3,32,32,dtype=torch.double), torch.arange(3)
            out = net(x)
            F.cross_entropy(out, y).backward()
            grads = [p.grad.clone() for p in net.parameters()]
            net.zero_grad(set_to_none=True)
            game = ng.NeuronGames(net, layout(net), feedback="symmetric",
                                  controller=ng.Controller(0, fixed=1.))
            actual, n = game.gradients(x, y)
            torch.testing.assert_close(out, actual)
            for p, g in zip(net.parameters(), grads):
                torch.testing.assert_close(p.grad, g, atol=1e-8, rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA reference")
    def test_resnet_prefix(self):
        net = ref.local.build(10)
        reference = ref.local.Local(net, 2)
        game = ng.NeuronGames(net, ng.resnet(net), 2, controller=ng.Controller(2, fixed=.625))
        x, y = torch.randn(16,3,32,32,device="cuda"), torch.arange(16,device="cuda")%10
        logits, n = reference.gradients(x, y, force=10)
        grads = [p.grad.clone() for p in net.parameters()]
        net.zero_grad(set_to_none=True)
        actual, used = game.gradients(x, y)
        self.assertEqual(used, n)
        torch.testing.assert_close(actual, logits)
        for p, g in zip(net.parameters(), grads):
            torch.testing.assert_close(p.grad, g, atol=2e-5, rtol=1e-4)

    def test_kp_and_windows(self):
        for net, layout, x in [
            (ref.RecurrentLIF(5,3,8), ng.recurrent, torch.randn(9,6,5)),
            (ref.LocalFF(), ng.feedforward, torch.randn(9,6,3)),
            (ref.build_vgg8b(3,32,10,.125), ng.vgg, torch.randn(9,3,32,32))]:
            game = ng.NeuronGames(net, layout(net), 4)
            opt = torch.optim.SGD(net.parameters(), lr=.001, momentum=.9)
            delta = [(w - b).detach().clone() for w,b in game.feedback.items()]
            for _ in range(19):
                out, n = game.step(opt, x, torch.arange(9)%3)
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(game.controller.updates, 1)
            for (w,b), d in zip(game.feedback.items(), delta):
                torch.testing.assert_close(w-b, d*(1-game.decay)**19, atol=2e-6, rtol=1e-5)


