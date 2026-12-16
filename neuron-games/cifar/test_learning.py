import unittest
from unittest.mock import patch

import torch

from neuron_games.learning import NeuronGames
from neuron_games.model import build_vgg8b


class LocalUpdates(unittest.TestCase):
    def test_update_sizes(self):
        torch.manual_seed(1)
        net = build_vgg8b(3, 32, 10, width=.03125)
        rule = NeuronGames(net, seed=1)
        opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9)
        x, y = torch.randn(128, 3, 32, 32), torch.randint(10, (128,))
        for size in (64, 96, 128):
            with patch.object(rule.budget, "choose", return_value=size):
                before = net[-1].weight.detach().clone()
                feedback = rule.feedback[26].clone()
                logits, n = rule.step(opt, x, y)
                self.assertFalse(logits.requires_grad)
                self.assertEqual(n, size)
                error = logits[:n].softmax(1) - torch.nn.functional.one_hot(y[:n], 10)
                torch.testing.assert_close(net[-1].bias.grad, error.mean(0))
                delta = net[-1].weight - (1-rule.decay)*before
                torch.testing.assert_close(rule.feedback[26], (1-rule.decay)*feedback + delta)

    def test_online_learning(self):
        net = build_vgg8b(3, 32, 100, width=.03125)
        rule = NeuronGames(net, seed=1)
        opt = torch.optim.SGD(net.parameters(), lr=.01)
        start = rule.budget.values.copy()
        for _ in range(19):
            rule.step(opt, torch.randn(128, 3, 32, 32), torch.randint(100, (128,)))
        self.assertTrue((rule.budget.values != start).any())
