import unittest
import torch
from .sweep import WarmAllocation, summarize
from .nested import Allocation


class TestSweep(unittest.TestCase):
    def test_warm_transition(self):
        c = WarmAllocation([80]*36,4,[1]*8,9,.75)
        for i in range(36):
            n = c.rows(128)
            if i<9:
                self.assertEqual(c.sizes,(80,)*8)
            else:
                self.assertTrue(60<=min(c.sizes)<=80)
            for site in reversed(range(6)):
                c.observe(site,torch.ones(c.sizes[site],2,2,2))
            c.finish(n,128)
        self.assertEqual(c.policy.updates,2)

    def test_baseline(self):
        a = Allocation("F_learned",[84]*36,4,[1]*8)
        b = WarmAllocation([84]*36,4,[1]*8,0,.375)
        for _ in range(36):
            for c in (a,b):
                n = c.rows(128)
                for site in reversed(range(6)):
                    c.observe(site,torch.ones(c.sizes[site],2,2,2))
                c.finish(n,128)
            self.assertEqual(a.sizes,b.sizes)

    def test_cost(self):
        rows=[dict(validation=v,train_energy_j=500,mmac=100,sizes=[80],
                   train_peak_mem_mib=20,seconds=2) for v in (.6,.92,.93,.91,.93)]
        self.assertIsNone(summarize(rows[:3])["hit_epoch"])
        self.assertEqual(summarize(rows)["hit_epoch"],4)
        self.assertEqual(summarize(rows)["kj"],2)

