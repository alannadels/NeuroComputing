import unittest
import numpy as np
import torch
from .ablations import BoundedBeta, Quadratic


class Policies(unittest.TestCase):
    def test_bounds_and_credit(self):
        for cls in BoundedBeta, Quadratic:
            c = cls(4)
            self.assertEqual(c.rows(128), 96)
            seen = set()
            for i in range(450):
                batch = (31,64,128,256)[i%4]
                n = c.rows(batch)
                self.assertTrue((batch+1)//2 <= n <= batch)
                seen.add(c.ratio)
                old = c.ratio
                for j in range(3):
                    c.observe(j, torch.ones(n,3,4)*(1+(.01*i*(j+1)))/n)
                c.finish(n,batch)
                if (i+1)%9:
                    self.assertEqual(old,c.ratio)
            self.assertEqual(c.updates,49)
            self.assertGreater(len(seen),3)
            if cls is Quadratic:
                self.assertFalse(np.allclose(c.weights[0],c.weights[1]))

    def test_maximum(self):
        c = Quadratic(42)
        for slope, curvature in ((1,-1),(1,1),(-1,1),(-5,-1),(.7,0)):
            c.weights = np.array([[0.,slope,curvature]])
            def utility(r):
                z = (r-.75)*4
                return z*slope+z*z*curvature-c.price*r
            self.assertGreaterEqual(utility(c.optimum())+1e-10,
                                    utility(np.linspace(.5,1,10001)).max())

