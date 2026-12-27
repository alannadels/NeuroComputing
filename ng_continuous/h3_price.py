"""GPU cost sharing at the classifier-to-trunk boundary.

For the active interval fit C(k)=a+b*k+d*k**2 joules/step. Divide the
variable cost b*k+d*k**2 equally among the k exchangeable participants.
This is also the average marginal price E[C'(u)] for u uniform on [0,k].
Normalize by the full-load share b+d*B. Freeze the price at the expected
unpriced H3 demand, before drawing any uniforms. No online state or budget.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def fit(windows, batch):
    # Neither the empty branch nor fixed KP executes the active H3 pipeline.
    active = [w for w in windows if isinstance(w['k'],int) and w['k']>0]
    x = np.array([w['k'] for w in active],dtype=float)
    y = np.array([w['joules'] for w in active])
    if len(set(x)) < 3 or max(x) != batch or min(y) <= 0:
        raise ValueError('incomplete energy calibration')
    a,b,d = np.polynomial.polynomial.polyfit(x,y,2)
    if not (np.isfinite([a,b,d]).all() and min(b,b+2*d*batch)>0):
        raise ValueError('nonmonotone fitted energy cost')
    gamma = -batch*d/(b+batch*d)
    residual = y-(a+b*x+d*x*x)
    return dict(intercept_J=a,linear_J=b,quadratic_J=d,gamma=gamma,
                rmse_J=np.sqrt(np.mean(residual**2)),observations=len(active))


def calibrate(source, target):
    data = json.loads(source.read_text())
    windows = data['windows']
    mid = len(windows)//2
    fits = [fit(w,data['batch']) for w in (windows,windows[:mid],windows[mid:])]
    if not all(f['gamma']>0 for f in fits):
        raise ValueError('cost curvature not supported by both profiling orders')
    result = dict(batch=data['batch'],gpu='RTX 5080',profile_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  fit=fits[0],ascending=fits[1],descending=fits[2],
                  rule='1 + gamma * (1 - mean(p_h3)); normalize the variable cost per row at full load',
                  tail='apply the same dimensionless utilization curve to the 8-row tail')
    with target.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    return result


def load_price(path):
    source = Path(path).with_name('profile.json')
    result = json.loads(Path(path).read_text())
    if result['batch']!=32 or hashlib.sha256(source.read_bytes()).hexdigest()!=result['profile_sha256']:
        raise ValueError('mismatched profile')
    gamma = float(result['fit']['gamma'])
    if not 0 < gamma < 1:
        raise ValueError('invalid elasticity')
    return gamma


def admission(score,gamma):
    """A single reprice at the batch's revealed demand. Keep pre-clip bids."""
    high = score.amax()
    relative = score / torch.where(high>0,high,torch.ones_like(high))
    scale = relative.pow(3).mean().pow(1./3)
    bid = relative / torch.where(scale>0,scale,torch.ones_like(scale))
    demand = bid.clamp_max(1.).mean()
    price = 1. + gamma*(1. - demand)
    return (bid/price.sqrt()).clamp_max_(1.)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    print(calibrate(root/'profile.json',root/'price.json'))

