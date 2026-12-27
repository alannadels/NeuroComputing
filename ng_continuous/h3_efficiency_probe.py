"""Offline comparison on frozen KP states. No parameter or checkpoint updates."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

from ng_v1_frozen.cifar10_four import ref
from .h2_energy import load_data
from .h2 import proposal_size
from .h2_shared import WholeBatch
from .h3_ablation_game import MatrixGame
from .h3_power import power_admission
from .h3_price import admission,load_price


def inclusion(r,k):
    """Capped proportional probabilities summing to k, without a score floor."""
    if not 0 < k <= len(r) or not np.isfinite(r).all() or min(r)<0:
        raise ValueError('invalid sample or scores')
    p = np.zeros(len(r),float)
    pos = r>0
    if pos.sum()<=k:
        p[pos] = 1
        if (~pos).any():
            p[~pos] = (k-pos.sum())/(~pos).sum()
        return p
    active = pos.copy()
    room = k
    while room:
        tentative = r[active]*(room/r[active].sum())
        if max(tentative)<=1:
            p[active]=tentative
            break
        chosen = np.flatnonzero(active)[tentative>1]
        p[chosen] = 1
        active[chosen] = False
        room -= len(chosen)
    assert abs(p.sum()-k)<1.e-9 and np.all((0<=p)&(p<=1))
    return p


def systematic(p,order,u):
    """Randomly permute then hit cumulative probability intervals one unit apart."""
    k = int(round(p.sum()))
    cdf = np.cumsum(p[order])
    cdf[-1] = k
    take = order[np.searchsorted(cdf,np.arange(k)+u,side='right')]
    assert len(np.unique(take))==k and min(p[take])>0
    return np.sort(take)


def test_sampler():
    rng = np.random.default_rng(431)
    for r in (np.zeros(32), np.eye(32)[0], np.ones(32), np.arange(32,dtype=float)**3):
        p = inclusion(r,13)
        counts = np.zeros(32)
        order = rng.permutation(32)
        for j in range(4096):
            counts[systematic(p,order,(j+.5)/4096)] += 1
        assert np.max(abs(counts/4096-p))<=1/4096+1e-9


def cat(gs):
    return torch.cat([w.reshape(-1) for w in gs])


def frozen(root,data,state):
    torch.manual_seed(7)
    rng = np.random.default_rng(4281)
    net = ref.build_vgg8b(3,32,10).cuda().train()
    game = MatrixGame(net,7,'dense_kp')
    if state!='initial':
        path = root/('s7_'+state)
        net.load_state_dict(torch.load(path/'final.pt',map_location='cpu',weights_only=True))
        saved = torch.load(path/'learning_state.pt',map_location='cpu',weights_only=True)
        for name,w in net.named_parameters():
            if w in game.feedback:
                game.feedback[w].copy_(saved['feedback'][name])
    gamma = load_price(root/'price.json')
    weights = [c.layer.weight for c,b,pool in game.groups]
    buffers = [(w,w.clone()) for w in net.buffers()]
    original = [w.clone() for w in net.parameters()]
    result = []
    for idx in range(len(data)//2):
        x,y = data[idx*2]
        px,py = data[idx*2+1]
        # BP is an offline measuring instrument on a disjoint training batch.
        # It is never passed to the sampler or to a parameter update.
        probe = cat(torch.autograd.grad(F.cross_entropy(net(px),py),weights))
        with torch.no_grad():
            n = len(x)
            b = WholeBatch(game,n)
            z = game.encode(b,x)
            m = b.error = (z.softmax(1)-F.one_hot(y,10))/n
            for op in reversed(game.head):
                if op is game.head[1]:
                    features = b.saved[-1]
                m = op.learn(m,b)
            score = proposal_size(features,m,False)
            h3 = power_admission(score,3).double().cpu().numpy()
            price = admission(score,gamma).double().cpu().numpy()
            assert np.all(price<=h3)
            fixed = np.full(n,13/n)
            pps = inclusion(score.double().cpu().numpy(),13)
            def compute(ids,p):
                k = len(ids)
                if k==0:
                    return torch.zeros_like(probe)
                ids_gpu = torch.as_tensor(ids,dtype=torch.long,device='cuda')
                sub = WholeBatch(game,k)
                sub.saved = list(b.saved)
                scale = torch.as_tensor(p[ids],device='cuda',dtype=m.dtype)
                message = m.index_select(0,ids_gpu)/scale[:,None,None,None]
                game.decode(sub,message,ids_gpu,n)
                assert not sub.saved
                return cat([w.grad for w in weights])
            dense = compute(np.arange(n),np.ones(n))
            def metrics(name,draw,g,rows,expected):
                num = torch.stack([g.norm(),dense.norm(),probe.norm(),g@dense,g@probe,
                                   (g-dense).square().sum()]).double().cpu().numpy()
                ng,nd,npb,gd,gp,diff = num
                if not (np.isfinite(num).all() and nd>0 and npb>0):
                    raise FloatingPointError((state,idx,name,num))
                result.append(dict(state=state,batch=idx,draw=draw,method=name,rows=rows,expected=expected,
                    cosine_dense=gd/max(ng*nd,1e-35),relative_squared_error=diff/nd**2,
                    cosine_probe=gp/max(ng*npb,1e-35),probe_dot=gp))
            metrics('dense',0,dense,n,n)
            for draw in range(4):
                order = rng.permutation(n)
                u = rng.random()
                rand = rng.random(n)
                for name,p,ids in [('uniform13',fixed,systematic(fixed,order,u)),
                                   ('weighted13',pps,systematic(pps,order,u)),
                                   ('H3',h3,np.flatnonzero(rand<h3)),
                                   ('priced',price,np.flatnonzero(rand<price))]:
                    metrics(name,draw,compute(ids,p),len(ids),float(p.sum()))
            for w,old in buffers:
                w.copy_(old)
    assert all(torch.equal(w,v) for w,v in zip(net.parameters(),original))
    return result


def save(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    test_sampler()
    data = load_data()
    summary,records = [],[]
    for state in ('initial','fixed_fast','fast','priced','h3_kp'):
        group = frozen(root,data,state)
        records.extend(group)
        for name in ('dense','uniform13','weighted13','H3','priced'):
            rows = [z for z in group if z['method']==name]
            summary.append(dict(state=state,method=name,batches=len(data)//2,
                **{k:float(np.mean([z[k] for z in rows])) for k in
                   ['rows','expected','cosine_dense','relative_squared_error','cosine_probe','probe_dot']}))
        print(state,[(r['method'],round(r['expected'],3),round(r['cosine_dense'],3),round(r['cosine_probe'],4))
                     for r in summary[-5:]],flush=True)
        save(root/'frozen_raw.csv',records)
        save(root/'frozen.csv',summary)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    main(Path(sys.argv[1]))

