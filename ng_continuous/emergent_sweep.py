"""Paired validation-only price screen. Only the selected fresh trial reads test data."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch,pynvml
from .emergent_trial import train,tag,save,report,verify,digest

PRICES=(2,4,8,16)
BP=Path('neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp')
FIELDS=('kj','pmac','mib')
def read(q):
    return json.loads(q.read_text(encoding='utf-8-sig'))
def rows(p):
    return [json.loads(q) for q in (p/'epochs.jsonl').read_text().splitlines()]

def check(p,epochs):
    assert read(p/'config.json')['initial']==read(BP/'config.json')['initial']
    h=rows(p)
    assert len(h)==epochs
    assert all(x['order']==y['order'] and x['lr']==y['lr'] and x['steps']==1407 for x,y in zip(h,rows(BP)))
    return h

def winner(pool):
    feasible=[r for r in pool if not r['misses']]
    return min(feasible,key=lambda r:(-r['validation'],r['kj'],r['price'])) if feasible else None

def main(root,wait=None,only=None):
    verify()
    target=rows(BP)[4]
    root.mkdir(exist_ok=True,parents=True)
    limits={k:target[k] for k in FIELDS}
    plan=dict(prices=list(PRICES),horizon=50,epochs=5,seed=7,batch=32,limits=limits,
        selection='Max mean validation on epochs 3 to 5 below all three limits, ties by energy then price',
        hashes={k:digest(Path(__file__).with_name(k+'.py')) for k in ('emergent','emergent_trial','emergent_sweep','kp_clocks')})
    if (root/'protocol.json').exists():
        assert plan==read(root/'protocol.json')
    save(root/'protocol.json',plan)
    if wait:
        stop=time.monotonic()+700
        while not (Path(wait)/'b32_s7_local_kp'/'result.json').exists():
            if time.monotonic()>stop:
                raise TimeoutError('Original experiment unfinished')
            time.sleep(3)
        time.sleep(5)
    screen=root/'screen'
    pool=[]
    for v in PRICES:
        name=f"price{v}"
        p=screen/tag(name,32,7)
        if not (p/'result.json').exists():
            print('START screen',v,flush=True)
            train(screen,name,32,7,5,50,False,v)
        assert read(p/'result.json')['test'] is None
        h=check(p,5)
        z=h[-1]
        item=dict(price=v,validation=sum(q['val'] for q in h[2:])/3,work=np.mean([q['work'] for q in h]),
                  misses=[k for k in FIELDS if z[k]>=limits[k]],**{k:z[k] for k in FIELDS})
        pool.append(item)
        report(screen)
        print('RESULT screen',item,flush=True)
    pick=winner(pool)
    if only is not None:
        assert pick is None
        pick=next(q for q in pool if q['price']==only)
    save(root/'selection.json',dict(candidates=pool,winner=pick,user_override=only))
    if pick is None:
        print('NO FEASIBLE SETTING',flush=True)
        return
    v=pick['price']
    name=f"price{v}"
    print('START fresh confirmation',v,flush=True)
    d=root/'confirm'
    p=d/tag(name,32,7)
    if not (p/'result.json').exists():
        train(d,name,32,7,50,50,True,v)
    check(p,50)
    report(d)
    r=read(p/'result.json')
    print('RESULT confirmation',v,r['test'],r['final'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)==3 else None,
             int(sys.argv[3]) if len(sys.argv)==4 and sys.argv[2]=='--override' else None)
    finally:
        pynvml.nvmlShutdown()

