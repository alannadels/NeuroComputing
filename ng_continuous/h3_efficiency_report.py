"""Audit and compare the fresh H3 execution and pricing trials, on CPU."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

TITLES = {
    'fixed_kp':'Fixed KP', 'fixed_fast':'Fixed KP + graph', 'h3_kp':'Original H3',
    'fast':'H3 + graph', 'priced':'H3 + graph + pricing',
}
TARGETS = (85,88,90,91,92,93)
PAIRS = [('priced','fixed_fast'),('priced','fixed_kp'),('priced','fast'),
         ('fast','h3_kp'),('fixed_fast','fixed_kp'),('fast','fixed_fast')]
SIZES = np.r_[np.full(1406,32),8]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def validate(path):
    cfg = read(path/'config.json')
    out = read(path/'result.json')
    arm,seed = cfg['arm'],cfg['seed']
    assert path.name==f's{seed}_{arm}' and arm in TITLES
    assert cfg==out['config'] and cfg['mode']=='kp' and cfg['full_classifier']
    assert cfg['batch']==32 and cfg['epochs']==50 and cfg['decay']==.0001
    for key,sha in cfg['source'].items():
        assert digest(Path(__file__).with_name(key+'.py')).upper()==sha.upper(),key
    if arm=='priced':
        assert cfg['price']==read(path.parent/'price.json')
        assert cfg['price']['profile_sha256']==digest(path.parent/'profile.json')
    fb = read(path/'feedback_check.json')
    assert len(fb)==7 and max(r['residual'] for r in fb.values())<1e-4
    sched = np.load(path/'schedule.npy',allow_pickle=False).reshape(50,1407)
    assert np.issubdtype(sched.dtype,np.integer)
    assert np.all((sched>=0)&(sched<=SIZES))
    if arm.startswith('fixed'):
        assert np.all(sched==(13*SIZES+16)//32)
    hist = [json.loads(line) for line in (path/'epochs.jsonl').read_text().splitlines()]
    assert len(hist)==50 and hist[-1]==out['final']
    cumulative = 0
    for i,(h,s) in enumerate(zip(hist,sched)):
        assert h['epoch']==i+1 and h['steps']==len(s)
        assert 0<h['val']<=1 and h['mib']>0 and h['selected']==s.sum()
        assert h['min_k']==s.min() and h['max_k']==s.max()
        assert h['zero']==(s==0).sum() and h['one']==(s==1).sum()
        assert h['participation']==float(s.sum())/45000
        assert math.isclose(h['lr'],.05*(1+math.cos(math.pi*i/50)))
        if i>=2:
            assert abs(h['rolling']-statistics.mean(t['val'] for t in hist[i-2:i+1]))<1e-10
        for k in ('kj','sec'):
            assert h[k]>(hist[i-1][k] if i else 0)
        selected = int(s.sum())
        overhead = 2048*selected
        if not arm.startswith('fixed'):
            overhead += 4099*45000
        if arm=='priced':
            overhead += 3*45000+6*1407
        assert h['extra_macs']==overhead
        cumulative += (949364736+4214784)*45000+1890975744*selected+overhead
        assert abs(h['pmac']-cumulative/1e15)<1e-10
    f=hist[-1]
    summary=dict(seed=seed,arm=arm,test_pct=100*out['test'],last3_val_pct=100*f['rolling'],
                 kj=f['kj'],pmac=f['pmac'],mib=f['mib'],seconds=f['sec'],watts=1000*f['kj']/f['sec'],
                 participation_pct=sched.sum()/22500,zeros=int((sched==0).sum()),ones=int((sched==1).sum()),
                 initial=cfg['initial'],checkpoint=digest(path/'final.pt'))
    return summary,hist


def hit(hist,t):
    return next((r for r in hist[2:] if r['rolling']>=t/100.-1.e-10),None)


def report(root):
    runs = {}
    for result in sorted(root.glob('s*_*/result.json')):
        row,hist = validate(result.parent)
        runs[row['seed'],row['arm']] = (row,hist)
    seeds = sorted({s for s,a in runs})
    targets,stages,pairs,summaries = [],[],[],[]
    body = ['# H3 energy and fixed KP','',
     'VGG8B on CIFAR-10, batch 32, 50 epochs per completed run. Each pair uses the same initialization, shuffled image order and learning rates. The classifier and numerical forward pass stay dense. All arms use KP.','',
     '## Completed training runs','',
     '| Seed | Method | Test % | Last 3 val % | kJ | PMAC | Peak MiB | Seconds | W | Conv % |',
     '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in seeds:
        match = None
        for name in TITLES:
            if (s,name) not in runs:
                continue
            r,h = runs[s,name]
            chk = (r['initial'],[(v['order'],v['lr']) for v in h])
            if match is not None:
                assert match==chk
            match = chk
            summaries.append(r)
            data = [r[k] for k in ('test_pct','last3_val_pct','kj','pmac','mib','seconds','watts','participation_pct')]
            body.append(f'| {s} | {TITLES[name]} | '+' | '.join(f'{v:.3f}' if i==3 else f'{v:.2f}' for i,v in enumerate(data))+' |')
            for t in TARGETS:
                v = hit(h,t)
                targets.append(dict(seed=s,arm=name,target_pct=t,epoch=v['epoch'] if v else None,
                              kj=v['kj'] if v else None,seconds=v['sec'] if v else None))
            for j in range(0,50,10):
                m = h[j+9]
                stages.append(dict(seed=s,arm=name,start=j+1,end=j+10,
                    participation_pct=statistics.mean(z['participation'] for z in h[j:j+10])*100,
                    end_rolling_pct=m['rolling']*100,kj=m['kj']-(h[j-1]['kj'] if j else 0),
                    seconds=m['sec']-(h[j-1]['sec'] if j else 0)))
        for name,other in PAIRS:
            if (s,name) not in runs or (s,other) not in runs:
                continue
            a,x = runs[s,name]
            b,y = runs[s,other]
            pairs.append(dict(seed=s,arm=name,control=other,test_pp=a['test_pct']-b['test_pct'],
                  last3_pp=a['last3_val_pct']-b['last3_val_pct'],kj=a['kj']-b['kj'],
                  pmac=a['pmac']-b['pmac'],mib=a['mib']-b['mib'],seconds=a['seconds']-b['seconds'],
                  accuracy_and_energy=a['test_pct']>=b['test_pct'] and a['kj']<b['kj']))
    body += ['', '## Paired changes','',
        'Each row subtracts the control named in the third column. Positive test points and negative resource changes favor the first method.','',
        '| Seed | Method | Control | Test points | kJ | PMAC | MiB | Seconds |',
        '|---:|---|---|---:|---:|---:|---:|---:|']
    for p in pairs:
        body.append(f"| {p['seed']} | {TITLES[p['arm']]} | {TITLES[p['control']]} | "+
            ' | '.join(f'{p[k]:+.3f}' for k in ('test_pp','kj','pmac','mib','seconds'))+' |')
    body += ['','## Training energy to validation accuracy','',
        'The entries give the first epoch and cumulative training kJ at which the trailing three-epoch validation mean reached each target. A dash marks an unreached target. The test set was scored only after 50 epochs.','',
        '| Seed | Method | '+' | '.join(str(t)+'%' for t in TARGETS)+' |',
        '|---:|---|'+'---:|'*len(TARGETS)]
    for r in summaries:
        row=[t for t in targets if (t['seed'],t['arm'])==(r['seed'],r['arm'])]
        body.append(f"| {r['seed']} | {TITLES[r['arm']]} | "+
           ' | '.join(f"{z['epoch']} / {z['kj']:.2f}" if z['epoch'] else '—' for z in row)+' |')
    body += ['','## Interpretation','',
     'The primary comparison is H3 with graph and pricing versus fixed KP with the same classifier graph. The other arms separate the effect of pricing from the execution change. Energy integrates sampled RTX 5080 board power during training. Setup, profiling and evaluation are excluded. Peak memory is allocated PyTorch memory. PMAC is the estimated operation count using the earlier H3 convention.','',
     'Each complete row passed schedule, operation count, source hash, KP feedback, initialization and order checks. Deterministic short trajectories verify the implementation. Full training uses the original nondeterministic GPU settings. Seed 7 was used during H3 development. Results are exploratory.','',
     'The price calibration uses 18 active-step windows on the original adaptive execution path. It excludes the no-update and fixed branches. The dimensionless curve is transferred to the graph version and short batches. It estimates a shared incremental cost and does not claim exact instantaneous joules. See [price.json](price.json) and [profile.json](profile.json).']
    dump(root/'summary.csv',summaries)
    dump(root/'pairs.csv',pairs)
    dump(root/'energy_to_accuracy.csv',targets)
    dump(root/'stages.csv',stages)
    (root/'report.md').write_text('\n'.join(body)+'\n',encoding='utf-8')
    print('\n'.join(body[:8+len(summaries)]))
    return runs


if __name__=='__main__':
    report(Path(sys.argv[1]))

