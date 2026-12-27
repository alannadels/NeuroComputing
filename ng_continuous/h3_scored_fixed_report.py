"""Independently audit the VGG8B fixed-count ablation against graph controls."""
import csv
from pathlib import Path
import json
import sys
import statistics

import numpy as np
import torch

from .h3_efficiency_report import validate,dump,read,digest,hit,TARGETS,SIZES
from .h3_report import verify_saved_weights
from ng_v1_frozen.cifar10_four import ref,images,accuracy

CONTROLS=Path('neuron-games/runs/vgg8b-h3-efficiency-20261227-0018')
LABELS={'fixed_fast':'Uniform 13','scored_fixed':'H3 scores, 13','fast':'Adaptive H3'}


def check_scored(root,seed):
    path=root/f's{seed}_scored_fixed'
    trial=read(path/'result.json')
    cfg=read(path/'config.json')
    assert cfg==trial['config'] and cfg['seed']==seed and cfg['arm']=='scored_fixed'
    assert trial['invalid_draws']==0
    for name,sha in cfg['source'].items():
        assert digest(Path(__file__).with_name(name+'.py')).upper()==sha.upper(),name
    proof=read(root/'verified.json')
    assert proof['source']==cfg['source']['h3_scored_fixed'] and proof['exact'] and not proof['errors']
    hist=[json.loads(s) for s in (path/'epochs.jsonl').read_text().splitlines()]
    assert len(hist)==50 and trial['final']==hist[-1]
    rows=np.load(path/'schedule.npy',allow_pickle=False).reshape(50,1407)
    assert np.array_equal(rows,np.tile(np.where(SIZES==32,13,3),(50,1)))
    assert rows.sum()==914050
    for i,h in enumerate(hist):
        assert h['epoch']==i+1 and h['steps']==1407 and h['selected']==18281
        assert h['participation']==18281/45000 and h['min_k']==3 and h['max_k']==13
        for t in ('kj','sec'):
            assert h[t]>(hist[i-1][t] if i else 0)
        if i>1:
            assert abs(h['rolling']-statistics.mean(z['val'] for z in hist[i-2:i+1]))<1.e-10
        expected=45000*(949364736+4214784+4098)+18281*(1890975744+2048)
        assert abs(h['pmac']-expected*(i+1)/1e15)<1.e-10
    check=verify_saved_weights(path,cfg)
    assert len(check)==7
    f=hist[-1]
    row=dict(seed=seed,arm='scored_fixed',test_pct=100*trial['test'],last3_val_pct=100*f['rolling'],
             kj=f['kj'],pmac=f['pmac'],mib=f['mib'],seconds=f['sec'],watts=1000*f['kj']/f['sec'],
             participation_pct=float(rows.sum()/22500),zeros=0,ones=0,initial=cfg['initial'],
             checkpoint=digest(path/'final.pt'))
    return row,hist


@torch.no_grad()
def independent_test(seed,dirs,runs):
    test=ref.build_loaders('cifar10',ref.CIFAR/'data/raw',seed)['test'].dataset
    x,y=images(test)
    assert len(y)==10000
    net=ref.build_vgg8b(3,32,10).cuda().eval()
    verified={}
    for arm,path in dirs.items():
        net.load_state_dict(torch.load(path/'final.pt',map_location='cpu',weights_only=True))
        score=accuracy(net,ref.Prep('CIFAR10',torch.device('cuda'),True,seed),x,y,torch.arange(len(y),device='cuda'))
        assert abs(score*100-runs[arm][0]['test_pct'])<1e-10
        verified[arm]=dict(correct=round(score*len(y)),total=len(y))
    return verified


def report(root,seed=7):
    dirs={a:(root if a=='scored_fixed' else CONTROLS)/f's{seed}_{a}' for a in LABELS}
    runs={a:check_scored(root,seed) if a=='scored_fixed' else validate(p) for a,p in dirs.items()}
    refcfg=read(dirs['fixed_fast']/'config.json')
    for a,(r,h) in runs.items():
        cfg=read(dirs[a]/'config.json')
        for key in ('arch','ds','seed','native','batch','epochs','lr','mom','mode','decay','full_classifier','initial','gpu','torch'):
            assert cfg[key]==refcfg[key],(a,key)
        assert [(z['order'],z['lr']) for z in h]==[(z['order'],z['lr']) for z in runs['fixed_fast'][1]]
    assert np.array_equal(np.load(dirs['fixed_fast']/'schedule.npy'),np.load(dirs['scored_fixed']/'schedule.npy'))
    checks=independent_test(seed,dirs,runs)
    (root/'checkpoints.json').write_text(json.dumps(checks,indent=2))
    body=['# What do H3 scores buy at the same participation count?','',
          f'VGG8B on CIFAR-10, seed {seed}, batch 32, 50 epochs. All three methods use the same classifier graph strategy, dense forward pass, KP feedback, universal learning operators, initial weights, schedule and data order. Each final model was independently evaluated on 10,000 test images.','',
          '| Method | Test % | Last 3 val % | GPU kJ | PMAC | Peak MiB | Seconds | Mean W | Conv % |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    targets=[]
    stages=[]
    diffs=[]
    for a,(r,h) in runs.items():
        keys=('test_pct','last3_val_pct','kj','pmac','mib','seconds','watts','participation_pct')
        body.append('| '+LABELS[a]+' | '+' | '.join(f'{r[k]:.4f}' if k=='pmac' else f'{r[k]:.2f}' for k in keys)+' |')
        for t in TARGETS:
            z=hit(h,t)
            targets.append(dict(arm=a,target_pct=t,epoch=z['epoch'] if z else None,kj=z['kj'] if z else None,
                                seconds=z['sec'] if z else None))
        for i in range(0,50,10):
            z=h[i+9]
            stages.append(dict(arm=a,start=i+1,end=i+10,rolling_end_pct=100*z['rolling'],
                kj=z['kj']-(h[i-1]['kj'] if i else 0),seconds=z['sec']-(h[i-1]['sec'] if i else 0),
                conv_pct=100*statistics.mean(q['participation'] for q in h[i:i+10])))
    body+=['','## Differences at 50 epochs','',
           '| First arm | Minus | Test points | kJ | Seconds | MiB |','|---|---|---:|---:|---:|---:|']
    for a,b in [('scored_fixed','fixed_fast'),('fast','scored_fixed'),('fast','fixed_fast')]:
        change={k:runs[a][0][k]-runs[b][0][k] for k in ('test_pct','kj','seconds','mib')}
        diffs.append(dict(arm=a,control=b,**change))
        body.append(f'| {LABELS[a]} | {LABELS[b]} | '+' | '.join(f'{v:+.2f}' for v in change.values())+' |')
    body+=['','## First epoch and training kJ to each validation target','',
           'Each crossing uses the trailing three-epoch mean in a 50-epoch run. A dash indicates a miss. Only epoch 50 has a test score.','',
           '| Method | '+' | '.join(f'{t}%' for t in TARGETS)+' |','|---|'+'---:|'*len(TARGETS)]
    for a in runs:
        body.append('| '+LABELS[a]+' | '+' | '.join(f"{r['epoch']} / {r['kj']:.2f}" if r['epoch'] else '—' for r in targets if r['arm']==a)+' |')
    body+=['','## How the comparison works','',
      'Uniform 13 keeps the first 13 rows of each shuffled 32-image batch and 3 of the final 8. H3 scores use feature norm times the norm of returning KP credit. A shared scale sets capped inclusion probabilities that sum to 13 or 3. A random ordering and a single uniform offset select exactly that many distinct rows. Each selected message receives one inverse-inclusion correction. Both fixed arms processed 914,050 convolutional examples over 70,350 steps.','',
      'The fixed count is diagnostic. Adaptive H3 uses the original cubic-mean threshold, independent Bernoulli draws and a variable count. Comparing these arms changes the count, probability normalization and dependence among draws. It cannot attribute a difference solely to count timing. The inverse correction applies to the boundary signal. Batch normalization couples selected examples deeper in the network.','',
      'The shuffled prefix can discard unused state early. Score-based selection must retain full activations until KP credit arrives. Its sample count is known in advance, so the scored fixed path avoids waiting for a GPU count. The validation suite compared 256 GPU selections with NumPy and checked 12 deterministic optimizer steps against an independent sampler. Full training follows the earlier nondeterministic GPU settings.','',
      'GPU kJ integrates training-only board power, excluding setup and evaluation. Memory reports peak PyTorch allocations. PMAC counts model products and selected scoring arithmetic. Sorting, scans, sampling checks and indexing are included in measured time and energy. Both controls come from earlier runs on the same RTX 5080. These exploratory results use one previously examined seed. Small differences may vary across runs.','',
      '[Source control results](../'+CONTROLS.name+'/report.md) · [Per-target data](targets.csv) · [Ten-epoch breakdown](stages.csv) · [Verification](verified.json)']
    dump(root/'results.csv',[r for r,h in runs.values()])
    dump(root/'targets.csv',targets)
    dump(root/'stages.csv',stages)
    dump(root/'differences.csv',diffs)
    (root/'report.md').write_text('\n'.join(body)+'\n',encoding='utf-8')
    print('\n'.join(body[:28]))


if __name__=='__main__':
    torch.set_num_threads(4)
    report(Path(sys.argv[1]))

