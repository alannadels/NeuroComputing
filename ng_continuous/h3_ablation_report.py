"""Audit completed arms and update the comparison after each training job. Standard library only."""
from pathlib import Path
import csv
import json
import statistics
import sys

ARMS=('bp32','bp16','dense_kp','fixed_sym','fixed_kp','random_kp','h3_sym','h3_kp')
NAMES=dict(zip(ARMS,('BP 32','BP 16','Dense KP','Fixed symmetric','Fixed KP','Random KP','H3 symmetric','H3 KP')))
SEEDS=(7,8,9)
PRIOR={(7,'bp32'):Path('neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp'),
       (7,'h3_kp'):Path('neuron-games/runs/vgg8b-h3-compact-20261226-1534/b32_s7_h3_compact_q3')}


def folder(root,seed,arm):
    return PRIOR.get((seed,arm),root/f's{seed}_{arm}')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path,content):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(content,encoding='utf-8')
    temp.replace(path)


def write_csv(path,rows):
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def lines(path):
    return [json.loads(s) for s in (path/'epochs.jsonl').read_text().splitlines()]


def validate(root,seed,arm):
    d=folder(root,seed,arm)
    hist=lines(d)
    bp=folder(root,seed,'bp32')
    ref=lines(bp)
    result=read(d/'result.json')
    cfg=read(d/'config.json')
    c=read(bp/'config.json')
    batch=16 if arm=='bp16' else 32
    assert cfg['seed']==seed and cfg['batch']==batch
    assert cfg['initial']==c['initial']
    assert all(cfg[k]==c[k] for k in ('mom','lr','decay','gpu','torch','epochs','ds','arch','native'))
    assert len(hist)==len(ref)==50 and (d/'final.pt').is_file()
    steps=(45000+batch-1)//batch
    total=0
    selected=0
    for i,(r,b) in enumerate(zip(hist,ref)):
        assert (r['order'],r['lr'])==(b['order'],b['lr'])
        assert r['steps']==steps and r['epoch']==i+1
        if i>=2:
            assert abs(r['rolling']-statistics.mean(a['val'] for a in hist[i-2:i+1]))<1e-12
        if arm.startswith('bp'):
            k=45000
            assert abs(r['rows'][0]*steps-k)<1e-5
            extra=0
        else:
            k=r['selected']
            assert 0<=k<=45000 and all(abs(v*steps-k)<1e-5 for v in r['rows'][:6])
            assert abs(r['rows'][-1]*steps-45000)<1e-5
            extra=4099*45000 if arm.startswith('h3_') else 0
            if arm!='dense_kp':
                extra+=k*2048
            assert r['extra_macs']==extra
            if arm.startswith('fixed_'):
                assert k==13*1406+3
            if arm=='dense_kp':
                assert k==45000
        total+=45000*(949364736+4214784)+1890975744*k+extra
        selected+=k
        assert abs(r['pmac']-total/1e15)<1e-9
        assert 0<r['kj'] and 0<r['sec'] and 0<r['mib']
        if i:
            assert r['kj']>hist[i-1]['kj'] and r['sec']>hist[i-1]['sec']
    if arm=='random_kp':
        assert (d/'schedule.npy').read_bytes()==(folder(root,seed,'h3_kp')/'schedule.npy').read_bytes()
    if arm=='fixed_kp' or arm=='fixed_sym':
        other=folder(root,seed,'fixed_sym' if arm=='fixed_kp' else 'fixed_kp')
        if (other/'result.json').exists():
            assert (d/'schedule.npy').read_bytes()==(other/'schedule.npy').read_bytes()
    assert all(r[k]==result['final'][k] for k in ('epoch','pmac','kj','mib','sec','val','rolling'))
    assert 0<result['test']<1
    z=dict(seed=seed,arm=arm,batch=batch,test_pct=round(100*result['test'],4),val_pct=100*r['val'],
           rolling_pct=100*r['rolling'],energy_kj=r['kj'],pmac=r['pmac'],peak_mib=r['mib'],
           seconds=r['sec'],watts=r['kj']*1000/r['sec'],conv_pct=selected/22500,
           steps=steps*50,previous=(seed,arm) in PRIOR)
    for t in (90,91,92,93):
        h=next((a for a in hist if (a['rolling'] or 0)>=t/100-1e-12),None)
        z[f'epoch{t}']=h['epoch'] if h else None
        z[f'kj{t}']=h['kj'] if h else None
    return z


def report(root):
    loc={}
    for seed in SEEDS:
        for arm in ARMS:
            if (folder(root,seed,arm)/'result.json').exists():
                loc[seed,arm]=validate(root,seed,arm)
    write_csv(root/'comparison.csv',list(loc.values()))
    cols=('test_pct','energy_kj','pmac','peak_mib','seconds','watts','conv_pct')
    title='| Method | n | Test % | GPU kJ | PMAC | Peak MiB | Seconds | W | Conv % |'
    line='|---|---|---|---|---|---|---|---|---|'
    md=['# Neuron Games · VGG8B on CIFAR-10','',
        f'{len(loc)} of 24 results verified. Each result covers 50 epochs. The table updates after each job.','',
        '## Mean of completed seeds','',title,line]
    def fmt(name,rows):
        return '| '+name+' | '+str(len(rows))+' | '+' | '.join(f'{statistics.mean(a[k] for a in rows):.{4 if k=="pmac" else 2}f}' for k in cols)+' |'
    for arm in ARMS:
        sub=[v for (s,k),v in loc.items() if k==arm]
        if sub: md.append(fmt(NAMES[arm],sub))
    pairs=[]
    md+=['','## Paired differences','',
         'H3 KP minus each control on shared seeds. Positive test points and negative resource differences favor H3. Parentheses give sample standard deviations when multiple paired seeds are available.','',
         '| Control | Paired seeds | Test points | GPU kJ | PMAC | Peak MiB | Seconds |','|---|---|---|---|---|---|---|']
    for arm in ARMS[:-1]:
        common=[s for s in SEEDS if (s,arm) in loc and (s,'h3_kp') in loc]
        if not common: continue
        cells=[]
        for k in cols[:5]:
            values=[loc[s,'h3_kp'][k]-loc[s,arm][k] for s in common]
            cells.append(f'{statistics.mean(values):+.3f}'+(f' ({statistics.stdev(values):.3f})' if len(values)>1 else ''))
        md.append('| '+NAMES[arm]+' | '+', '.join(map(str,common))+' | '+' | '.join(cells)+' |')
        for s in common:
            pairs.append(dict(seed=s,control=arm,**{k:loc[s,'h3_kp'][k]-loc[s,arm][k] for k in cols}))
    if pairs: write_csv(root/'paired.csv',pairs)
    md+=['','## Individual results','',title,line]+[fmt(f'Seed {s} · '+NAMES[arm],[v]) for (s,arm),v in loc.items()]
    md+=['','## Energy to validation targets','',
        'First epoch and cumulative training kJ when the three-epoch validation mean reached the threshold.','',
        '| Seed | Method | 90% | 91% | 92% | 93% |','|---|---|---|---|---|---|']
    for (s,arm),v in loc.items():
        md.append(f'| {s} | {NAMES[arm]} | '+' | '.join(f"{v[f'epoch{t}']} / {v[f'kj{t}']:.2f}" if v[f'epoch{t}'] else 'Missed' for t in (90,91,92,93))+' |')
    md+=['','## Interpretation','',
        '- Each seed shares the same initialization and per-epoch image order. BP 16 rebatches all images and takes 2,813 steps per epoch. Other arms take 1,407. Rebatching can change random crops, BatchNorm statistics and cumulative per-step decay.',
        '- Both fixed controls take the first 13 rows of each shuffled batch of 32, or 3 of 8 on the last batch. This was chosen near the exploratory H3 average. It uses no controller schedule. The older fixed KP used different layer counts learned by NG-V1 and is kept separate.',
        '- The symmetric control uses current forward weights to propagate messages. It shares the same sparse operators as KP. BatchNorm learns from selected rows with full forward statistics. The two dense BP controls use standard PyTorch autograd.',
        '- H3 uses q=3. H3 symmetric calculates its own probabilities using its own signals. Random KP draws uniform subsets independently and replays H3 KP counts exactly with inverse inclusion weighting. Its energy excludes obtaining these counts. The classifier stays dense for every arm.',
        '- All trials use the original learning rate, momentum and decay settings. This is a controlled comparison at one setting. H3 was selected using earlier seed-7 experiments. Only seeds 8 and 9 are new replications.',
        '- Energy integrates GPU board power during training. Setup, test and validation are excluded. Peak memory is the maximum allocated by PyTorch. MAC estimates count affine work plus an allowance for scoring and scaling. Wall time includes data movement. Compare energy within measurement uncertainty.',
        '- Reused results are seed-7 BP 32 and optimized H3 KP. Random replay requires its matching H3 checkpoint. All other trials start fresh.','',
        '## Source folders','',*[f'- {s} · {NAMES[a]} — `{folder(root,s,a).as_posix()}`' for s,a in loc]]
    save(root/'report.md','\n'.join(md)+'\n')
    return loc


if __name__=='__main__':
    report(Path(sys.argv[1]))

