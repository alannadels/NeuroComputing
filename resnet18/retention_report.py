"""Read-only log aggregation with paired comparisons for the retention study."""
import argparse
import json
import math
import time
from datetime import datetime,timedelta
from pathlib import Path
from statistics import mean


def sign_test(deltas):
    n = sum(d!=0 for d in deltas)
    w = sum(d>0 for d in deltas)
    p = min(1,2*sum(math.comb(n,i) for i in range(min(w,n-w)+1))/2**n)
    return f'{w}/{len(deltas)} (p={p:.4f})'


def refresh(out):
    rows = ['# FP32 ResNet-18 · previous-step retention', '',
            'All arms use full 128-image forward batches. Retained NG saves 64 or 96 rows. '
            'Each dataset uses six paired seeds (4–9). Only complete triplets contribute to comparisons.', '']
    done = finished = 0
    for ds,epochs in [('cifar10',50),('cifar100',200)]:
        rows += [f'## CIFAR-{ds[5:]}', '',
                 '| Seed | Arm | Test % | Training kJ | MMAC/image | Peak MiB |',
                 '|---|---|---:|---:|---:|---:|']
        arms = ['bp','ng','retained']
        pairs = []
        for seed in range(4,10):
            scores = {}
            hashes = set()
            for arm in arms:
                folder = out/f'{ds}-{seed}-{arm}'
                if not folder.exists():
                    continue
                f = folder/'results.json'
                if not f.exists():
                    log = folder/'epochs.jsonl'
                    steps = log.read_bytes().count(b'\n') if log.exists() else 0
                    done += steps
                    rows.append(f'| {seed} | {arm} | {steps}/{epochs} epochs | — | — | — |')
                    continue
                r = json.loads(f.read_text())
                assert (r['seed'],r['dataset'],r['epochs'],r['arm'])==(seed,ds,epochs,arm)
                assert arm=='bp' or r['ng_cache_dtype']=='fp32'
                done += epochs
                finished += 1
                hashes.add(r['initial'])
                scores[arm] = [round(100*r['test'],6),r['kj'],r['mmac'],r['peak_mib']]
                rows.append(f'| {seed} | {arm} | '+' | '.join(f'{x:.2f}' for x in scores[arm])+' |')
            if len(scores)==3:
                assert len(hashes)==1
                pairs.append(scores)
        if pairs:
            avg = {a:[mean(col) for col in zip(*(s[a] for s in pairs))] for a in arms}
            for a,v in avg.items():
                rows.append(f'| Mean | {a} | '+' | '.join(f'{x:.2f}' for x in v)+' |')
            for a in arms[:2]:
                trial,ref = avg['retained'],avg[a]
                gain = [f'{trial[0]-ref[0]:+.2f} pp']+[f'{100*(1-x/y):+.2f}%' for x,y in zip(trial[1:],ref[1:])]
                rows.append(f'| Gain | retained vs {a} | '+' | '.join(gain)+' |')
                if len(pairs)==6:
                    tests = [sign_test([(s['retained'][i]-s[a][i])*(1 if i==0 else -1)
                                        for s in pairs]) for i in range(4)]
                    rows.append(f'| Wins | retained vs {a} | '+' | '.join(tests)+' |')
        rows.append('')
    rows += ['Positive gains favor retained NG. Savings use ratios of means. '
             'Final two-sided paired sign tests exclude ties and are unadjusted across outcomes. '
             'A nonsignificant accuracy difference does not establish equivalence.','']
    status = f'{finished}/36 runs · {done}/4500 epochs'
    if done>=10 and finished<36:
        elapsed = time.time()-(out/'queue.log').stat().st_ctime
        if elapsed>0:
            eta = datetime.now()+timedelta(seconds=elapsed*(4500-done)/done)
            status += f' · Estimated finish {eta:%b %d %H:%M} local'
    rows.insert(2,status+'\n')
    tmp = out/'comparison.tmp'
    tmp.write_text('\n'.join(rows),encoding='utf8')
    tmp.replace(out/'comparison.md')
    return finished


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--watch',action='store_true')
    args = p.parse_args()
    while True:
        try:
            if refresh(args.out)==36 or not args.watch:
                break
        except (PermissionError,json.JSONDecodeError):
            if not args.watch:
                raise
        if time.time()-(args.out/'queue.log').stat().st_mtime>1800:
            break
        time.sleep(30)
