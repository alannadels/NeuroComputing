"""Compare only fully paired BP, original NG and compact NG runs."""
import json
from pathlib import Path
from statistics import mean


def report(out):
    lines = ['# ResNet-18 saved activation experiment', '',
             'Only completed triplets enter the means. MACs are estimated per training image. '
             'Positive savings favor compact NG. The controller chooses its own sizes in each NG arm.', '']
    for ds in ('cifar10','cifar100'):
        lines += [f'## {ds.upper()}', '',
                  '| Seed | Arm | Test % | kJ | MMAC | Peak MiB |',
                  '|---|---|---:|---:|---:|---:|']
        arms = ['bp','ng','compact']
        groups = {arm:[] for arm in arms}
        for seed in (1,2,3):
            results = {}
            for arm in arms:
                path = out/f'{ds}-{seed}-{arm}'/'results.json'
                if path.exists():
                    r = json.loads(path.read_text())
                    results[arm] = r
                    lines.append(f"| {seed} | {arm} | {100*r['test']:.2f} | {r['kj']:.2f} | {r['mmac']:.2f} | {r['peak_mib']:.2f} |")
            if len(results)==3:
                assert len({(r['initial'],r['epochs'],r['seed']) for r in results.values()})==1
                for arm,r in results.items():
                    groups[arm].append((100*r['test'],r['kj'],r['mmac'],r['peak_mib']))
        if groups['bp']:
            means = {arm:[mean(col) for col in zip(*rows)] for arm,rows in groups.items()}
            for arm,vals in means.items():
                lines.append(f'| Mean | {arm} | '+' | '.join(f'{x:.2f}' for x in vals)+' |')
            c = means['compact']
            for arm in ['bp','ng']:
                ref = means[arm]
                savings = [f'{100*(1-x/y):+.2f}%' for x,y in zip(c[1:],ref[1:])]
                lines.append(f'| Gain | compact vs {arm} | {c[0]-ref[0]:+.2f} pp | '+' | '.join(savings)+' |')
        lines.append('')
    (out/'comparison.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]))
