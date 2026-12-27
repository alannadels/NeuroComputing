"""Generate a live Markdown comparison without importing CUDA."""
import argparse
import json
import time
from pathlib import Path
from statistics import mean, stdev


def render(folder):
    name = 'MobileNetV2' if 'mobile' in folder.name.lower() else 'ResNet-18'
    lines = [f'# {name} on CIFAR', '',
             'Final test accuracy, training energy, estimated training MACs per image and peak allocated GPU memory. '
             'Each arrow goes from BP to NG. Savings use the ratio of paired means. Positive values favor NG.', '']
    completed = 0
    for ds, epochs in [('cifar10',50), ('cifar100',200)]:
        pairs = []
        lines += [f'## CIFAR-{ds[5:]} · {epochs} epochs', '',
                  '| Seed | Test % | kJ | Million MACs | Peak MiB |',
                  '|---|---:|---:|---:|---:|']
        def row(label, arms):
            cells = [' → '.join(f'{v:.2f}' for v in col) for col in zip(*arms)]
            lines.append('| '+' | '.join([label]+cells)+' |')
        for seed in (1,2,3):
            arms, hashes, status = [], [], []
            for arm in ('bp','ng'):
                path = folder/f'{ds}-{seed}-{arm}'
                log = path/'epochs.jsonl'
                f = path/'results.json'
                if not f.exists():
                    done = log.read_bytes().count(b'\n') if log.exists() else 0
                    status.append(f'{arm.upper()} {done}/{epochs}')
                    continue
                r = json.loads(f.read_text())
                assert (r['dataset'],r['seed'],r['arm'],r['epochs'])==(ds,seed,arm,epochs)
                hashes.append(r['initial'])
                arms.append([100*r['test'],r['kj'],r['mmac'],r['peak_mib']])
                completed += 1
            if status:
                lines.append(f'| {seed} | {", ".join(status)} | — | — | — |')
            else:
                assert hashes[0]==hashes[1]
                pairs.append(arms)
                row(str(seed),arms)
        if pairs:
            bp,ng = [[mean(c) for c in zip(*a)] for a in zip(*pairs)]
            row('Mean',[bp,ng])
            if len(pairs)>1:
                row('Sample SD',[[stdev(c) for c in zip(*a)] for a in zip(*pairs)])
            gains = [f'{ng[0]-bp[0]:+.2f} pp'] + [f'{100*(1-n/b):+.2f}%' for b,n in zip(bp[1:],ng[1:])]
            lines.append('| NG gain or savings | '+' | '.join(gains)+' |')
        lines.append('')
    lines += [f'{completed}/12 runs complete. Only complete pairs contribute to means.', '',
              'See resnet18/README.md for the protocol. Check errors.log if progress stops.']
    tmp = folder/'comparison.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(folder/'comparison.md')
    return completed


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--watch',action='store_true')
    args = p.parse_args()
    while True:
        try:
            if render(args.folder)==12 or not args.watch:
                break
        except (json.JSONDecodeError, PermissionError):
            if not args.watch:
                raise
        if time.time()-(args.folder/'queue.log').stat().st_mtime>1800:
            break
        time.sleep(30)
