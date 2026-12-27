"""Recompute paired metrics directly from December run files."""
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


root = Path(__file__).resolve().parents[1]
cnn = root.parent / 'NeuroComputing-experiments/neuron-games/experiments/filter_trials_20261214'
snn = root / 'neuron-games/runs/shd-wisdm-100-20261217-110148'
for dataset, epochs in [('cifar10', 50), ('cifar100', 200)]:
    folder = cnn / f'paired_{dataset}_flat{epochs}'
    hashes = {}
    for arm in ('bp', 'ng'):
        rows = []
        for seed in (1, 2, 3):
            name = f'{arm}_{seed}'
            summary = read(folder/name/f'flat{epochs}.json')
            history = read(folder/name/'results.json')['history']
            assert hashes.setdefault(seed, summary['initial_hash']) == summary['initial_hash']
            assert len(history['train_energy_j']) == epochs
            assert abs(sum(history['train_energy_j'])/1000 - summary['kj']) < .001
            # Padded direct convolution convention. Forward, dW, and dX
            # except for the raw input. KP uses the same dX shapes as BP.
            side, channels, forward = 32, 3, 0
            for width in (128,256,None,256,512,None,512,None):
                if width is None:
                    side //= 2
                else:
                    forward += side**2 * channels * width * 9
                    channels = width
            forward += side**2*channels*1024 + int(dataset[5:])*1024
            backward = 2*forward - 32**2*3*128*9
            fraction = 1
            if arm == 'ng':
                plan = read(folder/(name+'.json'))['plan']
                assert len(plan)*9 == epochs*351
                assert all(len(set(p)) == 1 for p in plan)
                fraction = mean((.5,.75,1)[p[0]] for p in plan)
            train = forward + fraction*backward
            rows.append((100*summary['final_test'], summary['kj'],
                         max(history['train_peak_mem_mib']), history['val_macs_nonzero'][-1]/1e6,
                         train/1e6, 100*(1-train/(forward+backward))))
        print(dataset, arm, 'test %, kJ, peak MiB, final val active MMAC, training MMAC/example, saving %', list(map(mean,zip(*rows))))
for task in ('SHD', 'WISDM'):
    hashes = {}
    for rule in ('bptt', 'three_factor'):
        rows = []
        for seed in (1, 2, 3):
            folder = snn/task/rule/str(seed)
            r, cfg = read(folder/'results.json'), read(folder/'config.json')
            assert hashes.setdefault(seed, cfg['initial_sha256']) == cfg['initial_sha256']
            assert r['epoch'] == cfg['epochs'] == 100
            rows.append((100*r.get('test', r['best']), 100*r['validation'], r['joules']/1000))
        print(task, rule, 'test or best %, final validation %, kJ', list(map(mean,zip(*rows))))

# Dense GEMMs including eligibility traces, excluding pointwise ops.
# First recurrent input spike is constant and needs no input gradient.
f = 100*828*128 + 128*20
print('SHD BP, NG MAC', 2*f + 99*128**2 + 128*20, 2*f + 100**2*828 + 128*20)
f = 200*(3*128+128*256+256**2)+256*18
print('WISDM BP, NG MAC', 3*f-200*3*128,
      2*f + 200**2*(3+128+256) + (18+200)*(128+256+256))
