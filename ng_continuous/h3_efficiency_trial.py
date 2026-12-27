"""Fresh efficiency trials using the original 50-epoch trainer unchanged.

The footprint of each variant is logged as part of the configuration.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import pynvml
import torch

from . import h3_ablation_train as runner
from .h3_ablation_report import folder
from .h3_efficiency import make_game
from .v1_ablations import digest

PRIOR = Path('neuron-games/runs/vgg8b-h3-ablation-20261226-1610')


def run(root,seed,arm):
    fixed = arm=='fixed_fast'
    base = 'fixed_kp' if fixed else 'h3_kp'
    record = 'verified_fused.json' if arm.endswith('_fused') else 'verified.json'
    checked = json.loads((root/record).read_text())
    assert all(row['exact'] for row in checked) and len(checked)==3
    price = root/'price.json'
    def create(model,seed,method,donor):
        assert method==base and donor is None
        return make_game(model,seed,arm,price_file=price if arm=='priced' else None)
    save,macs = runner.save,runner.macs
    def annotated(path,obj):
        if path.name in ('config.json','result.json'):
            cfg = obj if path.name=='config.json' else obj['config']
            cfg['arm'] = arm
            cfg['parent'] = base
            cfg['execution'] = 'CUDA graph for the full classifier and optional selector'
            if arm=='priced':
                cfg['price'] = json.loads(price.read_text())
            for key in ('h3_efficiency','h3_price','h3_efficiency_trial','h3_efficiency_test'):
                cfg['source'][key] = digest(Path(__file__).with_name(key+'.py'))
        save(path,obj)
    def charge(method,n,selected):
        total,extra = macs(method,n,selected)
        fee = 3*n+6*runner.STEPS if arm=='priced' else 0
        return total+fee,extra+fee
    with patch.object(runner,'MatrixGame',create), patch.object(runner,'save',annotated), patch.object(runner,'macs',charge):
        runner.train(root/f's{seed}_{arm}',seed,base,folder(PRIOR,seed,'bp32'),None)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=[7,8,9])
    parser.add_argument('arm',choices=['fixed_fast','fast','priced'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(args.root,args.seed,args.arm)
    finally:
        pynvml.nvmlShutdown()

