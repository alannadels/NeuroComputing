"""Train one fixed-count scored KP arm with the unchanged 50-epoch harness."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import pynvml
import torch
from . import h3_ablation_train as runner
from .h3_efficiency_trial import PRIOR
from .h3_ablation_report import folder
from .h3_scored_fixed import ScoredFixed
from .v1_ablations import digest


def train(root,seed):
    checks = json.loads((root/'verified.json').read_text())
    assert checks['exact'] and not checks['errors'] and checks['gpu_sampler_cases']==256
    assert checks['source']==digest(Path(__file__).with_name('h3_scored_fixed.py'))
    save = runner.save
    game = None

    def create(net,s,method,donor):
        nonlocal game
        assert method=='fixed_kp' and donor is None and s==seed
        game = ScoredFixed(net,s)
        return game

    def annotated(path,obj):
        if path.name in ('config.json','result.json'):
            cfg = obj if path.name=='config.json' else obj['config']
            cfg.update(arm='scored_fixed',parent='fixed_kp',execution='CUDA graph classifier and systematic PPS',
                       score='feature L2 norm times KP message L2 norm',k32=13,k8=3,
                       sampling='inclusion probabilities proportional to score capped at one, random order, systematic draw',
                       weighting='one inverse inclusion factor on selected messages',
                       mac_convention='H3 count plus one scalar per example for probability scaling. Sort, scans and indexing enter measured timing and energy.')
            for key in ('h3_scored_fixed','h3_scored_fixed_test','h3_scored_fixed_train'):
                cfg['source'][key]=digest(Path(__file__).with_name(key+'.py'))
            if path.name=='result.json':
                obj['invalid_draws']=game.check()
        save(path,obj)

    macs = runner.macs
    def charge(method,n,selected):
        total,extra = macs('fixed_kp',n,selected)
        # Two 2048-element norms, their product and scaling by alpha.
        return total+4098*n,extra+4098*n
    with patch.object(runner,'MatrixGame',create),patch.object(runner,'save',annotated),patch.object(runner,'macs',charge):
        runner.train(root/f's{seed}_scored_fixed',seed,'fixed_kp',folder(PRIOR,seed,'bp32'),None)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        train(Path(sys.argv[1]),int(sys.argv[2]))
    finally:
        pynvml.nvmlShutdown()

