"""Train optimized H3 with the original frozen H3 runner and matched seed."""
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import pynvml
from .h3_compact import CompactPath
from .h3_power import h3_trial, digest, save, read, preflight, REFERENCE
from .h3_report import verify_saved_weights

PREVIOUS = Path("neuron-games/runs/vgg8b-h3-power-20261226-1458")
SOURCES = ('h3_compact', 'h3_compact_cuda', 'h3_compact_train', 'h3_power')


def train(out,q):
    arm=f'h3_compact_q{q}'
    target=out/h3_trial.tag(arm,32,7)
    if (target/'result.json').is_file():
        result=read(target/'result.json')
        assert result['config']['q']==q and result['final']['epoch']==50
        return
    def metadata(path,obj):
        if path.name in ('result.json','config.json'):
            c=obj if path.name=='config.json' else obj['config']
            c.update(q=q,admission='min(1,score/power_mean(score,q))',
                     execution='compact pooling eligibility, reuse ReLU outputs, CUDA ballot and static selection graph')
            c['source'].update({mod:digest(Path(__file__).with_name(mod+'.py')) for mod in SOURCES})
        save(path,obj)
    print('START compact q',q,flush=True)
    factory=partial(CompactPath,q=q)
    with patch.object(h3_trial,'SharedPath',factory),patch.object(h3_trial,'save',metadata):
        result=h3_trial.train(out,arm,32,7,50,50,True)
    z=result['final']
    save(target/'feedback_check.json',verify_saved_weights(target,read(target/'config.json')))
    h3_trial.report(out)
    print('RESULT q',q,result['test'],z['val'],z['kj'],z['pmac'],z['mib'],z['sec'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    preflight()
    save(out/'protocol.json',dict(arch='VGG8B',dataset='CIFAR-10',batch=32,epochs=50,seed=7,
        order=[3,2],changes=['compact traces','GPU selection'],controls=[str(REFERENCE),str(PREVIOUS/'b32_s7_h3_q3')],
        criterion='Report both settings at epoch 50 against original H3 at the same q, BP, and fixed KP. No tuning or early stopping.'))
    pynvml.nvmlInit()
    try:
        for q in (3,2):
            train(out,q)
    finally:
        pynvml.nvmlShutdown()

