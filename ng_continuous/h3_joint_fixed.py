"""Independently specified fixed-symmetric control at a neighboring energy level."""
import sys
from pathlib import Path
from unittest.mock import patch
import pynvml
import torch
from . import h3_ablation_game as game
from . import h3_ablation_train as trial
from .h3_ablation_report import folder
from .v1_ablations import save, digest

PRIOR=Path('neuron-games/runs/vgg8b-h3-ablation-20261226-1610')


def run(out,seed,k):
    assert 0<k<=32
    target=out/f's{seed}_fixed_sym_k{k}'
    def count(n):
        return (n*k+16)//32
    def save_meta(path,obj):
        if path.name in ('result.json','config.json'):
            c=obj if path.name=='config.json' else obj['config']
            c.update(arm='fixed_sym_k'+str(k),fixed_k=k,short_k=count(8))
            c['source']['h3_joint_fixed']=digest(Path(__file__))
        save(path,obj)
    with patch.object(game,'fixed_count',count),patch.object(trial,'fixed_count',count),patch.object(trial,'save',save_meta):
        trial.train(target,seed,'fixed_sym',folder(PRIOR,seed,'bp32'),None)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
    finally:
        pynvml.nvmlShutdown()

