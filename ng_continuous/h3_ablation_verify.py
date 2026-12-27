"""Independently check all final test accuracies after the training queue exits."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch
from .h3_ablation_report import SEEDS, ARMS, folder, validate, save, read, write_csv
from ng_v1_frozen.cifar10_four import ref, images, accuracy


@torch.no_grad()
def check_all(root):
    status=read(root/'status.json')
    assert status['stage']=='complete' and len(status['finished'])==24
    net=ref.build_vgg8b(3,32,10).cuda().eval()
    manifest=[]
    for s in SEEDS:
        loader=ref.build_loaders('cifar10',ref.CIFAR/'data/raw',s)
        x,y=images(loader['test'].dataset)
        idx=torch.arange(len(y),device='cuda')
        assert len(y)==10000
        prep=ref.Prep('CIFAR10',torch.device('cuda'),True,s)
        split=hashlib.sha256(np.asarray(loader['train'].dataset.indices,dtype=np.int64).tobytes()).hexdigest()
        for a in ARMS:
            metrics=validate(root,s,a)
            d=folder(root,s,a)
            pt=d/'final.pt'
            net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
            score=accuracy(net,prep,x,y,idx)
            correct=round(score*10000)
            assert correct==round(metrics['test_pct']*100),(s,a,score,metrics['test_pct'])
            manifest.append(dict(seed=s,arm=a,correct=correct,test_size=len(y),split_hash=split,
                            checkpoint_sha256=hashlib.sha256(pt.read_bytes()).hexdigest()))
        print('PASS',s,split[:10],[(t['arm'],t['correct']) for t in manifest if t['seed']==s])
    write_csv(root/'verified_checkpoints.csv',manifest)
    print('Complete',len(manifest),'independent test scores.')
    print((root/'paired.csv').read_text())
    print((root/'validation_energy.csv').read_text())

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    check_all(Path(sys.argv[1]))

