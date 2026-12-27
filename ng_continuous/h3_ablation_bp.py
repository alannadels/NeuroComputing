"""True, full-coverage BP. Each epoch always contains 45,000 examples."""
from pathlib import Path
import sys
import torch
import pynvml
from ng_v1_frozen import study
from .v1_ablations import config, verify, save
from .emergent_report import rows, read, BP


def run(folder,seed,b):
    c=config("bp",b,seed)
    assert c['mode']=='bp' and c['native'] and c['epochs']==50 and b in (16,32)
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    print('START true BP',b,seed,flush=True)
    result=study.trial(folder,c,source=None,confirm=True)
    result['config']=c
    hist=rows(folder)
    assert len(hist)==50 and all(v['steps']==(45000+b-1)//b for v in hist)
    if seed==7:
        assert read(folder/'config.json')['initial']==read(BP/'config.json')['initial']
        assert all((a['lr'],a['order'])==(v['lr'],v['order']) for a,v in zip(rows(BP),hist))
    save(folder/'result.json',result)
    print('RESULT bp',b,seed,result['test'],result['final'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    verify()
    pynvml.nvmlInit()
    try:
        run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
    finally:
        pynvml.nvmlShutdown()

