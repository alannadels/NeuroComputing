from pathlib import Path
import sys,torch,pynvml,json
from compare_snn import prepare,run
from shd_diversity import check
torch.set_num_threads(4)
check()
pynvml.nvmlInit()
try:
    splits=prepare(Path(sys.argv[1]),'SHD')
    jobs=['none','plasticity_signature','bptt']
    for seed in (1,2,3):
        hashes=set()
        for rule in jobs:
            cfg=None if rule=='bptt' else dict(feature=rule,beta=1.e-6 if rule=='plasticity_signature' else 0.,epochs=50)
            run('SHD',seed,rule,splits,Path.cwd(),screen=cfg)
            hashes.add(json.loads((Path('SHD')/rule/str(seed)/'config.json').read_text())['initial_sha256'])
        assert len(hashes)==1
        jobs=jobs[1:]+jobs[:1]
    print('COMPLETE',flush=True)
finally:
    pynvml.nvmlShutdown()
