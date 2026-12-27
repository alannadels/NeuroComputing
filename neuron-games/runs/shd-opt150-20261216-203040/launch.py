from pathlib import Path
import sys,torch,pynvml,json
from compare_snn import prepare,run
from shd_diversity import check
import time
prior=Path('../shd-opt50-20261216-202347/queue.log')
while 'COMPLETE' not in prior.read_text(): time.sleep(3)
torch.set_num_threads(4)
check()
pynvml.nvmlInit()
try:
    splits=prepare(Path(sys.argv[1]),'SHD')
    jobs=['plasticity_signature','none']
    for seed in (1,2,3):
        hashes=set()
        for rule in jobs:
            cfg=None if rule=='bptt' else dict(feature=rule,beta=1.e-6 if rule=='plasticity_signature' else 0.,epochs=150)
            run('SHD',seed,rule,splits,Path.cwd(),screen=cfg)
            hashes.add(json.loads((Path('SHD')/rule/str(seed)/'config.json').read_text())['initial_sha256'])
        assert len(hashes)==1
        jobs=jobs[1:]+jobs[:1]
    print('COMPLETE',flush=True)
finally:
    pynvml.nvmlShutdown()

