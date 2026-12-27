import sys
sys.path.insert(0,".")
import numpy as np, torch, math,json
from pathlib import Path
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import Learning
from ng_v1_frozen.marginal import retained_bytes
torch.set_num_threads(2)
d=Path('neuron-games/runs/vgg8b-v1-ablations-20261225-132003')
for seed,root in [(7,d/'b32_s7_v1'),(4,Path('neuron-games/runs/vgg8b-native-20261225-035247/b32_current'))]:
 s=np.load(root/'schedule.npy').reshape(50,-1,7)[:,:-1].astype(float)
 torch.manual_seed(seed)
 net=study.ref.build_vgg8b(3,32,10)
 initial=__import__('hashlib').sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
 assert initial==json.loads((root/'config.json').read_text())['initial']
 g=Learning(net,'vgg',seed,dict(reward='power',shared=15,mode='current',scale=False,decay=.0001,init='independent'),torch.optim.SGD(net.parameters(),lr=.1,momentum=.9),None)
 print(seed,'MACs',g.costs/1e6,'bytes',retained_bytes(net))
 z=s@g.costs/g.costs.sum()
 def share(a):
  return 100*(1-(.3*a[:15].var(axis=(0,1))+.7*a[15:].var(axis=(0,1)))/a.var(axis=(0,1)))
 print('explained per-layer',share(s).round(1),'work',share(z))
 print('dominant phases',s[:15].mean((0,1)).round(2),s[15:].mean((0,1)).round(2))
 print('mac',z[:15].mean()/32,z[15:].mean()/32,'row sd',z[:15].std(),z[15:].std(),'nonpeak',s[15:].max((0,1)))
 print('memory eligibility MiB',[(a@retained_bytes(net)).max()/2**20 for a in (s[:15],s[15:])])
 print('ideal KP residual factor',[(e,round(.9999**(e*1407),6)) for e in (1,5,10,15,25,35,50)])

