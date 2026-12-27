"""Offline diagnostic only. No optimizer steps. CPU and training split only."""
import sys
sys.path.insert(0,".")
import copy, numpy as np, torch
from pathlib import Path
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import Learning
from ng_v1_frozen.marginal import retained_bytes
torch.set_num_threads(5)
torch.manual_seed(7)
root=Path('neuron-games/runs/vgg8b-v1-ablations-20261225-132003')/'b32_s7_v1'
s=np.load(root/'schedule.npy').astype(int)
net=study.ref.build_vgg8b(3,32,10)
cfg=dict(reward='power',shared=15,mode='current',scale=False,decay=.0001,init='independent')
opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
g=Learning(net,'vgg',7,cfg,opt,[])
diff=[(b-w).detach().clone() for w,b in g.rule.feedback.items()]
data=study.ref.build_loaders('cifar10',study.ref.CIFAR/'data/raw',7)['train'].dataset
prep=study.ref.Prep('CIFAR10',torch.device('cpu'),True,71)
rng=np.random.default_rng(37)
indices=rng.choice(data.indices,(8,32),replace=False)
probes=[]
for ix in indices:
 x=prep(torch.from_numpy(data.dataset.data[ix]).permute(0,3,1,2).contiguous().float()/255,True)
 y=torch.tensor(np.array(data.dataset.targets)[ix])
 probes.append((x,y))
caps=np.tile([32]*1406+[8],50)
assert (s[:,-1]<=caps).all()
for kind in ['v1','head','last+head']:
 a=s.copy()
 if kind!='v1': a[:, -1]=caps
 if kind=='last+head': a[:,-2]=caps
 print(kind,'extra PMAC',(a-s).sum(0)@g.costs/1e15,'max extra saved MiB',((a-s)@retained_bytes(net)).max()/2**20)
for stage in ['init','final']:
 if stage=='final':
  net.load_state_dict(torch.load(root/'final.pt',weights_only=True,map_location='cpu'))
  with torch.no_grad():
   for (w,b),d in zip(g.rule.feedback.items(),diff):
    b.copy_(w+d*(1-cfg['decay'])**len(s))
 result={}
 for i,(x,y) in enumerate(probes):
  rows=s[(0 if stage=='init' else 49*1407)+131*i].tolist()
  for name,k in [('full',[32]*7),('v1',rows),('head',rows[:-1]+[32]),('last+head',rows[:-2]+[32,32])]:
   g.ctrl.replay.append(k)
   out,n=g.rule.gradients(x,y)
   grad=[l.weight.grad.flatten() for l in net if isinstance(l,(torch.nn.Conv2d,torch.nn.Linear))]
   if name=='full':
    target=[t.clone() for t in grad]
    expected=out
    continue
   torch.testing.assert_close(out,expected)
   cos=[float((u@v)/(u.norm()*v.norm()).clamp_min(1e-20)) for u,v in zip(grad,target)]
   result.setdefault(name,[]).append(cos)
 for name,z in result.items():
  print(stage,name,'layerwise mean cosine',np.mean(z,axis=0).round(4))

