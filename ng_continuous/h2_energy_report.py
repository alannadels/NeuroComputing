"""Summarize frozen tests. Run after h2_energy, h2_path_stress and h2_rank_audit."""
import sys
from .emergent_report import table
import json
from pathlib import Path
import numpy as np
path=Path(sys.argv[1])
def analyze(path):
 rng=np.random.default_rng(772)
 indices=rng.integers(0,64,size=(3000,64))
 res={}
 for model in ['initial','final']:
  for fb in ['kp','symmetric']:
   d=json.loads((path/f'rank_{model}_{fb}.json').read_text())
   stats={}
   ref=None
   for mode in ('product','credit','features','error','shuffle'):
    a=[x for x in d if x['mode']==mode]
    k=[x['k'] for x in a]
    if ref is None: ref=k
    assert ref==k
    assert len(a)==192
    s=np.array([x['metrics'] for x in a]).reshape(64,3,6,2).sum(1)
    def metric(ss):
     return (ss[...,0]/ss[...,1]).mean(-1)
    score=float(metric(s.sum(0)))
    sampled=metric(s[indices].sum(1))
    if mode=='product':
     baseline=sampled
    low,high=np.quantile(sampled-baseline,[.025,.975])
    stats[mode]=[score,float(low),float(high)]
   res[model+'_'+fb]=stats
 return res
def summarize(data,mode):
    rows=[r for r in data if r['mode']==mode]
    a,b,err,ip=np.asarray([r['norm2'] for r in rows]).transpose(2,0,1)
    return [np.mean(err.sum(0)/b.sum(0)),err.sum()/b.sum(),
       np.mean(ip/np.sqrt(np.maximum(a*b,1e-40))),np.max(np.sqrt(a/b)),np.mean([r['k'] for r in rows])],err.sum(0)/b.sum(0)

ranks=analyze(path)
energy=[json.loads(s) for s in (path/'timing.jsonl').read_text().splitlines()]
assert len(energy)==24
md=['# Can KP save energy by making one participation decision?','',
    'A frozen-state pilot on the RTX 5080. It measures energy per step and error against dense KP. No new end-to-end model was trained. The saved H2 model was used for the final state, so these are conditional measurements.','',
    '## GPU energy and runtime','']
measured=[]
for arm,label in [('dense','Full KP'),('H2','H2'),('local_prefix','H2 count replay, dense transport'),
                  ('shared','Shared path'),('path_prefix','Shared count replay'),('fixed','Fixed KP schedule replay')]:
    row=[label]
    for name in ['initial','final']:
        z=[t for t in energy if t['state']==name and t['arm']==arm]
        assert len(z)==2
        row+=[round(np.mean([v['j'] for v in z]),4),round(np.mean([v['ms'] for v in z]),3)]
    measured.append(row)
md+=table(['Method','Initial J/step','Initial ms','H2 checkpoint J/step','H2 checkpoint ms'],measured)
md+=['The candidate sent 29.11 of 32 examples through the convolutional learning path at initialization and 13.63 at the H2 checkpoint in the timing windows. A single admission decision is used for the weight gradients and feedback products. All examples still contribute to the forward and classifier. Actual implementation gathers saved tensors on demand. It does not remove full-batch storage.','',
    'Each reported value averages two order-reversed windows of 384 minibatches after 128 warmup steps. The same 64 pre-augmented CIFAR-10 training batches were cycled. The NVML cumulative GPU energy counter was differenced with synchronization at both ends. Training-mode operators, momentum and KP kernels were executed with zero learning rate and zero decay. Model weights were checked for equality after timing. BatchNorm running statistics can change but training uses minibatch statistics. Final feedback was reconstructed approximately using the known decay and initial mismatch.','',
    'H2 uses dynamic masks and its normal internal bookkeeping, without the training runner’s additional epoch telemetry. The prefix controls reuse exact counts but take contiguous rows without the dynamic decisions or inverse weights. Fixed uses 512 sampled full-length batches from the prior schedule. These controls diagnose cost and do not represent equivalent updates. Energy cannot be compared directly with historical 50-epoch sampled-power totals. Only two timing windows were measured. Small differences are unresolved.','',
    '## Fidelity to full KP','',
    'Normalized error is the sum of squared weight-gradient differences across 64 batches divided by the summed squared dense target norm per convolution, then averaged equally across six convolutions. Lower is better. Uniform takes the first k shuffled examples with the same realized count. Every comparison used the same logits. Forced full admission matched dense KP gradients at both states.','']
data=[]
for name in ('initial','final'):
    d=json.loads((path/(name+'_probe.json')).read_text())
    for mode in ('shared','uniform','H2'):
        met,_=summarize(d,mode)
        data.append([name,mode,round(met[0],4),round(met[2],4),round(met[3],3)])
md+=table(['State','Method','Normalized error','Mean cosine','Largest norm ratio'],data)
md+=['## What matters in the decision?','',
     'Each method assigns the same sorted probabilities to different examples. The same random draws per rank fix the count and inverse weights for each comparison. Three draws per batch, 64 batches. The interval is a paired percentile bootstrap over batches with 3,000 resamples. It describes diagnostic uncertainty for this model, not variation across training seeds. Symmetric uses the current forward weights for the reverse maps. It is a frozen check of the same mechanism relative to its own dense reference, not an accuracy or energy comparison of trained BP models.','']
data=[]
for state,arms in ranks.items():
    for label,(v,lo,hi) in arms.items():
        data.append([state,label,round(v,5),'reference' if label=='product' else f'{lo:.5f} to {hi:.5f}'])
md+=table(['State','Ranking','Normalized error','95% interval for error minus product'],data)
md+=['At the H2 checkpoint, ranking by returning credit alone slightly wins under a different aggregation that pools raw squared errors across all six layers (0.14235 vs 0.14342). The product advantage over credit alone is sensitive to layer weighting. Error and shuffled rankings are worse under both aggregations.','',
    '## Stress checks','']
s=json.loads((path/'stress.json').read_text())
a=np.asarray(s['samples'])
b=np.asarray(s['final'])
q=b[b[:,0]==32]
assert len(q)==1406
md+=[f"Replaying the H1-A masks to just before step 45 gave a Conv1 gradient norm of {s['reference']['prefix'][0]:,.2f} with the historical three-example mask and {s['reference']['full'][0]:.2f} with full KP. Over 128 draws on that same batch, the candidate ranged from {a[:,1].min():.2f} to {a[:,1].max():.2f} with a median of {np.median(a[:,1]):.2f}. It retained {a[:,0].min():.0f} to {a[:,0].max():.0f} examples. Different counts and different choices both contribute.",'',
     f"At the H2 final weights, {len(q)} complete training batches retained between {q[:,1].min():.0f} and {q[:,1].max():.0f} rows, averaging {q[:,1].mean():.2f}. The largest sampled-to-dense gradient norm ratio across convolutional layers was {q[:,2:].max():.3f}. The remaining batch had eight examples and retained {int(b[-1,1])}. This does not preclude smaller samples on a new learning trajectory.",'',
     '## Reproducibility','',
     'From the repository root, replace DEST with a fresh output directory and run these modules in order. The scripts use the existing local H1-A, H2 and fixed KP artifacts.','',
     '~~~text','python -m ng_continuous.h2_energy DEST','python -m ng_continuous.h2_path_stress DEST','python -m ng_continuous.h2_rank_audit DEST','python -m ng_continuous.h2_energy_report DEST','~~~']
(path/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
print(*md[:14],sep='\n')
print(md[-10])

