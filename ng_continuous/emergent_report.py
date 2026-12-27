"""Verify the per-layer decisions and report the results without using CUDA."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from collections import OrderedDict

BP=Path('neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp')
DENSE=Path('neuron-games/runs/vgg8b-kp-20261225-2003/full/b32_s7_dense')
FIXED=Path('neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head')
CAPPED=Path('neuron-games/runs/vgg8b-intrinsic-fresh-20261225-2230/b32_s7_kp_game')

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def rows(p):
    return [json.loads(x) for x in (p/"epochs.jsonl").read_text().splitlines()]

def table(labels,data):
    return ["| "+" | ".join(str(x) for x in row)+" |" for row in [labels,["---"]*len(labels),*data]]+[""]

def check(p):
    c=read(p/"config.json")
    h=rows(p)
    assert c['initial']==read(BP/'config.json')['initial']
    assert all(a['order']==b['order'] and a['lr']==b['lr'] for a,b in zip(h,rows(BP)))
    assert len(h)==c['epochs']
    for key,dig in c['source'].items():
        source=Path(__file__).with_name(key+'.py')
        if key=='emergent_trial' and 'price' not in c:
            source=p.parent/'original_runner.py'
        assert hashlib.sha256(source.read_bytes()).hexdigest().upper()==dig
    z,r,q,m=[np.load(p/(f+'.npy')) for f in ('schedule','requests','probabilities','moments')]
    n=len(h)*1407
    assert z.shape==r.shape==q.shape==(n,7)
    assert np.array_equal(z,np.maximum.accumulate(r,axis=1))
    b=np.tile(np.r_[np.full(1406,32),8],len(h))
    price=c.get('price',1)
    costs=np.array(c['costs'])
    assert np.all((q>=0)&(q<=1))
    assert np.array_equal(q[0],np.ones(7))
    ix=np.searchsorted(m[:,0],np.arange(n),side='right')-1
    v=m[ix[1:],1::2]
    d=m[ix[1:],2::2]
    ratio=np.divide(c['forward_unit']*v,b[1:,None]*price*costs*d,out=np.ones_like(d),where=d>0)
    np.testing.assert_allclose(q[1:],np.minimum(np.sqrt(ratio),1.),rtol=1.e-10)
    rng=np.random.default_rng(c['seed']+32719)
    for j in range(0,n,1407):
        u=rng.random(45000)
        assert np.array_equal((u[:-8].reshape(-1,32,1)<q[j:j+1406,None,:]).sum(1),r[j:j+1406])
        assert np.array_equal((u[-8:,None]<q[j+1406]).sum(0),r[j+1406])
    pmac=(b.sum()*c['forward']+z.sum(0)@costs+sum(t['extra_macs'] for t in h))/1e15
    assert abs(pmac-h[-1]['pmac'])<1e-9
    if len(h)==50:
        assert (p/'final.pt').stat().st_size>1000000 and read(p/'result.json')['test'] is not None
    else:
        assert read(p/'result.json')['test'] is None
    print(p.name,len(h), 'verified. work',round(z.sum(0)@costs/(b.sum()*costs.sum()),4),
          'avg rows',z.mean(0).round(2),'min rows',z.min(0),'peak',round(h[-1]['mib'],2))
    return [round(100*z.sum(0)@costs/(b.sum()*costs.sum()),2),round(100*r.sum(0)@costs/(b.sum()*costs.sum()),2),
            int((z==0).sum()),int((z==1).sum())]

def main(root):
    sweep=root/"cost_sweep"
    fresh=root/"b32_s7_local_kp"
    models=OrderedDict([('BP',BP),('Full KP',DENSE),('Fixed KP',FIXED),('Previous capped rule',CAPPED),('Local KP, price 1',fresh)])
    local=[fresh]
    verified={fresh:check(fresh)}
    details=[]
    if (sweep/'selection.json').exists():
        sel=read(sweep/'selection.json')
        details+=['## Five-epoch price screen','',
          'Only the cost multiplier changed. Every screen used the first five epochs of the same cosine schedule. No test set was read. Eligibility required strictly lower energy, estimated MACs and peak allocated memory than BP over five epochs. Selection maximized average validation accuracy over epochs 3–5, breaking ties by energy and then lower price.','']
        data=[]
        for entry in sel['candidates']:
            v=entry['price']
            p=sweep/'screen'/f'b32_s7_price{v}'
            info=check(p)
            data.append([v,round(entry['validation']*100,3),round(entry['kj'],3),round(entry['pmac'],4),round(entry['mib'],2),info[0],', '.join(entry['misses']) or 'pass'])
        details+=table(['Price','Mean val %','kJ','PMAC','Peak MiB','Backward %','Missed limits'],data)
        if sel['winner']:
            v=sel['winner']['price']
            p=sweep/'confirm'/f'b32_s7_price{v}'
            if (p/'result.json').exists():
                verified[p]=check(p)
                models[f'Local KP, price {v}']=p
                local.append(p)
    text=['# Local participation in Neuron Games','',
       'VGG8B on CIFAR-10, batch 32, seed 7. The earlier comparison runs were reused. Every full trial starts from the same random initialization and uses 50 epochs of 45,000 training images. The 5,000 validation images are separate from the 10,000 test images.','',
       '## Final results','']
    data=[]
    for label,p in models.items():
        a=read(p/'result.json')
        u=a['final']
        h=rows(p)
        target=next((r for r in h if (r['rolling'] or 0)>=.92),None)
        data.append([label,round(100*a['test'],2),round(100*u['val'],2),round(u['kj'],2),round(u['pmac'],4),round(u['mib'],2),round(u['sec'],1),str(target['epoch'])+' / '+str(round(target['kj'],2)) if target else 'miss'])
    text+=table(['Method','Test %','Val %','GPU kJ','PMAC','Peak MiB','Seconds','92% rolling val, epoch / kJ'],data)
    text+=details
    for p in local:
        price=read(p/'config.json').get('price',1)
        h=rows(p)
        w,u,n0,n1=verified[p]
        text+=[f'## Local KP at price {price}','',f'Local requests represented {u}% of full backward affine MACs. After accounting for the feedback path, actual participation was {w}%. Across all seven groups and 70,350 steps, {n0} group updates retained zero examples and {n1} retained one.','']
        text+=table(['Epoch','Conv1','Conv2','Conv3','Conv4','Conv5','Conv6','Head','Backward %','Val %'],[
            [r['epoch']]+[round(x,2) for x in r['rows']]+[round(100*r['work'],2),round(100*r['val'],2)] for r in h if r['epoch'] in (1,5,10,20,30,40,50)])
    text+=[r"""## Learning rule

Each group estimates the squared size of individual KP innovations \(V\) and their mean innovation's squared size \(Q\). An innovation is a local per-example weight contribution minus the previous normalized SGD momentum. The two estimates use 32 sampled weight coordinates every 36 optimizer steps, with exponential smoothing of 0.92. Every decision uses past evidence only. There is no prior schedule, fixed total work limit, separate learned controller or minimum trace count. The cold start uses full KP.

The cost of adding one trace is \(c\) affine MACs, including feedback transport. The reference \(u\) is average forward MACs per example per group. With actual batch length \(B\) and cost multiplier \(\lambda\), minimize the following error and cost proxy

\[
J(p)=\frac{V}{BQ}(p^{-1}-1)+\lambda p c/u,\qquad
p^*=\min(1,\sqrt{u V/(B\lambda c Q)}).
\]

The first term is motivated by the sampling variance of an inverse-probability estimate of fixed innovations. The actual update averages retained rows, so this is a heuristic criterion. It is not an unbiasedness or convergence claim. A group without a usable scale defaults to full participation. Since \(V\ge Q\) on active observations, the formula itself favors larger probabilities in inexpensive layers. The cost reference and smoothing choices are still modeling assumptions.

Every example gets a shared uniform draw across groups. Requests are independent across examples. A cumulative maximum ensures that every earlier-layer request has the later traces needed for KP transport. The shuffled examples are stored as nested prefixes. All examples pass through the unchanged forward network. An inactive population skips its parameter step and can participate again next batch. Active layers use the frozen universal operators and ordinary momentum SGD, with feedback mirroring the actual displacement. No additional participation multiplier is applied.

GPU energy and time exclude validation and test. Peak memory is PyTorch peak allocated memory during training including resident data. PMACs count affine work and sampled probes. Optimizer, data movement, normalization and indexing costs appear in measured time and energy. The results use one seed, and CUDA kernels can vary between runs. The historical baselines were timed in other sessions.

The verification script checks initialization and minibatch order, reconstructs local probabilities from the previous recorded moments, replays the random draws and nesting, and reconciles estimated MACs. The per-step arrays are available in each run folder.
"""]
    (root/'report.md').write_text('\n'.join(text),encoding='utf-8')

if __name__=='__main__':
    main(Path(sys.argv[1]))

