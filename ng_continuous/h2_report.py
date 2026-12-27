"""Recompute H2 work and compare the completed trial with historical controls."""
import sys
import hashlib
from .emergent_report import BP, DENSE, FIXED, read, rows, table
from pathlib import Path
import numpy as np

H1=Path('neuron-games/runs/vgg8b-h1a-20261226-1238/b32_s7_h1a')
PREV=Path('neuron-games/runs/vgg8b-emergent-20261225-2243')

def report(out):
    h2=out/'b32_s7_h2'
    models={'BP':BP,'Full KP':DENSE,'Fixed KP':FIXED,'Local KP (1)':PREV/'b32_s7_local_kp',
            'Local KP (4)':PREV/'cost_sweep/confirm/b32_s7_price4','H1-A':H1,'H2':h2}
    c=read(h2/'config.json')
    hist=rows(h2)
    for key,sha in c['source'].items():
        assert hashlib.sha256(Path(__file__).with_name(key+'.py').read_bytes()).hexdigest().upper()==sha
    assert len(hist)==50 and c['initial']==read(BP/'config.json')['initial']
    assert all(r['order']==s['order'] and r['lr']==s['lr'] for r,s in zip(hist,rows(BP)))
    assert (h2/'final.pt').stat().st_size>1000000
    counts=np.load(h2/'schedule.npy')
    expected=np.load(h2/'expected.npy')
    assert counts.shape==expected.shape==(70350,8)
    b=np.tile(np.r_[np.full(1406,32),8],50)
    assert (counts>=0).all() and (counts<=b[:,None]).all()
    assert (expected>=0).all() and (expected<=b[:,None]).all()
    costs=np.array(c['costs'])
    f=c['forward']
    t=c['transport_macs']
    assert f==costs.sum() and t==f-costs[0]
    w=counts.sum(0)@costs
    pmac=(b.sum()*(f+t)+w+sum(r['extra_macs'] for r in hist))/1e15
    plasticity=w/(f*b.sum())
    work=(w+b.sum()*t)/((f+t)*b.sum())
    np.testing.assert_allclose([pmac,plasticity,work],
        [hist[-1]['pmac'],np.mean([r['plasticity'] for r in hist]),np.mean([r['work'] for r in hist])])
    np.testing.assert_allclose(counts.reshape(50,-1,8).mean(1),[r['rows'] for r in hist])
    np.testing.assert_allclose(expected.reshape(50,-1,8).mean(1),[r['expected'] for r in hist])
    print('Verified initial parameters, epoch ordering, learning rates, source, local counts and work.')
    md=['# H2 on CIFAR-10 with VGG8B','',
        'One fresh seed-7 trial, batch 32, 50 epochs, 45,000 training examples per epoch. Historical controls were run separately. H2 matched the BP initialization, order hashes and learning rates. Differences are descriptive and do not establish statistical superiority.','']
    data=[]
    for name,folder in models.items():
        info=read(folder/'result.json')
        a=info['final']
        data.append([name,round(info['test']*100,2),round(a['val']*100,2),round(a['kj'],2),
                     round(a['pmac'],4),round(a['mib'],2),round(a['sec'],1)])
    print(data)
    md+=table(['Method','Test %','Val %','GPU kJ','PMAC','Peak MiB','Training seconds'],data)
    md+=['## Participation','',
        f'Local affine weight updates used {plasticity:.2%} of their dense MACs. Credit transport used 100%. The combined backward affine work was {work:.2%} of dense. Expected participation was {(expected.sum(0)@costs)/(f*b.sum()):.2%} for local weight updates. Full transport and full forward computation together cost {b.sum()*(f+t)/1e15:.4f} PMAC even if local updates cost nothing.','',
        'The table gives mean numbers of participating examples per local weight update. The last batch each epoch has eight examples. Biases follow their weight mask. BatchNorm retains full participation.','']
    print(md[-3])
    tab=[[r['epoch'],round(100*r['val'],2),round(100*r['plasticity'],2),round(100*r['work'],2),
          *[round(v,2) for v in r['rows']]] for r in hist if r['epoch'] in [1,5,10,15,20,25,30,35,40,45,50]]
    layers=['Conv'+str(i+1) for i in range(6)]+['FC1','FC2']
    md+=table(['Epoch','Val %','Weight %','Backward %']+layers,tab)
    print(tab)
    md+=table(['Layer','Expected rows','Actual rows','Fewest rows','Most rows','Zero-row batches','One-row batches'],
        [[name,round(expected[:,i].mean(),3),round(counts[:,i].mean(),3),counts[:,i].min(),
          counts[:,i].max(),int((counts[:,i]==0).sum()),int((counts[:,i]==1).sum())] for i,name in enumerate(layers)])
    if (out/'variance.json').exists():
        v=read(out/'variance.json')
        md+=['## Does scoring help at matched expected work?','',
             'At each frozen state, compare the exact conditional squared error of the sampled affine gradient against independent uniform sampling with the same expected count per layer and batch. Both estimators use inverse-probability weighting and dense KP feedback. Each of 32 training batches contributes the sum of squared individual gradient norms times (1/p − 1). Zero gradients contribute zero. Ratios below one favor H2. The final feedback weights are approximated by decaying the initial feedback discrepancy over 70,350 steps. This check measures sampling variance, not end-to-end accuracy.','']
        md+=table(['Layer','H2 / uniform, initial','H2 / uniform, final'],
             [[name]+[round(v[s]['ratio'][i],4) for s in ['initial','final']] for i,name in enumerate(layers)]
             +[['Pooled']+[round(v[s]['pooled'],4) for s in ['initial','final']]])
    md+=['## Verification','',
         'The training runner checked every example probability against the layer RMS and every realized count against the random draws before discarding the full row logs. The retained schedule and expected counts were checked again against all epoch summaries. Estimated PMACs include an allowance for norms and reweighting. Runtime and energy include GPU indexing, logging transfers and memory traffic. No forward change or participation schedule was applied.','',
         'H1-A and H2 differ in both credit transport and sample selection. Their accuracy difference cannot isolate either mechanism. Full KP and fixed KP give useful reference points but do not replace matched-mask controls.']
    (out/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')


if __name__=="__main__":
    report(Path(sys.argv[1]))

