"""Independently recompute costs and check the saved H3 training history."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .emergent_report import BP, FIXED, read, rows, table
from ng_v1_frozen.cifar10_four import ref


def verify_saved_weights(folder, cfg):
    # The first convolution has no feedback transport. For all other weights
    # mirrored optimizer motion implies this discrepancy up to FP32 roundoff.
    torch.manual_seed(cfg["seed"])
    net=ref.build_vgg8b(3,32,10)
    initial=hashlib.sha256(b"".join(w.detach().numpy().tobytes() for w in net.parameters())).hexdigest()
    assert initial==cfg["initial"]
    gen=torch.Generator().manual_seed(7919+cfg["seed"])
    final=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
    saved=torch.load(folder/'learning_state.pt',map_location='cpu',weights_only=True)
    assert len(saved['feedback'])==7 and saved['steps']==70350
    assert all(torch.isfinite(w).all() for w in final.values())
    assert all(torch.isfinite(s['momentum_buffer']).all() for s in saved['optimizer']['state'].values())
    discrepancies={}
    for name,w in net.named_parameters():
        if name not in saved['feedback']:
            continue
        delta0=(torch.rand(w.shape,generator=gen)*2-1)/np.sqrt(w[0].numel()).item()-w.detach()
        delta=saved['feedback'][name]-final[name]
        contraction=(1-cfg['decay'])**saved['steps']
        residual=float((delta-delta0*contraction).norm()/delta0.norm())
        assert residual<1e-4,(name,residual)
        discrepancies[name]=dict(ratio=float(delta.norm()/delta0.norm()),residual=residual)
    assert len(discrepancies)==7
    return discrepancies


def check(out):
    h3=out/'b32_s7_h3'
    models={'BP':BP,'Fixed KP':FIXED,'H3':h3}
    c=read(h3/'config.json')
    for key,sha in c['source'].items():
        assert hashlib.sha256(Path(__file__).with_name(key+'.py').read_bytes()).hexdigest().upper()==sha
    histories={label:rows(folder) for label,folder in models.items()}
    for label,folder in models.items():
        other=read(folder/'config.json')
        for key in ('initial','seed','epochs','arch','ds','batch','lr','mom','decay','gpu','torch','native'):
            assert c[key]==other[key],(label,key)
        hist=histories[label]
        assert len(hist)==50
        for i,r in enumerate(hist):
            assert (r['order'],r['lr'])==(histories['BP'][i]['order'],histories['BP'][i]['lr'])
            assert r['epoch']==i+1 and r['steps']==1407
            if i>=2:
                assert abs(r['rolling']-sum(t['val'] for t in hist[i-2:i+1])/3)<1e-12
            if i:
                assert all(r[k]>hist[i-1][k] for k in ('kj','sec','pmac'))
    counts=np.load(h3/'schedule.npy')
    fixed=np.load(FIXED/'schedule.npy')
    b=np.r_[np.full(1406,32),8]
    assert counts.shape==(70350,) and fixed.shape==(70350,7)
    counts=counts.reshape(50,-1)
    fixed=fixed.reshape(50,-1,7)
    assert ((counts>=0)&(counts<=b)).all()
    assert (np.diff(fixed,axis=2)>=0).all() and (fixed[:,:,-1]==b).all()
    f=949364736
    dense=2*f-3538944
    # Fixed KP transports FC1 only on the Conv6 prefix. H3 transports the
    # full classifier signal up to the shared decision on the trunk.
    costs=np.array([305528832,452984832,452984832,452984832,188743680,39845888,2117632])
    assert costs.sum()==dense
    denom=45000*dense
    cumulative={name:0 for name in models}
    data=[]
    for i,k in enumerate(counts):
        h=histories['H3'][i]
        selected=int(k.sum())
        assert h['selected']==selected and h['min_k']==k.min() and h['max_k']==k.max()
        assert h['zero']==(k==0).sum() and h['one']==(k==1).sum()
        np.testing.assert_allclose(h['rows'],[k.mean()]*6+[b.mean()])
        back={'BP':denom,'Fixed KP':int(fixed[i].sum(0)@costs),'H3':4214784*45000+1890975744*selected}
        ex=4099*45000+2048*selected
        assert ex==h['extra_macs']
        assert abs(back['H3']/denom-h['work'])<1e-12
        for label,hist in histories.items():
            r=hist[i]
            cumulative[label]+=45000*f+back[label]+(ex if label=='H3' else 0)
            assert abs(cumulative[label]/1e15-r['pmac'])<1e-9,(label,i,r['pmac'],cumulative[label]/1e15)
            data.append(dict(method=label,epoch=i+1,validation_pct=100*r['val'],
                rolling_pct=100*r['rolling'] if r['rolling'] is not None else None,
                energy_kj=r['kj'],pmac=r['pmac'],peak_mib=r['mib'],seconds=r['sec'],
                backward_pct=100*back[label]/denom,avg_conv1_rows=float(r['rows'][0]),
                learning_rate=r['lr'],epoch_kj=r['kj']-(hist[i-1]['kj'] if i else 0)))
    with (out/'comparison_epochs.csv').open('w',newline='') as fobj:
        writer=csv.DictWriter(fobj,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    alignment=verify_saved_weights(h3,c)
    (out/'feedback_check.json').write_text(json.dumps(alignment,indent=2))
    print('Verified all 50 orders and rates, schedules, PMACs and seven KP feedback tensors.')
    print(alignment)
    totals=[]
    for label,folder in models.items():
        r=read(folder/'result.json')
        h=histories[label][-1]
        assert all(r['final'][k]==h[k] for k in ('epoch','val','rolling','kj','pmac','mib','sec')) and 0<=r['test']<=1
        row=dict(method=label,test_pct=round(r['test']*100,3),validation_pct=round(h['val']*100,3),
             energy_kj=h['kj'],pmac=h['pmac'],peak_mib=h['mib'],seconds=h['sec'],
             avg_watts=1000*h['kj']/h['sec'],backward_pct=float(np.mean([x['backward_pct'] for x in data if x['method']==label])))
        totals.append(row)
    with (out/'comparison.csv').open('w',newline='') as fobj:
        w=csv.DictWriter(fobj,fieldnames=list(totals[0]))
        w.writeheader()
        w.writerows(totals)
    md=['# H3 versus BP and fixed KP','',
        'One fresh H3 trial on VGG8B and CIFAR-10. All three runs used batch 32, seed 7, the same initial parameters, the same 50 image-order hashes and the same cosine learning rates. BP and fixed KP are previously completed controls. A single seed and separate GPU sessions limit conclusions about small differences.','']
    md+=table(['Method','Test %','Val %','GPU kJ','PMAC','Peak MiB','Seconds','Avg W','Backward %'],
        [[r['method'],r['test_pct'],r['validation_pct'],round(r['energy_kj'],2),round(r['pmac'],4),
          round(r['peak_mib'],2),round(r['seconds'],1),round(r['avg_watts'],1),round(r['backward_pct'],2)] for r in totals])
    md+=['## Changes relative to the controls','']
    h=totals[-1]
    md+=table(['H3 minus','Test points','kJ','PMAC','MiB','Seconds'],[[r['method']]+
          [round(h[key]-r[key],4 if key=='pmac' else 2) for key in ['test_pct','energy_kj','pmac','peak_mib','seconds']] for r in totals[:2]])
    md+=['## Energy to validation targets','',
         'The first epoch at which the mean validation accuracy over three consecutive epochs reached the target. Entries show epoch and cumulative GPU kJ. The final test set was evaluated only after training.','']
    def reach(label,target):
        r=next((a for a in histories[label] if (a['rolling'] or 0)>=target/100-1e-12),None)
        return f"{r['epoch']} / {r['kj']:.2f}" if r else 'Missed'
    md+=table(['Target']+list(models),[[f'{target}%']+[reach(label,target) for label in models] for target in [85,90,91,92,93]])
    md+=['## Emergent participation','',
         f"H3 selected {int(counts.sum()):,} of 2,250,000 examples ({counts.sum()/2250000:.2%}) for all six convolutional layers. Classifier participation stayed full. Of 70,350 steps, {(counts==0).sum():,} selected no examples and {(counts==1).sum():,} selected one. The final batch of each epoch had eight examples.",'']
    md+=table(['Epoch','BP val %','Fixed KP val %','H3 val %','H3 mean rows','H3 conv %','H3 kJ'],[
        [i+1]+[round(histories[label][i]['val']*100,2) for label in models]+[round(counts[i].mean(),2),
        round(100*counts[i].sum()/45000,2),round(histories['H3'][i]['kj'],2)] for i in [0,4,9,14,19,24,29,34,39,44,49]])
    md+=['## Implementation and verification','',
        'The shared-path implementation from the frozen pilot was used unchanged. The classifier sends KP credit for all examples. At its input boundary, each example is admitted with probability equal to its feature norm times the returning signal norm divided by the batch RMS of those products, capped at one. The signed message is scaled by the inverse probability once. All convolutional weight and feedback operations reuse the same selected examples. BatchNorm still couples examples, so exact unbiasedness through the network is not assumed.','',
        'Momentum SGD used a starting learning rate of 0.1 and momentum 0.9. KP mirrored optimizer displacements with decay 0.0001 per step. Initial parameters, dense classifier participation, the logged counts, source hashes, and the final KP feedback differences were checked. All three runs used 45,000 training examples, 5,000 validation examples and 10,000 test examples.','',
        'GPU energy integrates sampled board power during training only. Peak memory is maximum PyTorch allocation during training. The MAC estimate counts forward and backward affine operations. H3 additionally includes the norm and weighting allowance. Indexing, memory movement and kernel overhead are reflected in energy and time. The fixed control replays predefined layer-specific prefixes with full classifier updates. H3 retains the full forward eligibility state before selecting rows.','',
        'Control directories relative to the repository root','',*[f'- {label} — `{folder.as_posix()}`' for label,folder in models.items()]]
    (out/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print('\n'.join(md[:43]))
    return data,totals


if __name__=='__main__':
    torch.set_num_threads(3)
    check(Path(sys.argv[1]))

