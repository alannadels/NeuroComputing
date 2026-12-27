"""Reconcile trial log, recorded participation and model state for each H3 execution path."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from .emergent_report import table
from .h3_power import BP, FIXED, REFERENCE, digest, preflight, read, rows
from .h3_power_report import write_csv
from .h3_report import verify_saved_weights
from .h3_compact_train import PREVIOUS

BATCH = np.r_[np.full(1406,32),8]
COST = np.array([305528832,452984832,452984832,452984832,188743680,39845888,2117632])
FORWARD = 949364736


def check(root):
    preflight()
    folders={'BP':BP, 'Fixed KP':FIXED, 'Original q=2':REFERENCE, 'Optimized q=2':root/'b32_s7_h3_compact_q2',
             'Original q=3':PREVIOUS/'b32_s7_h3_q3','Optimized q=3':root/'b32_s7_h3_compact_q3'}
    ref=read(REFERENCE/'config.json')
    baseline=rows(BP)
    epochs=[]
    results={}
    alignment={}
    histories={}
    for key,folder in folders.items():
        cfg=read(folder/'config.json')
        hist=histories[key]=rows(folder)
        result=read(folder/'result.json')
        assert len(hist)==50 and len(baseline)==50 and 0<result['test']<1
        for k in ('initial','seed','epochs','arch','ds','batch','lr','mom','decay','gpu','torch','native'):
            assert cfg[k]==ref[k],(key,k)
        h3=key not in ('BP','Fixed KP')
        if h3:
            assert cfg.get('q',2)==int(key[-1])
            for module,sha in cfg['source'].items():
                assert digest(Path(__file__).with_name(module+'.py'))==sha,(key,module)
            alignment[key]=verify_saved_weights(folder,cfg)
            sizes=np.load(folder/'schedule.npy').reshape(50,len(BATCH))
            assert ((sizes>=0)&(sizes<=BATCH)).all()
        elif key=='Fixed KP':
            fixed=np.load(folder/'schedule.npy').reshape(50,len(BATCH),7)
            assert (fixed[:,:,-1]==BATCH).all()
        pmac=0.
        for i,r in enumerate(hist):
            assert (r['order'],r['lr'])==(baseline[i]['order'],baseline[i]['lr'])
            assert r['epoch']==i+1 and r['steps']==1407
            if i>=2:
                assert abs(r['rolling']-np.mean([t['val'] for t in hist[i-2:i+1]]))<1e-12
            extra=0
            if h3:
                k=sizes[i]
                n=int(k.sum())
                assert n==r['selected'] and abs(n/45000-r['participation'])<1e-12
                assert (k.min(),k.max(),(k==0).sum(),(k==1).sum())==(r['min_k'],r['max_k'],r['zero'],r['one'])
                np.testing.assert_allclose(r['rows'],[k.mean()]*6+[BATCH.mean()])
                backward=4214784*45000+1890975744*n
                extra=4099*45000+2048*n
                assert extra==r['extra_macs']
            else:
                backward=int(COST.sum()*45000 if key=='BP' else fixed[i].sum(0)@COST)
            pmac+=(45000*FORWARD+backward+extra)/1e15
            assert abs(pmac-r['pmac'])<1e-9
            prev=hist[i-1] if i else dict(sec=0.,kj=0.,mib=0.)
            dt=r['sec']-prev['sec']
            energy=r['kj']-prev['kj']
            assert min(energy,dt)>0 and r['mib']>=prev['mib']
            epochs.append(dict(method=key,epoch=i+1,validation_pct=100*r['val'],
                        rolling_pct=100*r['rolling'] if i>=2 else None,energy_kj=r['kj'],
                        pmac=r['pmac'],peak_mib=r['mib'],seconds=r['sec'],epoch_kj=energy,
                        epoch_watts=1000*energy/dt,ms_step=1000*dt/1407,avg_conv1_rows=r['rows'][0],
                        backward_pct=float(100*backward/(45000*COST.sum()))))
        assert all(result['final'][k]==r[k] for k in ('epoch','val','rolling','kj','pmac','mib','sec'))
        results[key]=dict(method=key,test_pct=round(result['test']*100,4),validation_pct=r['val']*100,
                          rolling_pct=r['rolling']*100,energy_kj=r['kj'],pmac=r['pmac'],peak_mib=r['mib'],
                          seconds=r['sec'],avg_watts=1000*r['kj']/r['sec'],ms_step=r['sec']*1000/70350,
                          conv_pct=float(sizes.sum()/22500) if h3 else None)
    write_csv(root/'comparison.csv',list(results.values()))
    write_csv(root/'comparison_epochs.csv',epochs)
    (root/'alignment.json').write_text(json.dumps(alignment,indent=2))
    print('PASS all initializations, 300 epochs of image order and LR, MAC estimates, participation, states and KP residuals')
    return folders,histories,results,epochs


@torch.no_grad()
def paired(root,folders,results):
    """Optional post-training comparison on the same images, with fixed checkpoints."""
    from ng_v1_frozen.cifar10_four import ref,images
    net=ref.build_vgg8b(3,32,10).cuda().eval()
    test=ref.build_loaders('cifar10',ref.CIFAR/'data/raw',7)['test'].dataset
    x,y=images(test)
    assert len(y)==10000
    prep=ref.Prep('CIFAR10',torch.device('cuda'),True,7)
    pred={}
    for key,folder in folders.items():
        net.load_state_dict(torch.load(folder/'final.pt',map_location='cpu',weights_only=True))
        out=torch.cat([net(prep(x[idx].float()/255,False)).argmax(1)
                       for idx in torch.arange(len(y),device='cuda').split(256)])
        pred[key]=(out==y).cpu().numpy()
        assert int(pred[key].sum())==round(results[key]['test_pct']*100),key
    records=[]
    for q in [2,3]:
        name=f'Optimized q={q}'
        for k in ['BP','Fixed KP',f'Original q={q}']:
            delta=pred[name].astype(float)-pred[k].astype(float)
            mean=100*delta.mean()
            spread=1.96*100*delta.std(ddof=1)/np.sqrt(len(delta))
            records.append(dict(optimized=name,control=k,optimized_only=int((delta>0).sum()),
                         control_only=int((delta<0).sum()),difference_pp=round(mean,2),
                         lower_pp=round(mean-spread,3),upper_pp=round(mean+spread,3)))
    write_csv(root/'paired_test.csv',records)
    print('Verified all six test scores from saved checkpoints')
    return records


def report(root):
    folders,hist,results,epochs=check(root)
    md=['# H3 execution experiment','',
        'VGG8B on CIFAR-10 with batch 32, seed 7 and 50 epochs. Both optimized runs trained from the same initialization as the four previously measured controls. The q=3 run preceded q=2. Each epoch used 45,000 training examples and 5,000 validation examples. Each final model was evaluated on the 10,000 test examples.','',
        '## Matched results','']
    md+=table(['Method','Test %','Val %','Last 3 val %','GPU kJ','PMAC','Peak MiB','Seconds','Mean W','ms/step'],
              [[k,*[round(r[t],d) for t,d in zip(('test_pct','validation_pct','rolling_pct','energy_kj','pmac','peak_mib','seconds','avg_watts','ms_step'),(2,2,2,2,4,2,1,1,3))]] for k,r in results.items()])
    md+=['## Differences from the controls','',
        'Each row subtracts the listed control from the optimized result. Positive accuracy and negative resource differences favor optimized H3.','']
    cols=('test_pct','energy_kj','pmac','peak_mib','seconds','avg_watts')
    md+=table(['Optimized','Control','Test points','GPU kJ','PMAC','Peak MiB','Seconds','Mean W'],
       [[f'q={q}',k]+[round(results[f'Optimized q={q}'][t]-results[k][t],4 if t=='pmac' else 2) for t in cols]
        for q in (2,3) for k in (f'Original q={q}','BP','Fixed KP')])
    if (root/'paired_test.csv').is_file() or '--paired' in sys.argv:
        if '--paired' in sys.argv:
            paired(root,folders,results)
        import csv
        with (root/'paired_test.csv').open(encoding='utf-8') as paired_file:
            pairs=list(csv.DictReader(paired_file))
        md+=['## Paired test comparison','',
             'The two count columns show how often each model was correct when the other missed the same image. The approximate 95% interval uses the sample standard deviation of the per-image difference in correctness divided by the square root of 10,000, with a normal multiplier of 1.96. These descriptive intervals condition on the saved models. They omit training-seed variation and multiple-comparison adjustment.','']
        md+=table(['Model','Control','Model only','Control only','Test points','Lower','Upper'],[list(r.values()) for r in pairs])
    md+=['## Convolution participation','',
         'The classifier uses every example. Each admitted example carries a single inverse-probability weighted signal down all six convolutional layers. The learning rule still uses the product of feature and incoming KP signal norms divided by the within-batch power mean, capped at one. Neither exponent sets the number of examples.','']
    md+=table(['Method','Overall %','Epoch 1 %','Epoch 10 %','Epoch 25 %','Epoch 50 %','Steps with k of 0 or 1'],
           [[k,round(results[k]['conv_pct'],2)]+[round(100*h[i]['participation'],2) for i in (0,9,24,49)]+[sum(t['zero']+t['one'] for t in h)]
            for k,h in hist.items() if results[k]['conv_pct'] is not None])
    md+=['## Training energy to validation targets','',
         'First epoch and cumulative GPU kJ at a three-epoch mean validation accuracy threshold. These retrospective figures use validation only.','']
    def hit(h,t):
        r=next((r for r in h if (r['rolling'] or 0)>=t/100-1e-12),None)
        return f"{r['epoch']} / {r['kj']:.2f}" if r else 'Missed'
    md+=table(['Target']+list(hist),[[f'{t}%']+[hit(h,t) for h in hist.values()] for t in (90,91,92,93)])
    bench=read(root/'bench.json')
    md+=['## Separate component timing','',
         'All variants used the same q=2 checkpoint with q=3 selection, identical training batches, frozen parameters and the same participation counts. Two windows of 384 steps per variant followed 128 warmup steps each, with the order reversed in the second pass. Means of the two windows follow. The benchmark keeps a smaller data buffer than training. Short energy windows were unstable, so compare energy using the 50-epoch runs above.','']
    md+=table(['Enabled change','ms/step','Mean peak MiB','Mean selected rows'],
              [[k,round(r['ms'],3),round(r['mib'],2),round(r['rows'],3)] for k,r in bench['means'].items()])
    md+=['## Implementation and interpretation','',
         '- Selection uses a small CUDA graph to replay the original norm and probability calculation. A warp ballot preserves the order of admitted rows and applies the original credit scaling. One host wait remains for the exact convolution batch size.',
         '- Storage uses the original numerical forward operations. It keeps one byte per pooling window for the winning position or an inactive marker. A single kernel gathers selected positions, unpools the message and gates it. Unpooled ReLUs use the selected input of the next convolution. No forward example is dropped.',
         '- The deterministic equivalence test covers 12 updates per exponent, including short batches. It checks logits, sampled indices, probabilities, gradients on all 23 parameter tensors, BatchNorm state, momentum and KP feedback. Timed training uses the original GPU settings, where roundoff in convolution reductions can change later trajectories. A single seed cannot resolve small accuracy differences.',
         '- The training audit checked starting weights, order hashes, learning rates, all 70,350 steps per run, PMAC accounting and final KP feedback discrepancies. MAC counts are estimates. Indexing and memory movement affect time and measured energy.',
         '- Training energy integrates GPU board power during training epochs. Setup, graph construction, validation and test are excluded. The peak is PyTorch allocated memory, including selector scratch and excluding non-PyTorch driver memory. Fixed KP inherits its counts from NG-V1, with a dense classifier. Its cost excludes obtaining the earlier schedule. BP and fixed KP were reused from separate sessions and did not receive the H3-specific kernels.',
         '','## Run directories','',*[f'- {k} — `{p.as_posix()}`' for k,p in folders.items()]]
    (root/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print('\n'.join(md[:55]))
    return epochs,list(results.values())

if __name__=='__main__':
    torch.set_num_threads(3)
    report(Path(sys.argv[1]))

