"""Paired H3 power-mean sensitivity and execution report."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .emergent_report import table
from .h3_power import preflight, REFERENCE, BP, FIXED, read, rows, digest
from .h3_report import verify_saved_weights


def write_csv(path,records):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def compare(root):
    preflight()
    protocol=read(root/'protocol.json')
    assert protocol['source']==digest(Path(__file__).with_name('h3_power.py'))
    models={"BP":BP,"Fixed KP":FIXED}
    for q in (1,2,3,4):
        models[f"q={q}"]=REFERENCE if q==2 else root/f'b32_s7_h3_q{q}'
    history={k:rows(path) for k,path in models.items()}
    ref=read(REFERENCE/'config.json')
    totals=[]
    epochs=[]
    checks={}
    b=np.r_[np.full(1406,32),8]
    first=3538944
    f=949364736
    dense=2*f-first
    for key,folder in models.items():
        c=read(folder/'config.json')
        h=history[key]
        assert len(h)==50
        for k in ('initial','seed','epochs','arch','ds','batch','lr','mom','decay','gpu','torch','native'):
            assert c[k]==ref[k],(key,k)
        if key.startswith("q="):
            assert c.get("q",2)==int(key[-1])
            for module,sha in c["source"].items():
                assert digest(Path(__file__).with_name(module+'.py'))==sha,(key,module)
            checks[key]=verify_saved_weights(folder,c)
            sizes=np.load(folder/'schedule.npy').reshape(50,1407)
            assert ((sizes>=0)&(sizes<=b)).all()
        fx=np.load(FIXED/'schedule.npy').reshape(50,1407,7)
        cost=np.array([305528832,452984832,452984832,452984832,188743680,39845888,2117632])
        total_macs=0
        for i,r in enumerate(h):
            assert r["epoch"]==i+1 and r["steps"]==1407
            assert (r['order'],r['lr'])==(history['BP'][i]['order'],history['BP'][i]['lr'])
            if i>=2:
                assert abs(r['rolling']-np.mean([v['val'] for v in h[i-2:i+1]]))<1e-12
            extra=0
            if key=='BP':
                work=dense*45000
            elif key=='Fixed KP':
                work=int(fx[i].sum(0)@cost)
            else:
                k=sizes[i]
                n=int(k.sum())
                assert n==r["selected"] and abs(n/45000-r['participation'])<1e-12
                assert (k.min(),k.max(),(k==0).sum(),(k==1).sum())==(r['min_k'],r['max_k'],r['zero'],r['one'])
                np.testing.assert_allclose(r['rows'],[k.mean()]*6+[b.mean()])
                work=4214784*45000+1890975744*n
                extra=4099*45000+2048*n
                assert extra==r['extra_macs']
            total_macs+=45000*f+work+extra
            assert abs(total_macs/1e15-r['pmac'])<1e-9
            prev=h[i-1] if i else {'kj':0,'sec':0}
            kj=r['kj']-prev['kj']
            dt=r['sec']-prev['sec']
            assert kj>0 and dt>0
            epochs.append(dict(method=key,epoch=i+1,validation_pct=r['val']*100,
                rolling_pct=100*r['rolling'] if i>=2 else None,energy_kj=r['kj'],seconds=r['sec'],
                pmac=r['pmac'],peak_mib=r['mib'],epoch_kj=kj,avg_conv1_rows=r["rows"][0],
                backward_pct=100*work/(dense*45000),epoch_watts=1000*kj/dt))
    # Use the stated validation filter before considering any test scores.
    eligible=[k for k in models if k.startswith("q=") and
               history[k][-1]['rolling']>=history["BP"][-1]["rolling"]-1e-12]
    chosen=min(eligible,key=lambda k:history[k][-1]['kj']) if eligible else None
    print("Validation-qualified",eligible,"lowest energy",chosen)
    for key,folder in models.items():
        res=read(folder/'result.json')
        r=history[key][-1]
        assert all(res['final'][k]==r[k] for k in ('epoch','val','rolling','pmac','mib','kj','sec'))
        totals.append(dict(method=key,test_pct=round(res['test']*100,4),validation_pct=r['val']*100,
                     rolling_pct=r['rolling']*100,energy_kj=r['kj'],pmac=r['pmac'],peak_mib=r['mib'],
                     seconds=r['sec'],avg_watts=1000*r['kj']/r['sec'],
                     backward_pct=float(np.mean([t['backward_pct'] for t in epochs if t['method']==key]))))
    write_csv(root/'comparison.csv',totals)
    write_csv(root/'comparison_epochs.csv',epochs)
    (root/'alignment.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    md=['# H3 power-mean sweep','',
        'VGG8B on CIFAR-10, batch 32, seed 7, 50 epochs. Three fresh runs used q=3, q=4 and q=1 in that order. The q=2 reference is the original RMS run. BP and fixed KP also came from earlier sessions. The validation criterion uses the final three-epoch mean. Final test scores are descriptive. The reference test result was already known.','']
    md+=table(['Method','Test %','Final val %','Three-epoch val %','GPU kJ','PMAC','MiB','Seconds','Avg W','Backward %'],
        [[r['method'],round(r['test_pct'],2),round(r['validation_pct'],2),round(r['rolling_pct'],3),
         round(r['energy_kj'],2),round(r['pmac'],4),round(r['peak_mib'],2),round(r['seconds'],1),
         round(r['avg_watts'],1),round(r['backward_pct'],2)] for r in totals])
    md+=[f"The lowest-energy H3 setting meeting BP’s {totals[0]['rolling_pct']:.2f}% three-epoch validation mean was {chosen}."
         if chosen else "No H3 setting matched the final BP three-epoch validation mean.",'',
         '## What fixed KP uses','',
         'The fixed KP arm uses a replay interface. We reconstructed its counts from the earlier NG-V1 run. On complete batches the construction distributes each layer’s total over the horizon using integer rounding and a shared random ordering. The short batches preserve the source counts. Classifier participation was set to full. All 70,350 steps matched across the seven columns. The earlier controller determined the totals indirectly. There was no online participation adaptation and the energy to obtain those totals is excluded.','',
         '## H3 participation','',
         'Only the power-mean exponent changes. Admission probability is min(1, score / power mean), using the product of feature norm and returning KP signal norm. The classifier stays dense. The selected rows carry signed messages through all six convolutions after a single inverse-probability correction. Higher q gives no larger probabilities for fixed scores. Model trajectories change the scores.','']
    md+=table(['Exponent','Total conv %','Epoch 1 %','Epoch 10 %','Epoch 25 %','Epoch 50 %','Minimum k','Steps with k of 0 or 1'],
        [[k,round(sum(r['selected'] for r in h)/22500,2),*[round(100*h[i]['participation'],2) for i in (0,9,24,49)],
          min(t['min_k'] for t in h),sum(t['zero']+t['one'] for t in h)] for k,h in history.items() if k.startswith('q=')])
    md+=['## Energy to validation targets','',
         'Each cell gives the first epoch and cumulative training energy in kJ at which a three-epoch mean met the target.','']
    def hit(k,target):
        r=next((t for t in history[k] if (t['rolling'] or 0)>=target/100-1e-12),None)
        return f"{r['epoch']} / {r['kj']:.2f}" if r else "Missed"
    md+=table(['Target']+list(models),[[f'{t}%']+[hit(k,t) for k in models] for t in (90,91,92,93)])
    md+=['## Power and runtime','']
    md+=table(['Arm','First 10 epochs kJ','Next 20 kJ','Last 20 kJ','ms/step','J/step'],
        [[k,round(h[9]['kj'],2),round(h[29]['kj']-h[9]['kj'],2),round(h[-1]['kj']-h[29]['kj'],2),
          round(h[-1]['sec']*1000/70350,3),round(h[-1]['kj']*1000/70350,3)] for k,h in history.items()])
    if (root/'profile.json').is_file():
        prof=read(root/'profile.json')
        md+=['## Separate GPU execution profile','',
            'All exponents were applied to the same frozen q=2 final model and feedback tensors, using 64 pre-augmented training batches. Each time averages two reverse-order windows of 256 steps after 64 warmups. The online column uses ordinary H3. Cached replays the same example indices and probabilities for free. Prefix uses the same counts as contiguous prefixes and omits dynamic selection and reweighting. This last control changes which examples are used and how the classifier message is computed. It measures execution cost only.','']
        md+=table(['Arm','Mean k','Online ms','Cached ms','Prefix ms','Online minus cached ms'],
             [[f'q={q}',round(v['rows'],2),*[round(v['ms'][name],3) for name in ['online','cached','prefix']],
             round(v['ms']['online']-v['ms']['cached'],3)] for q,v in sorted(prof.items())])
        md+=['CUDA events in a separate instrumented pass include stream idle time and instrumentation overhead. Intervals are in milliseconds. The compaction interval includes the data-dependent index operation.','']
        md+=table(['Arm','Forward','Head','Score and draw','Compact','Rescale','Conv and gathers','Optimizer'],
            [[f'q={q}']+[round(t,4) for t in v['phase_ms'].values()] for q,v in sorted(prof.items())])
    md+=['## Verification','',
        'Checked identical initial weights, image order hashes, cosine learning rates and training split size across the runs. Reconstructed estimated MACs from layer costs and actual counts. Verified finite model and momentum tensors and the KP feedback discrepancy in all seven feedback matrices. Estimated PMAC includes the same small scoring allowance for each q. Exact power-function overhead, indexing and data movement appear in runtime and energy. The logged energy integrates GPU board power during training only. Peak memory is PyTorch allocated memory. Devices and software versions matched, but one seed and separate measurement sessions limit comparisons of small differences.','',
        'Local experiment folders','',*[f'- {label} — `{folder.as_posix()}`' for label,folder in models.items()]]
    (root/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print('\n'.join(md[:-8]))
    return epochs,totals


if __name__=='__main__':
    torch.set_num_threads(3)
    compare(Path(sys.argv[1]))

