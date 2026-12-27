"""Validate H3 extensions against prior paired trials. Write all outcomes without selecting a winner."""
import json
import statistics as stats
import sys
from pathlib import Path

import numpy as np
import torch

from ng_v1_frozen.cifar10_four import ref, images, accuracy
from .h3_ablation_report import folder, lines, validate, save, write_csv, read, SEEDS, NAMES
from .h3_ablation_game import macs
from .h3_ablation_train import N,COUNTS
from .h3_joint_fixed import PRIOR
from .h3_joint_train import epoch_macs
from .h3_joint_game import KEYS
from .v1_ablations import digest
from .emergent_report import table
from .h3_ablation_energy import PAGE

LABELS={**NAMES,'fixed_sym':'Fixed sym 13','fixed_sym_k16':'Fixed sym 16','joint':'Joint KP'}
ORDER=('bp32','bp16','dense_kp','fixed_sym','fixed_sym_k16','fixed_kp','random_kp','h3_sym','h3_kp','joint')
NEW=('fixed_sym_k16','joint')


def verify_new(d,seed,arm):
    h=lines(d)
    cfg=read(d/'config.json')
    result=read(d/'result.json')
    bp=folder(PRIOR,seed,'bp32')
    refcfg=read(bp/'config.json')
    assert len(h)==50 and cfg['arm']==arm and cfg['seed']==seed
    assert all(cfg[k]==refcfg[k] for k in ('initial','epochs','seed','batch','ds','lr','mom','native','decay','gpu','torch'))
    assert cfg['full_classifier'] and cfg['mode']==('kp' if arm=='joint' else 'symmetric')
    for name,sha in cfg['source'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==sha
    counts=np.load(d/'schedule.npy').reshape(50,-1)
    assert ((counts>=0)&(counts<=COUNTS)).all()
    total=0
    for i,(r,c,b) in enumerate(zip(h,counts,lines(bp))):
        assert r['epoch']==i+1 and r['steps']==len(COUNTS) and r['order']==b['order'] and r['lr']==b['lr']
        assert r['selected']==c.sum() and abs(r['participation']-c.sum()/N)<1e-12
        np.testing.assert_allclose(r['rows'],[c.mean()]*6+[N/len(c)])
        if arm=='fixed_sym_k16':
            np.testing.assert_array_equal(c,COUNTS//2)
            work,extra=macs('fixed_sym',N,int(c.sum()))
        else:
            work,extra=epoch_macs('joint',int(c.sum()))
            assert all(0<=r[k]<=1.000001 for k in KEYS)
            assert r['mean_p']<=r['mean_h3_p']+1e-6
        total+=work
        assert extra==r['extra_macs'] and abs(total/1e15-r['pmac'])<1e-9
        if i>=2: assert abs(r['rolling']-stats.mean(x['val'] for x in h[i-2:i+1]))<1e-12
        if i: assert r['kj']>h[i-1]['kj'] and r['sec']>h[i-1]['sec']
    if arm=='joint':
        fb=read(d/'feedback_check.json')
        assert len(fb)==7 and sum(t['projected_correction'] for t in fb.values())==1
    assert all(result['final'][k]==r[k] for k in ('epoch','val','rolling','mib','sec','pmac','kj'))
    assert 0<result['test']<1 and (d/'final.pt').is_file()
    z=dict(seed=seed,arm=arm,batch=32,test_pct=round(100*result['test'],4),val_pct=100*r['val'],
           rolling_pct=100*r['rolling'],energy_kj=r['kj'],pmac=r['pmac'],peak_mib=r['mib'],
           seconds=r['sec'],watts=r['kj']*1000/r['sec'],conv_pct=float(counts.sum()/22500),
           steps=counts.size,previous=False)
    for t in (90,91,92,93):
        hit=next((q for q in h if (q['rolling'] or 0)>=t/100-1e-12),None)
        z[f'epoch{t}']=hit['epoch'] if hit else None
        z[f'kj{t}']=hit['kj'] if hit else None
    return z


@torch.no_grad()
def test_scores(root,records):
    net=ref.build_vgg8b(3,32,10).cuda().eval()
    audit=[]
    for s in SEEDS:
        x,y=images(ref.build_loaders('cifar10',ref.CIFAR/'data/raw',s)['test'].dataset)
        prep=ref.Prep('CIFAR10',torch.device('cuda'),True,s)
        for arm in NEW:
            if (s,arm) not in records:continue
            pt=root/f's{s}_{arm}'/'final.pt'
            net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
            score=accuracy(net,prep,x,y,torch.arange(len(y),device='cuda'))
            assert len(y)==10000 and round(100*score,4)==records[s,arm]['test_pct']
            audit.append(dict(seed=s,arm=arm,correct=round(score*len(y)),images=len(y),sha256=digest(pt)))
    write_csv(root/'checked_models.csv',audit)
    print('Replayed',len(audit),'checkpoints')


def report(root):
    records={}
    diagnostics=[]
    for s in SEEDS:
        for a in ORDER:
            if a in NEW:
                p=root/f's{s}_{a}'
                if not (p/'result.json').exists():continue
                r=verify_new(p,s,a)
            else:
                p=folder(PRIOR,s,a)
                r=validate(PRIOR,s,a)
                r['previous']=True
            h=lines(p)
            if a=='joint':
                for z in h:
                    diagnostics.append(dict(seed=s,epoch=z['epoch'],**{k:z[k] for k in KEYS},
                                        changed_draws=round(z['mask_flip_rate']*N),participation=z['participation'],
                                        ratio_to_pure=z['boundary_ratio']/z['pure_ratio']))
            records[s,a]=dict(**r,curve=[[round(t['kj'],4),round(100*t['rolling'],5),t['epoch']] for t in h[2:]])
    if '--verify-models' in sys.argv:test_scores(root,records)
    write_csv(root/'comparison.csv',[{k:v for k,v in z.items() if k!='curve'} for z in records.values()])
    if diagnostics: write_csv(root/'diagnostics.csv',diagnostics)
    metrics=('test_pct','energy_kj','pmac','peak_mib','seconds','conv_pct')
    digits=(2,2,4,2,1,2)
    averages=[]
    for a in ORDER:
        trials=[v for (s,k),v in records.items() if k==a]
        if not trials:continue
        summary=dict(method=LABELS[a],n=len(trials))
        for k in metrics:
            summary[k]=stats.mean(t[k] for t in trials)
            summary[k+'_sd']=stats.stdev(t[k] for t in trials) if len(trials)>1 else None
        averages.append(summary)
    write_csv(root/'means.csv',averages)
    md=['# H3, fixed participation and projected feedback consistency','',
        'VGG8B on CIFAR-10. Fifty epochs with seeds 7, 8 and 9 on the same RTX 5080. All rows except BP 16 use batch 32. Each new trial reused the initialization, learning rates and image order of the corresponding earlier controls. The reference results come from earlier GPU sessions.','',
        '## Training outcomes','',
        'The test and GPU energy columns show mean ± sample standard deviation across seeds. Other columns are means.','']
    def fmt(r,k,d):
        mean=round(r[k],d)
        return f"{mean:.{d}f} ± {r[k+'_sd']:.{d}f}" if r[k+'_sd'] is not None and k in ('test_pct','energy_kj') else str(mean)
    md+=table(['Method','Seeds','Test %','GPU kJ','PMAC','Peak MiB','Seconds','Conv %'],
            [[r['method'],r['n']]+[fmt(r,k,d) for k,d in zip(metrics,digits)] for r in averages])
    pairs=[]
    md+=['## Paired differences','',
         'Rows subtract the control from the first method on the same seeds. The accuracy list is in seed order. Fewer kJ, MiB or seconds favor the first method.','']
    side=[]
    for a,b in [('h3_kp','bp32'),('h3_kp','fixed_sym'),('h3_kp','fixed_sym_k16'),('h3_kp','random_kp'),('h3_kp','h3_sym'),
                ('joint','h3_kp'),('joint','fixed_sym_k16'),('joint','bp32')]:
        subset=[]
        for s in SEEDS:
            if (s,a) not in records or (s,b) not in records: continue
            diff=dict(seed=s,method=a,control=b,**{k:records[s,a][k]-records[s,b][k] for k in metrics})
            pairs.append(diff)
            subset.append(diff)
        if subset:
            side.append([LABELS[a],LABELS[b],', '.join(f"{r['test_pct']:+.2f}" for r in subset)]+
                    [round(stats.mean(t[k] for t in subset),d) for k,d in zip(metrics,digits)][:5])
    write_csv(root/'pairs.csv',pairs)
    md+=table(['Method','Control','Seed gaps (pp)','Mean pp','kJ','PMAC','MiB','Seconds'],side)
    md+=['## Testing the feedback interaction','',
        'At fixed participation, symmetric and KP use the same 13 shuffled rows per full batch. In adaptive H3 each arm makes its own selections. The interaction is the adaptive KP advantage over adaptive symmetric minus the fixed KP advantage over fixed symmetric. This describes whole policies. It cannot isolate the effect of feedback for identical adaptive draws.','']
    def gap(s,a,b):
        return records[s,a]['test_pct']-records[s,b]['test_pct']
    effects=[]
    for s in SEEDS:
        fixed=gap(s,'fixed_kp','fixed_sym')
        ad=gap(s,'h3_kp','h3_sym')
        effects.append([s,round(fixed,2),round(ad,2),round(ad-fixed,2)])
    md+=table(['Seed','Fixed KP effect (pp)','Adaptive KP effect (pp)','Interaction (pp)'],effects)
    md+=['## Energy at common validation targets','',
         'First crossing of a three-epoch rolling validation mean. A numeric entry requires every corresponding seed to reach the target. Individual results and misses are in comparison.csv. Training continued for 50 epochs.','']
    targets=[]
    for a in ORDER:
        subset=[r for (s,k),r in records.items() if k==a]
        if not subset:continue
        cells=[]
        for t in (90,91,92,93):
            hits=[r[f'kj{t}'] for r in subset if r[f'kj{t}'] is not None]
            cells.append(f'{stats.mean(hits):.2f} kJ' if len(hits)==len(subset) else f'{len(hits)}/{len(subset)} reached')
        targets.append([LABELS[a]]+cells)
    md+=table(['Method','90%','91%','92%','93%'],targets)
    if diagnostics:
        md+=['## Is the new mechanism active?','',
            'Changed decisions compare the original H3 probability and penalized probability with the same random draws on each joint trajectory. The feedback column divides the measured final discrepancy norm by that predicted under pure KP decay. A ratio below one means the extra feedback correction reduced discrepancy.','']
        diag=[]
        for s in SEEDS:
            z=[t for t in diagnostics if t['seed']==s]
            if not z: continue
            changes=sum(t['changed_draws'] for t in z)
            diag.append([s,changes,round(changes/22500,5),sum(t['changed_draws'] for t in z[10:]),round(z[-1]['ratio_to_pure'],5)])
        md+=table(['Seed','Changed of 2,250,000','Changed %','Changes after epoch 10','Feedback ratio'],diag)
    md+=['## Scope','',
        'Fixed symmetric feedback uses live forward weights for reverse credit, with no independent KP matrix. Only participation is fixed. The 16-row rule uses four of eight in tail batches. It was chosen as a neighboring resource level after seeing the original H3 and 13-row results. It has its own measured energy. The measured costs may differ. Two fixed counts cover a limited part of the possible schedules.','',
        'These are exploratory comparisons. The H3 exponent was selected during earlier seed-7 work. Three previously examined seeds on one model and dataset cannot establish generalization, equivalence or a publication outcome. The GPU figures cover training only and exclude setup and evaluation. The peak records allocated PyTorch memory. Estimated MACs include the joint matrix products.','',
        'The formulas, assumptions and numerical checks are documented in [method.md](method.md). See [energy.html](energy.html) for the interactive comparison.']
    save(root/'report.md','\n'.join(md)+'\n')
    print('\n'.join(md[:64]).encode('ascii',errors='replace').decode())
    payload=json.dumps(dict(records=list(records.values()),names=LABELS,arms=ORDER),allow_nan=False,separators=(',',':'))
    page=PAGE.replace('__PAYLOAD__',payload).replace('of 24 results','of 30 results').replace('all eight methods','all ten methods')
    page=page.replace("const colors={","const colors={joint:'#0078ca',fixed_sym_k16:'#93770d',")
    page=page.replace('Both fixed controls use 13 of 32 shuffled rows or 3 of 8 in the last batch.',
        'Fixed controls use 13/32 or 16/32 shuffled rows and 3/8 or 4/8 on the tail. Joint KP adds a projected feedback consistency step. Earlier controls were reused across measurement sessions.')
    page=page.replace('<div class="cards" id="cards"></div>','''<header><label>Compare &nbsp;<select id="main"></select></label><label>With &nbsp;<select id="reference"></select></label></header><div class="cards" id="cards"></div>''')
    page=page.replace('function draw(){',"""for(const field of ['main','reference']){
 $(field).innerHTML=arms.map(a=>'<option value="'+a+'">'+names[a]+'</option>').join('');
 $(field).onchange=draw;
}
$('main').value='joint';$('reference').value='fixed_sym_k16';
function draw(){""")
    page=page.replace("const h=items.find(t=>t.a==='h3_kp'), b=items.find(t=>t.a==='bp32');",
        "const h=items.find(t=>t.a===$('main').value), b=items.find(t=>t.a===$('reference').value);")
    page=page.replace("'H3 KP vs BP 32 · test accuracy'","names[h.a]+' vs '+names[b.a]+' · test'").replace(
         "'Training energy saved',(b.x-h.x).toFixed(2)+' kJ', (100*(1-h.x/b.x)).toFixed(1)+'% of BP energy saved'",
         "'Energy difference',signed(h.x-b.x)+' kJ', signed(100*(h.x/b.x-1))+'% relative to '+names[b.a]").replace(
         "'Training time saved',(b.val('seconds')-h.val('seconds')).toFixed(1)+' s','Average across selected runs'",
         "'Memory difference',signed(h.val('peak_mib')-b.val('peak_mib'))+' MiB',signed(h.val('seconds')-b.val('seconds'))+' s training time difference'")
    page=page.replace('tr[data-a="h3_kp"]','tr[data-m="main"]').replace('tr[data-a="bp32"]','tr[data-m="ref"]')
    page=page.replace("""'<tr data-a="'+a+'"><td style="color:'""",
        """'<tr data-a="'+a+'" data-m="'+(a===$('main').value?'main':a===$('reference').value?'ref':'')+'"><td style="color:'""")
    page=page.replace("t.a==='h3_kp'?3.6:2.2","t===h||t===b?3.6:1.8")
    save(root/'energy.html',page)


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    report(Path(sys.argv[1]))

