"""Compare confidence with the same-batch KP target on held-out probes."""
import sys, json, csv
from pathlib import Path
import numpy as np
from .emergent_report import table

NAMES=["initial","dense2","h1a2","dense216","h1a216","dense50","h1a50"]


def evaluate(path):
    result=[]
    diagnostics=[]
    for name in NAMES:
        data=np.load(path/(name+".npz"))
        pairs=data["probes"]
        rho=float(data["history"])
        # Signed EMA on 32 calibration pairs, before any evaluation.
        est=pairs[0]
        for pair in pairs[1:]:
            est=rho*est+(1-rho)*pair
        ks=data["counts"]
        k=ks[:,None]
        x,y,z=data["scores"].mean(axis=0).transpose(2,0,1)
        np.testing.assert_allclose(x,np.broadcast_to(x[-1],x.shape))
        s,n=est.transpose(2,0,1)
        s=s.clip(min=0)
        def gain(s,n,k):
            return np.divide(k*s,k*s+n,out=np.zeros_like(k*s),where=k*s+n>0)
        a=gain(s,n,k)
        fixed=gain(s[-1],n[-1],k)
        simple=np.broadcast_to(k/ks[-1],a.shape)
        finite=a+(1-a)*simple
        gains={"raw":np.ones_like(a),"memory":np.zeros_like(a),"H1":a,"fraction":simple,
               "finite":finite,"H1_full_cal":fixed}
        def err(g):
            return np.maximum(x-2*g*y+g*g*z,0)
        # Use the same S,N for each pair of counterfactual counts.
        marginal=[]
        for j,kk in enumerate(ks[:-1]):
            after=gain(s[j],n[j],ks[j+1])
            predicted=s[j]*(after-a[j])
            actual=err(a)[j]-(x[j+1]-2*after*y[j+1]+after**2*z[j+1])
            marginal.append((predicted,actual))
        pred,real=np.stack(marginal).transpose(1,0,2)
        assert np.all(pred>=-1e-12)
        best=np.argmax(pred,1)
        valid=pred.max(1)>0
        pos=(pred>0)
        diagnostics.append([name,int(valid.sum()),int(((best==real.argmax(1))&valid).sum()),
                            int((real[pos]>0).sum()),int(pos.sum()),int((real[~pos]>0).sum()),int((~pos).sum())])
        np.savez(path/(name+"_metrics.npz"),predicted=pred,actual=real,counts=ks,signal=s,noise=n,
                 **{key:err(g)/x for key,g in gains.items()})
        for j,kk in enumerate(ks):
            for method,g in gains.items():
                ratio=err(g)[j]/x[j]
                retained=g[j]*y[j]/x[j]
                result.append(dict(checkpoint=name,k=kk,method=method,
                    error=ratio.mean(),projection=retained.mean(),pooled_error=err(g)[j].sum()/x[j].sum(),
                    gain=g[j].mean(),wins_vs_fraction=int((err(g)[j]<err(simple)[j]).sum()),
                    zero_gain=int((g[j]==0).sum())))
    with (path/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    return result,diagnostics



def main(path):
    baseline, diag = evaluate(path)
    alternate, _ = evaluate(path/"count")
    replay=json.loads((path.parent/"replay.json").read_text())
    def pick(data,name,k,method):
        return next(v for v in data if v['checkpoint']==name and v['k']==k and v['method']==method)
    md=['# Testing confidence-weighted KP updates on frozen VGG8B states','',
        'CIFAR-10, batch 32, seed 7. These are local update diagnostics. No validation or test examples were used for measurement. No new 50-epoch model was trained.','',
        '## Update error with 12 retained rows out of 32','',
        'The target is the full KP mean on the same batch. Subtract the previous normalized momentum h from both the target and the retained proposal. The error is the sum of squared differences divided by the sum of squared target innovations across 64 evaluation batches, averaged equally across seven groups. Zero is exact. Returning memory alone gives one. Projection measures the component along the target innovation relative to its squared norm. It is not cosine similarity.','']
    metrics=[]
    for name in NAMES:
        row=lambda m:pick(baseline,name,12,m)
        metrics.append([name,*[round(row(m)['error'],4) for m in ['raw','H1','fraction','finite']],
                        round(row('H1')['projection'],4),round(row('fraction')['projection'],4)])
    md+=table(['State','Raw','H1 gain','k/B','Finite batch gain','Projection H1','Projection k/B'],metrics)
    md+=['With gain a, the local gradient estimate is h + a (g_k − h). H1 uses kS/(kS + N), with signed S clipped after smoothing. The finite batch comparison uses a + (1 − a) k/B. It accounts for shared examples in a sample and the full-batch target under an independent additive noise model. The k/B control also interpolates from h. The raw proposal uses a = 1.','',
        '## Does marginal utility identify where more traces help?','',
        'For adjacent diagnostic counts, compare U(k2) − U(k1) using U(k) = kS²/(kS+N) to the actual drop in held-out squared error. S and N are held fixed at the smaller count for both gains. The table counts how often the predicted best group gave the largest improvement among seven groups. The next comparison instead ranks the actual improvement under simple k/B interpolation. Both rankings use absolute error reductions. These comparisons do not account for nested path costs.','']
    ranking=[]
    for name, tested, hits, *_ in diag:
        met=np.load(path/(name+"_metrics.npz"))
        pred,actual=met['predicted'],met['actual']
        full=np.load(path/(name+'.npz'))['scores'].mean(0)[:,:,0]
        err=met['fraction']*full
        alt=err[:-1]-err[1:]
        zero=pred==0
        ranking.append([name,str(hits)+' / '+str(tested),str(int((pred.argmax(1)==alt.argmax(1)).sum()))+' / 7',
                        str(int((alt[zero]>0).sum()))+' / '+str(int(zero.sum()))])
    md+=table(['State','Best group with H1','Best group with k/B','Zero predicted benefit, k/B improved'],ranking)
    md+=['## First-layer gradient norm at startup','',
        'This second replay forced every recorded stage count. Four measurements use the same weights and identical forward logits before the recorded update. Full KP uses all labels. Prefix uses only the first k examples through the existing sparse path. Padded uses only those k labels but transports credit through all 32 examples. Corrected keeps the sparse path and changes only the divisor for BatchNorm backward reductions. It is equivalent locally to zero-padding omitted drives then keeping the first k output drives.','']
    md+=table(['Step','k','Full KP','Prefix','Padded','Corrected'],[
        [i,replay['history'][int(i)-1][1]]+[round(m[key][0],4) for key in ('full','prefix','padded','corrected')] for i,m in replay['probes'].items()])
    md+=['## Testing the BatchNorm change across frozen batches','',
         'Each cell compares the raw prefix error with the corrected prefix error under the same metric as above. The paired forward outputs are unchanged. The last column is the number of evaluation batches where the correction lowered total squared error at k = 4.','']
    count=[]
    for name in NAMES:
        a=np.load(path/(name+'.npz'))
        b=np.load(path/'count'/(name+'.npz'))
        x,y=a['scores'],b['scores']
        diff=np.max(np.abs(x[:,-1]-y[:,-1]))/np.max(np.abs(x[:,-1]))
        print(name,'full relative max drift',diff)
        ix=list(a['counts']).index(4)
        def total(s):
            return (s[:,ix,:,0]-2*s[:,ix,:,1]+s[:,ix,:,2]).sum(1)
        count.append([name]+['%.3g / %.3g'%(pick(baseline,name,k,'raw')['error'],pick(alternate,name,k,'raw')['error']) for k in [1,2,4,12,24]]+[str(int((total(y)<total(x)).sum()))+' / 64'])
    md+=table(['State','k=1','k=2','k=4','k=12','k=24','Lower error at k=4'],count)
    md+=['## Protocol and limitations','',
         'Initial means the untrained model. Dense2 and h1a2 start after two identical full updates and should be counted only once. Dense216 and h1a216 are early training replays. An exploratory free replay differed on 7 of 216 steps, so both the paired evaluation and the step comparison use the recorded masks. The step comparison was replayed separately. GPU arithmetic can differ slightly between executions. Dense50 and h1a50 load the saved epoch-50 parameters. Their checkpoints omit optimizer state, so feedback was approximated from initial discrepancy times per-layer decay and momentum was estimated over 64 separate frozen batches.','',
         'Calibration used 32 pairs of disjoint training batches with shared pre-pair memory, 2,048 sampled coordinates per affine and EMA retention 0.92. Evaluation used 64 other training batches, with every affine coordinate scored. The same batches were reused across states. Each diagnostic query uses one common prefix length across all groups. The tested counts are measurement points and impose no participation policy. BatchNorm running buffers are restored after frozen checks.','',
         'These measurements concern the KP gradient proposal before the optimizer. They cannot establish how a given training policy would change final accuracy.']
    print('metrics',metrics,'ranking',ranking,'count',count,sep='\n')
    (path/'report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')


if __name__=='__main__':
    main(Path(sys.argv[1]))

