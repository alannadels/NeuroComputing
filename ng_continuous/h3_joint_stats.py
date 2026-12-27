"""Exploratory seed-level paired estimates for the H3 study. No pooled image tests."""
import csv
import math
import statistics as st
import sys
from pathlib import Path
from .h3_ablation_report import save,write_csv,NAMES
from .emergent_report import table

def paired(values):
    assert len(values)==3
    m=st.mean(values)
    se=st.stdev(values)/math.sqrt(3)
    # For two degrees of freedom, the two-sided t tail is
    # 1 - |t| / sqrt(2+t^2). Invert the expression for the 95% critical t.
    critical=math.sqrt(2*.95**2/(1-.95**2))
    prob=1-abs(m)/math.sqrt(m*m+2*se*se) if (se or m) else 1.
    positive=sum(v>0 for v in values)
    nonzero=sum(v!=0 for v in values)
    tail=min(positive,nonzero-positive)
    p_sign=min(1.,2*sum(math.comb(nonzero,j) for j in range(tail+1))/2**nonzero)
    return dict(seed7=values[0],seed8=values[1],seed9=values[2],mean=m,sd=st.stdev(values),
                lower=m-critical*se,upper=m+critical*se,p_t=prob,p_sign=p_sign)


def main(root):
    with (root/'comparison.csv').open() as f:
        rows={(int(r['seed']),r['arm']):r for r in csv.DictReader(f)}
    assert len(rows)==30
    labels={**NAMES,'fixed_sym':'Fixed sym 13','fixed_sym_k16':'Fixed sym 16','joint':'Joint KP'}
    records=[]
    for a,b in [('h3_kp','fixed_kp'),('h3_kp','fixed_sym'),('h3_kp','fixed_sym_k16'),('h3_kp','h3_sym'),
                ('h3_kp','random_kp'),('h3_kp','bp32'),('h3_kp','bp16'),('joint','h3_kp'),('joint','fixed_sym_k16')]:
        for metric in ('test_pct','energy_kj','seconds','peak_mib','pmac'):
            vals=[float(rows[s,a][metric])-float(rows[s,b][metric]) for s in (7,8,9)]
            records.append(dict(method=labels[a],control=labels[b],metric=metric,**paired(vals)))
    effects=[(float(rows[s,'h3_kp']['test_pct'])-float(rows[s,'fixed_kp']['test_pct']))-
             (float(rows[s,'h3_sym']['test_pct'])-float(rows[s,'fixed_sym']['test_pct'])) for s in (7,8,9)]
    records.append(dict(method='Interaction',control='13-row fixed pair',metric='test_pct',**paired(effects)))
    write_csv(root/'paired_statistics.csv',records)
    md=['# H3 paired comparisons','',
        'Three paired runs per method, with seeds 7, 8 and 9. Each difference subtracts the control from the first method. Accuracy is in percentage points. Negative resource differences mean the first method used less.','',
        'The 95% intervals and two-sided t tests assume independent, normally distributed seed differences. With three pairs this assumption is difficult to assess. The exact two-sided sign test uses only the direction of each nonzero difference under equal probabilities of winning and losing. Its smallest possible p value with three nonzero pairs is 0.25. It tests a different hypothesis from the paired t test.','',
        'These are exploratory, unadjusted comparisons. The same test set and seeds have been used repeatedly. Seed 7 informed the H3 exponent choice. GPU variability across sessions and alternative hyperparameters are outside these intervals. Failure to detect a difference does not establish equivalence.','',
        'The interaction subtracts the adaptive gain under symmetric feedback from the adaptive gain under KP, using the 13-row fixed controls.','']
    for k,section in [('test_pct','Test accuracy'),('energy_kj','Training energy in kJ')]:
        md+=['## '+section,'']
        md+=table(['Method','Control','Seed 7','Seed 8','Seed 9','Mean','95% paired t interval','Two-sided t p','Sign p'],
            [[r['method'],r['control'],*[f"{r[q]:+.2f}" for q in ('seed7','seed8','seed9','mean')],
              f"{r['lower']:+.2f} to {r['upper']:+.2f}",f"{r['p_t']:.4g}",f"{r['p_sign']:.2f}"] for r in records if r['metric']==k])
    save(root/'statistics.md','\n'.join(md)+'\n')
    print('\n'.join(md[10:]))
if __name__=='__main__':
    main(Path(sys.argv[1]))

