"""V4 projection and credit audit. Read only saved trials."""
import json,sys
from pathlib import Path
import numpy as np
from .mechanism_audit import ROOT
from .v4_policy import WINDOW,ACT
from .v3_experiment import STEPS
from .v4_experiment import previous,rows

def run(dest):
    logs=[json.loads(l) for l in (ROOT/"decisions.jsonl").read_text().splitlines()]
    a=np.load(ROOT/"schedule.npy")
    n=len(logs)
    b=np.array([r["agent"] for r in logs])
    equal=np.array([r["low"]==r["high"] for r in logs])
    initial=np.arange(n)*WINDOW
    full=initial%STEPS+ACT<=STEPS-1
    request=np.array([r["request"] for r in logs])
    change=np.diff([0.]+[r["shift"] for r in logs])
    shift=np.array([r["shift"] for r in logs])
    old=np.r_[0,shift[:-1]]
    signals=np.array([r["signal"] for r in logs])
    contrast=np.array([r["loss_contrast"] for r in logs])
    g=b<0
    assert np.allclose(np.clip(old[g]*.98+.018*signals[g],-.24,.24),shift[g])
    for i,r in enumerate(logs):
        if full[i]:
            assert (a[i*WINDOW:i*WINDOW+ACT]==r["high" if r["sign"]==1 else "low"]).all()
    null=g & equal & full
    result=dict(total=n,global_requests=int(g.sum()),global_equal=int((g&equal).sum()),
                global_equal_no_short_tail=int(null.sum()),
                nonzero_shift_in_equal_full=int((null & (abs(change)>1e-10)).sum()),
                abs_shift_share=float(abs(change[null]).sum()/abs(change[g]).sum()),
                signal_squared_share=float((signals[null]**2).sum()/(signals[g]**2).sum()),
                mean_request=float(request.mean()),all_equal=int(equal.sum()),
                global_shift_saturated=int((abs(shift[g])>=.24-1e-9).sum()))
    metrics={}
    for name,select in [("global",g),("local",~g),("global_identical",null),("global_changes",g&~equal),("local_changes",(~g)&~equal)]:
        m=select & full & (initial>0)
        metrics[name]=dict(n=int(m.sum()),contrast=float(contrast[m].mean()),rms=float(np.mean(contrast[m]**2)**.5),
                           mean_abs_signal=float(abs(signals[m]).mean()))
    result["complete_normal_batches"]=metrics
    h=rows(ROOT)
    result["actual_work"]=float(np.mean([x["work_ratio"] for x in h]))
    result["frontier"]={}
    for threshold in [.90,.91,.915,.92,.925,.93]:
        entry={}
        for name in ("bp","fixed_head","v3","v4","v4_fixed","v4_shuffle","no_competition"):
            hist=rows(ROOT.parent/name if name in ("v4","v4_fixed","v4_shuffle","no_competition") else previous(name))
            hit=next((x for x in hist if (x["rolling"] or 0)>=threshold),None)
            entry[name]=[hit["epoch"],round(hit["kj"],2)] if hit else None
        result["frontier"][str(threshold)]=entry
    (dest/"decision_audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=="__main__":
    run(Path(sys.argv[1]))

