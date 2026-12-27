"""Summarize finished trials and the active epoch. This script never opens the GPU."""
import json, math, csv, sys, hashlib
from pathlib import Path
import numpy as np

NAMES={
    "kp":"Fixed KP, full classifier", "bp":"BP", "align":"B · feedback clock", "weight":"B · forward decay",
    "both":"B · both clocks", "bp_norm":"BP, matched forward decay", "initial":"B · initialization only",
    "adaptive":"B · adaptive alignment", "hybrid":"C · learned verification", "sparse":"C · zero predictor",
    "replace":"A · local readouts", "sym":"Symmetric, fixed rows", "dense":"Full-participation KP",
}
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def lines(p):
    if not (p/"epochs.jsonl").exists():
        return []
    data=[]
    for s in (p/"epochs.jsonl").read_text().splitlines():
        if not s.strip():
            continue
        try:
            data.append(json.loads(s))
        except json.JSONDecodeError:
            break
    return data

def hit(h,target):
    return next((q for q in h if (q.get("rolling") or 0)>=target),None)

def table(labels,body):
    return ["| "+" | ".join(str(x) for x in row)+" |" for row in [labels,["---"]*len(labels),*body]]+[""]

def save(p,txt):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(txt,encoding="utf-8")
    tmp.replace(p)

def fmt(x,n=2):
    return f"{x:.{n}f}" if x is not None else "—"

def run(root):
    plan=read(root/"plan.json")
    prior=plan["prior"]
    base=Path(prior['kp']['folder'])
    orig=read(base/"config.json")
    ref=lines(base)
    fixed=np.load(base/"schedule.npy")
    assert len(ref)==50
    for arm,meta in prior.items():
        q=Path(meta["folder"])/"result.json"
        assert hashlib.sha256(q.read_bytes()).hexdigest().upper()==meta["result_sha256"]
    paths={(32,k):Path(v['folder']) for k,v in prior.items()}
    for name in plan["full"]:
        b,arm=name.split("/")
        paths[int(b),arm]=root/"full"/f"b{b}_s7_{arm}"
    status=[]
    raw=[]
    final={}
    hist={}
    trials=[]
    for (b,arm),p in paths.items():
        h=lines(p)
        data=read(p/"result.json") if (p/"result.json").exists() else None
        name=f"{b} · {NAMES[arm]}"
        if not h:
            status.append([name,"queued","—","—","—","—","—","—"])
            continue
        c=read(p/"config.json")
        assert c["initial"]==orig["initial"]
        assert all(r["epoch"]==j+1 and r["steps"]==math.ceil(45000/b) and r["order"]==ref[j]["order"]
                   and abs(r["lr"]-ref[j]["lr"])<1e-10 for j,r in enumerate(h))
        if (p/"failure.json").exists():
            status.append([name,"failed","—","—","—","—","—","—"])
            continue
        row=h[-1]
        test=None
        if data:
            assert len(h)==50 and abs(data["final"]["kj"]-row["kj"])<1e-8
            if b==32 and arm not in ("bp","bp_norm","dense"):
                assert np.array_equal(fixed,np.load(p/"schedule.npy"))
            final[b,arm]=data
            hist[b,arm]=h
            test=data["test"]*100
            trials.append([name]+[f"{v['epoch']} / {v['kj']:.2f}" if (v:=hit(h,target)) else "miss"
                                      for target in (.9,.915,.92,.925)])
        z=[name, str(row["epoch"])+"/50",fmt(test),fmt(row["val"]*100),fmt(row["kj"]),fmt(row["pmac"],3),fmt(row["mib"],1),fmt(row["sec"],1)]
        status.append(z)
        raw.append([b,arm,row["epoch"],test,100*row["val"],100*(row["rolling"] or 0),row["kj"],row["pmac"],row["mib"],row["sec"],str(p)])
    done=len(final)-len(prior)
    m=["# VGG8B · CIFAR-10 · feedback experiments","",
       f"**{done} of {len(plan['full'])} new 50-epoch trials completed.** Two previously completed batch-32 trials provide the BP and fixed-KP references. All runs use seed 7. Live energy and MACs are cumulative. Test scores appear at completion.","",
       "## Accuracy and cost",""]+table(["Batch and method","Epoch","Test %","Validation %","GPU kJ","PMAC","Peak MiB","Seconds"],status)
    m+=["## Energy to reach a validation target","",
        "Each entry shows the first qualifying epoch and cumulative training kJ using the trailing three-epoch mean. A miss means 50 complete epochs fell short.",""]+table(["Batch and method","90%","91.5%","92%","92.5%"],trials)
    score=lambda b,a:final[b,a]["test"]*100
    if all((32,k) in final for k in ("align","weight","both","bp_norm")):
        diff=lambda a,b:score(32,a)-score(32,b)
        m+=["## Batch-32 decomposition","",
            f"* Feedback change alone moved test accuracy by {diff('align','kp'):+.2f} percentage points. With forward decay also normalized the feedback effect was {diff('both','weight'):+.2f} points.",
            f"* Forward decay alone moved KP by {diff('weight','kp'):+.2f} points and BP by {diff('bp_norm','bp'):+.2f} points.",
            f"* The gap from KP to BP was {diff('kp','bp'):+.2f} points with the original clocks and {diff('both','bp_norm'):+.2f} with the matched clocks.",
            f"* The two-factor interaction was {diff('both','weight')-diff('align','kp'):+.2f} points. Single-run differences can reflect training noise.",""]
    if (128,"bp") in final:
        m+=["## Batch size","",
             f"Fixed KP minus BP was {score(32,'kp')-score(32,'bp'):+.2f} points at 32 and {score(128,'kp')-score(128,'bp'):+.2f} at 128. The larger batch used the batch-32 profile scaled to the actual batch length.",""]
    if (32,'adaptive') in final:
        caps=hist[32,"adaptive"][-1]["caps"]
        m+=["## Option B","",
            f"The mismatch cap activated {sum(caps)} times across the seven feedback tensors, including initialization. Counts in network order were "+", ".join(map(str,caps))+".",""]
    if (32,'hybrid') in final:
        z=hist[32,'hybrid'][-1]['predictor']
        assert z["layers"]==7
        m+=["## Option C","",
            f"Realized verification consumed {100*z['verification_mac_share']:.2f}% of the available KP transport MACs on the retained rows. Full calibration checks are included. Predictor and probe MACs totaled {z['predictor_and_probe_macs']/1e15:.4f} PMAC. Skipped KP transports saved {z['omitted_macs']/1e15:.4f} PMAC before those overheads.",""]
        tbl=[]
        for i in range(7):
            tbl.append([f"Conv{i+1}" if i<6 else "Hidden linear",z["eligible_rows"][i],z["audit_rows"][i],
                        fmt(100*z["audit_rate"][i])]+[fmt(100*hist[32,"hybrid"][j-1]["predictor"]["last"]["p"][i]) for j in (1,10,25,50)])
        m+=table(["Receiving layer","Eligible","Verified","Actual %","p% at 1","p% at 10","p% at 25","p% at 50"],tbl)
        if (32,"sparse") in final:
            assert np.array_equal(np.load(paths[32,'hybrid']/'counts.npy'),np.load(paths[32,'sparse']/'counts.npy'))
            m+=["The sparse baseline replayed every logged verification count and probability. Both arms use a separate identically seeded generator for row selection.",""]
    m+=["## Protocol","",
        "* All 45,000 training examples participate in the forward pass. Validation uses 5,000 examples and final test uses 10,000. Initialization, image order, SGD momentum 0.9 and the 0.1 cosine schedule are paired. The augmentation generator has the same seed. Batch shape can change individual random crops. CUDA kernels can be nondeterministic.",
        "* The fixed schedule comes from a previous batch-32 run with a full classifier. The same nested activation prefixes are used for all batch-32 sparse learning comparisons. Full KP and dense BP use all rows. The earlier five-epoch pilot is excluded.",
        "* The original per-step multiplier is 0.9999. A normalized clock uses 0.9999 to the power of actual batch length divided by 128. This handles a short final batch by fractional exposure. Separating the clocks and capping the weight mismatch require access to the forward weights. The diagnostic is not evidence of a biologically local rule.",
        "* A learns seven local readouts, fits each on the training labels and projects the signed network residual through them. B tests clock changes and a relative feedback mismatch cap of 1 checked every 4,096 examples. C uses seven local maps trained on verified messages, a shared verification budget of 90% of retained feedback MACs, a 5% probability floor, and full calibration every 32 updates. A random-sign projection estimates per-row squared weight-update discrepancy. The target concerns verification only. Activation retention remains fixed.",
        "* GPU energy covers training via NVML. Timed work excludes validation, test and epoch-end logging. Peak allocated MiB includes the resident training set. PMACs count affine operations and explicit controller work, with normalization, indexing and optimizer updates omitted. The reused baselines were timed in a different session.",
        "* This is an exploratory single-seed comparison. The data do not estimate cross-seed uncertainty. The test set has been inspected in prior development.",""]
    save(root/"comparison.md","\n".join(m))
    with (root/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["batch","arm","epochs","test_pct","val_pct","rolling_pct","kj","pmac","peak_mib","seconds","source"])
        w.writerows(raw)
    print(f"{done} new arms complete")
    for s in status:
        if s[1]!="queued":
            print(*s)
    return done

if __name__=="__main__":
    run(Path(sys.argv[1]))

