"""Audit V4 pairing, action logs and resource measurements, and write final report."""
import json,sys,csv
from pathlib import Path
import torch,numpy as np
from .v4_experiment import REF,NEW,ARMS,previous,signature,rows,B,STEPS,replay,REPLAYS
from .v4_policy import WINDOW,ACT,WORK,STORAGE
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import layout
from ng_v1_frozen.marginal import retained_bytes


def audit(root):
    s=json.loads((root/"summary.json").read_text())
    assert list(s)==REF+NEW
    sig=signature(previous("bp"))
    caps=np.tile([B]*(STEPS-1)+[45000%B],50)
    model=study.ref.build_vgg8b(3,32,10)
    costs=layout(model,"vgg")[1]
    mem=retained_bytes(model)
    profile=[]
    epochs=[]
    for name,r in s.items():
        p=previous(name) if name in REF else root/name
        assert signature(p)==sig and (p/"final.pt").is_file()
        h=rows(p)
        assert [x["epoch"] for x in h]==list(range(1,51))
        hit=next((x for x in h if (x["rolling"] or 0)>=.915),{})
        assert hit.get("epoch")== (r["hit"] or {}).get("epoch")
        assert all(abs(r["final"][k]-h[-1][k])<1e-8 for k in ("pmac","kj","sec","mib"))
        if name=="bp":
            continue
        a=np.load(p/"schedule.npy")
        assert (a[:,0]>=1).all() and (np.diff(a,axis=1)>=0).all() and (a[:,-1]<=caps).all()
        if name in REPLAYS:
            assert np.array_equal(a,replay(root,name))
        probes=sum(z.get("probe_macs",0) for z in h)
        pmac=(caps.sum()*949364736+a.sum(0)@costs+probes)/1e15
        assert abs(pmac-r["final"]["pmac"])<1e-9
        if name in ARMS:
            assert (a@mem/(caps*mem.sum())).max()<=STORAGE+1e-10
            log=[json.loads(x) for x in (p/"decisions.jsonl").read_text().splitlines()]
            assert len(log)==len(a)//WINDOW
            for i,q in enumerate(log):
                delta=np.array(q["high"])-q["low"]
                assert q["step"]==(i+1)*WINDOW
                assert q["sign"] in (-1,1)
                sl=slice(i*WINDOW,i*WINDOW+ACT)
                target=q["high"] if q["sign"]==1 else q["low"]
                assert (a[sl][caps[sl]==B]==target).all()
                if i:
                    assert abs(q["loss_contrast"]-2*q["sign"]*(q["prediction"]-q["loss"]))<1e-9
                if name=="no_demand":
                    assert q["request"]==WORK
                if name=="no_credit":
                    assert q["shift"]==0 and not any(q["bid"])
                if name=="no_competition" and q["agent"]>=0:
                    assert not delta.any()
            vals=np.array([x["request"] for x in log])
            print(name,"requested min/mean/max",vals.min(),vals.mean(),vals.max(),
                  "nonzero experiments",sum(x["low"]!=x["high"] for x in log),
                  "global",sum(x["agent"]<0 for x in log))
        full=a[caps==B]
        w=np.array([x["work_ratio"] for x in h])
        profile.append([name,w.min(),w.mean(),w.max(),(a@mem).max()/2**20,*full.mean(0)])
        for x in h:
            epochs.append([name,x["epoch"],x["val"],x["rolling"],x["work_ratio"],x["retained_ratio"],*x["rows"]])
    layers=[f"conv{i}" for i in range(1,7)]+["classifier"]
    for file,fields,records in (("participation.csv",["arm","min_epoch_work","mean_work","max_epoch_work","max_saved_mib"]+layers,profile),
                                 ("epochs.csv",["arm","epoch","validation","rolling","work","retained"]+layers,epochs)):
        with (root/file).open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(fields)
            writer.writerows(records)
    lines=["# Neuron Games V4 · VGG8B on CIFAR-10","",
           "Batch 32, seed 7, 50 epochs. Six verified prior results and eight new trials. All runs share the initialization, training data order, augmentation seed, learning rate and momentum schedule. No new hyperparameter tuning was performed. The target is the first trailing three-epoch validation mean of at least 91.5%. Test is evaluated at epoch 50. Missing targets are marked with a dash.","",
           "| Arm | Test % | kJ | PMAC | Peak MiB | Seconds | Hit epoch | Hit kJ | Hit PMAC |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in s.items():
        h=r["hit"]
        f=r["final"]
        hit=f'{h["epoch"]} | {h["kj"]:.2f} | {h["pmac"]:.4f}' if h else "— | — | —"
        lines.append(f'| {name} | {100*r["test"]:.2f} | {f["kj"]:.2f} | {f["pmac"]:.4f} | {f["mib"]:.1f} | {f["sec"]:.1f} | {hit} |')
    lines.extend(["","## How the controller works","",
        "V4 reuses the V3 update probes, KP transport and universal operators. Only learning counts change. Every 36 optimizer steps the controller randomly selects a global request comparison or one layer’s bid comparison. It uses one of two randomly assigned allocations for 24 steps. It returns to the pre-action central policy for the next 12 and observes mean training loss from those ordinary forward passes. No validation or test data enter the controller.",
        "",
        "The advantage estimate is twice the random sign times predicted minus observed loss. The predictor is an exponential moving average computed before the action. The controller scales and clips the signal, subtracts an incremental work and storage charge, then updates a global demand offset or a layer bid. The estimated sampling uncertainty also affects work requests. Competing bids are resolved under nested count constraints. An intervention on one bid can change other counts, so the contrast concerns the resulting allocation. Short-term loss is noisy and does not establish a long-term accuracy effect.",
        "",
        "41.7% is the initial backward-work reference. 45% is the hard cap on retained eligibility bytes relative to retaining every row, separate from actual peak device memory. V4 uses no epoch switch. The full batch always goes through the network. Direct affine MACs and sampled update contractions are counted. Scalar controller operations and loss evaluation are outside this MAC estimate but included in training time and energy. No energy is charged to offline replays for acquiring their schedules.",
        "","## Controls","",
        "- bp, v1, kp_fixed, fixed_head, two_phase and v3 are previous paired trials. fixed_head holds V1’s retrospective mean convolution counts and trains both linear layers on the full batch. two_phase matches separate totals before and after epoch 15.",
        "- no_demand keeps the 41.7% work request constant. no_credit retains exploration and uncertainty-based estimates but disables reward-driven bid and demand updates. no_competition scales a single fixed layer profile with global demand. Component removals can change total cost.",
        "- v4_fixed preserves V4’s layer totals with integer rounding. v4_shuffle permutes full-batch count vectors. v4_sym and v4_sym_fixed replay dynamic and fixed counts with symmetric transport and the same prefix operators. These are retrospective controls, distinct from conventional autograd BP.",
        "- Use results.csv for absolute costs, participation.csv for full-batch counts and epoch work shares, epochs.csv for training curves, and each online arm’s decisions.jsonl for randomized probes. With one previously examined seed, small differences are exploratory. Compare fresh paired seeds before drawing general conclusions."])
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("AUDIT PASS",len(s)*50,"epoch records")


if __name__=="__main__":
    torch.set_num_threads(2)
    audit(Path(sys.argv[1]))

