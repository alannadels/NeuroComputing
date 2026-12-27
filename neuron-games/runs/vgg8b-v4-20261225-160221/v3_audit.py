"""Recompute the paired report and check schedules. Run as ng_continuous.v3_audit ROOT."""
import sys,json,csv
from pathlib import Path
import numpy as np
import torch
from .v3_experiment import OLD,CONTROLS,ADAPTIVE,STEPS,signature,old,source,rows
from .v3_policy import WORK,STORAGE
from ng_v1_frozen import study
from ng_v1_frozen.lab_policy import layout
from ng_v1_frozen.marginal import retained_bytes

def audit(root):
    r=json.loads((root/"summary.json").read_text())
    assert list(r)==OLD+CONTROLS+ADAPTIVE
    ref=signature(old("v1"))
    torch.set_num_threads(2)
    net=study.ref.build_vgg8b(3,32,10)
    _,costs=layout(net,"vgg")
    memory=retained_bytes(net)
    caps=np.tile([32]*(STEPS-1)+[8],50)
    v3=np.load(root/"v3"/"schedule.npy")
    flags= (v3@costs)/(costs.sum()*caps), (v3@memory)/(memory.sum()*caps)
    assert flags[0].max()<=WORK+1e-10 and flags[1].max()<=STORAGE+1e-10
    hist=rows(root/"v3")
    probes=sum(x["probe_macs"] for x in hist)
    print("peak work, peak retained fraction",*(x.max() for x in flags))
    print("probe MACs",probes)
    print("full classifier, conv6",np.mean(v3[:,6]==caps),np.mean(v3[:,5]==caps))
    print("means",v3[caps==32].mean(axis=0),"sd",v3[caps==32].std(axis=0))
    with (root/"participation.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["epoch","validation","backward_share","saved_share","conv1","conv2","conv3","conv4","conv5","conv6","classifier"])
        for row in hist:
            w.writerow([row["epoch"],row["val"],row["work_ratio"],row["retained_ratio"],*row["rows"]])
    lines=["# VGG8B · CIFAR-10 · batch 32 · seed 7","",
           "50 epochs per arm. The previous BP, frozen V1 and fixed KP results were reused after checking their configuration, initialization, training order and learning rates. Seven new runs used the same protocol. The 91.5% target uses a trailing three-epoch mean on the validation split. Test accuracy is measured at epoch 50. Resource totals are for training and exclude evaluation.",
           "","| Arm | Test % | kJ | PMAC | Peak MiB | Seconds | Hit epoch | kJ to hit |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,z in r.items():
        p=old(name) if name in OLD else root/name
        assert signature(p)==ref and (p/"final.pt").is_file()
        logs=rows(p)
        hit=next((h for h in logs if (h["rolling"] or 0)>=.915),None)
        assert (hit or {}).get("epoch")== (z["hit"] or {}).get("epoch")
        if name!="bp":
            a=np.load(p/"schedule.npy")
            assert (a[:,0]>=1).all() and (a[:,-1]<=caps).all() and (np.diff(a,axis=1)>=0).all()
            if name not in OLD and name!="v3":
                assert np.array_equal(a,source(root,name))
            mac=(caps.sum()*949364736+a.sum(0)@costs+(probes if name=="v3" else 0))/1e15
            assert abs(mac-z["final"]["pmac"])<1e-9
        v=z["final"]
        target=f'{hit["epoch"]} | {hit["kj"]:.2f}' if hit else "miss | —"
        lines.append(f'| {name} | {100*z["test"]:.2f} | {v["kj"]:.2f} | {v["pmac"]:.4f} | {v["mib"]:.1f} | {v["sec"]:.1f} | {target} |')
    interaction=100*((r["v3"]["test"]-r["v3_fixed"]["test"])-(r["v3_sym"]["test"]-r["v3_sym_fixed"]["test"]))
    lines.extend(["","## Reading the comparisons","",
        "- kp_fixed spreads V1’s total rows per layer evenly over full batches. fixed_head preserves those convolution budgets and uses every example at both linear layers. two_phase matches V1 totals separately over epochs 1–15 and 16–50.",
        "- V3 uses the existing KP update and samples 32 weight coordinates per affine every 36 steps. The controller estimates variance of eligibility times teaching drive relative to update strength. It pools adjacent layers to respect nesting and rounds within 41.7% of full learning MACs and 45% of full eligibility bytes. Both limits were chosen for this experiment. They exclude the forward computation and controller overhead. The PMAC column includes the forward computation and sampled update contractions. Measured energy and time include online overhead.",
        "- V3 has no epoch-dependent participation switch. No layer is forced to use the whole batch. Initialization uses equal values. Epoch 15 belongs to V1 and its two-phase ablation.",
        "- v3_fixed redistributes V3’s schedule totals uniformly. v3_shuffle permutes entire full-batch allocation vectors. Short final batches retain their original counts. v3_sym and v3_sym_fixed use symmetric feedback with the corresponding V3 schedules and the same prefix operators. They are distinct from standard BP. Replays are retrospective and exclude the cost of acquiring schedules.",
        f"- The test-accuracy difference between changing and fixed counts under KP minus the same difference under symmetric feedback is {interaction:+.2f} percentage points. It is descriptive only. The symmetric arms replay the KP-derived schedules. No independent optimization of their controller was attempted.",
        "- This is one exploratory seed with prior exposure to test results. A claim of generalization needs fresh seeds. Energy and peak memory are hardware-specific, and small differences can reflect run-to-run variability."])
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("PASS",len(r),"arms",len(r)*50,"epochs",interaction)

if __name__=="__main__":
    audit(Path(sys.argv[1]))

