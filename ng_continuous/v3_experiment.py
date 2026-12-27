"""VGG8B seed 7. Stage one controls, then adaptive KP and matched schedule replays."""
import sys,json,csv,math
from pathlib import Path
import numpy as np
import torch,pynvml
from .v1_ablations import schedules,verify,DIGEST,config,save,trial

BASE=Path("neuron-games/runs/vgg8b-v1-ablations-20261225-132003")
B=32
SEED=7
STEPS=math.ceil(45000/B)
OLD=["bp","v1","kp_fixed"]
CONTROLS=["fixed_head","two_phase"]
ADAPTIVE=["v3","v3_fixed","v3_sym","v3_shuffle","v3_sym_fixed"]
def old(name):
    return BASE/f"b32_s7_{name}"

def rows(path):
    return [json.loads(line) for line in (path/"epochs.jsonl").read_text().splitlines()]

def signature(path):
    hist=rows(path)
    assert len(hist)==50 and all(x["steps"]==STEPS for x in hist)
    return json.loads((path/"config.json").read_text())["initial"],[(x["order"],x["lr"]) for x in hist]

def report(root,data):
    save(root/"summary.json",data)
    with (root/"results.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["arm","test_pct","best_rolling_pct","kj","pmac","peak_mib","seconds","hit_epoch","hit_kj","hit_pmac","hit_sec"])
        for arm,r in data.items():
            z,h=r["final"],r["hit"] or {}
            w.writerow([arm,round(r["test"]*100,3),round(r["best"]*100,3),z["kj"],z["pmac"],z["mib"],z["sec"],
                        h.get("epoch"),h.get("kj"),h.get("pmac"),h.get("sec")])

def source(root,name):
    if name=="fixed_head":
        a=np.load(old("kp_fixed")/"schedule.npy")
        a[:,-1]=B
        a[STEPS-1::STEPS,-1]=45000%B
        return a
    if name=="two_phase":
        a=np.load(old("v1")/"schedule.npy")
        return np.concatenate([schedules(z,B,SEED,"fixed") for z in np.split(a,[15*STEPS])])
    if name=="v3":
        return None
    a=np.load(root/"v3"/"schedule.npy")
    return schedules(a,B,SEED,name.split("_")[-1] if name!="v3_sym" else "exact")

def run(root,stage):
    assert stage in ("controls","adaptive")
    protocol=json.loads((BASE/"protocol.json").read_text())
    assert protocol["dependencies"]==verify() and protocol["frozen"]==DIGEST
    ref=signature(old("v1"))
    results={}
    for name in OLD:
        p=old(name)
        assert signature(p)==ref
        r=json.loads((p/"result.json").read_text())
        assert r["config"]==config(name,B,SEED)
        results[name]=r
    assert np.array_equal(schedules(np.load(old("v1")/"schedule.npy"),B,SEED,"fixed"),
                          np.load(old("kp_fixed")/"schedule.npy"))
    if stage=="controls":
        report(root,results)
    for name in CONTROLS+(ADAPTIVE if stage=="adaptive" else []):
        c=config("sym_exact" if "sym" in name else "kp_exact",B,SEED)
        c["arm"]=name
        p=root/name
        dest=p/"result.json"
        a=source(root,name)
        if dest.exists():
            r=json.loads(dest.read_text())
            assert r["config"]==c
        else:
            print("START",name,flush=True)
            if name=="v3":
                from .v3_training import trial as online
                r=online(p,c,None,True)
            else:
                r=trial(p,c,a.tolist(),True)
            r["config"]=c
        assert signature(p)==ref
        actual=np.load(p/"schedule.npy")
        if a is not None:
            assert np.array_equal(a,actual)
        if name=="two_phase":
            assert abs(r["final"]["pmac"]-results["v1"]["final"]["pmac"])<1e-9
        if name.startswith("v3_"):
            assert np.array_equal(actual.sum(0),np.load(root/"v3"/"schedule.npy").sum(0))
        results[name]=r
        save(dest,r)
        report(root,results)
        print("RESULT",name,r["test"],r["final"],flush=True)
    print("COMPLETE",stage,flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(Path(sys.argv[1]),sys.argv[2])
    finally:
        pynvml.nvmlShutdown()

