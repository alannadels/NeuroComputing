"""V4 paired batch-32 study. Resume at trial boundaries with the same root."""
import sys,json
from pathlib import Path
import numpy as np
import torch,pynvml
from .v1_ablations import schedules,verify,DIGEST,config,save,trial,digest
from .v3_experiment import BASE,B,SEED,STEPS,OLD,CONTROLS,old,rows,signature,report,source
from .v4_policy import ARMS,WINDOW,STORAGE
from .v4_training import trial as online

PRIOR=Path("neuron-games/runs/vgg8b-v3-20261225-150811")
REF=OLD+CONTROLS+["v3"]
REPLAYS=["v4_fixed","v4_shuffle","v4_sym","v4_sym_fixed"]
NEW=list(ARMS)+REPLAYS


def previous(name):
    return old(name) if name in OLD else PRIOR/name


def replay(root,name):
    a=np.load(root/"v4"/"schedule.npy")
    kind=name.split("_")[-1]
    return schedules(a,B,SEED,"exact" if kind=="sym" else kind)


def run(root):
    protocol=json.loads((BASE/"protocol.json").read_text())
    assert protocol["dependencies"]==verify() and protocol["frozen"]==DIGEST
    ref=signature(old("v1"))
    manifest=dict(seed=SEED,batch=B,epochs=50,new=NEW,prior=REF,
                  sources={k.name:digest(k) for k in Path(__file__).parent.glob("v[34]_*.py")})
    if (root/"manifest.json").exists():
        assert json.loads((root/"manifest.json").read_text())==manifest
    else:
        save(root/"manifest.json",manifest)
    data={}
    for name in REF:
        p=previous(name)
        assert signature(p)==ref
        r=json.loads((p/"result.json").read_text())
        cfg=config(name if name in OLD else "kp_exact",B,SEED)
        cfg["arm"]=name
        assert r["config"]==cfg and abs(rows(p)[-1]["kj"]-r["final"]["kj"])<1e-8
        if name in CONTROLS:
            assert np.array_equal(np.load(p/"schedule.npy"),source(PRIOR,name))
        data[name]=r
    report(root,data)
    for name in NEW:
        p=root/name
        c=config("sym_exact" if "sym" in name else "kp_exact",B,SEED)
        c["arm"]=name
        dest=p/"result.json"
        if dest.exists():
            r=json.loads(dest.read_text())
            assert r["config"]==c
        else:
            print("START",name,flush=True)
            if name in ARMS:
                r=online(p,c,None,True)
            else:
                r=trial(p,c,replay(root,name).tolist(),True)
            r["config"]=c
        assert signature(p)==ref
        a=np.load(p/"schedule.npy")
        assert a.shape==(50*STEPS,7) and a.min()>=2 and a.max()<=B
        assert (np.diff(a,axis=1)>=0).all() and a[STEPS-1::STEPS].max()<=45000%B
        if name in REPLAYS:
            assert np.array_equal(a,replay(root,name))
            assert np.array_equal(a.sum(0),np.load(root/"v4"/"schedule.npy").sum(0))
        else:
            logs=(p/"decisions.jsonl").read_text().splitlines()
            assert len(logs)==len(a)//WINDOW
            if name=="no_credit":
                assert all(json.loads(q)["bid"]==[0.]*7 and json.loads(q)["shift"]==0 for q in logs)
            if name=="no_demand":
                assert len({json.loads(q)["request"] for q in logs})==1
        data[name]=r
        save(dest,r)
        report(root,data)
        print("RESULT",name,r["test"],r["final"],flush=True)
    print("COMPLETE",len(data),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(Path(sys.argv[1]))
    finally:
        pynvml.nvmlShutdown()

