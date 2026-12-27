"""Run a component subset in the original folder, reusing completed trials."""
import argparse
from . import v1_ablations as suite
from .v1_ablations import (Path,json,verify,plan,DIGEST,save,frozen,trial,np,math,
                            schedules,traceback,torch,pynvml,EPOCHS,ARMS,SEEDS,BATCHES)


def subset(root,batch,seed,arms):
    protocol=json.loads((root/"protocol.json").read_text())
    deps=verify()
    assert protocol["dependencies"]==deps and protocol["frozen"]==DIGEST
    assert protocol["plan"]==json.loads(json.dumps(list(plan(root))))
    chosen=list(dict.fromkeys(["v1","bp"]+arms))
    index=dict(plan(root))
    names=[f"b{batch}_s{seed}_{arm}" for arm in chosen]
    N=len(names)
    results={}
    signatures={}
    for name in names:
        c=index[name]
        b,seed,arm=c["batch"],c["seed"],c["arm"]
        path=root/name
        dest=path/"result.json"
        if dest.exists():
            r=json.loads(dest.read_text())
            assert r["config"]==c
        else:
            print("START",len(results)+1,N,name,flush=True)
            assert verify()==deps
            try:
                source=None
                if arm in ("v1","bp","v2","sym_online"):
                    r=frozen.trial(path,c,confirm=True)
                else:
                    src=root/f"b{b}_s{seed}_v1"/"schedule.npy"
                    kind=arm.split("_")[1]
                    if kind in ("mask","small"):
                        kind="exact"
                    a=schedules(np.load(src),b,seed,kind)
                    source=a.tolist()
                    r=trial(path,c,source,True)
                    if c["mode"]=="bp":
                        np.save(path/"source.npy",a)
                    else:
                        assert np.array_equal(np.load(path/"schedule.npy"),a)
                        if kind in ("fixed","shuffle","random","exact"):
                            v1=results[f"b{b}_s{seed}_v1"]
                            assert abs(v1["final"]["pmac"]-r["final"]["pmac"])<1e-9
                del source
            except FloatingPointError as exc:
                r=dict(error=str(exc))
                traceback.print_exc()
            r["config"]=c
        if "error" not in r:
            hist=[json.loads(x) for x in (path/"epochs.jsonl").read_text().splitlines()]
            assert len(hist)==EPOCHS and all(x["steps"]==math.ceil(45000/b) for x in hist)
            signature=(json.loads((path/"config.json").read_text())["initial"],
                       [(x["order"],x["lr"]) for x in hist])
            assert signatures.setdefault(seed,signature)==signature
            if c["mode"]!="bp":
                a=np.load(path/"schedule.npy")
                assert a.shape==(EPOCHS*math.ceil(45000/b),7)
                assert np.all(a[:,0]>=1) and np.all(np.diff(a,axis=1)>=0) and a.max()<=b
                assert a[math.ceil(45000/b)-1::math.ceil(45000/b)].max()<=45000%b
        save(dest,r)
        results[name]=r
        complete={key:json.loads((root/key/"result.json").read_text()) for key in index
                  if (root/key/"result.json").exists()}
        save(root/"summary.json",complete)
        suite.report(root,complete)
        print("RESULT",name,r.get("test"),r.get("final"),flush=True)
    print("COMPLETE",len(results),flush=True)



if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arms",nargs="+",choices=ARMS)
    p.add_argument("--batch",type=int,default=32,choices=BATCHES)
    p.add_argument("--seed",type=int,default=7,choices=SEEDS)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        subset(args.root,args.batch,args.seed,args.arms)
    finally:
        pynvml.nvmlShutdown()

