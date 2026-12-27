"""Run from the repository root with a fresh directory, or resume completed trials."""
import sys,json
from pathlib import Path
import numpy as np
import torch,pynvml
from .study import trial,save

# lr, momentum, warmup, duration, KP initialization, shrinkage, layer scaling, BP batch
grid = [
(.10,.90,0,40,"independent",.0001,False,80),
(.10,.90,0,40,"matched",.0001,False,64),
(.10,.90,0,40,"sign",.0001,False,96),
(.10,.90,0,40,"independent",.0001,True,32),
(.10,.90,0,40,"independent",.0002,False,128),
(.05,.90,3,50,"matched",.0001,False,32),
(.15,.90,3,40,"sign",.0001,False,96),
(.20,.90,5,35,"matched",.0001,False,128),
(.05,.95,3,40,"independent",.0001,False,64),
(.10,.95,5,35,"sign",.0002,False,80),
(.15,.95,5,50,"matched",.0001,True,128),
(.20,.90,3,50,"independent",.0002,True,96)]


def control(a,kind,seed):
    if kind=="fixed":
        # Distribute integer remainders across steps, preserving all column sums.
        total=a.sum(0,dtype=np.int64)
        a=(total//len(a)+(np.arange(len(a))[:,None]<(total%len(a)))).astype(int)
    elif kind=="shuffle":
        a=np.random.default_rng(seed).permutation(a.reshape(-1,9,a.shape[1])).reshape(a.shape)
    assert (a[:,1:]>=a[:,:-1]).all()
    return a.tolist()


def rank(result):
    h=result["hit"]
    return (0,h["kj"],h["pmac"]) if h else (1,-result["best"],result["final"]["kj"])


def run(root):
    results={}
    configs={}
    pairs={}
    def launch(name,c,source=None,confirm=False):
        p=root/name
        done=p/"result.json"
        configs[name]=c
        if done.exists():
            result=json.loads(done.read_text())
            assert result["config"]==c
        else:
            print("START",name,c,flush=True)
            try:
                result=trial(p,c,source,confirm)
            except FloatingPointError as exc:
                result=dict(error=str(exc))
            result["config"]=c
            save(done,result)
        if "error" not in result:
            key=c["ds"],c["arch"],c["seed"]
            init=json.loads((p/"config.json").read_text())["initial"]
            orders=[json.loads(r)["order"] for r in (p/"epochs.jsonl").read_text().splitlines()]
            old,seq=pairs.get(key,(init,orders))
            m=min(len(seq),len(orders))
            assert init==old and orders[:m]==seq[:m]
            pairs[key]=(init,max((seq,orders),key=len))
        results[name]=result
        save(root/"summary.json",results)
        print("RESULT",name,result,flush=True)

    def best(names):
        return min((n for n in names if "error" not in results[n]),key=lambda n:rank(results[n]))
    def schedule(name,kind="exact"):
        a=np.load(root/name/"schedule.npy")
        out=control(a,kind,configs[name]["seed"])
        assert np.array_equal(np.sum(out,0),a.sum(0))
        return out

    ng,bp=[],[]
    for i,(lr,mom,warm,epochs,init,decay,scale,batch) in enumerate(grid):
        c=dict(seed=4,arch="vgg",ds="cifar10",lr=lr,mom=mom,warm=warm,epochs=epochs,
               init=init,decay=decay,scale=scale,mode="ng",batch=128,shared=15,reward="power")
        ng.append(f"ng{i:02}")
        bp.append(f"bp{i:02}")
        launch(ng[-1],c)
        launch(bp[-1],dict(c,mode="bp",batch=batch,scale=False,init=None,reward=None))
        if i==0 and "error" not in results[ng[0]]:
            launch("pilot_replay",dict(c,mode="bp"),schedule(ng[0]))
    base=best(ng)
    bc=configs[best(bp)]
    for kind,batch in zip(("direction","loss","combined","fixed","shuffle","shared"),(32,64,80,96,128,128)):
        offline=kind in ("fixed","shuffle")
        launch(kind,dict(configs[base],reward=kind),schedule(base,kind) if offline else None)
        if not offline:
            ng.append(kind)
        alt="bp_alt_"+kind
        decay=0 if kind=="shared" else bc["decay"]
        decay=next(d for d in dict.fromkeys([decay,0,.0001,.0002,.00005,.00015]) 
                   if all(dict(bc,batch=batch,decay=d)!=configs[n] for n in bp))
        launch(alt,dict(bc,batch=batch,decay=decay))
        bp.append(alt)
    locked=dict(ng=best(ng),small=best([n for n in bp if configs[n]["batch"]<128]),
                full=best([n for n in bp if configs[n]["batch"]==128]))
    save(root/"locked.json",locked)
    for ds in ("cifar10","cifar100"):
        for arch in ("vgg","resnet"):
            for seed in (7,8,9):
                prefix=f"{arch}_{ds}_{seed}_"
                def config(key):
                    c=configs[locked[key]]
                    factor=4 if ds=="cifar100" else 1
                    return dict(c,seed=seed,ds=ds,arch=arch,epochs=factor*c["epochs"],
                                shared=factor*c["shared"],warm=factor*c["warm"])
                selected=config("ng")
                launch(prefix+"ng",selected,confirm=True)
                for key in ("small","full"):
                    launch(prefix+key,config(key),confirm=True)
                if "error" in results[prefix+"ng"]:
                    continue
                source=schedule(prefix+"ng")
                launch(prefix+"replay",dict(selected,mode="bp",scale=False),source,True)
                launch(prefix+"sym",dict(selected,mode="sym"),source,True)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(Path(sys.argv[1]))
    finally:
        pynvml.nvmlShutdown()

