"""NG-V1 matched ablation study. Restart with the same root to resume at trial boundaries."""
import csv,hashlib,inspect,json,math,statistics,sys,traceback
from pathlib import Path
import numpy as np
import torch,pynvml
from ng_v1_frozen import study as frozen
from ng_v1_frozen.study import save,ref
from .v1_controls import trial,restricted

SEEDS=(7,8,9)
BATCHES=(32,64,80)
EPOCHS=50
# First complete the primary pairs, then the mechanism tests.
PHASES=(("v1","bp"),("sym_exact","bp_exact","bp_small","bp_mask","sym_online"),
        ("kp_fixed","sym_fixed","bp_fixed","kp_random","sym_random","bp_random",
         "kp_shuffle","sym_shuffle","bp_shuffle"),
        ("kp_exact","kp_full","kp_shared","sym_shared","v2"))
ARMS=sum(PHASES,())
N=len(SEEDS)*len(BATCHES)*len(ARMS)
FROZEN=Path(frozen.__file__).parent
DIGEST="5CD65006482B7B0722666CA53C016072BD83F1ABFF7487859AD2629247ED61BB"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def verify():
    sums=FROZEN/"SHA256SUMS"
    assert digest(sums)==DIGEST
    for line in sums.read_text().splitlines():
        h,f=line.split()
        assert digest(FROZEN/f)==h
    deps=[ref.build_vgg8b,ref.build_loaders,frozen.PowerEnergy]
    paths=[Path(inspect.getfile(d)) for d in deps]+[Path(__file__),Path(inspect.getfile(trial))]
    return {str(p.resolve()):digest(p) for p in paths}


def config(arm,b,seed):
    c=json.loads((FROZEN/"reference.json").read_text())
    for k in ("initial","forward","first","torch","gpu","confirm"):
        del c[k]
    mode=("bp" if arm.startswith("bp") else "sym" if arm.startswith("sym")
          else "marginal" if arm=="v2" else "current")
    c.update(batch=b,seed=seed,arm=arm,mode=mode,shared=15 if arm in ("v1","sym_online") else 0)
    return c


def schedules(a,b,seed,kind):
    """Offline controls. Match each column sum over the horizon, including short tails."""
    a=np.asarray(a,dtype=np.int32).reshape(-1,7)
    steps=math.ceil(45000/b)
    assert len(a)%steps==0
    cap=np.full(len(a),b,dtype=int)
    cap[steps-1::steps]=45000%b or b
    out=a.copy()
    ix=np.flatnonzero(cap==b)
    full=a[ix]
    n=len(ix)
    rng=np.random.default_rng(seed*1000+b)
    sums=full.sum(axis=0,dtype=np.int64)
    if kind=="fixed":
        # Integer apportionment with a common random order keeps counts nested.
        out[ix]=sums//n+(rng.permutation(n)[:,None]<(sums%n))
    elif kind=="random":
        # Randomly allocate marginal rows, conditioning on exact layer totals.
        # Reserve two common rows per step, then shuffle the remaining stage labels.
        gaps=np.diff(np.r_[2*n,sums,b*n])
        labels=np.repeat(np.arange(8,dtype=np.int8),gaps)
        rng.shuffle(labels)
        labels=labels.reshape(n,b-2)
        out[ix]=np.stack([2+(labels<=j).sum(axis=1) for j in range(7)],axis=1)
    elif kind=="shuffle":
        out[ix]=full[rng.permutation(n)]
    elif kind=="shared":
        out[:]=a[:,[-1]]
    elif kind=="full":
        out[:]=cap[:,None]
    elif kind!="exact":
        raise ValueError(kind)
    assert np.all(out[:,0]>=2) and np.all(out[:,-1]<=cap) and np.all(np.diff(out,axis=1)>=0)
    if kind not in ("full","shared"):
        assert np.array_equal(a.sum(0),out.sum(0))
    return out


def plan(root):
    for phase,arms in enumerate(PHASES):
        for i,seed in enumerate(SEEDS):
            for j,b in enumerate(np.roll(BATCHES,i).tolist()):
                order=list(arms)
                if phase==0:
                    if (i+j)%2:
                        order.reverse()
                else:
                    np.random.default_rng(seed*1000+b+phase).shuffle(order)
                for arm in order:
                    yield f"b{b}_s{seed}_{arm}",config(arm,b,seed)


def report(root,results):
    data=[]
    for name,r in results.items():
        c=r["config"]
        row=dict(name=name,batch=c["batch"],seed=c["seed"],arm=c["arm"])
        if "error" not in r:
            row.update(test=100*r["test"],best=100*r["best"])
            for key in ("epoch","kj","pmac","mib","sec"):
                row[key]=r["final"][key]
                row["hit_"+key]=(r["hit"] or {}).get(key)
        data.append(row)
    fields=list(dict.fromkeys(k for d in data for k in d))
    with (root/"absolute.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(data)
    lines=["# Frozen NG-V1 paired study","",f"{len(results)} / {N} trials recorded. "
           f"{sum('error' in r for r in results.values())} failed.",
           "Final test and training totals are means. SD is across seeds. Hit requires a three-epoch mean validation of 91.5%.",
           "Hit costs average only successful runs. Compare paired seeds in absolute.csv before interpreting incomplete results.","",
           "| Batch | Arm | n | Test % ± SD | kJ | PMAC | MiB | s | Hits | Hit kJ | Hit PMAC |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in BATCHES:
        for arm in ARMS:
            subset=[r for r in data if r["batch"]==b and r["arm"]==arm and "test" in r]
            if not subset:
                continue
            def avg(k):
                vals=[r[k] for r in subset if r[k] is not None]
                return f"{statistics.mean(vals):.3f}" if vals else "—"
            sd=f'{statistics.stdev(r["test"] for r in subset):.2f}' if len(subset)>1 else "—"
            hits=sum(r["hit_epoch"] is not None for r in subset)
            vals=[b,arm,len(subset),avg("test")+" ± "+sd,avg("kj"),avg("pmac"),avg("mib"),
                  avg("sec"),hits,avg("hit_kj"),avg("hit_pmac")]
            lines.append("| "+" | ".join(map(str,vals))+" |")
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")

def checks():
    import copy
    from ng_v1_frozen.marginal import make_game
    torch.manual_seed(17)
    assert len({n for n,_ in plan(None)})==N
    for b in BATCHES:
        steps=math.ceil(45000/b)
        a=np.tile(np.arange(7)+b//3,(steps,1))
        a[-1]=np.arange(7)+2
        for kind in ("fixed","random","shuffle","full","shared","exact"):
            schedules(a,b,7,kind)
        net=ref.build_vgg8b(3,32,10).cuda()
        x=torch.randn(b,3,32,32,device="cuda")
        y=torch.arange(b,device="cuda")%10
        bp=copy.deepcopy(net)
        expected=bp(x)
        torch.nn.functional.cross_entropy(expected,y).backward()
        out=restricted(net,x,[b]*7)
        torch.testing.assert_close(out,expected)
        torch.nn.functional.cross_entropy(out,y).backward()
        for p,q in zip(net.parameters(),bp.parameters()):
            torch.testing.assert_close(p.grad,q.grad)
        opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
        game=make_game(net,7,config("v1",b,7),opt,steps)
        assert game.ctrl.start==15*steps and game.rule.mode=="kp"
        assert game.costs.sum()==2*949364736-3538944
        for arm in ("sym_exact","kp_exact"):
            c=config(arm,b,7)
            control=frozen.Learning(net,"vgg",7,c,opt,a.tolist())
            result=control.step(x,y)
            assert control.ctrl.sizes==a[0].tolist() and torch.isfinite(result).all()
        print("PASS",b,flush=True)


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    deps=verify()
    protocol=dict(frozen=DIGEST,dependencies=deps,plan=list(plan(root)))
    manifest=root/"protocol.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())==json.loads(json.dumps(protocol))
    else:
        save(manifest,protocol)
    results={}
    signatures={}
    for name,c in plan(root):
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
        save(root/"summary.json",results)
        report(root,results)
        print("RESULT",name,r.get("test"),r.get("final"),flush=True)
    print("COMPLETE",len(results),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    verify()
    if sys.argv[1]=="--check":
        checks()
    else:
        pynvml.nvmlInit()
        try:
            run(Path(sys.argv[1]))
        finally:
            pynvml.nvmlShutdown()

