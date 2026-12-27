"""Paired VGG8B intrinsic plasticity trials, resumable at completed arm boundaries."""
import argparse, csv, json, math, gc, time, hashlib
from pathlib import Path
import torch, pynvml
import numpy as np
from .kp_clocks import N
from .intrinsic import Intrinsic
from .v1_ablations import config, verify, save, digest
from ng_v1_frozen.cifar10_four import ref, images, accuracy, PowerEnergy, macs

PRIOR=Path("neuron-games/runs/vgg8b-v3-20261225-150811/fixed_head")
BP=Path("neuron-games/runs/vgg8b-v1-ablations-20261225-132003/b32_s7_bp")

def readrows(folder):
    return [json.loads(s) for s in (folder/"epochs.jsonl").read_text().splitlines()]

def schedule(batch,epochs,dense=False):
    a=np.load(PRIOR/"schedule.npy")
    if batch==32 and not dense:
        return a[:epochs*math.ceil(N/batch)].copy()
    n=math.ceil(N/batch)
    cap=np.full(n,batch)
    cap[-1]=N%batch or batch
    fractions=np.ones(7) if dense else a.sum(0)/(50*N)
    u=np.random.default_rng(303).uniform(size=(n*epochs,1))
    return np.maximum(2,np.floor(np.tile(cap,epochs)[:,None]*fractions+u)).astype(int)

def tag(arm,b,seed):
    return f"b{b}_s{seed}_{arm}"

def train(root,arm,b,seed,epochs,horizon,confirm):
    p=root/tag(arm,b,seed)
    p.mkdir(parents=True,exist_ok=True)
    c=config("sym_exact" if arm.startswith("sym") else arm,b,seed)
    c.update(arm=arm,epochs=epochs,horizon=horizon,confirm=confirm,probe_interval=36,probe_width=32)
    c["source"]={k:digest(Path(__file__).with_name(k+".py")) for k in
        (["intrinsic","intrinsic_trial","kp_clocks"]+(["intrinsic_bids","v3_policy"] if arm.endswith(("_trust","_game")) else []))}
    c=json.loads(json.dumps(c))
    if (p/"result.json").exists():
        r=json.loads((p/"result.json").read_text())
        assert r["config"]==c
        return r
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    f,first=macs(net)
    opt=torch.optim.SGD(net.parameters(),lr=c["lr"],momentum=c["mom"])
    loaders=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",seed)
    loader=loaders["train"]
    a=schedule(b,epochs)
    assert (np.diff(a,axis=1)>=0).all() and (a.min()>=2)
    replay=None
    if arm.endswith(("_replay","_allocation")):
        src=root/tag("kp_game",b,seed)
        a=np.load(src/"schedule.npy")
        if arm.endswith("_replay"):
            replay=np.load(src/"gains.npy")
    run=Intrinsic(net,opt,c,a.tolist(),replay)
    if run.game:
        assert run.game.costs.sum()==2*f-first
    x,y=images(loader.dataset.dataset)
    train_ids,val=[torch.tensor(loaders[k].dataset.indices,device="cuda") for k in ("train","val")]
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,seed)
    reference=readrows(PRIOR)
    if seed==7:
        assert json.loads((PRIOR/"config.json").read_text())["initial"]==initial
    save(p/"config.json",dict(c,initial=initial,gpu=torch.cuda.get_device_name(),torch=torch.__version__,forward=f))
    meter=PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    hist=[]
    kj=sec=peak=pmac=0.
    hit=None
    n=math.ceil(N/b)
    try:
        with (p/"epochs.jsonl").open("w") as log:
            for e in range(epochs):
                lr=.5*c["lr"]*(1+math.cos(math.pi*e/horizon))
                opt.param_groups[0]["lr"]=lr
                net.train()
                if run.game:
                    run.game.ctrl.log.clear()
                prev=run.extras()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                clock=time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                order=train_ids[torch.tensor(list(loader.sampler),device="cuda")].flatten()
                assert len(order)==N
                for ids in order.split(b):
                    out=run.step(prep(x[ids].float()/255,True),y[ids])
                torch.cuda.synchronize()
                sec+=time.perf_counter()-clock
                energy=(meter.read()-start)/1000
                assert energy>0
                kj+=energy
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError("nonfinite final batch")
                sizes=np.asarray(run.ledger[-n:])
                gain=np.stack(run.history[-n:])
                assert (np.diff(sizes,axis=1)>=0).all() and sizes.min()>=2
                assert sizes[:,-1].sum()==N and np.all(gain>0) and np.all(gain<=1.000001)
                if not arm.endswith("_game"):
                    assert np.array_equal(sizes,a[e*n:(e+1)*n])
                ex=int(run.extras()-prev)
                if run.game:
                    assert np.array_equal(run.game.ctrl.log,sizes)
                    pmac+=(f*N+sizes.sum(0)@run.game.costs+ex)/1e15
                else:
                    pmac+=(3*f-first)*N/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h["val"] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                if seed==7 and e<50:
                    assert orderhash==reference[e]["order"]
                    if horizon==50:
                        assert abs(lr-reference[e]["lr"])<1e-12
                row=dict(epoch=e+1,steps=n,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=float(pmac),
                    extra_macs=ex,order=orderhash,rows=sizes.mean(0).tolist(),gain=gain.mean(0).tolist(),gain_sd=gain.std(0).tolist(),
                    bid_stats=run.probes.stats.tolist() if run.probes is not None else None)
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if hit is None and rolling is not None and rolling>=.915:
                    hit=row
                print(p.name,e+1,round(score*100,2),round(kj,2),round(sec,1),flush=True)
    finally:
        meter.close()
    np.save(p/"schedule.npy",np.asarray(run.ledger,dtype=np.int32))
    np.save(p/"gains.npy",np.stack(run.history))
    test=None
    if confirm:
        assert epochs==horizon==50
        tx,ty=images(loaders["test"].dataset)
        test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device="cuda"))
        torch.save(net.state_dict(),p/"final.pt")
    result=dict(config=c,final=hist[-1],hit=hit,test=test,best=max((q["rolling"] for q in hist[2:]),default=None))
    save(p/"result.json",result)
    return result

def report(root):
    files=sorted(root.glob("b*/result.json"))
    with (root/"results.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["name","epochs","validation_pct","rolling_pct","test_pct","kj","pmac","peak_mib","sec","hit915"])
        for path in files:
            r=json.loads(path.read_text())
            z=r["final"]
            pct=lambda a: round(100*a,4) if a is not None else None
            w.writerow([path.parent.name,z["epoch"],pct(z["val"]),pct(z["rolling"]),pct(r["test"]),
                z["kj"],z["pmac"],z["mib"],z["sec"],(r["hit"] or {}).get("epoch")])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("runs",nargs="+",help="batch/arm")
    parser.add_argument("--epochs",type=int,default=50)
    parser.add_argument("--horizon",type=int,default=50)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--confirm",action="store_true")
    args=parser.parse_args()
    assert 1<=args.epochs<=args.horizon and (not args.confirm or args.epochs==args.horizon==50)
    args.root.mkdir(parents=True,exist_ok=True)
    verify()
    for run in args.runs:
        b,arm=run.split("/")
        print("START",run,flush=True)
        try:
            result=train(args.root,arm,int(b),args.seed,args.epochs,args.horizon,args.confirm)
        except FloatingPointError as exc:
            save(args.root/tag(arm,int(b),args.seed)/"failure.json",dict(reason=str(exc)))
            print("FAILED",run,exc,flush=True)
            continue
        report(args.root)
        print("DONE",run,result["test"],flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        main()
    finally:
        pynvml.nvmlShutdown()

