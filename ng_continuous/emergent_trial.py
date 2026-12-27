"""One fresh VGG8B run. No inherited participation profile or weights."""
import argparse, csv, json, math, gc, time, hashlib
from pathlib import Path
import torch, pynvml
import numpy as np
from .kp_clocks import N
from .emergent import LocalKP, INTERVAL, WIDTH, RHO
from .v1_ablations import verify, save, digest
from ng_v1_frozen.cifar10_four import ref, images, accuracy, PowerEnergy, macs

def tag(arm,b,seed):
    return f"b{b}_s{seed}_{arm}"

def train(root,arm,b,seed,epochs,horizon,confirm,price=1.):
    p=root/tag(arm,b,seed)
    p.mkdir(parents=True,exist_ok=True)
    if any(p.iterdir()):
        raise FileExistsError("fresh run requires an empty directory")
    c=dict(arch="vgg",ds="cifar10",native=True,seed=seed,batch=b,epochs=epochs,lr=.1,mom=.9,
        mode="kp",decay=.0001,init="independent",arm=arm,horizon=horizon,confirm=confirm,
        probe_interval=INTERVAL,probe_width=WIDTH,history=RHO,price=price)
    c["source"]={k:digest(Path(__file__).with_name(k+".py")) for k in
        ["emergent","emergent_trial","kp_clocks"]}
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    f,first=macs(net)
    opt=torch.optim.SGD(net.parameters(),lr=c["lr"],momentum=c["mom"])
    loaders=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",seed)
    loader=loaders["train"]
    run=LocalKP(net,opt,seed,f,c["decay"])
    assert run.costs.sum()==2*f-first
    assert price>0
    # Change only the cost in the local first-order condition. Never
    # change the measured cost vector or prescribe a number of rows.
    for group in run.groups:
        group.cost*=price
    c.update(costs=run.costs.tolist(),forward_unit=run.unit,bytes=run.memory.tolist())
    x,y=images(loader.dataset.dataset)
    train_ids,val=[torch.tensor(loaders[k].dataset.indices,device="cuda") for k in ("train","val")]
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,seed)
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
                prev=run.probe_macs
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                clock=time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                order=train_ids[torch.tensor(list(loader.sampler),device="cuda")].flatten()
                assert len(order)==N
                for ids in order.split(b):
                    out=run.train_step(prep(x[ids].float()/255,True),y[ids])
                torch.cuda.synchronize()
                sec+=time.perf_counter()-clock
                energy=(meter.read()-start)/1000
                assert energy>0
                kj+=energy
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError("nonfinite final batch")
                sizes=np.asarray(run.ledger[-n:])
                local=np.asarray(run.requested[-n:])
                probs=np.stack(run.probabilities[-n:])
                assert np.array_equal(np.maximum.accumulate(local,axis=1),sizes)
                assert (sizes>=0).all() and (sizes[:,-1]<=b).all() and sizes[-1,-1]<=N%b
                ex=run.probe_macs-prev
                pmac+=(f*N+sizes.sum(0)@run.costs+ex)/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h["val"] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                row=dict(epoch=e+1,steps=n,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=float(pmac),
                    extra_macs=ex,order=orderhash,rows=sizes.mean(0).tolist(),request=local.mean(0).tolist(),
                    probabilities=probs.mean(0).tolist(),zero=(sizes==0).sum(0).tolist(),
                    one=(sizes==1).sum(0).tolist(),work=float(sizes.sum(0)@run.costs/(N*run.costs.sum())),
                    storage=float(sizes.sum(0)@run.memory/(N*run.memory.sum())))
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if hit is None and rolling is not None and rolling>=.915:
                    hit=row
                print(p.name,e+1,round(score*100,2),round(kj,2),round(sec,1),round(row["work"],3),flush=True)
    finally:
        meter.close()
    np.save(p/"schedule.npy",np.asarray(run.ledger,dtype=np.int32))
    np.save(p/"requests.npy",np.asarray(run.requested,dtype=np.int32))
    np.save(p/"probabilities.npy",np.stack(run.probabilities))
    np.save(p/"moments.npy",np.asarray(run.records))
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

if __name__=="__main__":
    import sys
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    verify()
    pynvml.nvmlInit()
    try:
        print("START fresh local_kp",flush=True)
        r=train(root,"local_kp",32,7,50,50,True)
        report(root)
        print("RESULT fresh",r["test"],r["final"],flush=True)
    finally:
        pynvml.nvmlShutdown()

