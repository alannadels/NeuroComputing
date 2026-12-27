"""One fresh VGG8B run. No inherited participation profile or weights."""
import csv, json, math, gc, time, hashlib
from pathlib import Path
import torch, pynvml
import numpy as np
from .kp_clocks import N
from .h2 import SplitKP, weight_costs
from .v1_ablations import verify, save, digest
from ng_v1_frozen.cifar10_four import ref, images, accuracy, PowerEnergy, macs

def tag(arm,b,seed):
    return f"b{b}_s{seed}_{arm}"

def train(root,arm,b,seed,epochs,horizon,confirm):
    p=root/tag(arm,b,seed)
    p.mkdir(parents=True,exist_ok=True)
    if any(p.iterdir()):
        raise FileExistsError("fresh run requires an empty directory")
    c=dict(arch="vgg",ds="cifar10",native=True,seed=seed,batch=b,epochs=epochs,lr=.1,mom=.9,
        mode="kp",decay=.0001,init="independent",arm=arm,horizon=horizon,confirm=confirm,
        admission="min(1,score/rms)",transport="full",gain="inverse probability",history=None)
    c["source"]={k:digest(Path(__file__).with_name(k+".py")) for k in
        ["h2","h2_trial","kp_clocks"]}
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    f,first=macs(net)
    opt=torch.optim.SGD(net.parameters(),lr=c["lr"],momentum=c["mom"])
    loaders=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",seed)
    loader=loaders["train"]
    run=SplitKP(net,opt,seed)
    costs=np.asarray(weight_costs(net),dtype=np.int64)
    assert costs.sum()==f and costs[0]==first and len(costs)==8
    transport=f-first
    c.update(costs=costs.tolist(),transport_macs=transport)
    x,y=images(loader.dataset.dataset)
    train_ids,val=[torch.tensor(loaders[k].dataset.indices,device="cuda") for k in ("train","val")]
    prep=ref.Prep("CIFAR10",torch.device("cuda"),True,seed)
    save(p/"config.json",dict(c,initial=initial,gpu=torch.cuda.get_device_name(),torch=torch.__version__,forward=f))
    meter=PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    hist=[]
    logs=torch.empty((N,8,3),dtype=torch.float32,pin_memory=True)
    summaries=[]
    
    kj=sec=peak=pmac=0.
    hit=None
    n=math.ceil(N/b)
    try:
        with (p/"epochs.jsonl").open("w") as log:
            for e in range(epochs):
                lr=.5*c["lr"]*(1+math.cos(math.pi*e/horizon))
                opt.param_groups[0]["lr"]=lr
                net.train()
                prev=run.extra
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                clock=time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                order=train_ids[torch.tensor(list(loader.sampler),device="cuda")].flatten()
                assert len(order)==N
                pos=0
                for ids in order.split(b):
                    out=run.train_step(prep(x[ids].float()/255,True),y[ids])
                    stats=torch.stack(run.stats,1).view(len(ids),8,3)
                    logs[pos:pos+len(ids)].copy_(stats,non_blocking=True)
                    pos+=len(ids)
                torch.cuda.synchronize()
                sec+=time.perf_counter()-clock
                energy=(meter.read()-start)/1000
                assert energy>0
                kj+=energy
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError("nonfinite final batch")
                sizes=np.asarray(run.ledger[-n:])
                assert pos==N
                strength,draw,prob=logs.numpy()[:,::-1,:].transpose(2,0,1)
                assert np.isfinite(strength).all() and np.isfinite(prob).all()
                assert ((prob>=0)&(prob<=1)).all()
                offsets=np.arange(0,N,b)
                ns=np.diff(np.r_[offsets,N])
                assert np.array_equal(np.add.reduceat((draw<prob).astype(int),offsets,axis=0),sizes)
                scales=np.sqrt(np.add.reduceat(strength.astype(float)**2,offsets,axis=0)/ns[:,None])
                scale=np.repeat(scales,ns,axis=0)
                check=np.divide(strength,scale,where=scale>0,out=np.zeros_like(scale))
                np.testing.assert_allclose(prob,np.minimum(check,1.),rtol=2e-5,atol=1e-7)
                expected=np.add.reduceat(prob.astype(float),offsets,axis=0)
                summaries.append(expected)
                ex=run.extra-prev
                weight=int(sizes.sum(0)@costs)
                pmac+=((f+transport)*N+weight+ex)/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h["val"] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                row=dict(epoch=e+1,steps=n,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=float(pmac),
                    extra_macs=ex,order=orderhash,rows=sizes.mean(0).tolist(),expected=expected.mean(0).tolist(),
                    probabilities=prob.mean(0,dtype=float).tolist(),zero=(sizes==0).sum(0).tolist(),
                    one=(sizes==1).sum(0).tolist(),work=float((weight/N+transport)/(f+transport)),
                    plasticity=float(weight/(N*f)),transport=1.)
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if hit is None and rolling is not None and rolling>=.915:
                    hit=row
                print(p.name,e+1,round(score*100,2),round(kj,2),round(sec,1),round(row["work"],3),np.round(row["rows"],1).tolist(),flush=True)
    finally:
        meter.close()
    np.save(p/"schedule.npy",np.asarray(run.ledger,dtype=np.int32))
    np.save(p/"expected.npy",np.concatenate(summaries))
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
        print("START fresh h2",flush=True)
        r=train(root,"h2",32,7,50,50,True)
        report(root)
        print("RESULT fresh",r["test"],r["final"],flush=True)
    finally:
        pynvml.nvmlShutdown()

