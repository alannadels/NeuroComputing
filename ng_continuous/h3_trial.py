"""One fresh VGG8B run. No inherited participation profile or weights."""
import csv, json, math, gc, time, hashlib
from pathlib import Path
import torch, pynvml
import numpy as np
from .kp_clocks import N
from .h2 import weight_costs
from .h2_shared import SharedPath
from .kp_clocks import update
from .emergent_report import BP, FIXED, read, rows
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
        admission="min(1,score/rms)",transport="shared convolutional path, dense classifier",gain="inverse probability",history=None)
    c["source"]={k:digest(Path(__file__).with_name(k+".py")) for k in
        ["h2","h2_shared","h3_trial","kp_clocks"]}
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    net=ref.build_vgg8b(3,32,10).cuda()
    initial=hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes() for w in net.parameters())).hexdigest()
    f,first=macs(net)
    opt=torch.optim.SGD(net.parameters(),lr=c["lr"],momentum=c["mom"])
    loaders=ref.build_loaders("cifar10",ref.CIFAR/"data/raw",seed)
    loader=loaders["train"]
    run=SharedPath(net,seed)
    assert run.mode=="shared" and len(run.feedback)==7 and len(run.sites)==6
    weights=list(run.feedback)
    controls=[rows(d) for d in (BP,FIXED)]
    for d in (BP,FIXED):
        prior=read(d/"config.json")
        assert initial==prior["initial"]
        assert all(c[key]==prior[key] for key in ("batch","arch","seed","ds","epochs","lr","mom","decay"))
    costs=np.asarray(weight_costs(net),dtype=np.int64)
    assert costs.sum()==f and costs[0]==first and len(costs)==8
    conv=int(2*costs[:6].sum()-first)
    head=int(2*costs[6:].sum())
    width=run.head[1].layer.in_features
    assert conv+head==2*f-first and width==2048
    c.update(costs=costs.tolist(),trunk_backward=conv,head_backward=head,width=width)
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
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=meter.read()
                clock=time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                order=train_ids[torch.tensor(list(loader.sampler),device="cuda")].flatten()
                assert len(order)==N
                for ids in order.split(b):
                    opt.zero_grad(set_to_none=True)
                    out,_=run.gradients(prep(x[ids].float()/255,True),y[ids])
                    # SharedPath.mode names the sampler. Mirror the actual SGD
                    # displacement with the same explicit KP update as H2.
                    update(opt,weights,run.feedback,c["decay"],c["decay"])
                torch.cuda.synchronize()
                sec+=time.perf_counter()-clock
                energy=(meter.read()-start)/1000
                assert energy>0
                kj+=energy
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError("nonfinite final batch")
                sizes=np.asarray(run.counts[-n:])
                assert len(run.counts)==n*(e+1)
                assert (sizes>=0).all() and (sizes<=b).all() and sizes[-1]<=(N%b or b)
                selected=int(sizes.sum())
                # Same operation allowance as H2 for norms and inverse scaling.
                ex=N*(2*width+3)+selected*width
                pmac+=(N*(f+head)+selected*conv+ex)/1e15
                score=accuracy(net,prep,x,y,val)
                rolling=(score+sum(h["val"] for h in hist[-2:]))/3 if e>=2 else None
                orderhash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
                assert all((r[e]["lr"],r[e]["order"])==(lr,orderhash) for r in controls)
                row=dict(epoch=e+1,steps=n,lr=lr,val=score,rolling=rolling,kj=kj,sec=sec,mib=peak,pmac=float(pmac),
                    extra_macs=ex,order=orderhash,rows=[float(sizes.mean())]*6+[float(N/n)],
                    selected=selected,participation=selected/N,zero=int((sizes==0).sum()),one=int((sizes==1).sum()),
                    min_k=int(sizes.min()),max_k=int(sizes.max()),work=(head+conv*selected/N)/(head+conv))
                hist.append(row)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if hit is None and rolling is not None and rolling>=.92:
                    hit=row
                print(p.name,e+1,round(score*100,2),round(kj,2),round(sec,1),round(row["work"],3),np.round(row["rows"],1).tolist(),flush=True)
    finally:
        meter.close()
    np.save(p/"schedule.npy",np.asarray(run.counts,dtype=np.int32))
    test=None
    if confirm:
        assert epochs==horizon==50
        tx,ty=images(loaders["test"].dataset)
        test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device="cuda"))
        torch.save(net.state_dict(),p/"final.pt")
        torch.save(dict(feedback={name:run.feedback[w] for name,w in net.named_parameters() if w in run.feedback},
                        optimizer=opt.state_dict(),steps=len(run.counts)),p/"learning_state.pt")
    result=dict(config=c,final=hist[-1],hit=hit,test=test,best=max((q["rolling"] for q in hist[2:]),default=None))
    save(p/"result.json",result)
    return result

def report(root):
    files=sorted(root.glob("b*/result.json"))
    with (root/"results.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["name","epochs","validation_pct","rolling_pct","test_pct","kj","pmac","peak_mib","sec","hit92"])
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
        print("START fresh h3",flush=True)
        r=train(root,"h3",32,7,50,50,True)
        report(root)
        print("RESULT fresh",r["test"],r["final"],flush=True)
    finally:
        pynvml.nvmlShutdown()

