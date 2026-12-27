"""Controls only. The reference trials call ng_v1_frozen.study directly."""
import gc, hashlib, json, math, time
import numpy as np
import torch, pynvml
from ng_v1_frozen.cifar10_four import ref, images, accuracy, PowerEnergy
from ng_v1_frozen.lab_policy import Learning


def restricted(net,x,counts):
    """Unchanged dense forward. Mask BN and affine output gradients.
    BN reductions still use native full-batch autograd. Charge all dense MACs.
    """
    def mask(n,scale):
        def apply(g):
            if n==len(g) and scale==1:
                return g
            out=torch.zeros_like(g)
            out[:n]=g[:n]*scale
            return out
        return apply
    stage=-1
    previous=list(counts[1:])+[counts[-1]]
    for layer in net:
        x=layer(x)
        if isinstance(layer,torch.nn.Conv2d):
            stage+=1
            x.register_hook(mask(counts[stage],1.))
        elif isinstance(layer,torch.nn.BatchNorm2d):
            x.register_hook(mask(counts[stage],previous[stage]/counts[stage]))
        elif isinstance(layer,torch.nn.Linear):
            x.register_hook(mask(counts[-1],1.))
    return x


def save(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def trial(path,c,source=None,confirm=False):
    path.mkdir(exist_ok=True)
    gc.collect()
    torch.cuda.empty_cache()
    seed,ds,arch = c["seed"],c["ds"],c["arch"]
    classes = int(ds[5:])
    torch.manual_seed(seed)
    net = (ref.build_vgg8b(3,32,classes) if arch=="vgg" else ref.local.build(classes)).cuda()
    initial = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
    ops = [m for m in net.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
    units = []
    hooks = [m.register_forward_hook(lambda m,x,z: units.append(z.numel()*m.weight[0].numel())) for m in ops]
    with torch.no_grad():
        net.eval()(torch.zeros(1,3,32,32,device="cuda"))
    for h in hooks:
        h.remove()
    f,first = sum(units),units[0]
    opt = torch.optim.SGD(net.parameters(),lr=c["lr"],momentum=c["mom"])
    weights = [m.weight for m in ops[1:]]
    bp = c["mode"]=="bp"
    game = None
    loaders = ref.build_loaders(ds,ref.CIFAR/"data/raw",seed)
    loader = loaders["train"]
    native=c.get("native",False)
    if not bp:
        from ng_v1_frozen.marginal import retained_bytes
        game=Learning(net,arch,seed,c,opt,source)
        game.memory=retained_bytes(net)
        game.ctrl.start=c["shared"]*math.ceil(len(loader.dataset)/c["batch"])
        assert game.costs.sum()==2*f-first
    x,y = images(loader.dataset.dataset)
    train,val = [torch.tensor(loaders[k].dataset.indices,device="cuda") for k in ("train","val")]
    prep = ref.Prep(ds.upper(),torch.device("cuda"),True,seed)
    save(path/"config.json",dict(c,initial=initial,forward=f,first=first,torch=torch.__version__,
                                gpu=torch.cuda.get_device_name(),confirm=confirm))
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    target = .915 if classes==10 else .70
    hist,hit,schedule = [],None,[]
    kj = sec = pmac = peak = 0.
    try:
        with (path/"epochs.jsonl").open("w") as log:
            for e in range(c["epochs"]):
                warm = c["warm"]
                lr = c["lr"]*((e+1)/warm if e<warm else
                    .5*(1+math.cos(math.pi*(e-warm)/(c["epochs"]-warm))))
                opt.param_groups[0]["lr"]=lr
                net.train()
                if game:
                    game.ctrl.log.clear()
                    game.ctrl.dots=0
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = meter.read()
                clock = time.perf_counter()
                torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
                sampler=loader.sampler if native else loader.batch_sampler
                order = train[torch.tensor(list(sampler),device="cuda")].flatten()
                assert len(order)==(len(train) if native else 44928)
                batches = order.split(c["batch"])
                seen=0
                for j,ids in enumerate(batches):
                    xb,yb = prep(x[ids].float()/255,True),y[ids]
                    if bp:
                        counts=source[len(batches)*e+j]
                        n=counts[-1]
                        seen+=n if c["arm"]=="bp_small" else len(ids)
                        opt.zero_grad(set_to_none=True)
                        if c["arm"]=="bp_small":
                            out=net(xb[:n])
                        elif c["arm"]=="bp_mask":
                            out=net(xb)
                        else:
                            out=restricted(net,xb,counts)
                        torch.nn.functional.cross_entropy(out[:n],yb[:n]).backward()
                        with torch.no_grad():
                            torch._foreach_mul_(weights,1-c["decay"])
                        opt.step()
                    else:
                        out = game.step(xb,yb)
                torch.cuda.synchronize()
                sec += time.perf_counter()-clock
                energy = meter.read()-start
                assert energy>0
                kj += energy/1000
                peak = max(peak,torch.cuda.max_memory_allocated()/2**20)
                if not torch.isfinite(out).all():
                    raise FloatingPointError("invalid logits")
                if game:
                    sizes = np.asarray(game.ctrl.log)
                    assert (np.diff(sizes,axis=1)>=0).all() and sizes.min()>=1
                    assert (sizes[:,-1]<=np.array([len(z) for z in batches])).all()
                    schedule.extend(game.ctrl.log)
                    pmac += (f*len(order)+sizes.sum(0)@game.costs+game.ctrl.dots)/1e15
                    rows = sizes.mean(0).tolist()
                else:
                    pmac += (3*f-first)*seen/1e15
                    rows = [seen/len(batches)]
                val_acc = accuracy(net,prep,x,y,val)
                rolling = (val_acc+sum(a["val"] for a in hist[-2:]))/3 if e>=2 else None
                point = dict(epoch=e+1,val=val_acc,rolling=rolling,kj=kj,pmac=float(pmac),mib=peak,sec=sec)
                if hit is None and rolling is not None and rolling>=target:
                    hit = point
                row = dict(point,lr=lr,rows=rows,steps=len(batches),
                           order=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
                if game and native:
                    total=sizes.sum(0)
                    row.update(participation=(total/len(order)).tolist(),
                               work_ratio=float(total@game.costs/(len(order)*game.costs.sum())),
                               retained_ratio=float(total@game.memory/(len(order)*game.memory.sum())))
                    if c["mode"]=="marginal":
                        row.update(game.ctrl.metrics())
                hist.append(row)
                print(json.dumps(row),file=log,flush=True)
                print(path.name,e+1,round(val_acc*100,2),round(kj,2),round(rows[0],1),round(rows[-1],1),flush=True)
    finally:
        meter.close()
    if game:
        np.save(path/"schedule.npy",np.array(schedule,dtype=np.int32))
    test=None
    if confirm:
        tx,ty=images(loaders["test"].dataset)
        test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device="cuda"))
        torch.save(net.state_dict(),path/"final.pt")
    return dict(target=target,hit=hit,final=point,best=max(r["rolling"] for r in hist[2:]),test=test)

