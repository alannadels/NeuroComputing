"""VGG8B CIFAR-10 paired comparison. Run as a module from NeuroComputing."""
import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch
import pynvml
from torch.nn import functional as F
from . import Controller, NeuronGames, vgg
from . import references as ref
from neuron_games.learning import NeuronGames as Original
from energy import PowerEnergy

SEED, EPOCHS, BATCH = 4, 50, 128


def macs(net):
    costs = []
    def count(m, inputs, out):
        costs.append(out.numel() * m.weight[0].numel())
    hooks = [m.register_forward_hook(count) for m in net.modules()
             if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad():
        net.eval()(torch.zeros(1,3,32,32,device="cuda"))
    for h in hooks:
        h.remove()
    assert len(costs) == 8
    return sum(costs), costs[0]


@torch.no_grad()
def accuracy(net, prep, x, y, ids):
    net.eval()
    return sum((net(prep(x[i].float()/255, False)).argmax(1)==y[i]).sum()
               for i in ids.split(256)).item()/len(ids)


def images(ds):
    return torch.from_numpy(ds.data).permute(0,3,1,2).contiguous().cuda(), torch.tensor(ds.targets,device="cuda")


def train(root, arm, target, expected, policy_factory=None, pair=None, validation_target=None):
    from .matched import dense_mmac
    folder = root/arm
    folder.mkdir()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    net = ref.build_vgg8b(3,32,10).cuda()
    initial = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
    if expected and expected != initial:
        raise RuntimeError("unpaired initialization")
    f, first = macs(net)
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.9)
    game = None
    fixed = round(target) if arm == "fixed" else None
    if pair:
        game = pair.build(net, SEED)
    elif policy_factory:
        ctrl = policy_factory(SEED)
        game = NeuronGames(net,vgg(net),SEED,controller=ctrl)
    elif arm == "original":
        game = Original(net, SEED)
    elif arm in ("continuous","fixed"):
        ctrl = Controller(SEED, fixed=fixed/BATCH if fixed else None)
        game = NeuronGames(net,vgg(net),SEED,controller=ctrl)
    config = dict(arm=arm,seed=SEED,epochs=EPOCHS,batch=BATCH,initial=initial,fixed=fixed,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,forward=f,first=first,
                  lr=.1,momentum=.9,kp_decay=.0001 if game else 0,precision="fp32")
    if pair:
        config.update(mode=pair.mode, normalization="per 128 scheduled images", decay=.0001)
    if validation_target is not None:
        config.update(validation_target=validation_target,span=3,warm=pair.warm,floor=pair.floor)
    (folder/"config.json").write_text(json.dumps(config,indent=2))
    loaders = ref.build_loaders("cifar10",ref.CIFAR/"data/raw",SEED)
    x,y = images(loaders["train"].dataset.dataset)
    train_ids,val = [torch.tensor(loaders[k].dataset.indices,device="cuda") for k in ("train","val")]
    prep = ref.Prep("CIFAR10",torch.device("cuda"),True,SEED)
    print("START",config,flush=True)
    rows = []
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        for epoch in range(EPOCHS):
            lr = .05*(1+math.cos(math.pi*epoch/EPOCHS))
            opt.param_groups[0]["lr"] = lr
            net.train()
            sizes = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = meter.read()
            clock = time.perf_counter()
            # Reproduce DataLoader's base-seed draw and batch sampler, with GPU-resident images.
            loader = loaders["train"]
            torch.empty((),dtype=torch.int64).random_(generator=loader.generator)
            order = train_ids[torch.tensor(list(loader.batch_sampler),device="cuda")]
            for ids in order.unbind():
                xb,yb = prep(x[ids].float()/255,True),y[ids]
                if game is None:
                    opt.zero_grad(set_to_none=True)
                    logits,n = net(xb),len(yb)
                    F.cross_entropy(logits,yb).backward()
                    opt.step()
                else:
                    logits,n = game.step(opt,xb,yb)
                sizes.append(n)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-clock
            joules = meter.read()-start
            peak = torch.cuda.max_memory_allocated()/2**20
            assert len(sizes)==351 and torch.isfinite(logits).all() and joules>0
            score = accuracy(net,prep,x,y,val)
            row = dict(epoch=epoch+1,lr=lr,validation=score,train_energy_j=joules,seconds=seconds,
                       train_peak_mem_mib=peak,mean_rows=mean(sizes),
                       mmac=dense_mmac(pair.mode if pair else "prefix", f, first, mean(sizes)/BATCH),
                       order=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
            if arm == "continuous":
                row.update(policy_mean=ctrl.mean,price=ctrl.price,updates=ctrl.updates)
            if policy_factory:
                row.update(price=ctrl.price,updates=ctrl.updates,**ctrl.metrics())
            if pair:
                row.update(**pair.metrics())
                if hasattr(pair, "accounting"):
                    pair.accounting(row,BATCH,len(sizes))
            rows.append(row)
            with (folder/"epochs.jsonl").open("a") as log:
                print(json.dumps(dict(row,sizes=sizes)),file=log)
            print(arm,epoch+1,"val",round(score*100,2),"rows",round(mean(sizes),2),
                  "sec",round(seconds,2),flush=True)
            if validation_target is not None and len(rows)>=3 and mean(
                    r["validation"] for r in rows[-3:]) >= validation_target:
                break
            if (epoch+1)%10 == 0:
                torch.save(net.state_dict(),folder/"latest.pt")
    finally:
        meter.close()
    if validation_target is not None:
        torch.save(net.state_dict(),folder/"final.pt")
        return rows
    tx,ty = images(loaders["test"].dataset)
    result = dict(config,test=accuracy(net,prep,tx,ty,torch.arange(len(ty),device="cuda")),
                  mean_rows=mean(r["mean_rows"] for r in rows),kj=sum(r["train_energy_j"] for r in rows)/1000,
                  mmac=mean(r["mmac"] for r in rows),peak_mib=max(r["train_peak_mem_mib"] for r in rows),
                  seconds=sum(r["seconds"] for r in rows))
    torch.save(net.state_dict(),folder/"final.pt")
    (folder/"results.json").write_text(json.dumps(result,indent=2))
    print("FINAL",result,flush=True)
    return result,[r["order"] for r in rows]


def main(root):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    pynvml.nvmlInit()
    try:
        results = {}
        expected = orders = target = None
        for arm in ("continuous","original","bp","fixed"):
            result, order = train(root,arm,target,expected)
            if orders is not None and orders != order:
                raise RuntimeError("unpaired batch order")
            expected, orders = result["initial"],order
            if arm == "continuous":
                target = result["mean_rows"]
            results[arm] = result
            (root/"summary.json").write_text(json.dumps(results,indent=2))
        print("COMPLETE",flush=True)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)





