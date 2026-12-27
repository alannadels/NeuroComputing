"""Paired VGG8B CIFAR-10 comparison at native batch sizes."""
import argparse,json
from pathlib import Path
import torch,pynvml
from .study import trial,save


def report(root,results):
    lines=["# VGG8B on CIFAR-10", "",
           "Seed 4. Same native batch, order, augmentation seed and optimizer within each group.",
           "Target is 91.5% trailing three-epoch validation accuracy. Test is final epoch only.",
           "Costs exclude evaluation. PMAC includes direct affine work and marginal RMS probes.",
           "Memory is peak allocated training MiB including the resident training set.",
           "Participation is the backward MAC-weighted share of full learning rows.",
           "", "| Batch | Rule | Test % | Best rolling % | Hit epoch | Hit kJ | Hit PMAC | Total kJ | Total PMAC | Peak MiB | Participation % |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        if "error" in r:
            lines.append(f'| {name} | {r["error"]} |')
            continue
        f,h,c=r["final"],r["hit"],r["config"]
        target=f'{h["epoch"]} | {h["kj"]:.2f} | {h["pmac"]:.3f}' if h else "miss | — | —"
        lines.append(f'| {c["batch"]} | {c["mode"]} | {100*r["test"]:.2f} | {100*r["best"]:.2f} | {target} | {f["kj"]:.2f} | {f["pmac"]:.3f} | {f["mib"]:.1f} | {100*r["participation"]:.1f} |')
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def main(root,batches,epochs):
    results={}
    expected=None
    if epochs<3 or any(b<2 or 45000%b==1 for b in batches):
        raise ValueError("require >=3 epochs and no singleton batches for BatchNorm")
    for batch in batches:
        for mode in ("bp","marginal","current"):
            c=dict(seed=4,arch="vgg",ds="cifar10",lr=.1,mom=.9,warm=0,epochs=epochs,
                   init="independent",decay=.0001,scale=False,mode=mode,batch=batch,
                   shared=15 if mode=="current" else 0,reward="power",native=True)
            name=f"b{batch}_{mode}"
            path=root/name
            dest=path/"result.json"
            if dest.exists():
                r=json.loads(dest.read_text())
                assert r["config"]==c
            else:
                print("START",name,c,flush=True)
                try:
                    r=trial(path,c,confirm=True)
                except FloatingPointError as error:
                    r=dict(error=str(error))
                r["config"]=c
            if "error" not in r:
                hist=[json.loads(row) for row in (path/"epochs.jsonl").read_text().splitlines()]
                signature=(json.loads((path/"config.json").read_text())["initial"],[x["order"] for x in hist])
                if expected is None:
                    expected=signature
                assert signature==expected and len(hist)==epochs
                r["participation"]=sum(x.get("work_ratio",1.) for x in hist)/epochs
            save(dest,r)
            results[name]=r
            save(root/"summary.json",results)
            report(root,results)
            print("RESULT",name,r,flush=True)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--epochs",type=int,default=50)
    parser.add_argument("--batches",nargs="+",type=int,default=[80,128,64,256,32])
    args=parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        main(args.root,args.batches,args.epochs)
    finally:
        pynvml.nvmlShutdown()

