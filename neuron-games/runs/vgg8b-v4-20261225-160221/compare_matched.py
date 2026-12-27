"""Start with bounded and capped Beta. Expand based on paired final validation."""
import argparse
import json
from pathlib import Path
import torch
import pynvml
from .cifar10_four import train, SEED, EPOCHS, BATCH
from .matched import Pair


def history(folder):
    return [json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]


def run(root, base, prior):
    old = json.loads((prior/"summary.json").read_text())
    initial = old["bp"]["initial"]
    order = [r["order"] for r in history(base/"bp")]
    assert len(order)==EPOCHS
    results = {}

    def record(name, folder, source=None):
        r = json.loads((folder/"results.json").read_text())
        epochs = history(folder)
        assert (r["seed"],r["initial"],r["batch"],r["epochs"]) == (SEED,initial,BATCH,EPOCHS)
        assert [t["order"] for t in epochs]==order
        sizes = [n for t in epochs for n in t["sizes"]]
        assert len(sizes)==351*EPOCHS
        if source is not None:
            assert sizes == source
        r.update(validation=epochs[-1]["validation"],min_rows=min(sizes),max_rows=max(sizes),
                 total_pmac=r["mmac"]*BATCH*len(sizes)/1e9)
        results[name] = r
        tmp = root/"summary.tmp"
        tmp.write_text(json.dumps(results,indent=2))
        tmp.replace(root/"summary.json")
        return sizes

    def fit(name, mode, schedule=None):
        print("NEXT",name,flush=True)
        train(root,name,None,initial,pair=Pair(mode,schedule))
        return record(name,root/name,schedule)

    def beats(a,b):
        x,y = results[a],results[b]
        return x["validation"] >= y["validation"] and all(
            x[k] < y[k] for k in ("kj","total_pmac","peak_mib"))

    record("bp",base/"bp")
    bounded = record("bounded_beta",prior/"bounded_beta")
    assert min(bounded)>=64
    capped = fit("capped_beta","kp")
    assert 64<=min(capped)<=max(capped)<=96
    for mode in ("small","symmetric"):
        for label,sizes in (("bounded_beta",bounded),("capped_beta",capped)):
            fit(label+"_"+mode,mode,sizes)
    # Screen against full BP. Exact replay ties symmetric MACs by construction.
    promising = [label for label in ("bounded_beta","capped_beta") if beats(label,"bp") and
                 results[label]["validation"] >= results[label+"_small"]["validation"]]
    print("VALIDATION SCREEN",promising,flush=True)
    if promising:
        for label,sizes in (("bounded_beta",bounded),("capped_beta",capped)):
            if label in promising:
                fit(label+"_masked","masked",sizes)
        q = record("quadratic",prior/"quadratic")
        for mode in ("small","symmetric"):
            fit("quadratic_"+mode,mode,q)
    print("COMPLETE",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root","base","prior"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    pynvml.nvmlInit()
    try:
        run(args.root,args.base,args.prior)
    finally:
        pynvml.nvmlShutdown()

