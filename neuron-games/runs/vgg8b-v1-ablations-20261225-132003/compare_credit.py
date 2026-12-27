"""A is the completed capped KP run. B-F replay A's participation. G learns it."""
import argparse
import json
import traceback
from pathlib import Path
import torch
import pynvml
from .credit import CreditExperiment, ARMS
from .cifar10_four import SEED, EPOCHS, BATCH, train


def history(path):
    return [json.loads(line) for line in (path/"epochs.jsonl").read_text().splitlines()]


def run(root, matched):
    reference = matched/"capped_beta"
    prior = json.loads((matched/"summary.json").read_text())
    result = prior["capped_beta"]
    epochs = history(reference)
    orders = [r["order"] for r in epochs]
    sizes = [n for r in epochs for n in r["sizes"]]
    assert result["seed"]==SEED and len(orders)==EPOCHS and len(sizes)==351*EPOCHS
    assert min(sizes)>=64 and max(sizes)<=96
    results = {"A_KP":result,**{k:prior[k] for k in ("bp","capped_beta_small","capped_beta_masked","capped_beta_symmetric")}}
    failures = {}
    for name in ARMS:
        print("NEXT",name,flush=True)
        try:
            record, order = train(root,name,None,result["initial"],pair=CreditExperiment(name,sizes))
            hist = history(root/name)
            replay = [n for r in hist for n in r["sizes"]]
            assert order==orders and len(replay)==len(sizes)
            if name!="G_adaptive":
                assert replay==sizes
            else:
                assert hist[-1]["updates"]==1949 and min(replay)>=64 and max(replay)<=96
            record.update(validation=hist[-1]["validation"],min_rows=min(replay),max_rows=max(replay),
                          total_pmac=record["mmac"]*BATCH*len(replay)/1e9,
                          modulation_mmac=sum(r["modulation_mmac"] for r in hist)/len(hist))
            results[name]=record
        except Exception:
            failures[name] = traceback.format_exc()
            print(failures[name],flush=True)
            (root/"failures.json").write_text(json.dumps(failures,indent=2))
        tmp = root/"summary.tmp"
        tmp.write_text(json.dumps(results,indent=2))
        tmp.replace(root/"summary.json")
    if failures:
        raise RuntimeError(list(failures))
    print("COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("matched",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(args.root,args.matched)
    finally:
        pynvml.nvmlShutdown()

