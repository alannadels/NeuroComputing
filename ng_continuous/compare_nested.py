"""VGG8B 50-epoch nested KP comparisons. No change to the forward network."""
import argparse
import json
from pathlib import Path
import torch
import pynvml
from .nested import Nested,FRACTIONS
from .cifar10_four import train,SEED,BATCH,EPOCHS


def read(folder):
    return [json.loads(s) for s in (folder/"epochs.jsonl").read_text().splitlines()]


def run(root,base):
    prior = json.loads((base/"summary.json").read_text())
    a = prior["capped_beta"]
    rows = read(base/"capped_beta")
    top = [n for row in rows for n in row["sizes"]]
    orders = [row["order"] for row in rows]
    assert a["seed"]==SEED and len(orders)==EPOCHS and len(top)==351*EPOCHS
    assert 64 <= min(top) <= max(top) <= 96
    results = {k:prior[k] for k in ("bp","capped_beta_small","capped_beta_symmetric")}
    results["A_KP"] = a
    learned = None
    for name in (*FRACTIONS,"F_learned","G_symmetric"):
        print("NEXT",name,flush=True)
        if name=="G_symmetric":
            assert learned is not None
        pair = Nested(name,top,learned)
        record, order = train(root,name,None,a["initial"],pair=pair)
        assert order==orders
        hist = read(root/name)
        matrix = [v for r in hist for v in r["layer_schedule"]]
        assert [v[-1] for v in matrix]==top
        if name=="F_learned":
            assert hist[-1]["updates"]==1949
            learned = matrix
        if name=="G_symmetric":
            assert matrix==learned
        record.update(layer_means=[sum(col)/len(matrix) for col in zip(*matrix)],
                      validation=hist[-1]["validation"],total_pmac=record["mmac"]*BATCH*len(matrix)/1e9)
        results[name]=record
        tmp=root/"summary.tmp"
        tmp.write_text(json.dumps(results,indent=2))
        tmp.replace(root/"summary.json")
        print("VERIFIED",name,record["test"],record["layer_means"],flush=True)
        del pair
    print("COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("base",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(args.root,args.base)
    finally:
        pynvml.nvmlShutdown()

