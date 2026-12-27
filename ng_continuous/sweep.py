"""Seed-4 validation-only VGG8B time-to-target experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import pynvml
import torch

from .cifar10_four import train, BATCH, EPOCHS
from .nested import Allocation, Nested, NestedPolicy

TARGET = .915
STEPS = 351


class FloorPolicy(NestedPolicy):
    def __init__(self, seed, costs, floor):
        super().__init__(seed,costs)
        self.floor = floor
        self.ratios.fill((1+floor)/2)

    def _choose(self):
        super()._choose()
        # Rescale the same projected draws. The score uses the original latent draw.
        if self.floor != .375:
            self.ratios = self.floor+(1-self.floor)*(self.ratios-.375)/.625


class WarmAllocation(Allocation):
    def __init__(self, top, seed, costs, start, floor):
        super().__init__("warm",top,seed,costs)
        self.start = start
        self.learned = FloorPolicy(seed,costs,floor)

    def rows(self,batch):
        if self.index == self.start:
            self.policy = self.learned
        return super().rows(batch)


class Trial(Nested):
    def __init__(self, top, warm, floor):
        super().__init__("F_learned",top)
        self.warm,self.floor = warm,floor

    def build(self, net, seed):
        super().build(net,seed)
        self.ctrl = WarmAllocation(self.top,seed,self.work,self.warm*STEPS,self.floor)
        self.game.controller = self.ctrl
        return self


def read(path):
    return [json.loads(line) for line in (path/"epochs.jsonl").read_text().splitlines()]


def summarize(rows):
    scores = [mean(r["validation"] for r in rows[i-3:i]) for i in range(3,len(rows)+1)]
    hit = next((i for i,val in enumerate(scores,3) if val>=TARGET),None)
    used = rows[:hit]
    return dict(hit_epoch=hit, epochs=len(used), best_three=max(scores),
                last_three=scores[-1], validation=rows[-1]["validation"],
                kj=sum(r["train_energy_j"] for r in used)/1000,
                pmac=sum(r["mmac"]*len(r["sizes"])*BATCH for r in used)/1e9,
                mib=max(r["train_peak_mem_mib"] for r in used),
                seconds=sum(r["seconds"] for r in used))


def run(root,base,nested,original):
    a = read(base/"capped_beta")
    order = [r["order"] for r in a]
    top = [n for r in a for n in r["sizes"]]
    assert len(top)==STEPS*EPOCHS
    expected = json.loads((base/"capped_beta"/"config.json").read_text())["initial"]
    summary = {}
    def record(name,path):
        hist = read(path)
        assert json.loads((path/"config.json").read_text())["initial"]==expected
        assert [r["order"] for r in hist] == order[:len(hist)]
        summary[name]=summarize(hist)
        tmp = root/"summary.tmp"
        tmp.write_text(json.dumps(summary,indent=2))
        tmp.replace(root/"summary.json")
        print("SUMMARY",name,summary[name],flush=True)

    for name,path in (("bp",original/"bp"),("small_bp",base/"capped_beta_small"),
                      ("shared_kp",base/"capped_beta"),("warm0_min375",nested/"F_learned")):
        record(name,path)
    for warm,floor in [(5,.375),(15,.375),(0,.75),(5,.75),(15,.75)]:
        name = f"warm{warm}_min{int(floor*1000)}"
        pair = Trial(top,warm,floor)
        if not (root/name/"final.pt").exists():
            train(root,name,None,expected,pair=pair,validation_target=TARGET)
        hist = read(root/name)
        assert len(hist)==EPOCHS or summarize(hist)["hit_epoch"]==len(hist)
        assert all(len(r["sizes"])==STEPS for r in hist)
        for row in hist:
            assert all(v[-1]==n and v==sorted(v) and
                       (v[0]==n if row["epoch"]<=warm else v[0]>=math.ceil(n*floor))
                       for n,v in zip(row["sizes"],row["layer_schedule"],strict=True))
        assert [n for row in hist for n in row["sizes"]]==top[:len(hist)*STEPS]
        record(name,root/name)
        del pair
    print("COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("root","base","nested","original"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    pynvml.nvmlInit()
    try:
        run(args.root,args.base,args.nested,args.original)
    finally:
        pynvml.nvmlShutdown()

