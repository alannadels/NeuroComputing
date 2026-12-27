"""Short, paired training checks. Validation only. No downloads."""
import argparse
import gc
import json
import time
from pathlib import Path
import torch
import pynvml
from . import Controller, NeuronGames, resnet, recurrent
from . import references as ref
from energy import PowerEnergy


class DiscreteReference:
    """Use the existing three-action bandit with the new engine's probes."""
    def __init__(self, seed, sites):
        import numpy as np
        from neuron_games.budget import SharedBudget
        self.old = SharedBudget(seed)
        self.old.values = np.tile(self.old.values[0], (len(sites), 1))
        self.old.trend = np.zeros(len(sites))
        self.old.probes = [None] * len(sites)
        self.indices = {site:i for i, site in enumerate(sites)}
        self.ratio = self.old.choose()/128
        self.mean = None
        self.updates = 0

    def rows(self, batch):
        import math
        return math.ceil(self.ratio*batch)

    def observe(self, site, drive):
        if drive.ndim == 3:
            drive = drive.transpose(1,2).unsqueeze(-1)
        self.old.observe(self.indices[site], drive)

    def finish(self, rows, batch):
        self.old.steps += 1
        if self.old.steps % 9 == 0:
            self.ratio = self.old.choose()/128
            self.updates += int(self.old.steps >= 18)


def data(task, args):
    if task == "cnn":
        loaders = ref.build_loaders("cifar10", args.cifar, args.seed)
        dataset = loaders["train"].dataset.dataset
        x = torch.tensor(dataset.data, device="cuda").permute(0,3,1,2).contiguous()
        y = torch.tensor(dataset.targets, device="cuda")
        train, val = [torch.tensor(loaders[key].dataset.indices, device="cuda")
                      for key in ("train", "val")]
    else:
        x, y = ref.shd_file(args.shd / "shd_train.h5")
        x, y = x.cuda(), y.cuda()
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(1)).cuda()
        train, val = order[800:], order[:800]
    gen = torch.Generator().manual_seed(args.seed + 1)
    ids = []
    while len(ids) < args.steps:
        order = train[torch.randperm(len(train), generator=gen).cuda()]
        if len(order) < args.batch:
            raise ValueError("batch exceeds training set")
        ids.extend(order[:len(order)//args.batch*args.batch].split(args.batch))
    return x, y, ids[:args.steps], val


def run(task, args, dataset, arm, fixed):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    x, y, ids, val = dataset
    cnn = task == "cnn"
    if cnn:
        model = ref.local.build(10)
        prep = ref.Prep("CIFAR10", torch.device("cuda"), True, args.seed)
        opt = torch.optim.SGD(model.parameters(), lr=.05, momentum=.9)
        forward, first = ref.local.count(model)
    else:
        model = ref.RecurrentLIF(700,20).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
    policy = Controller(args.seed, fixed=fixed)
    game = NeuronGames(model, (resnet if cnn else recurrent)(model), args.seed,
                       controller=policy)
    if arm == "discrete":
        game.controller = policy = DiscreteReference(args.seed, game.sites)
    def inputs(i, train):
        z = x[i].float()
        return prep(z/255, train) if cnn else z
    sizes, losses, windows = [], [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meter = PowerEnergy(pynvml.nvmlDeviceGetHandleByIndex(0))
    try:
        start = time.perf_counter()
        for i, idx in enumerate(ids):
            if i % 9 == 0:
                windows.append(dict(ratio=policy.ratio, mean=policy.mean if fixed is None else fixed))
            out, k = game.step(opt, inputs(idx, True), y[idx])
            sizes.append(k)
            losses.append(torch.nn.functional.cross_entropy(out, y[idx]))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        joules = meter.read()
        peak = torch.cuda.max_memory_allocated()/2**20
    finally:
        meter.close()
    losses = torch.stack(losses)
    if not torch.isfinite(losses).all():
        raise FloatingPointError("nonfinite training loss")
    model.eval()
    with torch.no_grad():
        hits = []
        for idx in val.split(args.batch):
            pred = model(inputs(idx, False))
            hits.append((pred if cnn else pred[0]).argmax(1) == y[idx])
        accuracy = torch.cat(hits).float().mean().item()
    ratio = sum(sizes)/(args.batch*args.steps)
    record = dict(task=task, arm=arm, seed=args.seed, batch=args.batch, steps=args.steps,
                  mean_rows=sum(sizes)/len(sizes), participation=ratio,
                  first9_loss=losses[:9].mean().item(), last9_loss=losses[-9:].mean().item(),
                  validation=accuracy, seconds=seconds, board_j=joules, peak_mib=peak,
                  updates=policy.updates, final_mean=policy.mean, windows=windows, rows=sizes)
    if cnn:
        record["dense_mmac_per_image"] = (forward+ratio*(2*forward-first))/1e6
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shd", type=Path, required=True)
    parser.add_argument("--cifar", type=Path, default=ref.CIFAR/"data/raw")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--steps", type=int, default=54)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 19 or args.batch < 1:
        parser.error("use at least 19 steps and a positive batch")
    torch.set_num_threads(3)
    pynvml.nvmlInit()
    try:
        with args.out.open("x") as f:
            for task in ("cnn", "snn"):
                dataset = data(task, args)
                target = None
                for arm in ("continuous", "matched", "discrete", "full"):
                    fixed = {"continuous":None, "matched":target, "discrete":None, "full":1.}[arm]
                    result = run(task, args, dataset, arm, fixed)
                    if arm == "continuous":
                        target = (round(result["mean_rows"])-.25)/args.batch
                    print(json.dumps(result), file=f, flush=True)
                del dataset
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()

