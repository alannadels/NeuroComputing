"""Run the bounded policies sequentially after the existing queue releases the GPU."""
import argparse
import json
import time
from pathlib import Path
import torch
import pynvml
from .ablations import BoundedBeta, Quadratic
from .cifar10_four import train, EPOCHS, SEED


def compare(root, base):
    deadline = time.monotonic()+1800
    while not (base/"queue.log").read_text().rstrip().endswith("COMPLETE"):
        if time.monotonic() > deadline or "Traceback" in (base/"err.log").read_text():
            raise RuntimeError("check previous run before continuing")
        time.sleep(5)
    previous = json.loads((base/"summary.json").read_text())
    def orders(arm):
        return [json.loads(line)["order"] for line in (base/arm/"epochs.jsonl").read_text().splitlines()]
    reference = orders("continuous")
    initial = previous["continuous"]["initial"]
    assert len(reference)==EPOCHS and previous["fixed"]["fixed"] == 48
    for name in ("original","bp","fixed","continuous"):
        item = previous[name]
        assert item["seed"]==SEED and item["initial"]==initial and orders(name)==reference
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    pynvml.nvmlInit()
    try:
        for arm, cls in (("bounded_beta",BoundedBeta),("quadratic",Quadratic)):
            result, order = train(root, arm, None, initial, policy_factory=cls)
            assert order==reference
            previous[arm] = result
            (root/"summary.json").write_text(json.dumps(previous,indent=2))
            print("Paired comparison",arm,result["test"],"fixed48",previous["fixed"]["test"],flush=True)
        print("COMPLETE",flush=True)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    compare(args.root,args.base)

