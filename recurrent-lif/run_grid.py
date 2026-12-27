import argparse
import time
from pathlib import Path

import torch
import pynvml
from data import load
from train import fit
from energy import PowerEnergy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait-pid", type=int)
    p.add_argument("--datasets", nargs="+", choices=("SHD", "WISDM"), default=["SHD", "WISDM"])
    p.add_argument("--shd-epochs", type=int, default=150)
    p.add_argument("--wisdm-epochs", type=int, default=30)
    p.add_argument("--checkpoint-epochs", nargs="*", type=int, default=[])
    p.add_argument("--energy-method", choices=("cumulative", "sampled-power"), default="cumulative")
    args = p.parse_args()
    if min(args.shd_epochs, args.wisdm_epochs) < 1:
        p.error("Epoch counts must be positive")
    if args.wait_pid:
        import psutil
    if args.wait_pid and psutil.pid_exists(args.wait_pid):
        process = psutil.Process(args.wait_pid)
        if "launch.py" in " ".join(process.cmdline()):
            print("Waiting for existing GPU queue", process.pid, flush=True)
            while process.is_running():
                time.sleep(10)
    device = torch.device("cuda:0")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    sampler = PowerEnergy(handle) if args.energy_method == "sampled-power" else None
    def energy():
        torch.cuda.synchronize()
        if sampler is not None:
            return sampler.read()
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
    energy.method = sampler.method if sampler is not None else "nvml_cumulative_energy"
    energy.sample_hz = sampler.sample_hz if sampler is not None else None
    try:
        energy()
        for dataset in args.datasets:
            epochs = args.shd_epochs if dataset == "SHD" else args.wisdm_epochs
            splits = load(args.data, dataset)
            for seed in (1, 2, 3):
                for rule in (("bptt", "three_factor") if seed % 2 else ("three_factor", "bptt")):
                    dest = args.out / dataset / rule / f"seed-{seed}"
                    fit(splits, dataset, rule, seed, epochs, dest, device, energy,
                        checkpoint_epochs=args.checkpoint_epochs)
                    print("Completed", dataset, rule, seed, flush=True)
            del splits
    finally:
        if sampler is not None:
            sampler.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()

