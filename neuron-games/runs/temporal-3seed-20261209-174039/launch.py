from pathlib import Path
import os
import subprocess
import sys
root = Path(__file__).resolve().parent
for seed in (1, 2, 3):
    for dataset, epochs in (("SHD", 150), ("WISDM", 30)):
        for condition in ("ng_full", "bp_anchor", "three_factor"):
            dest = root / dataset / condition / f"seed-{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "neuron_games", "train", "--dataset", dataset,
                   "--condition", condition, "--epochs", str(epochs), "--seed", str(seed),
                   "--device", "cuda", "--num-workers", "0", "--data-dir", os.environ["TEMPORAL_DATA"],
                   "--run-dir", str(dest)]
            print("Starting", dataset, condition, seed, flush=True)
            with (dest / "train.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            print("Finished", dataset, condition, seed, "exit", result.returncode, flush=True)
            if result.returncode:
                sys.exit(result.returncode)
print("Completed all 18 runs", flush=True)
