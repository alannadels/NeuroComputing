"""Read-only audit of the published H3 comparison. Python standard library only.

This checks recorded evidence. Re-evaluating weights requires the local .pt files.
Run from any working directory with python scripts/check_h3_handoff.py.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "neuron-games/runs"
SCORED = RUNS / "vgg8b-h3-scored-fixed-20261227-0108"
GRAPH = RUNS / "vgg8b-h3-efficiency-20261227-0018"
ARMS = {"fixed_fast": GRAPH, "scored_fixed": SCORED, "fast": GRAPH}
FROZEN = ROOT / "ng_v1_frozen"


def require(condition, what):
    if not condition:
        raise ValueError(f"Audit failed for {what}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(name):
    with (SCORED / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = FROZEN / "SHA256SUMS"
    require(sha(manifest) == "5CD65006482B7B0722666CA53C016072BD83F1ABFF7487859AD2629247ED61BB", manifest)
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        require(sha(FROZEN / name) == expected, name)
    scores = read(SCORED / "checkpoints.json")
    summary = {row["arm"]: row for row in table("results.csv")}
    tests = read(SCORED / "verified.json")
    require(tests["exact"] and tests["errors"] == 0 and tests["gpu_sampler_cases"] == 256, "sampler test record")
    require(sha(ROOT / "ng_continuous/h3_scored_fixed.py") == tests["source"], "verified sampler source")
    require(sha(GRAPH / "profile.json") == read(GRAPH / "price.json")["profile_sha256"].upper(), "price calibration")
    control = None
    histories = {}
    for arm, base in ARMS.items():
        path = base / f"s7_{arm}"
        result = read(path / "result.json")
        cfg = read(path / "config.json")
        require(cfg == result["config"] and cfg["arm"] == arm, path)
        require((cfg["seed"], cfg["batch"], cfg["epochs"], cfg["mode"]) == (7, 32, 50, "kp"), arm)
        for key, expected in cfg["source"].items():
            require(sha(ROOT / "ng_continuous" / (key + ".py")) == expected.upper(), key)
        hist = [json.loads(line) for line in (path / "epochs.jsonl").read_text().splitlines()]
        histories[arm] = hist
        require(len(hist) == 50 and hist[-1] == result["final"], arm)
        pairing = (cfg["initial"], [(r["order"], r["lr"]) for r in hist])
        if control is None:
            control = pairing
        require(pairing == control, f"{arm} pairing")
        for i, r in enumerate(hist):
            require((r["epoch"], r["steps"]) == (i + 1, 1407), f"{arm} clock")
            if arm != "fast":
                require((r["selected"], r["min_k"], r["max_k"]) == (18281, 3, 13), f"{arm} counts")
            if i >= 2:
                avg = sum(z["val"] for z in hist[i - 2:i + 1]) / 3
                require(math.isclose(avg, r["rolling"], abs_tol=1e-10), f"{arm} validation")
            if i:
                require(r["kj"] > hist[i-1]["kj"] and r["sec"] > hist[i-1]["sec"], f"{arm} counters")
        if arm == "scored_fixed":
            require(result["invalid_draws"] == 0, "draws")
        test = scores[arm]["correct"] / scores[arm]["total"]
        require(test == result["test"] and math.isclose(100*test, float(summary[arm]["test_pct"])), arm)
        for label, field in (("kj","kj"), ("seconds","sec"), ("mib","mib"), ("pmac","pmac")):
            require(math.isclose(float(summary[arm][label]), hist[-1][field]), f"{arm} {label}")
        print(f"{arm:14} {100*test:5.2f}% test   {hist[-1]['kj']:5.2f} kJ   {hist[-1]['mib']:6.2f} MiB")
    require(sha(SCORED / "s7_scored_fixed/schedule.npy") == sha(GRAPH / "s7_fixed_fast/schedule.npy"), "identical fixed schedules")
    rows = table("targets.csv")
    require({(t["arm"],int(t["target_pct"])) for t in rows} ==
            {(a,t) for a in ARMS for t in (85,88,90,91,92,93)}, "target set")
    for t in rows:
        target = float(t["target_pct"]) / 100
        hit = next((r for r in histories[t["arm"]][2:] if r["rolling"] >= target - 1e-10), None)
        if hit is None:
            require(not (t["epoch"] or t["kj"] or t["seconds"]), t)
        else:
            require(hit["epoch"] == int(t["epoch"]) and math.isclose(hit["kj"],float(t["kj"]))
                    and math.isclose(hit["sec"],float(t["seconds"])), t)
    print("PASS: frozen manifest, source hashes, schedules, 150 epochs, saved scores and validation crossings.")


if __name__ == "__main__":
    main()
