from pathlib import Path

import numpy as np
import torch


def shd_file(path):
    import h5py

    with h5py.File(path) as file:
        labels = np.asarray(file["labels"], dtype=np.int64)
        raster = np.zeros((len(labels), 100, 700), dtype=np.uint8)
        for i, (times, channels) in enumerate(zip(file["spikes/times"], file["spikes/units"])):
            times = times.astype(np.float64)
            keep = (times >= 0) & (times < 1) & (channels < 700)
            raster[i, (100 * times[keep]).astype(int), channels[keep]] = 1
    return torch.from_numpy(raster), torch.from_numpy(labels)


def wisdm(root, return_metadata=False):
    windows, labels, people = [], [], []
    for file in sorted(root.rglob("raw/watch/gyro/data_*_gyro_watch.txt")):
        samples = []
        last = None
        for line in file.read_text(errors="replace").splitlines():
            parts = line.strip().rstrip(";").split(",")
            if len(parts) != 6:
                continue
            try:
                subject = int(parts[0])
                label = "ABCDEFGHIJKLMOPQRS".index(parts[1])
                stamp = int(parts[2])
                xyz = tuple(map(float, parts[3:]))
            except ValueError:
                continue
            if last is None or (subject, label) != last[:2] or not 0 < stamp - last[2] <= 1_000_000_000:
                samples = []
            samples.append(xyz)
            if len(samples) == 200:
                windows.append(np.asarray(samples, dtype=np.float32))
                labels.append(label)
                people.append(subject)
                samples = samples[100:]
            last = (subject, label, stamp)
    if not windows:
        raise ValueError("No WISDM windows found")
    x, y = torch.from_numpy(np.stack(windows)), torch.tensor(labels)
    ids = np.unique(people)
    if len(ids) <= 15:
        raise ValueError("Insufficient subjects for the held-out splits")
    splits = [torch.from_numpy(np.flatnonzero(np.isin(people, group)))
              for group in (ids[:-15], ids[-15:-10], ids[-10:])]
    train = x[splits[0]].reshape(-1, 3)
    x.sub_(train.mean(0)).div_(train.std(0, unbiased=False).clamp_min(1e-6))
    result = [(x, y, idx) for idx in splits]
    if return_metadata:
        return result, torch.tensor(people)
    return result


def load(root: Path, dataset):
    if dataset == "WISDM":
        return wisdm(root / "WISDM")
    train, labels = shd_file(root / "SHD/shd_train.h5")
    test, targets = shd_file(root / "SHD/shd_test.h5")
    # Fixed across model seeds so variation measures training randomness.
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(1))
    return [(train, labels, order[800:]), (train, labels, order[:800]),
            (test, targets, torch.arange(len(targets)))]

