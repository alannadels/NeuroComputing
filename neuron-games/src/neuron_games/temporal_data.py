"""SNN-native temporal datasets: Spiking Heidelberg Digits (SHD) and WISDM.

Every example is a float32 tensor [T, C] that is already a sequence in time,
so a DataLoader batch is [B, T, C] and encoding "sequence" (encoding.py)
hands it to the network as [T, B, C] without any rate or direct coding.

SHD (Cramer et al., IEEE TNNLS 2022, doi:10.1109/TNNLS.2020.3044364)
    Spoken digits 0-9 in English and German (20 classes), converted to spikes
    by a 700-channel cochlea model. The official train / test files are
    downloaded from zenkelab.org (or read from data_dir/SHD/shd_{train,test}.h5
    if you put them there). Spikes in the first `shd_max_time` seconds are
    binned into `num_steps` bins; a bin is 1 if the channel spiked in it.
    Validation: `val_size` recordings drawn from the official train file
    (same seeded split as the image datasets); test: the official test file.

WISDM (Weiss et al., IEEE Access 2019, doi:10.1109/ACCESS.2019.2940729;
UCI repository doi:10.24432/C5HK59)
    Smartwatch gyroscope (x, y, z) at 20 Hz from 51 subjects doing 18
    activities. Windows of `num_steps` samples with hop `wisdm_hop` are cut
    inside each continuous (subject, activity) recording. Split by subject, so
    no person appears in two splits: the last `wisdm_test_subjects` subject ids
    are test, the `wisdm_val_subjects` before them are validation, the rest
    train. Each axis is z-scored with mean / std of the training windows. The
    values are injected as input current (n_in = 3).

Download and preprocess ahead of time (optional; training does it on first use):

    PYTHONPATH=src python -m neuron_games.temporal_data --dataset SHD --data-dir ./data/raw
    PYTHONPATH=src python -m neuron_games.temporal_data --dataset WISDM --data-dir ./data/raw
"""
from __future__ import annotations

import argparse
import gzip
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ._baseline import BASELINE_ROOT  # noqa: F401  (puts neuron_baseline on sys.path)
from neuron_baseline.data import _split_indices  # noqa: E402

SHD_URL = "https://zenkelab.org/datasets/shd_{split}.h5.gz"
SHD_CHANNELS = 700
SHD_CLASSES = 20

WISDM_URL = ("https://archive.ics.uci.edu/static/public/507/"
             "wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip")
# Activity codes A..S; there is no N. Class index = position in this string.
WISDM_ACTIVITIES = "ABCDEFGHIJKLMOPQRS"
WISDM_ACTIVITY_NAMES = (
    "walking", "jogging", "stairs", "sitting", "standing", "typing", "teeth",
    "soup", "chips", "pasta", "drinking", "sandwich", "kicking", "catch",
    "dribbling", "writing", "clapping", "folding")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[data] downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "neuron-games"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


# ---------------------------------------------------------------- SHD

def shd_file(data_dir: str | Path, split: str, download: bool = True) -> Path:
    """Path of the uncompressed SHD h5 file for split 'train' or 'test'."""
    root = Path(data_dir) / "SHD"
    h5 = root / f"shd_{split}.h5"
    if h5.exists():
        return h5
    gz = root / f"shd_{split}.h5.gz"
    if not gz.exists():
        if not download:
            raise FileNotFoundError(f"{h5} not found (download disabled)")
        _download(SHD_URL.format(split=split), gz)
    with gzip.open(gz, "rb") as src, open(h5, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return h5


class SHDDataset(Dataset):
    """SHD recordings as binary spike rasters [num_steps, 700].

    The spikes are binned once at load time and kept sparse (one int32 index
    per active (bin, channel) pair); __getitem__ fills a dense raster.
    """

    def __init__(self, h5_path: str | Path, num_steps: int, max_time: float = 1.0,
                 n_channels: int = SHD_CHANNELS):
        import h5py

        self.T, self.C = int(num_steps), int(n_channels)
        self.max_time = float(max_time)
        with h5py.File(h5_path, "r") as f:
            times, units = f["spikes"]["times"], f["spikes"]["units"]
            self.labels = np.asarray(f["labels"], dtype=np.int64)
            self.index: list[np.ndarray] = []
            for t, u in zip(times, units):
                t = np.asarray(t, dtype=np.float64)
                u = np.asarray(u, dtype=np.int64)
                keep = (t >= 0) & (t < self.max_time) & (u >= 0) & (u < self.C)
                b = np.floor(t[keep] / self.max_time * self.T).astype(np.int64)
                self.index.append(np.unique(b * self.C + u[keep]).astype(np.int32))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = np.zeros(self.T * self.C, dtype=np.float32)
        x[self.index[i]] = 1.0
        return torch.from_numpy(x.reshape(self.T, self.C)), int(self.labels[i])


# ---------------------------------------------------------------- WISDM

def _wisdm_gyro_files(root: Path) -> list[Path]:
    return sorted(root.rglob("raw/watch/gyro/data_*_gyro_watch.txt"))


def wisdm_raw_dir(data_dir: str | Path, download: bool = True) -> Path:
    """Directory holding the extracted WISDM 2019 release (downloads it if needed)."""
    root = Path(data_dir) / "WISDM"
    if _wisdm_gyro_files(root):
        return root
    archive = root / "wisdm-dataset.zip.download"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"no WISDM watch gyroscope files under {root} (download disabled)")
        _download(WISDM_URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    # The UCI archive wraps the data in an inner wisdm-dataset.zip.
    for inner in list(root.rglob("*.zip")):
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.parent)
    if not _wisdm_gyro_files(root):
        raise FileNotFoundError(f"WISDM archive extracted under {root} but no "
                                f"raw/watch/gyro/data_*_gyro_watch.txt files were found")
    return root


def _parse_wisdm_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (subject [N], activity index [N], xyz [N, 3]); malformed lines are skipped."""
    subj, act, xyz = [], [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().rstrip(";").split(",")
            if len(parts) != 6 or parts[1] not in WISDM_ACTIVITIES:
                continue
            try:
                v = (float(parts[3]), float(parts[4]), float(parts[5]))
                s = int(parts[0])
            except ValueError:
                continue
            subj.append(s)
            act.append(WISDM_ACTIVITIES.index(parts[1]))
            xyz.append(v)
    return (np.asarray(subj, dtype=np.int64), np.asarray(act, dtype=np.int64),
            np.asarray(xyz, dtype=np.float32).reshape(-1, 3))


def wisdm_windows(data_dir: str | Path, window: int, hop: int, download: bool = True
                  ) -> dict[str, np.ndarray]:
    """All windows of the watch gyroscope stream, unnormalized.

    Returns {"x": [N, window, 3] float32, "y": [N] int64, "subject": [N] int64}.
    Cached in data_dir/WISDM/watch_gyro_w{window}_h{hop}.npz.
    """
    root = Path(data_dir) / "WISDM"
    cache = root / f"watch_gyro_w{window}_h{hop}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in ("x", "y", "subject")}
    raw = wisdm_raw_dir(data_dir, download=download)
    xs, ys, ss = [], [], []
    for path in _wisdm_gyro_files(raw):
        subj, act, xyz = _parse_wisdm_file(path)
        if len(act) == 0:
            continue
        # continuous runs of one (subject, activity)
        change = np.flatnonzero((np.diff(act) != 0) | (np.diff(subj) != 0)) + 1
        for a, b in zip(np.r_[0, change], np.r_[change, len(act)]):
            for start in range(a, b - window + 1, hop):
                xs.append(xyz[start:start + window])
                ys.append(act[a])
                ss.append(subj[a])
    if not xs:
        raise RuntimeError(f"no WISDM windows of length {window} found under {raw}")
    out = {"x": np.stack(xs).astype(np.float32), "y": np.asarray(ys, dtype=np.int64),
           "subject": np.asarray(ss, dtype=np.int64)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x[i], int(self.y[i])


def wisdm_splits(data_dir: str | Path, window: int, hop: int, val_subjects: int,
                 test_subjects: int, download: bool = True) -> dict[str, ArrayDataset]:
    w = wisdm_windows(data_dir, window, hop, download=download)
    subjects = np.unique(w["subject"])
    if len(subjects) <= val_subjects + test_subjects:
        raise ValueError(f"WISDM has {len(subjects)} subjects; cannot hold out "
                         f"{val_subjects} for val and {test_subjects} for test")
    test_s = subjects[len(subjects) - test_subjects:]
    val_s = subjects[len(subjects) - test_subjects - val_subjects:len(subjects) - test_subjects]
    split = {"test": np.isin(w["subject"], test_s), "val": np.isin(w["subject"], val_s)}
    split["train"] = ~(split["test"] | split["val"])
    train_x = w["x"][split["train"]]
    mean = train_x.reshape(-1, 3).mean(axis=0)
    std = train_x.reshape(-1, 3).std(axis=0) + 1e-6
    return {k: ArrayDataset((w["x"][m] - mean) / std, w["y"][m]) for k, m in split.items()}


# ---------------------------------------------------------------- loaders

def temporal_loaders(cfg, pin_memory: bool = False, download: bool = True) -> dict[str, DataLoader]:
    """{"train", "val", "test"} DataLoaders yielding ([B, T, C], [B])."""
    if cfg.dataset == "SHD":
        full_train = SHDDataset(shd_file(cfg.data_dir, "train", download), cfg.num_steps,
                                cfg.shd_max_time)
        test_ds = SHDDataset(shd_file(cfg.data_dir, "test", download), cfg.num_steps,
                             cfg.shd_max_time)
        train_idx, val_idx = _split_indices(len(full_train), cfg.val_size, cfg.seed)
        sets = {"train": Subset(full_train, train_idx), "val": Subset(full_train, val_idx),
                "test": test_ds}
    elif cfg.dataset == "WISDM":
        sets = wisdm_splits(cfg.data_dir, cfg.num_steps, cfg.wisdm_hop, cfg.wisdm_val_subjects,
                            cfg.wisdm_test_subjects, download=download)
    else:
        raise ValueError(f"{cfg.dataset!r} is not a temporal dataset")

    train_gen = torch.Generator().manual_seed(cfg.seed + 1)
    kw = dict(num_workers=cfg.num_workers, pin_memory=pin_memory)
    return {
        "train": DataLoader(sets["train"], batch_size=cfg.batch_size, shuffle=True,
                            drop_last=True, generator=train_gen, **kw),
        "val": DataLoader(sets["val"], batch_size=cfg.eval_batch_size, shuffle=False, **kw),
        "test": DataLoader(sets["test"], batch_size=cfg.eval_batch_size, shuffle=False, **kw),
    }


def main(argv: list[str] | None = None) -> int:
    from .config import NGRunConfig

    p = argparse.ArgumentParser(description="download and preprocess a temporal dataset")
    p.add_argument("--dataset", required=True, choices=["SHD", "WISDM", "shd", "wisdm"])
    p.add_argument("--data-dir", default="./data/raw")
    args = p.parse_args(argv)
    cfg = NGRunConfig.for_condition("bp_anchor", dataset=args.dataset, data_dir=args.data_dir,
                                    device="cpu")
    loaders = temporal_loaders(cfg)
    x, y = next(iter(loaders["train"]))
    print(f"[data] {cfg.dataset}: train={len(loaders['train'].dataset)} "
          f"val={len(loaders['val'].dataset)} test={len(loaders['test'].dataset)} "
          f"batch x={tuple(x.shape)} y={tuple(y.shape)} classes={cfg.n_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
