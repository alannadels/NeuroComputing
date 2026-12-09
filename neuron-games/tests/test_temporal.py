"""Temporal datasets (SHD, WISDM), the "sequence" encoding, and the MuJoCo
spiking-policy rules. Uses small synthetic files in the real on-disk formats,
so nothing is downloaded."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from neuron_games.config import NGRunConfig
from neuron_games.encoding import encode
from neuron_games.guard import forbid_autograd


# ---------------------------------------------------------------- fixtures

def _write_fake_shd(path, n, seed):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        vt = h5py.vlen_dtype(np.dtype("float16"))
        vu = h5py.vlen_dtype(np.dtype("uint16"))
        times = f.create_dataset("spikes/times", (n,), dtype=vt)
        units = f.create_dataset("spikes/units", (n,), dtype=vu)
        for i in range(n):
            k = rng.integers(50, 300)
            times[i] = rng.uniform(0.0, 1.3, size=k).astype(np.float16)
            units[i] = rng.integers(0, 700, size=k).astype(np.uint16)
        f.create_dataset("labels", data=rng.integers(0, 20, size=n).astype(np.uint16))


@pytest.fixture
def shd_dir(tmp_path):
    root = tmp_path / "SHD"
    root.mkdir()
    _write_fake_shd(root / "shd_train.h5", 40, 0)
    _write_fake_shd(root / "shd_test.h5", 12, 1)
    return tmp_path


@pytest.fixture
def wisdm_dir(tmp_path):
    gyro = tmp_path / "WISDM" / "wisdm-dataset" / "raw" / "watch" / "gyro"
    gyro.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for subj in range(1600, 1620):
        lines = []
        for act in "ABD":
            for t in range(450):
                x, y, z = rng.normal(size=3)
                lines.append(f"{subj},{act},{t},{x:.6f},{y:.6f},{z:.6f};")
        lines.append("garbage line")
        (gyro / f"data_{subj}_gyro_watch.txt").write_text("\n".join(lines))
    return tmp_path


# ---------------------------------------------------------------- config / encoding

def test_dataset_defaults_size_the_network():
    cfg = NGRunConfig.for_condition("three_factor", dataset="shd", device="cpu")
    assert (cfg.dataset, cfg.n_in, cfg.n_out, cfg.num_steps, cfg.encoding) == \
        ("SHD", 700, 20, 100, "sequence")
    cfg = NGRunConfig.for_condition("bp_anchor", dataset="WISDM", num_steps=150)
    assert (cfg.n_in, cfg.n_out, cfg.num_steps) == (3, 18, 150)
    assert NGRunConfig.for_condition("bp_anchor").n_in == 784   # image runs unchanged


def test_mismatched_temporal_config_is_rejected():
    with pytest.raises(ValueError):
        NGRunConfig(dataset="SHD")                       # n_in still 784
    with pytest.raises(ValueError):
        NGRunConfig.for_condition("bp_anchor", encoding="sequence")   # MNIST


def test_sequence_encoding_is_time_major_and_truncates():
    x = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    out = encode(x, 5, "sequence")
    assert out.shape == (5, 2, 3) and torch.equal(out[:, 1], x[1])
    assert torch.equal(encode(x, 3, "sequence"), out[:3])
    padded = encode(x, 7, "sequence")
    assert padded.shape == (7, 2, 3) and padded[5:].abs().sum() == 0


# ---------------------------------------------------------------- data

def test_shd_loader(shd_dir):
    from neuron_games.temporal_data import SHDDataset, temporal_loaders
    cfg = NGRunConfig.for_condition("three_factor", dataset="SHD", data_dir=str(shd_dir),
                                    val_size=8, batch_size=4, eval_batch_size=8)
    loaders = temporal_loaders(cfg)
    assert len(loaders["train"].dataset) == 32 and len(loaders["val"].dataset) == 8
    assert len(loaders["test"].dataset) == 12
    x, y = next(iter(loaders["train"]))
    assert x.shape == (4, 100, 700) and y.shape == (4,)
    assert set(torch.unique(x).tolist()) <= {0.0, 1.0}

    # binning: a spike at time t lands in bin floor(t / max_time * T)
    ds = SHDDataset(shd_dir / "SHD" / "shd_test.h5", num_steps=10, max_time=1.0)
    import h5py
    with h5py.File(shd_dir / "SHD" / "shd_test.h5") as f:
        t = np.asarray(f["spikes/times"][0], dtype=np.float64)
        u = np.asarray(f["spikes/units"][0], dtype=np.int64)
    raster = ds[0][0].numpy()
    keep = t < 1.0
    assert raster.sum() == len(set(zip(np.floor(t[keep] * 10).astype(int), u[keep])))
    for tt, uu in zip(t[keep], u[keep]):
        assert raster[int(tt * 10), uu] == 1.0


def test_wisdm_loader_splits_by_subject(wisdm_dir):
    from neuron_games.temporal_data import wisdm_splits, wisdm_windows
    w = wisdm_windows(wisdm_dir, window=200, hop=100)
    # 450 samples per (subject, activity) run -> starts 0, 100, 200 -> 3 windows
    assert w["x"].shape == (20 * 3 * 3, 200, 3)
    assert set(w["y"].tolist()) == {0, 1, 3}           # A, B, D -> class 0, 1, 3
    sets = wisdm_splits(wisdm_dir, 200, 100, val_subjects=3, test_subjects=4)
    sizes = {k: len(v) for k, v in sets.items()}
    assert sizes == {"train": 13 * 9, "val": 3 * 9, "test": 4 * 9}
    tr = sets["train"].x
    assert torch.allclose(tr.reshape(-1, 3).mean(0), torch.zeros(3), atol=1e-4)
    assert torch.allclose(tr.reshape(-1, 3).std(0), torch.ones(3), atol=1e-3)
    assert (wisdm_dir / "WISDM" / "watch_gyro_w200_h100.npz").exists()   # cached


# ---------------------------------------------------------------- end to end

@pytest.mark.parametrize("condition", ["bp_anchor", "three_factor", "ng_full"])
def test_train_runs_on_shd(shd_dir, tmp_path, condition):
    from neuron_games.data import loaders_for
    from neuron_games.train import train
    cfg = NGRunConfig.for_condition(condition, dataset="SHD", data_dir=str(shd_dir),
                                    val_size=8, batch_size=8, eval_batch_size=8,
                                    num_steps=20, eval_steps=(10, 20), epochs=1,
                                    n_hidden=16, device="cpu", diag_batches=1)
    out = train(cfg, loaders_for(cfg), torch.device("cpu"), tmp_path / condition)
    h = out["history"]
    assert len(h["epoch_val_acc"]) == 1 and math.isfinite(h["epoch_train_loss"][0])


def test_full_run_on_wisdm(wisdm_dir, tmp_path):
    from neuron_games.runner import run_training
    cfg = NGRunConfig.for_condition("three_factor", dataset="WISDM", data_dir=str(wisdm_dir),
                                    wisdm_val_subjects=3, wisdm_test_subjects=4,
                                    batch_size=16, eval_batch_size=32, n_hidden=16,
                                    epochs=2, device="cpu")
    res = run_training(cfg, run_dir=tmp_path / "run", verbose=False)["results"]
    assert res["meta"]["dataset"] == "WISDM"
    assert res["meta"]["autograd_calls_in_training"] == 0
    assert res["test"]["n"] == 36
    assert [s["num_steps"] for s in res["test_steps_sweep"]] == [50, 100, 150, 200]


# ---------------------------------------------------------------- MuJoCo policy

def test_three_factor_policy_grads_match_symmetric_feedback_bptt():
    """With the feedback matrix set to the readout weights (no random
    feedback), the three-factor estimate equals the BPTT gradient of the same
    objective; that is the exactness of e_ij = h_i eps_j for one LIF layer."""
    from neuron_games.modulator.random_feedback import RandomFeedback
    from neuron_games.rl import (RLConfig, SpikingPolicy, bptt_policy_grads,
                                 three_factor_policy_grads)
    torch.manual_seed(0)
    cfg = RLConfig(n_hidden=24, sim_steps=6)
    pol = SpikingPolicy(5, 2, cfg)
    with torch.no_grad():
        pol.hidden.fc.weight.mul_(4.0)
        pol.readout.weight.mul_(10.0)
    x = SpikingPolicy.with_bias(torch.randn(32, 5))
    a = torch.randn(32, 2)
    adv = torch.randn(32)

    bptt_policy_grads(pol, x, a, adv)
    ref = {n: p.grad.clone() for n, p in pol.named_parameters()}

    fb = RandomFeedback([24, 2], seed=0)
    fb.B = [pol.readout.weight.detach().clone()]          # B_l is [N_out, N_l], like W_out
    for p in pol.parameters():
        p.grad = None
    with forbid_autograd(), torch.no_grad():
        three_factor_policy_grads(pol, fb, x, a, adv)
    for n, p in pol.named_parameters():
        assert torch.allclose(p.grad, ref[n], atol=1e-5, rtol=1e-4), n
    assert ref["hidden.fc.weight"].abs().sum() > 0


@pytest.mark.parametrize("rule", ["three_factor", "bptt"])
def test_rl_smoke(tmp_path, rule):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from neuron_games.rl import RLConfig, run
    cfg = RLConfig(rule=rule, total_steps=2 * 4 * 16, n_envs=4, n_steps=16, n_hidden=16,
                   eval_every=1, eval_episodes=1, run_dir=str(tmp_path / rule))
    res = run(cfg, verbose=False)
    assert res["meta"]["updates"] == 2 and len(res["history"]["eval_return_mean"]) == 2
    if rule == "three_factor":
        assert res["meta"]["autograd_calls"] == 0
    assert (tmp_path / rule / "checkpoints" / "best.pt").exists()
