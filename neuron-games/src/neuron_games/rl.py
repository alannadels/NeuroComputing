"""Continuous control with a spiking policy: MuJoCo InvertedDoublePendulum.

The same two learning rules as the classification runs, on a control task:

- `three_factor` (ours): no backward pass. Each action comes from a window of
  `sim_steps` LIF steps; the synapse-local eligibility e_ij[t] = h_i[t] eps_j[t]
  (model.py) is combined with a learning signal that the output broadcasts
  to the hidden layer through a fixed random matrix (e-prop / random
  feedback, modulator/random_feedback.py), and the advantage A_n is the
  reward-based third factor:

      dW_ij = -eta * sum_n A_n * L_i[n] * (1/K) sum_t h_i[t] eps_j[t]

  where L[n] = d(-log pi(a_n|s_n))/d mu  @ B. Runs inside guard.forbid_autograd,
  so any autograd call is an error.
- `bptt` (baseline): the identical policy and critic, with the policy gradient
  of the same objective computed by surrogate-gradient BPTT through the K
  LIF steps.

Shared by both (so only the policy-gradient estimator differs):
- Policy: obs (running-normalized) + a constant 1 channel injected as input
  current for K steps into `n_hidden` LIF neurons; the action mean is a
  linear readout of the hidden firing rates; Gaussian exploration with a
  learned log std.
- Critic: linear on fixed random tanh features of the observation, trained
  with a closed-form delta rule (no autograd); advantages by GAE.
- Optimizer (Adam), learning rate, gradient-norm clip, reward scaling,
  rollout size, seeds.

Usage (from neuron-games/; needs `pip install "gymnasium[mujoco]"`):

    PYTHONPATH=src python -m neuron_games.rl --rule three_factor --device cpu
    PYTHONPATH=src python -m neuron_games.rl --rule bptt --device cpu
    PYTHONPATH=src python -m neuron_games.rl --rule three_factor --total-steps 20000   # quick check

Outputs under runs/rl/<env>/<rule>/<timestamp>/: config.json, results.json
(history of training / evaluation returns) and checkpoints/{best,last}.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .guard import BackpropInvoked, count_autograd_calls, forbid_autograd
from .learning_rule import eligibility_grad
from .model import LIFLayer, fast_sigmoid_grad
from .modulator.random_feedback import RandomFeedback

RULES = ("three_factor", "bptt")


@dataclass
class RLConfig:
    rule: str = "three_factor"
    env_id: str = "InvertedDoublePendulum-v5"
    total_steps: int = 1_000_000          # environment steps, summed over envs
    n_envs: int = 16
    n_steps: int = 64                     # rollout length per env per update
    sim_steps: int = 8                    # K: LIF steps per environment step
    n_hidden: int = 128
    alpha: float = math.exp(-1.0 / 10.0)  # same membrane decay as the classification runs
    threshold: float = 1.0
    surrogate_slope: float = 25.0
    feedback_scale: float = 1.0
    feedback_seed_offset: int = 7919
    log_std_init: float = -0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 1e-3
    max_grad_norm: float = 0.5
    critic_features: int = 256
    critic_lr: float = 3e-3
    critic_epochs: int = 4
    eval_every: int = 20                  # updates between evaluations
    eval_episodes: int = 5
    seed: int = 20260923
    device: str = "cpu"
    run_dir: str = ""

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"unknown rule {self.rule!r}; known: {list(RULES)}")


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        b_mean, b_var, n = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}


class SpikingPolicy(nn.Module):
    """[obs, 1] -> K LIF steps -> hidden rates r -> mu = W_out r + b; pi = N(mu, sigma^2)."""

    def __init__(self, n_obs: int, n_act: int, cfg: RLConfig):
        super().__init__()
        self.K = cfg.sim_steps
        self.hidden = LIFLayer(n_obs + 1, cfg.n_hidden, cfg.alpha, cfg.threshold,
                               cfg.surrogate_slope, bias=False)
        self.readout = nn.Linear(cfg.n_hidden, n_act)
        nn.init.zeros_(self.readout.bias)
        with torch.no_grad():
            self.readout.weight.mul_(0.1)
        self.log_std = nn.Parameter(torch.full((n_act,), cfg.log_std_init))

    @staticmethod
    def with_bias(obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, torch.ones_like(obs[:, :1])], dim=1)

    def forward(self, x: torch.Tensor, record_traces: bool = False):
        """x: [B, n_obs + 1]. Returns mu [B, A], rates r [B, N], traces (h, eps) or None."""
        layer = self.hidden
        u, s = layer.init_state(x.shape[0], x.device, x.dtype)
        s_sum = torch.zeros_like(u)
        hs, epss = [], []
        eps = torch.zeros_like(x)
        for _ in range(self.K):
            s, u = layer.step(x, u, s)
            s_sum = s_sum + s
            if record_traces:
                eps = layer.alpha * eps + x
                hs.append(fast_sigmoid_grad(u.detach() - layer.threshold, layer.surrogate_slope))
                epss.append(eps)
        r = s_sum / self.K
        mu = self.readout(r)
        traces = (torch.stack(hs), torch.stack(epss)) if record_traces else None
        return mu, r, traces


class RandomFeatureCritic:
    """V(s) = w . [tanh(P s + c), 1] with fixed random P, c. Trained by the delta rule."""

    def __init__(self, n_obs: int, n_feat: int, lr: float, seed: int, device):
        g = torch.Generator().manual_seed(seed)
        self.P = (torch.randn(n_feat, n_obs, generator=g) / math.sqrt(n_obs)).to(device)
        self.c = (torch.rand(n_feat, generator=g) * 2 - 1).to(device)
        self.w = torch.zeros(n_feat + 1, device=device, requires_grad=False)
        self.opt = torch.optim.Adam([self.w], lr=lr)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        f = torch.tanh(obs @ self.P.T + self.c)
        return torch.cat([f, torch.ones_like(f[:, :1])], dim=1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.features(obs) @ self.w

    def fit(self, obs: torch.Tensor, returns: torch.Tensor, epochs: int) -> float:
        phi = self.features(obs)
        err = returns - phi @ self.w
        for _ in range(epochs):
            err = returns - phi @ self.w
            self.w.grad = -(err[:, None] * phi).mean(dim=0)   # d/dw of 0.5 * mean(err^2)
            self.opt.step()
        return float((err ** 2).mean())


def gaussian_log_prob(a, mu, log_std):
    return (-0.5 * ((a - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def three_factor_policy_grads(policy: SpikingPolicy, fb: RandomFeedback, x, a, adv) -> None:
    """Sets .grad of every policy parameter to the three-factor estimate of
    d/dtheta [ -mean_n A_n log pi(a_n | s_n) ]. No autograd."""
    mu, r, (h, eps) = policy(x, record_traces=True)
    B = x.shape[0]
    sigma2 = (2 * policy.log_std).exp()
    diff = a - mu
    g_mu = -(adv[:, None] * diff / sigma2) / B                              # dL/dmu   [B, A]
    policy.readout.weight.grad = g_mu.T @ r                                 # local: error x rate
    policy.readout.bias.grad = g_mu.sum(dim=0)
    policy.log_std.grad = -(adv[:, None] * (diff ** 2 / sigma2 - 1.0)).mean(dim=0)
    L = fb.broadcast(g_mu)[0]                                               # [B, N] via fixed random B
    drive = L.unsqueeze(0) * h / policy.K                                   # [K, B, N]
    policy.hidden.fc.weight.grad = eligibility_grad(drive, eps)


def bptt_policy_grads(policy: SpikingPolicy, x, a, adv) -> None:
    mu, _, _ = policy(x)
    loss = -(adv * gaussian_log_prob(a, mu, policy.log_std)).mean()
    for p in policy.parameters():
        p.grad = None
    loss.backward()


def make_env(env_id: str):
    import gymnasium as gym
    try:
        return gym.make(env_id)
    except Exception:
        if env_id.endswith("-v5"):
            return gym.make(env_id[:-3] + "-v4")
        raise


def evaluate_policy(policy, obs_rms, cfg: RLConfig, device, episodes: int, seed: int) -> list[float]:
    env = make_env(cfg.env_id)
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            o = torch.as_tensor(obs_rms.normalize(obs)[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                mu, _, _ = policy(SpikingPolicy.with_bias(o))
            obs, rew, term, trunc, _ = env.step(np.clip(mu[0].cpu().numpy(), -1.0, 1.0))
            total += float(rew)
            done = term or trunc
        returns.append(total)
    env.close()
    return returns


def run(cfg: RLConfig, verbose: bool = True) -> dict:
    from ._baseline import seed_everything
    from .runner import resolve_device

    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    run_dir = Path(cfg.run_dir or Path("runs") / "rl" / cfg.env_id / cfg.rule
                   / time.strftime("%Y%m%d-%H%M%S"))
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg.run_dir = str(run_dir)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    envs = [make_env(cfg.env_id) for _ in range(cfg.n_envs)]
    n_obs = envs[0].observation_space.shape[0]
    n_act = envs[0].action_space.shape[0]
    policy = SpikingPolicy(n_obs, n_act, cfg).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    fb = RandomFeedback([cfg.n_hidden, n_act], seed=cfg.seed + cfg.feedback_seed_offset,
                        scale=cfg.feedback_scale, device=device)
    critic = RandomFeatureCritic(n_obs, cfg.critic_features, cfg.critic_lr, cfg.seed + 1, device)
    obs_rms, ret_rms = RunningMeanStd((n_obs,)), RunningMeanStd(())
    disc_ret = np.zeros(cfg.n_envs)

    obs = np.stack([e.reset(seed=cfg.seed + i)[0] for i, e in enumerate(envs)])
    ep_ret, ep_len = np.zeros(cfg.n_envs), np.zeros(cfg.n_envs, dtype=int)
    finished: list[float] = []
    history = {"update": [], "env_steps": [], "train_return": [], "eval_return_mean": [],
               "eval_return_std": [], "critic_mse": [], "policy_grad_norm": [], "log_std": [],
               "hidden_rate": [], "time_s": []}
    best = -float("inf")
    n_updates = max(cfg.total_steps // (cfg.n_envs * cfg.n_steps), 1)
    t_start = time.perf_counter()
    if verbose:
        print(f"[rl] env={cfg.env_id} rule={cfg.rule} obs={n_obs} act={n_act} "
              f"hidden={cfg.n_hidden} K={cfg.sim_steps} updates={n_updates} device={device}")

    with count_autograd_calls() as calls:
        for update in range(1, n_updates + 1):
            S, A_, R, D, V = [], [], [], [], []
            rates = []
            for _ in range(cfg.n_steps):
                obs_rms.update(obs)
                o = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                with torch.no_grad():
                    mu, r, _ = policy(SpikingPolicy.with_bias(o))
                    act = mu + policy.log_std.exp() * torch.randn_like(mu)
                    v = critic.value(o)
                rates.append(float(r.mean()))
                a_np = act.cpu().numpy()
                nxt, rew, done = np.empty_like(obs), np.zeros(cfg.n_envs), np.zeros(cfg.n_envs)
                for i, env in enumerate(envs):
                    ob, rw, term, trunc, _ = env.step(np.clip(a_np[i], -1.0, 1.0))
                    ep_ret[i] += rw
                    ep_len[i] += 1
                    disc_ret[i] = disc_ret[i] * cfg.gamma + rw
                    ret_rms.update(np.array([disc_ret[i]]))
                    rw_s = rw / math.sqrt(ret_rms.var + 1e-8)
                    if trunc and not term:   # time limit: bootstrap from the final state
                        fo = torch.as_tensor(obs_rms.normalize(ob)[None], dtype=torch.float32,
                                             device=device)
                        with torch.no_grad():
                            rw_s += cfg.gamma * float(critic.value(fo)[0])
                    if term or trunc:
                        finished.append(float(ep_ret[i]))
                        ep_ret[i], ep_len[i], disc_ret[i] = 0.0, 0, 0.0
                        ob, _ = env.reset()
                        done[i] = 1.0
                    nxt[i], rew[i] = ob, rw_s
                S.append(o); A_.append(act); V.append(v)
                R.append(torch.as_tensor(rew, dtype=torch.float32, device=device))
                D.append(torch.as_tensor(done, dtype=torch.float32, device=device))
                obs = nxt

            # GAE
            with torch.no_grad():
                o_last = torch.as_tensor(obs_rms.normalize(obs), dtype=torch.float32, device=device)
                v_next = critic.value(o_last)
                adv = torch.zeros(cfg.n_steps, cfg.n_envs, device=device)
                last = torch.zeros(cfg.n_envs, device=device)
                for t in reversed(range(cfg.n_steps)):
                    nonterm = 1.0 - D[t]
                    delta = R[t] + cfg.gamma * v_next * nonterm - V[t]
                    last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                    adv[t] = last
                    v_next = V[t]
                ret = adv + torch.stack(V)
            S_b = torch.cat(S)
            x_b = SpikingPolicy.with_bias(S_b)
            a_b = torch.cat(A_)
            adv_b = adv.reshape(-1)
            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            if cfg.rule == "three_factor":
                with forbid_autograd("three-factor policy update"), torch.no_grad():
                    three_factor_policy_grads(policy, fb, x_b, a_b, adv_b)
            else:
                bptt_policy_grads(policy, x_b, a_b, adv_b)
            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm))
            opt.step()
            with torch.no_grad():
                mse = critic.fit(S_b, ret.reshape(-1), cfg.critic_epochs)

            if update % cfg.eval_every == 0 or update == n_updates:
                ev = evaluate_policy(policy, obs_rms, cfg, device, cfg.eval_episodes,
                                     seed=cfg.seed + 10_000)
                train_ret = float(np.mean(finished[-20:])) if finished else float("nan")
                history["update"].append(update)
                history["env_steps"].append(update * cfg.n_envs * cfg.n_steps)
                history["train_return"].append(train_ret)
                history["eval_return_mean"].append(float(np.mean(ev)))
                history["eval_return_std"].append(float(np.std(ev)))
                history["critic_mse"].append(mse)
                history["policy_grad_norm"].append(gnorm)
                history["log_std"].append(policy.log_std.detach().cpu().tolist())
                history["hidden_rate"].append(float(np.mean(rates)))
                history["time_s"].append(time.perf_counter() - t_start)
                ckpt = {"policy": policy.state_dict(), "obs_rms": obs_rms.state_dict(),
                        "critic_w": critic.w.cpu(), "config": asdict(cfg), "update": update,
                        "eval_return": float(np.mean(ev))}
                torch.save(ckpt, run_dir / "checkpoints" / "last.pt")
                if np.mean(ev) > best:
                    best = float(np.mean(ev))
                    torch.save(ckpt, run_dir / "checkpoints" / "best.pt")
                if verbose:
                    print(f"[update {update}/{n_updates}] steps={history['env_steps'][-1]} "
                          f"train_return={train_ret:.1f} eval_return={np.mean(ev):.1f}"
                          f"±{np.std(ev):.1f} critic_mse={mse:.3f} rate={np.mean(rates):.3f} "
                          f"sigma={policy.log_std.exp().mean():.3f} "
                          f"time={history['time_s'][-1]:.0f}s")

    if cfg.rule == "three_factor" and calls.calls != 0:
        raise BackpropInvoked(f"{calls.calls} autograd calls during three-factor training")
    for e in envs:
        e.close()
    results = {"meta": {"env": cfg.env_id, "rule": cfg.rule, "autograd_calls": calls.calls,
                        "best_eval_return": best, "updates": n_updates,
                        "env_steps": n_updates * cfg.n_envs * cfg.n_steps},
               "history": history}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if verbose:
        print(f"[done] best eval return {best:.1f}; autograd calls: {calls.calls}; "
              f"artifacts under {run_dir.resolve()}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="neuron_games.rl",
                                description="spiking policy on a MuJoCo control task")
    for f in fields(RLConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "rule":
            p.add_argument(flag, choices=list(RULES))
        else:
            p.add_argument(flag, dest=f.name, type=type(f.default))
    args = p.parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in fields(RLConfig)
                 if getattr(args, f.name) is not None}
    run(RLConfig(**overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
