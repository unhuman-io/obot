"""PPO for the touch task (sim.py), and export of the policy to ONNX for the Jetson.

    python train.py --space joint --steps 5e6 --out ~/obot-data/impedance/joint1
    python train.py --space task  --steps 5e6 --out ~/obot-data/impedance/task1

The simulator runs on the CPU, in --workers processes of --envs-per-worker arms each; the
network is small (two layers of 256) so it trains on the CPU or a GPU alike. Writes
policy.pt and policy.onnx (observation normalisation inside the graph: obs in, action
mean out, no sampling) and a log of returns in log.csv. A small MLP like this one takes
well under a millisecond on the Nano's CPU with onnxruntime.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


# --- environments in worker processes -------------------------------------------------------


def _worker(conn, n, space, seed, task):
    import sim

    env = sim.VecEnv(n, space, seed, task=task)
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            conn.send(env.step(arg))
        else:
            break


class ProcVecEnv:
    """What ppo() trains on: n environments, reset() gives their observations, step(actions)
    observations, rewards, whether an episode ended, and {figure: [one for each that ended]}."""

    def __init__(self, workers: int, per: int, space: str, seed: int, task: str, device: str):
        self.device = device
        ctx = mp.get_context("spawn")
        self.conns, self.procs, self.per = [], [], per
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, per, space, seed + 1000 * w, task), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.n = workers * per

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return torch.tensor(np.concatenate([c.recv() for c in self.conns]), device=self.device)

    def step(self, actions):
        actions = actions.cpu().numpy()
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i * self.per:(i + 1) * self.per]))
        out = [c.recv() for c in self.conns]
        logs = {}
        for o in out:
            for info in o[3]:
                for k, x in info.get("log", {}).items():
                    logs.setdefault(k, []).append(x)
        return *(torch.tensor(np.concatenate([o[i] for o in out]), device=self.device) for i in range(3)), logs

    def close(self):
        for c in self.conns:
            c.send(("close", None))


# --- the policy ----------------------------------------------------------------------------


class Normalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10, 10)


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


class Agent(nn.Module):
    """The policy sees the first obs_dim numbers, the critic also the priv_dim after them."""

    def __init__(self, obs_dim, act_dim, priv_dim):
        super().__init__()
        self.obs_dim = obs_dim
        self.norm, self.norm_v = Normalizer(obs_dim), Normalizer(obs_dim + priv_dim)
        self.pi = mlp(obs_dim, act_dim)
        self.v = mlp(obs_dim + priv_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01)
            self.pi[-1].bias.zero_()

    def dist(self, obs):
        mean = self.pi(self.norm(obs[..., :self.obs_dim]))
        return torch.distributions.Normal(mean, self.log_std.exp()), self.v(self.norm_v(obs)).squeeze(-1)

    def see(self, obs):
        self.norm.update(obs[:, :self.obs_dim])
        self.norm_v.update(obs)


class Deployed(nn.Module):
    """What the robot runs: normalise, mean action, clamp."""

    def __init__(self, agent: Agent):
        super().__init__()
        self.norm, self.pi = agent.norm, agent.pi

    def forward(self, obs):
        return torch.clamp(self.pi(self.norm(obs)), -1, 1)


def export_onnx(agent: Agent, path: Path):
    m = Deployed(agent).cpu().eval()
    torch.onnx.export(m, torch.zeros(1, agent.obs_dim), str(path), input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "n"}, "action": {0: "n"}}, opset_version=17, dynamo=False)


# --- PPO -----------------------------------------------------------------------------------


def add_ppo_args(ap, steps: float, horizon: int, epochs: int, minibatches: int):
    ap.add_argument("--steps", type=float, default=steps)
    ap.add_argument("--horizon", type=int, default=horizon)
    ap.add_argument("--epochs", type=int, default=epochs)
    ap.add_argument("--minibatches", type=int, default=minibatches)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.0, help="keep each update's change of the policy near this (0.01), by the learning rate; "
                    "0: the learning rate just falls. Going on from a policy without it ruined it")
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--init", type=Path, help="folder of a policy to go on from")
    ap.add_argument("--std", type=float, help="with --init: how far the actions are drawn from the policy's again (a finished one's 0.07 finds nothing new)")
    ap.add_argument("--fresh-critic", type=int, default=0, metavar="N",
                    help="with --init from another task or simulator: a new critic, and the policy held for the first N iterations "
                         "(with the old one, which had seen other numbers, the first updates ruined the policy)")


def grow(old: dict, agent: Agent, at: int) -> dict:
    """A policy from before the observation got longer: its new numbers come in at `at`, without
    any weight yet, so that it does what it did."""
    new = agent.state_dict()
    for k, v in old.items():
        more = new[k].shape[-1] - v.shape[-1] if v.ndim else 0
        if more:
            fill = torch.full((*v.shape[:-1], more), 0.4 if k.endswith("var") else 0.0, device=v.device)
            old[k] = torch.cat([v[..., :at], fill, v[..., at:]], -1)
    return old


def ppo(env, agent: Agent, args, about: dict, device: str):
    """Trains agent on env and writes the best policy to args.out: policy.pt, policy.onnx, log.csv
    and `about` as <key>.txt files (space, task), which is all the other programs need."""
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.init:
        old = torch.load(args.init.expanduser() / "policy.pt", map_location=device)
        if args.fresh_critic:
            old = {k: v for k, v in old.items() if not k.startswith(("v.", "norm_v."))}
        agent.load_state_dict(grow(old, agent, 42), strict=not args.fresh_critic)  # the wrist roll, at the end of observe_sweep's
    if args.std:
        agent.log_std.data.fill_(float(np.log(args.std)))
    N, T, dev = env.n, args.horizon, device
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    obs = env.reset()
    act_dim = agent.log_std.shape[0]
    buf = {k: torch.zeros((T, N) + s, device=dev) for k, s in
           [("obs", (obs.shape[1],)), ("act", (act_dim,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ())]}
    log = open(out / "log.csv", "w", newline="")
    w = csv.writer(log)
    ep_ret, ret_hist, hist = torch.zeros(N, device=dev), [], {}
    recent = max(200, N)  # episodes the figures are averaged over
    rate = args.lr
    step, t0, it, best, said = 0, time.time(), 0, -1e9, 0.0
    while step < args.steps:
        with torch.no_grad():
            agent.see(obs)
            for t in range(T):
                d, v = agent.dist(obs)
                a = d.sample()
                buf["obs"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = obs, a, d.log_prob(a).sum(-1), v
                obs, rew, dn, logs = env.step(a)
                ep_ret += rew
                if logs:
                    ret_hist = (ret_hist + ep_ret[dn].tolist())[-recent:]
                    ep_ret[dn] = 0
                    for k, x in logs.items():
                        hist[k] = (hist.get(k, []) + x)[-recent:]
                buf["rew"][t], buf["done"][t] = rew, dn.float()
            _, last_v = agent.dist(obs)
            adv = torch.zeros_like(buf["rew"])
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else buf["val"][t + 1]
                nonterm = 1 - buf["done"][t]
                delta = buf["rew"][t] + args.gamma * nv * nonterm - buf["val"][t]
                gae = delta + args.gamma * args.lam * nonterm * gae
                adv[t] = gae
            ret = adv + buf["val"]
        b = {k: v.reshape((T * N,) + v.shape[2:]) for k, v in buf.items()}
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        mb = T * N // args.minibatches
        for _ in range(args.epochs):
            idx = torch.randperm(T * N, device=dev)
            for s in range(0, T * N, mb):
                j = idx[s:s + mb]
                d, v = agent.dist(b["obs"][j])
                logp = d.log_prob(b["act"][j]).sum(-1)
                ratio = (logp - b["logp"][j]).exp()
                A = b_adv[j]
                A = (A - A.mean()) / (A.std() + 1e-8)
                pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = 0.5 * ((v - b_ret[j]) ** 2).mean()
                if it < args.fresh_critic:
                    pl = 0.0 * pl
                elif args.kl:
                    with torch.no_grad():
                        kl = float((ratio - 1 - (logp - b["logp"][j])).mean())
                    rate = max(rate / 1.5, 1e-6) if kl > 2 * args.kl else min(rate * 1.5, args.lr) if kl < args.kl / 2 else rate
                    for p in opt.param_groups:
                        p["lr"] = min(rate, args.lr * max(0.1, 1 - step / args.steps))
                loss = pl + 0.5 * vl - args.ent * d.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if it < args.fresh_critic:  # Adam moves nothing that has no gradient
                    for x in (*agent.pi.parameters(), agent.log_std):
                        x.grad = None
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
        step += T * N
        if not args.kl:
            for p in opt.param_groups:
                p["lr"] = args.lr * max(0.1, 1 - step / args.steps)
        it += 1
        if it % 5 == 0 and ret_hist:
            R = float(np.mean(ret_hist))
            row = {"step": step, "return": R, **{k: float(np.mean(v)) for k, v in sorted(hist.items())}, "lr": opt.param_groups[0]["lr"], "std": float(agent.log_std.exp().mean()), "fps": step / (time.time() - t0)}
            if log.tell() == 0:
                w.writerow(row)
            w.writerow([f"{x:.4g}" for x in row.values()])
            log.flush()
            if time.time() - said > 10:
                said = time.time()
                print(" ".join(f"{h}={x:.4g}" for h, x in row.items()), flush=True)
            if R > best:
                best = R
                torch.save(agent.state_dict(), out / "policy.pt")
    torch.save(agent.state_dict(), out / "last.pt")
    for k, v in about.items():
        (out / f"{k}.txt").write_text(v + "\n")
    agent.load_state_dict(torch.load(out / "policy.pt"))
    export_onnx(agent, out / "policy.onnx")
    print("wrote", out / "policy.onnx", flush=True)


def main():
    import sim

    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=["joint", "task", "hand"], default="joint")
    ap.add_argument("--task", choices=list(sim.TASKS), default="touch")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_ppo_args(ap, steps=5e6, horizon=64, epochs=5, minibatches=4)
    args = ap.parse_args()
    if args.out is None:
        ap.error("--out is needed")
    torch.manual_seed(args.seed)
    Task = sim.TASKS[args.task]
    env = ProcVecEnv(args.workers, args.envs_per_worker, args.space, args.seed, args.task, args.device)
    agent = Agent(Task.obs_dim, Task.act_dim, Task.priv_dim).to(args.device)
    ppo(env, agent, args, {"space": args.space, "task": args.task}, args.device)
    env.close()


if __name__ == "__main__":
    main()
