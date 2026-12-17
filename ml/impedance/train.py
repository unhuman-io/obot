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

import sim


# --- environments in worker processes -------------------------------------------------------


def _worker(conn, n, space, seed, task):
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
    def __init__(self, workers: int, per: int, space: str, seed: int, task: str = "touch"):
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
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i * self.per:(i + 1) * self.per]))
        out = [c.recv() for c in self.conns]
        return (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]),
                np.concatenate([o[2] for o in out]), sum((o[3] for o in out), []))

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=["joint", "task"], default="joint")
    ap.add_argument("--task", choices=list(sim.TASKS), default="touch")
    ap.add_argument("--steps", type=float, default=5e6)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out = args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    env = ProcVecEnv(args.workers, args.envs_per_worker, args.space, args.seed, args.task)
    Task = sim.TASKS[args.task]
    N, T, dev = env.n, args.horizon, args.device
    agent = Agent(Task.obs_dim, Task.act_dim, Task.priv_dim).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    obs = torch.tensor(env.reset(), device=dev)
    buf = {k: torch.zeros((T, N) + s, device=dev) for k, s in
           [("obs", (Task.obs_dim + Task.priv_dim,)), ("act", (Task.act_dim,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ())]}
    log = open(args.out / "log.csv", "w", newline="")
    w = csv.writer(log)
    ep_ret, ret_hist, hist = np.zeros(N), [], {}
    step, t0, it = 0, time.time(), 0
    best = -1e9
    while step < args.steps:
        with torch.no_grad():
            agent.see(obs)
            for t in range(T):
                d, v = agent.dist(obs)
                a = d.sample()
                buf["obs"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = obs, a, d.log_prob(a).sum(-1), v
                o, r, dn, infos = env.step(a.cpu().numpy())
                ep_ret += r
                for i in np.flatnonzero(dn):
                    ret_hist.append(ep_ret[i])
                    ep_ret[i] = 0
                    for k, x in infos[i].get("log", {}).items():
                        hist.setdefault(k, []).append(x)
                buf["rew"][t] = torch.tensor(r, device=dev)
                buf["done"][t] = torch.tensor(dn, device=dev, dtype=torch.float32)
                obs = torch.tensor(o, device=dev)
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
        idx = np.arange(T * N)
        mb = T * N // args.minibatches
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, T * N, mb):
                j = torch.tensor(idx[s:s + mb], device=dev)
                d, v = agent.dist(b["obs"][j])
                logp = d.log_prob(b["act"][j]).sum(-1)
                ratio = (logp - b["logp"][j]).exp()
                A = b_adv[j]
                A = (A - A.mean()) / (A.std() + 1e-8)
                pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = 0.5 * ((v - b_ret[j]) ** 2).mean()
                loss = pl + 0.5 * vl - args.ent * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
        step += T * N
        for p in opt.param_groups:
            p["lr"] = args.lr * max(0.1, 1 - step / args.steps)
        it += 1
        if it % 5 == 0 and ret_hist:
            R = float(np.mean(ret_hist[-200:]))
            row = {"step": step, "return": R, **{k: float(np.mean(v[-200:])) for k, v in sorted(hist.items())}, "fps": step / (time.time() - t0)}
            if log.tell() == 0:
                w.writerow(row)
            w.writerow([f"{x:.4g}" for x in row.values()])
            log.flush()
            print(" ".join(f"{h}={x:.4g}" for h, x in row.items()), flush=True)
            if R > best:
                best = R
                torch.save(agent.state_dict(), args.out / "policy.pt")
    torch.save(agent.state_dict(), args.out / "last.pt")
    agent.load_state_dict(torch.load(args.out / "policy.pt"))
    export_onnx(agent, args.out / "policy.onnx")
    (args.out / "space.txt").write_text(args.space + "\n")
    (args.out / "task.txt").write_text(args.task + "\n")
    env.close()
    print("wrote", args.out / "policy.onnx")


if __name__ == "__main__":
    main()
