"""Score a trained policy in simulation, run through onnxruntime as on the robot, next to a
stiff position controller (the hand driven straight to the goal at the highest stiffness).

    python evaluate.py ~/obot-data/impedance/joint1 [--episodes 200]

Success: reach episodes end within 1 cm of the goal; press episodes end within 1.5 cm of
it (across the floor) with the force within 0.5 N of the one asked for. Sweeps have both jaw
tips on the floor for 90 % of the closing, around the point to 1.5 cm on average, with the
gripper within 0.1 rad of where it should be.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

import arm as armlib
import sim


def run(env: sim.TouchEnv, policy, episodes: int):
    out = []
    for _ in range(episodes):
        o = env.reset()
        done = False
        fs = []
        while not done:
            o, _, done, info = env.step(policy(env, o))
            fs.append(info["force"])
        f = float(np.mean(fs[-25:]))  # the last half second
        if info["press"]:
            ok = info["dist"] < 0.015 and abs(f - info["force_goal"]) < 0.5
        else:
            ok = info["dist"] < 0.01
        out.append((info["press"], info["dist"], f, info["force_goal"], ok))
    return out


def stiff(env: sim.TouchEnv, _obs):
    """Task space, straight at the goal, as stiff as it goes."""
    s = env.space
    step = np.array([armlib.DX] * 3 + [armlib.DPITCH])
    a = np.ones(armlib.ACTION_DIM)
    a[:4] = np.clip((env.goal - s.x_target) / step, -1, 1)
    return a


def run_sweep(env: sim.SweepEnv, policy, episodes: int):
    out = []
    for _ in range(episodes):
        o, done = env.reset(), False
        while not done:
            o, _, done, info = env.step(policy(env, o))
        out.append({**info["log"], "roll": abs(env.goal.roll)})
    return out


BANDS = ((0.0, 0.3), (0.3, 0.8), (0.8, 1.6))  # rad of wrist roll


def stiff_sweep(env: sim.SweepEnv, _obs):
    """The hand where both tips are level on the floor as far as it is known, for the gripper
    angle the sweep asks for now, everything as stiff as it goes."""
    g, s = env.goal, env.space
    ref = g.gripper_at((env.steps + 1) / armlib.POLICY_HZ)
    want = armlib.sweep_pose(env.arm, g.xy, g.floor_z, ref, g.roll)
    a = np.ones(env.act_dim)
    a[:4] = np.clip((want - s.x_target) / np.array([armlib.DX] * 3 + [armlib.DPITCH]), -1, 1)
    a[8] = np.clip((ref - env.gripper.target) / armlib.DQ, -1, 1)
    return a


def summary_sweep(name, res):
    print(f"{name:>8}, by wrist roll: " + "  ".join(f"to {hi:.1f} rad {succeeded([r for r in res if lo <= r['roll'] < hi]).mean():.0%}" for lo, hi in BANDS))
    # An episode that faults before the closing begins has no figures but is a failure.
    none = {"both_down": 0.0, "force_err_N": np.nan, "peak_N": np.nan, "middle_m": np.nan, "grip_err": np.nan, "fault": 1.0}
    k = {n: np.array([r.get(n, v) for r in res]) for n, v in none.items()}
    ok = succeeded(res)
    print(f"{name:>8}: success {ok.mean():.0%}  both tips on the floor {k['both_down'].mean():.0%} of the closing  force error "
          f"{np.nanmedian(k['force_err_N']):.2f} N  peak {np.nanmedian(k['peak_N']):.1f} N  middle off {np.nanmedian(k['middle_m']) * 1000:.1f} mm  "
          f"gripper behind {np.nanmedian(k['grip_err']):.2f} rad  "
          f"faults {k['fault'].mean():.0%}")


def succeeded(res):
    """Faulted before the closing: no figures, and a failure."""
    return np.array([r.get("both_down", 0) > 0.9 and r["middle_m"] < 0.015 and r["grip_err"] < 0.1 and not r["fault"] for r in res] or [0])


def job(a):
    """One process's share of a sweep's episodes."""
    pdir, space, which, episodes, seed, roll = a
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(pdir / "policy.onnx"), o, providers=["CPUExecutionProvider"])
    sees = sess.get_inputs()[0].shape[1]

    def learned(env, x):
        if len(x) == sees + 2:  # from before the wrist rolled: it is not told
            x = np.delete(x, [42, 43])
        return sess.run(None, {"obs": x[None]})[0][0]

    env = {"pick": sim.PickEnv, "sweep": sim.SweepEnv, "stiff": sim.SweepEnv}[which]("task" if which == "stiff" else space, seed)
    env.ROLL = roll
    return run_sweep(env, stiff_sweep if which == "stiff" else learned, episodes)


def shared(pdir, space, which, episodes, seed, roll, procs):
    each = -(-episodes // procs)
    with mp.get_context("spawn").Pool(procs) as pool:
        return sum(pool.map(job, [(pdir, space, which, each, seed + 1000 * k, roll) for k in range(procs)]), [])


def summary(name, res):
    res = np.array(res, dtype=object)
    press = res[:, 0].astype(bool)
    d, f, fg, ok = (res[:, i].astype(float) for i in (1, 2, 3, 4))
    print(f"{name:>8}: success {ok.mean():.0%}  reach {np.median(d[~press]) * 1000:.1f} mm  "
          f"press {np.median(d[press]) * 1000:.1f} mm, force error {np.median(np.abs(f - fg)[press]):.2f} N "
          f"(reach ok {ok[~press].mean():.0%}, press ok {ok[press].mean():.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--pick", action="store_true", help="a sweep's policy, with a plate to pick up")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--roll", type=float, default=armlib.ROLL, help="rad, the most the wrist is rolled")
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    import onnxruntime as ort

    pdir = args.policy.expanduser()
    space = (pdir / "space.txt").read_text().strip()
    sess = ort.InferenceSession(str(pdir / "policy.onnx"), providers=["CPUExecutionProvider"])
    learned = lambda env, o: sess.run(None, {"obs": o[None]})[0][0]  # noqa: E731
    task = (pdir / "task.txt").read_text().strip() if (pdir / "task.txt").exists() else "touch"
    if task == "pick" or args.pick:
        res = shared(pdir, space, "pick", args.episodes, args.seed, args.roll, args.procs)
        bands = [[x["picked"] for x in res if lo <= x["roll"] < hi] for lo, hi in BANDS]
        print(f"  policy: picked up {np.mean([x['picked'] for x in res]):.0%} of {len(res)} plates, faults {np.mean([x['fault'] for x in res]):.0%}; by wrist roll: "
              + "  ".join(f"to {hi:.1f} rad {np.mean(b):.0%} of {len(b)}" for (_, hi), b in zip(BANDS, bands, strict=True) if b))
        return
    if task == "sweep":
        for name, which in (("policy", "sweep"), ("stiff", "stiff")):
            summary_sweep(name, shared(pdir, space, which, args.episodes, args.seed, args.roll, args.procs))
        return
    summary("policy", run(sim.TouchEnv(space, args.seed), learned, args.episodes))
    summary("stiff", run(sim.TouchEnv("task", args.seed), stiff, args.episodes))


if __name__ == "__main__":
    main()
