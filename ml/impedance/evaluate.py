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
        out.append(info["log"])
    return out


def stiff_sweep(env: sim.SweepEnv, _obs):
    """The hand where both tips are level on the floor as far as it is known, for the gripper
    angle the sweep asks for now, everything as stiff as it goes."""
    g, s = env.goal, env.space
    ref = g.gripper_at((env.steps + 1) / armlib.POLICY_HZ)
    want = armlib.sweep_pose(env.arm, g.xy, g.floor_z, ref)
    a = np.ones(env.act_dim)
    a[:4] = np.clip((want - s.x_target) / np.array([armlib.DX] * 3 + [armlib.DPITCH]), -1, 1)
    a[8] = np.clip((ref - env.gripper.target) / armlib.DQ, -1, 1)
    return a


def summary_sweep(name, res):
    # An episode that faults before the closing begins has no figures but is a failure.
    none = {"both_down": 0.0, "force_err_N": np.nan, "peak_N": np.nan, "middle_m": np.nan, "grip_err": np.nan, "fault": 1.0}
    k = {n: np.array([r.get(n, v) for r in res]) for n, v in none.items()}
    ok = (k["both_down"] > 0.9) & (k["middle_m"] < 0.015) & (k["grip_err"] < 0.1) & (k["fault"] == 0)
    print(f"{name:>8}: success {ok.mean():.0%}  both tips on the floor {k['both_down'].mean():.0%} of the closing  force error "
          f"{np.nanmedian(k['force_err_N']):.2f} N  peak {np.nanmedian(k['peak_N']):.1f} N  middle off {np.nanmedian(k['middle_m']) * 1000:.1f} mm  "
          f"gripper behind {np.nanmedian(k['grip_err']):.2f} rad  "
          f"faults {k['fault'].mean():.0%}")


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
    args = ap.parse_args()
    import onnxruntime as ort

    pdir = args.policy.expanduser()
    space = (pdir / "space.txt").read_text().strip()
    sess = ort.InferenceSession(str(pdir / "policy.onnx"), providers=["CPUExecutionProvider"])
    learned = lambda env, o: sess.run(None, {"obs": o[None]})[0][0]  # noqa: E731
    task = (pdir / "task.txt").read_text().strip() if (pdir / "task.txt").exists() else "touch"
    if task == "pick" or args.pick:
        env = sim.PickEnv(space, args.seed)
        res = run_sweep(env, learned, args.episodes)
        print(f"  policy: picked up {np.mean([x['picked'] for x in res]):.0%} of {len(res)} plates, faults {np.mean([x['fault'] for x in res]):.0%}")
        return
    if task == "sweep":
        summary_sweep("policy", run_sweep(sim.SweepEnv(space, args.seed), learned, args.episodes))
        summary_sweep("stiff", run_sweep(sim.SweepEnv("task", args.seed), stiff_sweep, args.episodes))
        return
    summary("policy", run(sim.TouchEnv(space, args.seed), learned, args.episodes))
    summary("stiff", run(sim.TouchEnv("task", args.seed), stiff, args.episodes))


if __name__ == "__main__":
    main()
