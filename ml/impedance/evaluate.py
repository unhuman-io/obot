"""Score a trained policy in simulation, run through onnxruntime as on the robot, next to a
stiff position controller (the hand driven straight to the goal at the highest stiffness).

    python evaluate.py ~/obot-data/impedance/joint1 [--episodes 200]

Success: reach episodes end within 1 cm of the goal; press episodes end within 1.5 cm of
it (across the floor) with the force within 0.5 N of the one asked for.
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
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    import onnxruntime as ort

    pdir = args.policy.expanduser()
    space = (pdir / "space.txt").read_text().strip()
    sess = ort.InferenceSession(str(pdir / "policy.onnx"), providers=["CPUExecutionProvider"])
    learned = lambda env, o: sess.run(None, {"obs": o[None]})[0][0]  # noqa: E731
    summary("policy", run(sim.TouchEnv(space, args.seed), learned, args.episodes))
    summary("stiff", run(sim.TouchEnv("task", args.seed), stiff, args.episodes))


if __name__ == "__main__":
    main()
