"""One sweep on the real arm, from the folded rest and back to it. Runs on the robot, with
arm_run.py (ml/lego) and run_policy.py beside it.

    obot-venv/bin/python trial.py POLICY_DIR --goal X Y [--press N] [--open RAD] [--close-time S]

Out through the ways the Lego sorter uses, to a few centimetres over the goal with the hand
down and the gripper open (Position mode, slowly), then run_policy.py's sweep (Impedance), then
up 6 cm and home. Every Position move is arm_run.py's Runner: it stops and holds when a joint
is held back, a servo is warm, somebody else commands or this program's caller goes away. It
does not enable or disable the robot. The goal is in arm.py's task frame (from the pan axis).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path += [str(here), str(Path.home() / "lego"), str(here.parent / "lego")]
import arm as armlib  # noqa: E402
from arm_run import Runner, Stopped  # noqa: E402

from obot.client import Robot  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
OUT = [[0.0, -1.48, 1.37, 1.17, 0.0], [0.0, -0.88, 0.77, 1.17, 0.0]]  # from the rest, as the sorter goes
HOME = [[0.0, -0.88, 0.77, 1.17, 0.0], [0.0, -1.48, 1.37, 1.17, 0.0], [0.0, -1.68, 1.47, 1.16, 0.0]]
SPEED = 0.4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--goal", type=float, nargs=2, required=True)
    ap.add_argument("--press", type=float, default=2.0)
    ap.add_argument("--open", type=float, default=0.6)
    ap.add_argument("--close-time", type=float, default=1.5)
    ap.add_argument("--above", type=float, default=0.06, help="m over the floor to start from")
    ap.add_argument("--floor", type=float, default=-0.238)
    ap.add_argument("--config", type=Path, default=here / "obot1_so101.toml")
    ap.add_argument("--shm", default="obot")
    a = ap.parse_args()
    arm = armlib.Arm.from_config(a.config)
    xy = np.array(a.goal)
    psi = np.arctan2(xy[1], xy[0])
    radius = float(np.hypot(*xy))
    start_x = np.r_[(radius - 0.04) * np.array([np.cos(psi), np.sin(psi)]), a.floor + a.above, -1.7]
    q = arm.ik_exact(start_x, np.array([psi / arm.turn_sign, 0.6, 0.4, 0.4]))
    if q is None:
        sys.exit(f"the start {start_x.round(3).tolist()} is out of reach")
    start = [*q.tolist(), 0.0, a.open]
    r = Robot(a.shm)
    go = Runner(r, JOINTS, tether=True)
    result = 1
    try:
        go.begin(dict(name="out", start=[0.0] * 5, loose=10.0))
        if go.tgt[1] < -1.3:  # folded: out the sorter's way
            for p in OUT:
                go.go([*p, go.tgt[5]], SPEED)
        go.go([*go.tgt[:5], a.open], SPEED)
        go.go(start, 0.3)
        go.wait(0.5)
        print("at the start", np.round(go.measured(), 3).tolist(), flush=True)
        run = subprocess.run([sys.executable, str(here / "run_policy.py"), str(a.policy), "--goal", *map(str, a.goal), "--press", str(a.press),
                              "--open", str(a.open), "--close-time", str(a.close_time), "--floor", str(a.floor), "--config", str(a.config),
                              "--shm", a.shm], stdin=subprocess.DEVNULL)
        result = run.returncode
    except Stopped as e:
        print(f"STOPPED on the way out: {e}", flush=True)
    finally:
        try:  # up and home, from wherever it is
            go = Runner(r, JOINTS, tether=True)
            go.begin(dict(name="home", start=[0.0] * 5, loose=10.0))
            x = arm.fk(go.tgt[:4])
            up = arm.ik(np.r_[x[:2], max(x[2], a.floor) + 0.06, x[3]], go.tgt[:4])
            go.go([*up.tolist(), 0.0, go.tgt[5]], 0.25)
            for p in HOME:
                go.go([*p, 0.15], SPEED)
            go.wait(0.5)
            print("home", np.round(go.measured(), 3).tolist(), flush=True)
        except Stopped as e:
            print(f"STOPPED on the way home: {e}", flush=True)
            return 1
    return result


if __name__ == "__main__":
    sys.exit(main())
