"""One sweep on the real arm, from the folded rest and back to it. Runs on the robot, with
arm_run.py (ml/lego) and run_policy.py beside it.

    obot-venv/bin/python trial.py POLICY_DIR --goal X Y [--press N] [--open RAD] [--close-time S]

Out through the ways the Lego sorter uses, to a few centimetres over the goal with the hand
down and the gripper open (Position mode, slowly), there a slow press down to find the floor (the
policies are told its height, and r1's is some millimetres off by its joints), then run_policy.py's
sweeps (Impedance), then up 6 cm and home. Every Position move is arm_run.py's Runner: it stops and holds when a joint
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


def find_floor(go: Runner, arm, xy, floor: float, opening: float) -> float:
    """Both tips down on the floor 1.5 mm at a time, until the shoulder lift falls behind its target by
    more than it ever did in the air, two steps running: where the tips were at the first, by the
    joints. (Their height says it badly: pressed on, the printed jaws bend and the joints go on down,
    8 mm for 15 mm of target, on r1 on 2026-12-18.) Back up after it."""
    top = list(go.tgt)
    heights, behind, at = [], [], go.tgt[:4].copy()
    for k in range(31):
        q = arm.ik_exact(armlib.sweep_pose(arm, xy, floor + 0.025 - 0.0015 * k, opening), at)
        if q is None:
            raise Stopped("the floor is out of reach")
        at = q
        go.go([*q.tolist(), 0.0, opening], 0.15)
        go.wait(0.25)
        m = go.measured()
        heights.append(float(armlib.jaw_tips(arm, m[:4], m[5])[:, 2].mean()))
        behind.append(go.tgt[1] - m[1])
        if k > 10 and min(behind[-2:]) > max(behind[:10]) + 0.010:
            break
    else:
        go.go(top, 0.25)
        raise Stopped(f"no floor down to {heights[-1]:.4f}")
    go.go(top, 0.25)
    go.wait(0.4)
    return heights[-2]


def show_and_return(r, arm, floor: float) -> None:
    go = Runner(r, JOINTS, tether=True)
    go.begin(dict(name="lift", start=[0.0] * 5, loose=10.0))
    shut = go.measured()[5]
    q0, x = go.tgt[:4].copy(), arm.fk(go.tgt[:4])
    up = arm.ik(x + np.array([0, 0, 0.06, 0]), q0)
    go.go([*up.tolist(), 0.0, go.tgt[5]], 0.2)
    go.wait(2.0)
    now = go.measured()[5]
    # The angle does not tell whether it has something: with a 16 mm tile held up it stood at -0.2, the
    # printed jaws bent round it, as it does with nothing (r1, 2026-12-19). Look at the picture.
    print(f"gripper at {shut:.3f} after the sweep, {now:.3f} in the air", flush=True)
    down = arm.ik(x + np.array([0, 0, 0.008, 0]), up)
    go.go([*down.tolist(), 0.0, go.tgt[5]], 0.2)
    go.go([*go.tgt[:5], 0.5], 0.8)
    go.wait(0.3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--goal", type=float, nargs=2, required=True)
    ap.add_argument("--press", type=float, default=2.0)
    ap.add_argument("--open", type=float, default=0.6)
    ap.add_argument("--close-time", type=float, default=1.5)
    ap.add_argument("--above", type=float, default=0.06, help="m over the floor to start from")
    ap.add_argument("--floor", type=float, default=-0.238)
    ap.add_argument("--times", type=int, default=1, help="sweeps, each from the start again")
    ap.add_argument("--grasp", action="store_true", help="hold on, lift 6 cm, wait 2 s for the camera, put it back and let go")
    ap.add_argument("--probe-only", action="store_true")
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
        floor = find_floor(go, arm, xy, a.floor, a.open)
        print(f"the floor is at {floor:.4f} (told {a.floor})", flush=True)
        result = 0
        for k in range(0 if a.probe_only else a.times):
            if k:
                go = Runner(r, JOINTS, tether=True)
                go.begin(dict(name="again", start=[0.0] * 5, loose=10.0))
                x = arm.fk(go.tgt[:4])
                up = arm.ik(np.r_[x[:2], max(x[2], floor) + 0.06, x[3]], go.tgt[:4])
                go.go([*up.tolist(), 0.0, go.tgt[5]], 0.25)
                go.go(start, 0.4)
                go.wait(0.5)
            run = subprocess.run([sys.executable, str(here / "run_policy.py"), str(a.policy), "--goal", *map(str, a.goal), "--press",
                                  str(a.press), "--open", str(a.open), "--close-time", str(a.close_time), "--floor", f"{floor:.4f}",
                                  "--config", str(a.config), "--shm", a.shm, *(["--grasp"] if a.grasp else [])], stdin=subprocess.DEVNULL)
            result = run.returncode
            if a.grasp and not result:
                show_and_return(r, arm, floor)
            if result:
                break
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
