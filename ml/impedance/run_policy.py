"""Run a trained impedance policy on the robot, next to obot-rtd (on the Jetson).

    python run_policy.py POLICY_DIR --goal 0.20 -0.10 -0.15 -1.4 [--press 1.5] [--seconds 5]
    python run_policy.py POLICY_DIR --goal ... --dry-run      # read, think, print; send nothing

POLICY_DIR has policy.onnx and space.txt (joint or task) from train.py. The goal is the
finger tips' (x, y, z, pitch) in arm.py's task frame: x forward, y left, z up from where the
pan axis meets the shoulder lift axis's height (the floor is at about z = -0.238 on r1).

Every 1 / IMPEDANCE_HZ it reads the newest state from shared memory and writes an Impedance
command for the four arm joints (wrist roll and gripper held where they were, the wheels at
rest); every 1 / POLICY_HZ the network gives a new action first. obot-rtd turns the command
into goals for the servos (servo_stiffness in the robot's configuration; without it,
Impedance is plain Position at the target and kp, kd and tau are not used).

It does not enable the robot: the arm has to be Active already (someone else owns
enabling). When it stops, or the time is up, it writes one Position command at the measured
position and stops writing; obot-rtd then holds there.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
import arm as armlib  # noqa: E402

try:
    from obot.client import Robot
    from obot.layout import BaseMode, JointMode, RobotMode
except ImportError:  # running from the repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/src"))
    from obot.client import Robot
    from obot.layout import BaseMode, JointMode, RobotMode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--goal", type=float, nargs=4, required=True, metavar=("X", "Y", "Z", "PITCH"))
    ap.add_argument("--press", type=float, default=0.0, help="N: press the floor at the goal this hard")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--config", type=Path, default=armlib.CONFIG)
    ap.add_argument("--shm", default="obot")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    space_name = (args.policy / "space.txt").read_text().strip()
    sess = ort.InferenceSession(str(args.policy / "policy.onnx"), providers=["CPUExecutionProvider"])
    arm = armlib.Arm.from_config(args.config)
    space = armlib.make_space(space_name, arm)
    goal = np.array(args.goal, float)
    press = args.press > 0

    robot = Robot(args.shm, source=0x494D50)  # "IMP"
    info = robot.info
    idx = np.array([info.index(n) for n in armlib.ARM])
    held_idx = np.array([info.index(n) for n in armlib.HELD])
    s = robot.state()
    if s is None:
        sys.exit("no state from obot-rtd")
    if s["mode"] != RobotMode.ACTIVE and not args.dry_run:
        sys.exit("the robot is not Active: enable it first")
    held_q = np.array(s["q"])[held_idx].copy()
    space.reset(np.array(s["q"])[idx])
    prev_a = np.zeros(armlib.ACTION_DIM, np.float32)

    every = int(round(armlib.IMPEDANCE_HZ / armlib.POLICY_HZ))
    period = 1.0 / armlib.IMPEDANCE_HZ
    t_next = time.monotonic()
    t_end = t_next + args.seconds
    tick, infer_ms = 0, []
    try:
        while time.monotonic() < t_end:
            s = robot.state()
            if s["mode"] != RobotMode.ACTIVE and not args.dry_run:
                print("robot left Active: stopping")
                break
            q, qd, cur = (np.array(s[k])[idx].astype(float) for k in ("q", "qd", "tau"))
            if tick % every == 0:
                obs = armlib.observe(arm, space, q, qd, cur, goal, press, args.press, prev_a)
                t0 = time.perf_counter()
                a = sess.run(None, {"obs": obs[None]})[0][0]
                infer_ms.append(1000 * (time.perf_counter() - t0))
                space.act(a, q)
                prev_a = a.astype(np.float32)
            c = space.command(q)
            if args.dry_run:
                if tick % every == 0:
                    tip = arm.fk(q)
                    print(f"tip {np.round(tip, 3)} -> goal {np.round(goal, 3)}  q* {np.round(c.q, 3)}  kp {np.round(c.kp, 2)}")
            else:
                cmd = robot.new_command()
                cmd["base_mode"] = BaseMode.TWIST
                cmd["joint_mode"][idx] = JointMode.IMPEDANCE
                cmd["q"][idx], cmd["qd"][idx], cmd["kp"][idx], cmd["kd"][idx], cmd["tau"][idx] = c.q, c.qd, c.kp, c.kd, c.tau
                cmd["joint_mode"][held_idx] = JointMode.POSITION
                cmd["q"][held_idx] = held_q
                robot.send(cmd)
            tick += 1
            t_next += period
            time.sleep(max(0.0, t_next - time.monotonic()))
    finally:
        if not args.dry_run:
            s = robot.state()
            cmd = robot.new_command()
            cmd["base_mode"] = BaseMode.TWIST
            arm_all = np.r_[idx, held_idx]
            cmd["joint_mode"][arm_all] = JointMode.POSITION
            cmd["q"][arm_all] = np.array(s["q"])[arm_all]
            robot.send(cmd)
        if infer_ms:
            print(f"policy: {len(infer_ms)} steps, {np.median(infer_ms):.2f} ms median, {np.max(infer_ms):.2f} ms max")


if __name__ == "__main__":
    main()
