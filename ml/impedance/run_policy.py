"""Run a trained impedance policy on the robot, next to obot-rtd (on the Jetson).

    python run_policy.py POLICY_DIR --goal 0.20 -0.10 -0.15 -1.4 [--press 1.5] [--seconds 5]
    python run_policy.py SWEEP_DIR --goal 0.18 -0.08 --press 0.8 [--open 0.8] [--close-time 1.5]
    python run_policy.py POLICY_DIR --goal ... --dry-run      # read, think, print; send nothing

POLICY_DIR has policy.onnx, space.txt (joint or task) and task.txt (touch or sweep) from
train.py. For a sweep the goal is the point on the floor the gripper closes around (x, y),
--press is for each jaw tip, the wrist roll has to be at --roll and the gripper at --open; the
time is the sweep's own. For a touch the goal is the
finger tips' (x, y, z, pitch) in arm.py's task frame: x forward, y left, z up from where the
pan axis meets the shoulder lift axis's height (the floor is at about z = -0.238 on r1).

Every 1 / IMPEDANCE_HZ it reads the newest state from shared memory and writes an Impedance
command for the four arm joints, and for a sweep the gripper (the others held where they
were, the wheels at rest); every 1 / POLICY_HZ the network gives a new action first. obot-rtd turns the command
into goals for the servos (servo_stiffness in the robot's configuration; without it,
Impedance is plain Position at the target and kp, kd and tau are not used).

On the arm it stops (and holds where the arm is) when a joint goes faster than its qd_max (obot-rtd faults at 1.5 times that and
the arm goes limp), a servo is at WARM, the finger tips go more than BELOW under the floor or
more than AWAY from the goal across it, or somebody else commands the robot.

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


WARM = 52.0  # deg C
BELOW = 0.012  # m under the floor (where the robot thinks it is)
SQUEEZE = 0.12  # rad past where the jaws stand, as the Lego sorter does
AWAY = 0.08  # m across the floor from the goal


class Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("--goal", type=float, nargs="+", required=True, help="touch: X Y Z PITCH; sweep: X Y")
    ap.add_argument("--press", type=float, default=0.0, help="N: press the floor at the goal this hard")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--open", type=float, default=0.8, help="sweep: the gripper at the start, rad")
    ap.add_argument("--roll", type=float, default=0.0, help="sweep: where the wrist roll is held, rad")
    ap.add_argument("--close-time", type=float, default=1.5, help="sweep: s")
    ap.add_argument("--floor", type=float, default=-0.238, help="sweep: the floor's height in the task frame, m")
    ap.add_argument("--config", type=Path, default=armlib.CONFIG)
    ap.add_argument("--shm", default="obot")
    ap.add_argument("--grasp", action="store_true", help="sweep: at the end the gripper goes on squeezing what it has")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    space_name = (args.policy / "space.txt").read_text().strip()
    sess = ort.InferenceSession(str(args.policy / "policy.onnx"), providers=["CPUExecutionProvider"])
    arm = armlib.Arm.from_config(args.config)
    space = armlib.make_space(space_name, arm)
    goal = np.array(args.goal, float)
    press = args.press > 0
    task = (args.policy / "task.txt").read_text().strip() if (args.policy / "task.txt").exists() else "touch"
    sweep = task == "sweep"
    if len(goal) != (2 if sweep else 4):
        ap.error("--goal takes X Y for a sweep, X Y Z PITCH for a touch")
    if sweep:
        goal = armlib.SweepGoal(xy=goal, floor_z=args.floor, force=args.press or 2.0, q_open=args.open, q_closed=armlib.SHUT,
                                t_down=1.0, t_close=args.close_time, roll=args.roll)
        args.seconds = goal.t_down + goal.t_close + 0.4
    held = ["wrist_roll"] if sweep else armlib.HELD

    robot = Robot(args.shm, source=0x494D50)  # "IMP"
    info = robot.info
    idx = np.array([info.index(n) for n in armlib.ARM])
    led = np.r_[idx, info.index(armlib.GRIPPER)] if sweep else idx  # what the policy moves
    held_idx = np.array([info.index(n) for n in held])
    s = robot.state()
    if s is None:
        sys.exit("no state from obot-rtd")
    if s["mode"] != RobotMode.ACTIVE and not args.dry_run:
        sys.exit("the robot is not Active: enable it first")
    held_q = np.array(s["q"])[held_idx].copy()
    space.reset(np.array(s["q"])[idx])
    gripper = None
    if sweep:
        g = int(led[4])
        if not args.dry_run and (abs(held_q[0] - args.roll) > 0.1 or abs(float(s["q"][g]) - args.open) > 0.15):
            sys.exit("a sweep starts with the wrist roll at --roll and the gripper at --open")
        gripper = armlib.Gripper(float(info.q_min[g]), float(info.q_max[g]))
        gripper.reset(float(s["q"][g]))
    sees = sess.get_inputs()[0].shape[1]
    if sweep and sees != armlib.with_history(armlib.SWEEP_OBS_DIM, 5, armlib.SWEEP_ACTION_DIM):
        sys.exit(f"this policy takes {sees} numbers, arm.py gives others: it belongs to another version of arm.py")
    prev_a = np.zeros(armlib.SWEEP_ACTION_DIM if sweep else armlib.ACTION_DIM, np.float32)

    history = armlib.History()
    every = int(round(armlib.IMPEDANCE_HZ / armlib.POLICY_HZ))
    period = 1.0 / armlib.IMPEDANCE_HZ
    t_next = time.monotonic()
    t_end = t_next + args.seconds
    tick, infer_ms, late, why, mine = 0, [], None, "done", False
    centre = goal.xy if sweep else goal[:2]
    try:
        while time.monotonic() < t_end:
            s = robot.state()
            if not args.dry_run:
                if s["mode"] != RobotMode.ACTIVE:
                    raise Stop("the robot left Active")
                if mine and int(s["command_source"]) != robot.source:
                    raise Stop("somebody else took over")
                mine = mine or int(s["command_source"]) == robot.source
                if np.nanmax(s["temperature"][led]) > WARM:
                    raise Stop(f"a servo is at {np.nanmax(s['temperature'][led]):.0f} C")
                fast = np.abs(s["qd"][led]) / info.qd_max[led]
                if fast.max() > 1.0:
                    raise Stop(f"{info.joint_names[led[int(fast.argmax())]]} is at {fast.max():.1f} times its top speed")
                # How far a joint is from its target says nothing here: a soft spring's target leads it.
                tips = armlib.jaw_tips(arm, np.array(s["q"])[idx], float(s["q"][led[-1]]), args.roll) if sweep else arm.fk(np.array(s["q"])[idx])[None, :3]
                if tips[:, 2].min() < args.floor - BELOW:
                    raise Stop(f"the finger tips are {(args.floor - tips[:, 2].min()) * 1000:.0f} mm under the floor")
                if np.linalg.norm(tips[:, :2].mean(0) - centre) > AWAY:
                    raise Stop("the hand is too far from the goal")
            q5, qd, cur = (np.array(s[k])[led].astype(float) for k in ("q", "qd", "tau"))
            q = q5[:4]
            if tick % every == 0:
                if sweep:
                    obs = armlib.observe_sweep(arm, space, gripper, q5, qd, cur, goal, tick * period, prev_a)
                else:
                    obs = armlib.observe(arm, space, q, qd, cur, goal, press, args.press, prev_a)
                obs = np.concatenate([obs, history.add(q5, qd, cur, prev_a)])
                t0 = time.perf_counter()
                a = sess.run(None, {"obs": obs[None]})[0][0]
                infer_ms.append(1000 * (time.perf_counter() - t0))
                space.act(a[:8], q)
                if sweep:
                    gripper.act(a[8:])
                prev_a = a.astype(np.float32)
            c = space.command(q)
            if args.dry_run:
                if tick % every == 0:
                    tip = arm.fk(q)
                    print(f"tip {np.round(tip, 3)} q* {np.round(c.q, 3)}  kp {np.round(c.kp, 2)}")
            else:
                cmd = robot.new_command()
                cmd["base_mode"] = BaseMode.TWIST
                cmd["joint_mode"][idx] = JointMode.IMPEDANCE
                cmd["q"][idx], cmd["qd"][idx], cmd["kp"][idx], cmd["kd"][idx], cmd["tau"][idx] = c.q, c.qd, c.kp, c.kd, c.tau
                if sweep:
                    cmd["joint_mode"][g] = JointMode.IMPEDANCE
                    cmd["q"][g], cmd["kp"][g], cmd["kd"][g] = gripper.target, gripper.kp, gripper.kd
                cmd["joint_mode"][held_idx] = JointMode.POSITION
                cmd["q"][held_idx] = held_q
                robot.send(cmd)
            tick += 1
            t_next += period
            time.sleep(max(0.0, t_next - time.monotonic()))
    except Stop as e:
        why = f"STOPPED: {e}"
    finally:
        if not args.dry_run:
            # Stop where the arm is. obot-rtd moves an Impedance target there at no more than
            # qd_max, and a Position command would start from where that target got to, up to
            # half a radian ahead: first a target at the arm with no spring, only damping, until
            # obot-rtd's target is there too, then Position at the arm.
            arm_all = np.r_[led, held_idx]
            squeeze = args.grasp and sweep and why == "done"
            still = led[:4] if squeeze else led
            t_hold = time.monotonic() + 0.6
            while True:
                s = robot.state()
                here = np.array(s["q"])[arm_all]
                cmd = robot.new_command()
                cmd["base_mode"] = BaseMode.TWIST
                caught_up = np.abs(np.array(s["q_cmd"])[still] - np.array(s["q"])[still]).max() < 0.03
                if caught_up or time.monotonic() > t_hold:
                    cmd["joint_mode"][arm_all] = JointMode.POSITION
                    cmd["q"][arm_all] = here
                    if squeeze:
                        cmd["q"][g] = max(float(s["q"][g]) - SQUEEZE, armlib.GRIPPER_MIN + 0.005)
                    for _ in range(5):
                        robot.send(cmd)
                        time.sleep(0.01)
                    break
                cmd["joint_mode"][led] = JointMode.IMPEDANCE
                cmd["q"][led], cmd["kp"][led], cmd["kd"][led] = np.array(s["q"])[led], 0.0, 0.3
                if squeeze:
                    cmd["q"][g], cmd["kp"][g] = armlib.GRIPPER_MIN, armlib.KP_GRIPPER[1]
                cmd["joint_mode"][held_idx] = JointMode.POSITION
                cmd["q"][held_idx] = held_q
                robot.send(cmd)
                time.sleep(0.005)
        print(why)
        if infer_ms:
            print(f"policy: {len(infer_ms)} steps, {np.median(infer_ms):.2f} ms median, {np.max(infer_ms):.2f} ms max")
    if why != "done":
        sys.exit(3)


if __name__ == "__main__":
    main()
