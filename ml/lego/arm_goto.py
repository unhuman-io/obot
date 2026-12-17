"""Small arm moves around arm_run.py's stages, for sort_loop.py. Runs on r1.

    obot-venv/bin/python arm_goto.py state              # mode, joints, temperatures (JSON); moves nothing
    obot-venv/bin/python arm_goto.py enable             # enable the robot if it is not
    obot-venv/bin/python arm_goto.py disable
    obot-venv/bin/python arm_goto.py go 'JSON'          # {"points": [[6 joints or null], ...], "speed": s}
    obot-venv/bin/python arm_goto.py turn DEGREES       # the base turns on the spot (left is positive), slowly, at most 12

`go` starts from wherever the arm is held now (so it is for ways known to be clear: out from
home, home, back to the start from just over a pick) and stops like arm_run.py does: a joint held
back, a servo warm, somebody else commanding, the tether (stdin) gone. The wheels stand still.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from arm_run import Runner, Stopped
from obot.client import Robot
from obot.layout import BaseMode, JointMode, RobotMode

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def report(r: Robot, at, **more) -> None:
    s = r.state()
    print(json.dumps(dict(mode=RobotMode(int(s["mode"])).name.lower(),
                          q=s["q"][at].astype(float).round(3).tolist(),
                          temperature=s["temperature"][at].astype(float).round(0).tolist(),
                          command_age_us=int(s["command_age_us"]), **more)))


def turn(r: Robot, at, degrees: float) -> int:
    """The base on the spot by its own odometry, the arm held where it is. Stops by the tether too."""
    import select

    if abs(degrees) > 12:
        print(json.dumps(dict(result="STOPPED: more than 12 degrees is not a little")))
        return 1
    s = r.state()
    if int(s["mode"]) != RobotMode.ACTIVE or 0 <= int(s["command_age_us"]) < 250_000:
        print(json.dumps(dict(result="STOPPED: not enabled, or somebody else is commanding")))
        return 1
    held = np.isin(s["joint_mode"][at], (JointMode.POSITION, JointMode.IMPEDANCE))
    q = np.where(held, s["q_cmd"][at], s["q"][at]).astype(float)
    yaw0, goal, end = float(s["odom_yaw"]), np.radians(degrees), time.monotonic() + 3 + abs(degrees) / 4
    done, result = 0.0, "there"
    while True:
        s = r.state()
        done = (float(s["odom_yaw"]) - yaw0 + np.pi) % (2 * np.pi) - np.pi
        left = goal - done
        if abs(left) < np.radians(0.3):
            break
        if time.monotonic() > end:
            result = "STOPPED: the base did not get there in time"
            break
        if int(s["mode"]) != RobotMode.ACTIVE:
            result = "STOPPED: the robot is no longer enabled"
            break
        if select.select([sys.stdin], [], [], 0)[0] and not sys.stdin.readline():
            result = "STOPPED: the connection that started this is gone"
            break
        c = r.new_command()
        c["base_mode"] = BaseMode.TWIST
        c["base_v"] = 0.0
        c["base_omega"] = float(np.clip(2.0 * left, -0.12, 0.12))  # rad/s: 7 degrees a second at most
        c["joint_mode"][at] = JointMode.POSITION
        c["q"][at] = q
        r.send(c)
        time.sleep(0.02)
    for _ in range(25):  # stand still
        c = r.new_command()
        c["base_mode"] = BaseMode.TWIST
        c["joint_mode"][at] = JointMode.POSITION
        c["q"][at] = q
        r.send(c)
        time.sleep(0.02)
    report(r, at, result=result, turned_deg=round(float(np.degrees(done)), 2))
    return 0 if result == "there" else 1


def main() -> int:
    what = sys.argv[1]
    with Robot("obot") as r:
        at = np.array([r.info.index(n) for n in JOINTS])
        if what == "state":
            report(r, at)
            return 0
        if what == "enable":
            ok = int(r.state()["mode"]) == RobotMode.ACTIVE or r.enable()
            time.sleep(0.3)
            report(r, at, ok=bool(ok))
            return 0 if ok else 1
        if what == "disable":
            r.disable()
            time.sleep(0.3)
            report(r, at)
            return 0
        if what == "turn":
            return turn(r, at, float(sys.argv[2]))
        if what == "go":
            job = json.loads(sys.argv[2])
            run = Runner(r, JOINTS, tether=True)
            try:
                s = run.state()
                here = s["q"][at][:5].astype(float)
                run.begin(dict(name="go", start=here.tolist(), loose=10.0))
                for p in job["points"]:
                    run.go(p, job.get("speed", 0.4))
                run.wait(0.3)
                report(r, at, result="there")
                return 0
            except Stopped as e:
                report(r, at, result=f"STOPPED: {e}")
                return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
