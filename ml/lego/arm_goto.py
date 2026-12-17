"""Small arm moves around arm_run.py's stages, for sort_loop.py. Runs on r1.

    obot-venv/bin/python arm_goto.py state              # mode, joints, temperatures (JSON); moves nothing
    obot-venv/bin/python arm_goto.py enable             # enable the robot if it is not
    obot-venv/bin/python arm_goto.py disable
    obot-venv/bin/python arm_goto.py go 'JSON'          # {"points": [[6 joints or null], ...], "speed": s}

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
from obot.layout import RobotMode

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def report(r: Robot, at, **more) -> None:
    s = r.state()
    print(json.dumps(dict(mode=RobotMode(int(s["mode"])).name.lower(),
                          q=s["q"][at].astype(float).round(3).tolist(),
                          temperature=s["temperature"][at].astype(float).round(0).tolist(),
                          command_age_us=int(s["command_age_us"]), **more)))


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
