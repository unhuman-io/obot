"""Carries out one stage of a brick_test.py plan on the robot, through the installed obot-rtd.

    obot-venv/bin/python arm_run.py PLAN.json            # says where the arm is; moves nothing
    obot-venv/bin/python arm_run.py PLAN.json STAGE      # one stage, then the arm holds where it is

It never enables the robot: a person does that, and can disable it or stop it at any time. It
does not begin unless the arm is where the stage starts, and it stops, leaving obot-rtd to hold
the arm, when a joint lags (something is in the way), a servo gets warm, somebody else commands
the robot, or the program or connection that started it goes away (its stdin closes).
Needs only numpy and obot.client. The wheels are told to stand still.
"""

from __future__ import annotations

import argparse
import json
import select
import sys
import time

import numpy as np

from obot.client import Robot
from obot.layout import BaseMode, JointMode, RobotMode

DT = 0.02  # s
LAG, LAG_S = 0.20, 0.30  # rad, for s: something is in the way
WARM = 58.0  # deg C (obot-rtd faults at 65)
AT_START = 0.06  # rad
TOUCH = 0.003  # rad, least change of a joint's sag that counts as standing on the floor
BACK_OFF = 3  # steps up again from the touch (it is felt two or three steps late)
SQUEEZE_LAG = 0.05  # rad the gripper stays behind: it has hold of something, or is shut
SQUEEZE = 0.12  # rad further, for the fingers are flexible


class Stopped(Exception):
    pass


class Runner:
    def __init__(self, robot: Robot, joints: list[str], tether: bool):
        self.r, self.tether = robot, tether
        self.at = np.array([robot.info.index(n) for n in joints])
        self.lo, self.hi = robot.info.q_min[self.at] + 0.005, robot.info.q_max[self.at] - 0.005
        self.tgt = None
        self.late = None
        self.sent = False

    def state(self):
        s = self.r.state()
        if s is None:
            raise Stopped("obot-rtd says nothing")
        return s

    def measured(self) -> np.ndarray:
        return self.state()["q"][self.at].astype(float)

    def begin(self, stage: dict) -> None:
        s = self.state()
        if int(s["mode"]) != RobotMode.ACTIVE:
            raise Stopped(f"the robot is {RobotMode(int(s['mode'])).name.lower()}, not enabled (a person enables it)")
        for _ in range(2):
            if not 0 <= int(self.state()["command_age_us"]) < 250_000:
                break
            time.sleep(0.3)
        else:
            raise Stopped("somebody else is commanding the robot: let go of the controller or close the page")
        s = self.state()
        held = np.isin(s["joint_mode"][self.at], (JointMode.POSITION, JointMode.IMPEDANCE))
        self.tgt = np.where(held, s["q_cmd"][self.at], s["q"][self.at]).astype(float)
        off = np.abs(self.tgt[:5] - stage["start"])
        if off.max() > stage.get("loose", AT_START):
            raise Stopped(f"the arm is not where stage {stage['name']} starts: joint {int(off.argmax())} is off by {off.max():.2f} rad")

    def tick(self) -> None:
        c = self.r.new_command()
        if self.r.info.has_base:
            c["base_mode"] = BaseMode.TWIST
        c["joint_mode"][self.at] = JointMode.POSITION
        c["q"][self.at] = np.clip(self.tgt, self.lo, self.hi)
        self.r.send(c)
        time.sleep(DT)
        s = self.state()
        if int(s["mode"]) != RobotMode.ACTIVE:
            raise Stopped(f"the robot is now {RobotMode(int(s['mode'])).name.lower()}")
        if self.sent and int(s["command_source"]) != self.r.source:
            raise Stopped("somebody else took over")
        self.sent = self.sent or int(s["command_source"]) == self.r.source
        warm = s["temperature"][self.at]
        if np.nanmax(warm) > WARM:
            raise Stopped(f"joint {int(np.nanargmax(warm))} is at {np.nanmax(warm):.0f} C")
        behind = np.abs(s["q"][self.at] - s["q_cmd"][self.at])[:5]
        if behind.max() > LAG:
            self.late = self.late or time.monotonic()
            if time.monotonic() - self.late > LAG_S:
                self.tgt[:5] = s["q"][self.at][:5]  # do not go on pushing
                for _ in range(5):
                    self.r.send(self._hold())
                    time.sleep(DT)
                raise Stopped(f"joint {int(behind.argmax())} is held back by {behind.max():.2f} rad: something is in the way")
        else:
            self.late = None
        if self.tether and select.select([sys.stdin], [], [], 0)[0] and not sys.stdin.readline():
            raise Stopped("the connection that started this is gone")

    def _hold(self):
        c = self.r.new_command()
        if self.r.info.has_base:
            c["base_mode"] = BaseMode.TWIST
        c["joint_mode"][self.at] = JointMode.POSITION
        c["q"][self.at] = np.clip(self.tgt, self.lo, self.hi)
        return c

    def go(self, point, speed: float) -> None:
        goal = np.array([self.tgt[i] if v is None else v for i, v in enumerate(point)], float)
        if np.any(goal[:5] < self.lo[:5]) or np.any(goal[:5] > self.hi[:5]) or not np.all(np.isfinite(goal)):
            raise Stopped(f"that point is outside the joints' range: {goal.round(3).tolist()}")
        a, n = self.tgt.copy(), max(1, int(np.ceil(np.abs(goal - self.tgt).max() / min(speed, 0.8) / DT)))
        for k in range(1, n + 1):
            self.tgt = a + (goal - a) * k / n
            self.tick()

    def wait(self, seconds: float) -> None:
        for _ in range(int(seconds / DT)):
            self.tick()

    def sag(self) -> np.ndarray:
        s = np.array([self.measured() for _ in range(5) if not time.sleep(0.01)]).mean(0)
        return (s - self.tgt)[1:4]

    # -- the kinds of stage --
    def path(self, stage):
        for p in stage["points"]:
            self.go(p, stage["speed"])
        self.wait(0.4)
        return "there"

    def feel(self, stage):
        """Down a step at a time until a joint's sag is no longer what it was in the air.

        Measured on r1 on 2026-12-17, 33 cm out, 1.5 mm steps: in the air the shoulder lift's sag goes
        to and fro between 0.005 and 0.017 rad (the servo does not follow a small step at once), the
        elbow's stays put to 0.0001 and the wrist's within 0.002 to 0.007. Standing on the floor the
        wrist's rises 0.0018 a step from the first step on, the elbow's falls after three. So a joint
        has touched when its sag is further from its middle value in the air than it ever strayed
        there (and than 0.003), two steps running: closer in, where the elbow's sag goes to and fro
        as well, a joint strays that far for one step. The air is all steps but the last three,
        which may be on the floor."""
        seen, before = [], np.zeros(3)
        for k, p in enumerate(stage["points"]):
            self.go(p, stage["speed"])
            self.wait(0.3)
            sag = self.sag()
            air = np.array(seen[:-3] if len(seen) > 3 else seen[:1])
            if len(air) and k > stage.get("skip", 0):
                spread = air.max(0) - air.min(0)
                off = sag - np.median(air, 0)
                far = np.sign(off) * (np.abs(off) > np.maximum(TOUCH, spread * 0.75))
                if np.any((far != 0) & (far == before)):  # twice running: in the air a joint strays for one step only
                    self.go(stage["points"][max(0, k - BACK_OFF)], stage["speed"])
                    self.wait(0.3)
                    return f"floor felt at step {k}, {BACK_OFF} steps up again"
                before = far
            seen.append(sag)
        self.go(stage["points"][0], stage["speed"])
        raise Stopped("no floor felt where it should be: back up, nothing gripped")

    def grip(self, stage):
        g = self.tgt[5]
        while g > stage["least"]:
            g = max(stage["least"], g - 0.03)
            self.go([*self.tgt[:5], g], stage["speed"])
            self.wait(0.12)
            if self.measured()[5] - g > SQUEEZE_LAG:
                met = self.measured()[5]
                self.go([*self.tgt[:5], max(stage["least"], g - SQUEEZE)], stage["speed"])
                self.wait(0.3)
                return f"met something at {met:.2f} rad (the brick is expected at {stage['touch']:.2f})"
        raise Stopped("the gripper shut without meeting anything")

    def open(self, stage):
        self.go([*self.tgt[:5], stage["to"]], stage["speed"])
        self.wait(0.4)
        return "open"


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("plan")
    a.add_argument("stage", nargs="?")
    a.add_argument("--shm", default="obot")
    a.add_argument("--no-tether", action="store_true", help="go on when stdin is closed (tests)")
    o = a.parse_args()
    with open(o.plan) as f:
        plan = json.load(f)
    stages = {s["name"]: s for s in plan["stages"]}
    with Robot(o.shm) as robot:
        run, code, why = Runner(robot, plan["joints"], not o.no_tether), 0, "nothing asked: " + ", ".join(stages)
        if o.stage:
            stage = stages[o.stage]
            try:
                run.begin(stage)
                why = getattr(run, stage["kind"])(stage)
            except Stopped as e:
                code, why = 1, f"STOPPED: {e}"
        s = run.state()
        print(json.dumps(dict(stage=o.stage, result=why, mode=RobotMode(int(s["mode"])).name.lower(),
                              q=s["q"][run.at].astype(float).round(3).tolist(),
                              target=None if run.tgt is None else run.tgt.round(3).tolist(),
                              tau=s["tau"][run.at].astype(float).round(3).tolist(),
                              temperature=s["temperature"][run.at].astype(float).round(0).tolist())))
    return code


if __name__ == "__main__":
    sys.exit(main())
