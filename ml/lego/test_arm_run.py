"""arm_run.py's stages against a pretend arm that has a floor and a brick, at several sags.

    PYTHONPATH=python/src ~/venvs/obot-sim/bin/python -m pytest ml/lego/test_arm_run.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2] / "python/src")]
mujoco = pytest.importorskip("mujoco")

import arm_run  # noqa: E402
import brick_test  # noqa: E402
import real  # noqa: E402
from obot import layout  # noqa: E402

BINS = "842,256 1030,338; 678,190 836,236"


@pytest.fixture(scope="module")
def world():
    cam, arm = real.camera(), real.Arm()
    u = np.array([np.cos(0.5), np.sin(0.5)])
    v = np.array([-u[1], u[0]])
    top = np.array([[*(np.array([0.23, 0.0]) + a * 0.0159 * u + b * 0.0079 * v), 0.0096] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    bins = [brick_test.Bin(cam, brick_test.pixels(p)) for p in BINS.split(";")]
    return arm, brick_test.plan(cam, arm, cam.project(top), bins, 0, 0.0096)


class PretendArm:
    """obot.client.Robot with six joints: it sags, stands on a floor at height `floor`, and its
    fingers meet a brick `brick` wide (None: there is none)."""

    def __init__(self, arm, q, floor, brick, sag=0.008, warm=30.0):
        self.arm, self.floor, self.sag, self.warm, self.source = arm, floor, sag, warm, 7
        self.shut = -9.0 if brick is None else arm.gripper_for(brick)
        self.info = SimpleNamespace(index=brick_test.JOINTS.index, q_min=real.Q_MIN - 0.02, q_max=real.Q_MAX + 0.02, has_base=True)
        self.cmd, self.blocked = np.array(q, float), None
        self.age, self.source_now = 10**9, 0

    def new_command(self):
        return np.zeros((), layout.COMMAND)

    def send(self, c):
        assert c["base_mode"] == layout.BaseMode.TWIST and c["base_v"] == 0 and c["base_omega"] == 0
        self.cmd, self.source_now = c["q"][:6].astype(float), self.source

    def state(self):
        s = np.zeros((), layout.STATE)
        q = self.cmd.copy()
        q[1] += self.sag  # gravity: forward and down
        low = self.arm.lowest_tip(q)
        if low < self.floor:
            q[1] -= (self.floor - low) / 0.2  # the floor carries it
        q[5] = max(q[5], self.shut)
        if self.blocked:
            q[self.blocked[0]] = self.blocked[1]
        s["mode"], s["q"][:6], s["q_cmd"][:6] = layout.RobotMode.ACTIVE, q, self.cmd
        s["joint_mode"][:6], s["temperature"][:6] = layout.JointMode.POSITION, self.warm
        s["command_source"], s["command_age_us"] = self.source_now, self.age
        return s


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(arm_run.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(arm_run.time, "monotonic", lambda: clock[0])


def run(robot, plan, name):
    stage = next(s for s in plan["stages"] if s["name"] == name)
    r = arm_run.Runner(robot, plan["joints"], tether=False)
    r.begin(stage)
    return getattr(r, stage["kind"])(stage)


def start(plan):
    return [*plan["stages"][0]["start"], 0.0]


@pytest.mark.parametrize("floor", [-0.003, 0.0, 0.003])
def test_one_brick(world, floor):
    arm, plan = world
    robot = PretendArm(arm, start(plan), floor, plan["width"])
    for name in ("hover", "down"):
        run(robot, plan, name)
    assert "floor felt" in run(robot, plan, "feel")
    tips = arm.lowest_tip(robot.state()["q"][:6])
    assert floor - 0.0005 < tips < floor + 0.004  # beside the brick, not over it
    assert np.linalg.norm(arm.middle(robot.state()["q"][:6])[:2] - plan["brick"][:2]) < 0.005
    assert "met something" in run(robot, plan, "grip")
    squeezed = robot.cmd[5]
    for name in ("lift", "carry", "lower"):
        run(robot, plan, name)
        assert robot.cmd[5] == pytest.approx(squeezed, abs=1e-5)  # it does not let go on the way
    assert np.linalg.norm(arm.middle(robot.state()["q"][:6])[:2] - plan["bin"][:2]) < 0.01
    run(robot, plan, "let_go")
    run(robot, plan, "leave")
    assert np.abs(robot.cmd[:5] - plan["stages"][0]["start"]).max() < 1e-3


def test_no_floor_or_no_brick(world):
    arm, plan = world
    robot = PretendArm(arm, start(plan), -0.05, None)
    for name in ("hover", "down"):
        run(robot, plan, name)
    with pytest.raises(arm_run.Stopped, match="no floor"):
        run(robot, plan, "feel")
    with pytest.raises(arm_run.Stopped, match="without meeting"):
        run(robot, plan, "grip")


def test_stops_when_held_back(world):
    arm, plan = world
    robot = PretendArm(arm, start(plan), 0.0, None)
    robot.blocked = (0, start(plan)[0] + 0.0)
    robot.cmd[0] = robot.blocked[1]
    far = dict(name="x", kind="path", start=start(plan)[:5], points=[[0.5, *start(plan)[1:]]], speed=0.4)
    r = arm_run.Runner(robot, plan["joints"], tether=False)
    r.begin(far)
    with pytest.raises(arm_run.Stopped, match="held back"):
        r.path(far)
    assert abs(robot.cmd[0] - robot.blocked[1]) < 0.01  # and it does not go on pushing


def test_stops_when_warm(world):
    arm, plan = world
    with pytest.raises(arm_run.Stopped, match="60 C"):
        run(PretendArm(arm, start(plan), 0.0, None, warm=60.0), plan, "hover")


def test_plan_keeps_off_the_wrist_stop(world):
    _, plan = world
    assert max(abs(p[4]) for s in plan["stages"] for p in s.get("points", [])) < 2.45
