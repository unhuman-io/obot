"""trial.py's and aim.py's moves with the wrist rolled, against the Lego sorter's pretend arm (it has a
floor, and no policy: the sweep itself is left out)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

here = Path(__file__).parent
sys.path[:0] = [str(here), str(here.parent / "lego"), str(here.parents[1] / "python/src")]
pytest.importorskip("mujoco")
pytest.importorskip("scipy")

import aim  # noqa: E402
import arm as armlib  # noqa: E402
import arm_run  # noqa: E402
import brick_test  # noqa: E402
import real  # noqa: E402
import test_arm_run as pretend  # noqa: E402
import trial  # noqa: E402

REST = [0.0, -1.68, 1.47, 1.16, 0.0, 0.15]
AT = np.array([0.235, 0.022])


@pytest.fixture(scope="module")
def world():
    cam = real.camera()
    return cam, real.Arm(), armlib.Arm.from_config(), [brick_test.Bin(cam, brick_test.pixels(p)) for p in pretend.BINS.split(";")]


def way(deg):
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


@pytest.mark.parametrize("deg", range(0, 180, 20))
def test_the_jaws_shut_around_the_piece_whichever_way_it_lies(world, deg):
    _, real_arm, arm, _ = world
    goal, roll, miss = aim.goal_for(arm, real_arm, AT, 0.016, way(deg))
    assert miss < 1e-3 and abs(roll) <= armlib.ROLL + 1e-6
    grip = real_arm.gripper_for(0.03)
    q = np.r_[arm.ik_exact(armlib.sweep_pose(arm, goal, -0.2426, grip, roll), np.array([0, 0.8, 0.4, 0.4])), roll, grip]
    assert np.linalg.norm(real_arm.middle(q)[:2] - AT) < 0.003
    shuts = (real_arm.tip(real.MOV, q) - real_arm.tip(real.FIX, q)).mean(0)[:2]
    assert abs(shuts @ way(deg)) / np.linalg.norm(shuts) > 0.985


def go_through(monkeypatch, world, deg, into):
    """Runs trial.main; the commands it sent."""
    _, real_arm, arm, bins = world
    goal, roll, _ = aim.goal_for(arm, real_arm, AT, 0.016, way(deg))
    sweep_q = np.r_[arm.ik_exact(armlib.sweep_pose(arm, goal, -0.2426, 0.1, roll), np.array([0, 0.8, 0.4, 0.4])), roll, 0.1]
    robot, sent, policy = pretend.PretendArm(real_arm, REST, 0.0, 0.016), [], []
    send = robot.send
    robot.send = lambda c: (send(c), sent.append(robot.cmd.copy()))[0]

    def run_policy(cmd, **_):
        policy.append(cmd)
        robot.cmd = sweep_q.copy()
        robot.cmd[5] = real_arm.gripper_for(0.016) - 0.12
        sent.append(None)  # here it does not move by steps
        return SimpleNamespace(returncode=0)

    clock = [0.0]
    for m in (arm_run.time,):
        monkeypatch.setattr(m, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
        monkeypatch.setattr(m, "monotonic", lambda: clock[0])
    monkeypatch.setattr(trial, "Robot", lambda shm: robot)
    monkeypatch.setattr(trial, "Runner", lambda r, j, tether: arm_run.Runner(r, j, tether=False))
    monkeypatch.setattr(trial.subprocess, "run", run_policy)
    argv = ["trial.py", "policy", "--goal", *map(str, goal), "--roll", str(roll), "--open", "0.5", "--grasp", "--config", str(armlib.CONFIG)]
    k = None
    if into:
        p, k = aim.into_bin(real_arm, world[0], bins, AT, 0.016, sweep_q)
        argv += ["--into", json.dumps(p)]
    monkeypatch.setattr(sys, "argv", argv)
    assert trial.main() == 0
    assert policy[0][policy[0].index("--roll") + 1] == str(roll)
    return sent, roll, k


@pytest.mark.parametrize("deg", [10, 70, 130, 160])
@pytest.mark.parametrize("into", [False, True])
def test_a_rolled_pick(monkeypatch, world, deg, into):
    _, real_arm, _, bins = world
    sent, roll, k = go_through(monkeypatch, world, deg, into)
    for a, b in zip(sent, sent[1:], strict=False):
        if a is not None and b is not None:
            assert np.abs(b - a).max() < 0.03  # no jumps
    swept = next(i for i, s in enumerate(sent) if s is None)
    assert np.allclose(sent[-1][:5], trial.HOME[-1], atol=1e-3)
    after = [s for s in sent[swept + 1:] if s is not None]
    lets_go = next(i for i, s in enumerate(after) if s[5] > after[0][5] + 0.01)  # until then it holds on
    assert max(s[5] for s in after) > 0.49
    low = [real_arm.lowest_tip(s) for s in after]
    assert min(low) > -0.012
    at = real_arm.middle(np.r_[after[lets_go][:5], 0.3])
    if into:
        assert bins[k].holds([at[:2]], -0.015)[0] and at[2] < brick_test.BIN_HEIGHT
    else:
        assert np.linalg.norm(at[:2] - AT) < 0.02 and at[2] < 0.02
        assert abs(after[lets_go][4] - roll) < 1e-3
