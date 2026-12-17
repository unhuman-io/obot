import math
import random

import numpy as np
import pytest
from conftest import CONFIG
from test_teleop import active_state, pad

from obot.client import RobotInfo
from obot.config import load
from obot.kinematics import Planar3R
from obot.teleop.mapper import GamepadState, TeleopMapper

ARM = Planar3R((0.25, 0.22, 0.1308), (math.pi / 2, 0, 0), (-1.78, -0.087, -1.658), (0.733, 3.229, 1.431))


def test_zero_pose_matches_the_urdf():
    # All joints at zero: upper arm straight up, forearm and tool forward.
    x, z, pitch = ARM.fk((0, 0, 0))
    assert (x, z, pitch) == pytest.approx((0.22 + 0.1308, 0.25, 0.0))
    # Positive shoulder angle tips the arm back (the URDF axis is -y), positive elbow lifts the forearm.
    assert ARM.fk((0.3, 0, 0))[0] < x
    assert ARM.fk((0, 0.3, 0))[1] > z


def test_ik_inverts_fk_inside_the_limits():
    rng = random.Random(1)
    for _ in range(2000):
        q = tuple(rng.uniform(lo, hi) for lo, hi in zip(ARM.q_min, ARM.q_max, strict=True))
        pose = ARM.fk(q)
        solution = ARM.ik(*pose, near=q)
        assert solution is not None
        assert ARM.within_limits(solution)
        assert ARM.fk(solution) == pytest.approx(pose, abs=1e-9)
        assert solution == pytest.approx(q, abs=1e-6)        # the nearest branch is the one we came from


def test_ik_refuses_what_the_arm_cannot_do():
    assert ARM.ik(2.0, 0.0, 0.0) is None                     # out of reach
    assert ARM.ik(0.0, 0.0, 0.0) is None                     # folded onto the shoulder
    x, z, pitch = ARM.fk((0, 0, 0))
    assert ARM.ik(x, z, pitch + 3.0) is None                 # wrist limit


def make_mapper():
    tools = load(str(CONFIG))
    names = ("shoulder_pitch_joint", "elbow_pitch_joint", "wrist_pitch_joint", "wrist_roll_joint", "wl", "wr")
    info = RobotInfo(
        name="t", num_joints=6, period_s=0.001, joint_names=names,
        q_min=np.array([-1.78, -0.087, -1.658, -2.827, 0, 0], np.float32),
        q_max=np.array([0.733, 3.229, 1.431, 2.827, 0, 0], np.float32),
        qd_max=np.full(6, 2.0, np.float32), tau_max=np.ones(6, np.float32),
        continuous=np.array([False] * 4 + [True] * 2), left_wheel=4, right_wheel=5, wheel_radius=0.1, track_width=0.4,
    )
    return TeleopMapper(info, tools.teleop, arm=tools.arm)


def follow(mapper, p, seconds, q):
    """Run the mapper with joints that follow their targets perfectly."""
    for _ in range(int(seconds / 0.02)):
        out = mapper.step(p, active_state(q), 0.02)
        q = out.command["q"][:4].copy()
    return q, out


def test_cartesian_mode_moves_the_tool_in_straight_lines():
    mapper = make_mapper()
    q = np.array([0.5, 0.0, -0.5, 0.0], np.float32)
    start = mapper.kinematics.fk(q[:3])
    mapper.step(pad(x=1), active_state(q), 0.02)             # X: Cartesian mode
    q, out = follow(mapper, pad(axes=(0, 0, 0, -1), lb=1), 1.0, q)   # right stick up: forward
    assert out.cartesian
    x, z, pitch = mapper.kinematics.fk(q[:3])
    assert x - start[0] == pytest.approx(0.15, abs=0.01)     # cartesian_speed for one second
    assert z == pytest.approx(start[1], abs=1e-4)
    assert pitch == pytest.approx(start[2], abs=1e-4)

    q, _ = follow(mapper, pad(lb=1, down=1), 0.5, q)         # D-pad down: lower
    x2, z2, pitch2 = mapper.kinematics.fk(q[:3])
    assert z2 - z == pytest.approx(-0.075, abs=0.01)
    assert x2 == pytest.approx(x, abs=1e-4)

    q, _ = follow(mapper, pad(lb=1, left=1), 0.5, q)         # D-pad left: pitch down, tool point stays
    x3, z3, pitch3 = mapper.kinematics.fk(q[:3])
    assert pitch3 - pitch2 == pytest.approx(-0.4, abs=0.02)
    assert (x3, z3) == pytest.approx((x2, z2), abs=1e-4)

    q, _ = follow(mapper, pad(axes=(0, 0, 1, 0), lb=1), 0.5, q)      # right stick right: roll only
    assert q[3] > 0.2
    assert mapper.kinematics.fk(q[:3]) == pytest.approx((x3, z3, pitch3), abs=1e-4)


def test_cartesian_mode_stops_at_reach_and_joint_limits():
    mapper = make_mapper()
    q = np.array([0.5, 0.0, -0.5, 0.0], np.float32)
    mapper.step(pad(x=1), active_state(q), 0.02)
    q, _ = follow(mapper, pad(axes=(0, 0, 0, -1), lb=1), 20.0, q)    # forward for far longer than the arm is long
    assert np.all(q[:3] >= mapper.info.q_min[:3] - 1e-5) and np.all(q[:3] <= mapper.info.q_max[:3] + 1e-5)
    assert mapper.kinematics.fk(q[:3])[0] < 0.25 + 0.22 + 0.1308
    settled = q.copy()
    q, _ = follow(mapper, pad(axes=(0, 0, 0, -1), lb=1), 1.0, q)     # still pushing: nothing moves, nothing jumps
    assert q[:3] == pytest.approx(settled[:3], abs=1e-3)
    q, _ = follow(mapper, pad(axes=(0, 0, 0, 1), lb=1), 1.0, q)      # and it comes back
    assert mapper.kinematics.fk(q[:3])[0] < mapper.kinematics.fk(settled[:3])[0] - 0.1


def test_cartesian_mode_needs_arm_geometry_and_the_deadman():
    from test_teleop import make_info

    plain = TeleopMapper(make_info())
    assert not plain.step(pad(x=1), active_state(), 0.02).cartesian   # no [arm] section: stays in joint mode
    mapper = make_mapper()
    q = np.array([0.5, 0.0, -0.5, 0.0], np.float32)
    mapper.step(pad(x=1), active_state(q), 0.02)
    moved, _ = follow(mapper, pad(axes=(0, 0, 0, -1)), 1.0, q)        # no deadman
    assert moved == pytest.approx(q)


def so101():
    """r1's SO-101 as its configuration has it: joints that count the other way, an arm that turns, a gripper."""
    from obot.config import tomllib  # (tomli, before Python 3.11)

    path = CONFIG.parent / "obot1_so101.toml"
    joints = [j for j in tomllib.loads(path.read_text())["joint"]]
    n = len(joints)
    info = RobotInfo(
        name="r1", num_joints=n, period_s=0.001, joint_names=tuple(j["name"] for j in joints),
        q_min=np.array([j.get("q_min", 0) for j in joints], np.float32),
        q_max=np.array([j.get("q_max", 0) for j in joints], np.float32),
        qd_max=np.array([j["qd_max"] for j in joints], np.float32), tau_max=np.ones(n, np.float32),
        continuous=np.array([j.get("continuous", False) for j in joints]), left_wheel=0, right_wheel=1,
        wheel_radius=0.125, track_width=0.38)
    tools = load(str(path))
    return TeleopMapper(info, tools.teleop, arm=tools.arm), info


def test_the_so101_geometry_is_its_urdfs():
    """Where the finger tips are from the shoulder joint, against numbers from the full model."""
    mapper, _ = so101()
    for q, x, z in (((0.5, 0.3, 0.4), 0.2266, -0.1591), ((-1.0, 1.2, 0.9), 0.1188, -0.0828)):
        assert mapper.kinematics.fk(q)[:2] == pytest.approx((x, z), abs=2e-4)
        assert mapper.kinematics.ik(*mapper.kinematics.fk(q), near=q) == pytest.approx(q, abs=1e-6)


def test_moving_the_so101s_hand():
    """Along the robot's X and Y, with the fingers' direction kept, and the gripper; roll and pitch after RB."""
    mapper, info = so101()
    q = np.array([0, 0, -0.3, 0.6, 0.4, 0.52, 0, 0.4], np.float32)      # pointing down, ahead and to the left
    pan, plane, roll, gripper = 2, [3, 4, 5], 6, 7

    def hand():
        """x, y (from the axis the arm turns about), z, pitch, and where the fingers close."""
        out, z, pitch = mapper.kinematics.fk(q[plane])
        yaw = -q[pan]
        return np.array([(out + 0.0304) * np.cos(yaw), (out + 0.0304) * np.sin(yaw), z, pitch, yaw + q[roll]])

    def follow(p, seconds):
        for _ in range(round(seconds / 0.02)):
            out = mapper.step(p, active_state(q), 0.02)
            q[2:] = out.command["q"][2:8]
        return out

    mapper.step(pad(x=1), active_state(q), 0.02)
    start = hand()
    assert start[3] == pytest.approx(-np.pi / 2, abs=0.01) and start[1] > 0.05
    assert follow(pad(axes=(0, 0, 0, -1), lb=1), 0.2).sideways == "Y and gripper"          # up: forward, X
    assert hand() - start == pytest.approx([0.03, 0, 0, 0, 0], abs=2e-3)
    before = hand()
    follow(pad(axes=(0, 0, 1, 0), lb=1), 0.8)                                              # right: -Y
    assert hand() - before == pytest.approx([0, -0.12, 0, 0, 0], abs=2e-3)
    assert q[pan] > 0.1                                                                    # past straight ahead
    before = hand()
    follow(pad(axes=(0, 0, -1, 0), lb=1), 0.4)                                             # left: +Y
    assert hand() - before == pytest.approx([0, 0.06, 0, 0, 0], abs=2e-3)
    before, opened = hand(), q[gripper]
    follow(pad(lb=1, right=1), 0.2)
    assert q[gripper] > opened + 0.1 and hand() == pytest.approx(before, abs=1e-4)
    follow(pad(rb=1), 0.02)
    assert follow(pad(axes=(0, 0, 1, 0), lb=1), 0.2).sideways == "roll and pitch"
    assert (hand() - before)[:4] == pytest.approx([0, 0, 0, 0], abs=1e-3) and q[roll] > 0.1
    before = hand()
    follow(pad(lb=1, right=1), 0.2)
    assert (hand() - before)[3] > 0.1 and (hand() - before)[:3] == pytest.approx([0, 0, 0], abs=1e-3)


def test_the_so101s_hand_stops_at_its_limits_and_comes_back():
    mapper, info = so101()
    q = np.array([0, 0, 0, 0.6, 0.4, 0.52, 0, 0.4], np.float32)
    mapper.step(pad(x=1), active_state(q), 0.02)
    for axes in ((0, 0, 1, 0), (0, 0, 1, 1), (0, 0, -1, 0), (0, 0, -1, -1), (0, 0, 0, 1)):
        last = q.copy()
        for _ in range(400):
            q[2:] = mapper.step(pad(axes=axes, lb=1), active_state(q), 0.02).command["q"][2:8]
            assert np.all(q[2:] >= info.q_min[2:] - 1e-5) and np.all(q[2:] <= info.q_max[2:] + 1e-5)
            assert np.all(np.abs(q - last)[2:6] <= info.qd_max[2:6] * 0.02 + 1e-5)     # never faster than they are
            last = q.copy()
    out = q.copy()
    for _ in range(60):
        q[2:] = mapper.step(pad(axes=(0, 0, 0, -1), lb=1), active_state(q), 0.02).command["q"][2:8]
    assert np.abs(q - out).max() > 0.1


def test_the_so101_goes_home():
    """LB and A held: up, in, folded, with the gripper as it was; released it stops, and it goes on from there."""
    mapper, info = so101()
    q = np.array([0, 0, -0.5, 1.178, -0.464, 0.856, 0.3, -0.18], np.float32)      # at the floor, holding something
    home = np.array(list(mapper._shape.home[-1].values()))

    def follow(p, seconds):
        heights = []
        for _ in range(round(seconds / 0.02)):
            out, before = mapper.step(p, active_state(q), 0.02), q.copy()
            q[2:] = out.command["q"][2:8]
            assert np.all(np.abs(q - before)[2:] <= info.qd_max[2:] * 0.02 + 1e-5)
            heights.append(mapper.kinematics.fk(q[3:6])[1])
        return out, heights

    floor = mapper.kinematics.fk(q[3:6])[1]
    follow(pad(a=1), 0.5)                                                # without LB nothing moves
    assert q[3] == pytest.approx(1.178)
    out, heights = follow(pad(lb=1, a=1), 0.6)
    assert out.homing and q[2] == pytest.approx(-0.5)                    # straight up first: it does not turn yet
    assert heights[-1] > floor + 0.08
    out, heights = follow(pad(lb=1, a=1), 1.5)
    assert min(heights) > floor + 0.08
    stopped = q.copy()
    out, _ = follow(pad(lb=1), 0.5)
    assert not out.homing and q == pytest.approx(stopped)
    while np.abs(q[2:7] - home).max() > 1e-3:
        out, heights = follow(pad(lb=1, a=1), 0.02)
    assert out.homing.startswith("arm") and q[7] == pytest.approx(-0.18)
    follow(pad(lb=1, a=1), 0.8)
    assert q[2:7] == pytest.approx(home, abs=1e-3)                       # a moment to let go in
    for pause in (0.02, 0.5):                                            # held on, and let go and pressed again
        follow(pad(lb=1), pause)
        out, heights = follow(pad(lb=1, a=1), 1.0)
    out, heights = follow(pad(lb=1, a=1), 2.5)
    assert out.homing == "arm at its starting position" and q[7] == pytest.approx(-0.18)
    reach, z, pitch = mapper.kinematics.fk(q[3:6])
    # in the robot's middle (the arm stands 0.101 m to the right of it), pointing down, 0.10 m up
    assert (reach + 0.0304) * np.sin(-q[2]) == pytest.approx(0.101, abs=2e-3)
    assert pitch == pytest.approx(-np.pi / 2, abs=0.01) and 0.2375 + z == pytest.approx(0.10, abs=2e-3)
    follow(GamepadState(unheard=True), 1.0)                              # the page was not heard from for a while,
    out, _ = follow(pad(lb=1, a=1), 0.5)                                 # with the button held: not let go of
    assert out.homing == "arm at its starting position"
    follow(pad(lb=1), 0.1)
    out, _ = follow(pad(lb=1, a=1), 0.5)                                 # let go and pressed: home again
    assert out.homing == "arm going home"


def test_the_arm_goes_out_at_once_when_it_is_limp_at_home():
    mapper, _ = so101()
    q = np.array([0, 0, -0.23, -1.79, 1.185, 1.408, 0.017, 0.1], np.float32)    # as r1's lay on 2026-12-16
    out = mapper.step(pad(lb=1, a=1), active_state(q), 0.02)
    assert out.homing == "arm going to its starting position"


def test_holding_the_arm_home_buttons_is_not_taken_for_a_lost_controller():
    from obot.teleop.mapper import InputWatch

    watch = InputWatch(5.0)
    for pressed, seconds in ((pad(lb=1, a=1), 12.0), (pad(lb=1, up=1), 4.0)):
        watch.filter(pad(), 0.0)
        watch.filter(pressed, 0.0)
        assert not watch.filter(pressed, seconds).neutral() and watch.filter(pressed, seconds + 4).neutral()
