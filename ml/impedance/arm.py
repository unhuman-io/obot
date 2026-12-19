"""The SO-101's four pitching and turning joints as the policy sees them, and the two ways a
policy's action becomes the joint impedance commands obot-rtd follows.

Used by both the simulator (env.py) and the runner on the robot (run_policy.py), so that the
policy is trained on exactly what it will be given: no MuJoCo here, only numpy and the
robot's configuration file.

Joints (ARM): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex. Wrist roll and the gripper
are held in Position mode at targets of their own.

Task space is (x, y, z, pitch) of the finger tips: x forward, y left, z up, from the point
where the pan axis meets the height of the shoulder lift axis; pitch is the hand's
direction from forward towards up in the arm's plane (-pi/2: pointing straight down).
Four joints for four task coordinates: the Jacobian is square and, away from the
stretched-out and folded singularities, invertible.

Action spaces (each a vector in [-1, 1]^8, see ACTION_DIM):

- joint: a[0:4] moves the joint target by up to DQ per policy step (less where qd_max is lower); a[4:8] sets each
  joint's stiffness kp on a log scale between KP_JOINT. Damping is kd = 2 zeta sqrt(kp I).
- hand: as task, along the gripper's own axes instead of the robot's (HandSpace).
- task: a[0:4] moves the task target by up to DX (m) / DPITCH (rad) per policy step;
  a[4:8] sets the stiffness along x, y, z (KX, N/m) and pitch (KPITCH, N m/rad).
  The joint target is the inverse kinematics of the task target, the joint stiffness
  K_q = J^T K_x J. obot-rtd takes a diagonal kp per joint, so the diagonal goes as kp
  and the rest as a feed-forward torque, recomputed at the impedance rate
  (IMPEDANCE_HZ, faster than the policy) from the latest measured position.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config/obot1_so101.toml"

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
HELD = ["wrist_roll", "gripper"]  # Position mode, fixed targets
ACTION_DIM = 8

POLICY_HZ = 50.0
IMPEDANCE_HZ = 200.0  # the runner's own loop: task-space coupling, filters

# Joint space action scales.
DQ = 0.04  # rad per policy step at |a| = 1 (2 rad/s at 50 Hz)
# Not softer than it takes to move a joint against its friction (0.4 N m at r1's shoulder): on r1 a
# policy that could go softer let the arm stand still while the gripper closed (2026-12-17).
KP_JOINT = (4.0, 20.0)  # N m / rad
# Task space action scales.
DX = 0.008  # m per policy step (0.4 m/s)
DPITCH = 0.04  # rad per policy step
KX = (100.0, 400.0)  # N / m: the servos themselves give about 450 at 25 cm
LEASH = (0.05, 0.4)  # m, rad: how far the target may get from the hand (soft springs need it to beat friction)
KPITCH = (1.0, 6.0)  # N m / rad
ZETA = 0.7
# Inertia each joint sees with the arm half stretched (kg m^2), for the damping only.
# Torque to hold the arm up, N m: the moment of everything from each of the three pitching links on,
# as (along, across) pairs for upper arm, forearm and hand. Fitted to the MuJoCo model (to 0.003 N m,
# wrist roll at 0, any gripper opening); r1's shoulder sags at three poses in the same proportions.
GRAVITY = np.array([[0.0185, 0.5086], [-0.0016, 0.3901], [0.0118, 0.1359]])
INERTIA = np.array([0.012, 0.012, 0.004, 0.0008])
KD_MIN = 0.01


def log_scale(a, lo, hi):
    return np.exp(np.log(lo) + (np.clip(a, -1, 1) + 1) * 0.5 * (np.log(hi) - np.log(lo)))


@dataclass
class Arm:
    lengths: np.ndarray  # shoulder-elbow, elbow-wrist, wrist-finger tips
    zero: np.ndarray
    sign: float
    turn_sign: float
    turn_ahead: float
    q_min: np.ndarray  # ARM order
    q_max: np.ndarray
    tau_max: np.ndarray
    qd_max: np.ndarray

    @property
    def dq(self) -> np.ndarray:
        """How far a joint's target may move in a policy step: DQ, and no faster than obot-rtd
        lets it (qd_max)."""
        return np.minimum(DQ, self.qd_max / POLICY_HZ)

    @classmethod
    def from_config(cls, path: Path | str = CONFIG) -> Arm:
        cfg = tomllib.loads(Path(path).read_text())
        a = cfg["arm"]
        joints = {j["name"]: j for j in cfg["joint"]}
        assert a["joints"] == ARM[1:] and a["turn"] == ARM[0], "arm.py assumes the SO-101's planar3r layout"
        return cls(
            lengths=np.array(a["lengths"], float),
            zero=np.array(a["zero"], float),
            sign=float(a.get("sign", 1)),
            turn_sign=float(a.get("turn_sign", 1)),
            turn_ahead=float(a.get("turn_ahead", 0.0)),
            q_min=np.array([joints[n]["q_min"] for n in ARM], float),
            q_max=np.array([joints[n]["q_max"] for n in ARM], float),
            tau_max=np.array([joints[n].get("tau_max", 1.0) for n in ARM], float),
            qd_max=np.array([joints[n]["qd_max"] for n in ARM], float),
        )

    # --- kinematics -------------------------------------------------------------------

    def fk(self, q) -> np.ndarray:
        """(x, y, z, pitch) of the finger tips for ARM joint angles q (..., 4)."""
        q = np.asarray(q, float)
        total = np.cumsum(self.sign * q[..., 1:4], axis=-1)
        ang = self.zero + total
        r = self.turn_ahead + np.sum(self.lengths * np.cos(ang), axis=-1)
        z = np.sum(self.lengths * np.sin(ang), axis=-1)
        psi = self.turn_sign * q[..., 0]
        return np.stack([r * np.cos(psi), r * np.sin(psi), z, ang[..., 2]], axis=-1)

    def jacobian(self, q) -> np.ndarray:
        """d(x, y, z, pitch) / dq, 4 x 4, analytic."""
        q = np.asarray(q, float)
        total = np.cumsum(self.sign * q[1:4])
        ang = self.zero + total
        c, s = np.cos(ang), np.sin(ang)
        r = self.turn_ahead + np.sum(self.lengths * c)
        psi = self.turn_sign * q[0]
        cp, sp = math.cos(psi), math.sin(psi)
        J = np.zeros((4, 4))
        # pan
        J[0, 0] = -r * sp * self.turn_sign
        J[1, 0] = r * cp * self.turn_sign
        # joint k (1..3) moves links k-1.. : dr/dq_k = -sign * sum_{i>=k-1} l_i sin(ang_i)
        for k in range(1, 4):
            dr = -self.sign * np.sum(self.lengths[k - 1:] * s[k - 1:])
            dz = self.sign * np.sum(self.lengths[k - 1:] * c[k - 1:])
            J[0, k] = dr * cp
            J[1, k] = dr * sp
            J[2, k] = dz
            J[3, k] = self.sign
        return J

    def gravity(self, q) -> np.ndarray:
        """The torques that hold the arm up at q (the pan's is 0): every command carries them, so
        that a soft spring does not sag and the stiffness is left for what the hand meets."""
        ang = self.zero + np.cumsum(self.sign * np.asarray(q, float)[1:4])
        m = self.sign * (GRAVITY[:, 1] * np.cos(ang) - GRAVITY[:, 0] * np.sin(ang))
        return np.r_[0.0, np.cumsum(m[::-1])[::-1]]

    def ik_exact(self, x, q_near) -> np.ndarray | None:
        """Closed form (as obot.kinematics.Planar3R): of the elbow's two ways, the one in
        the limits nearest q_near; None if out of reach or out of the limits."""
        x = np.asarray(x, float)
        pan = math.atan2(x[1], x[0]) / self.turn_sign
        r = math.hypot(x[0], x[1]) - self.turn_ahead
        l1, l2, l3 = self.lengths
        wx, wz = r - l3 * math.cos(x[3]), x[2] - l3 * math.sin(x[3])
        c = (wx * wx + wz * wz - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        if abs(c) > 1:
            return None
        best = None
        for bend in (math.acos(c), -math.acos(c)):
            a1 = math.atan2(wz, wx) - math.atan2(l2 * math.sin(bend), l1 + l2 * math.cos(bend))
            q, total = [pan], 0.0
            for angle, zero in zip((a1, a1 + bend, x[3]), self.zero, strict=True):
                qi = self.sign * ((angle - zero - total + math.pi) % (2 * math.pi) - math.pi)
                q.append(qi)
                total += self.sign * qi
            q = np.array(q)
            if np.any(q < self.q_min) or np.any(q > self.q_max):
                continue
            cost = float(np.sum((q - q_near) ** 2))
            if best is None or cost < best[0]:
                best = (cost, q)
        return None if best is None else best[1]

    def ik(self, x, q_near, iters: int = 8) -> np.ndarray:
        """ARM joint angles reaching task pose x: closed form if it can, otherwise damped
        Newton steps from q_near toward the nearest reachable pose (the target moves a
        little each step, so a few iterations from the last answer suffice). Clamped to
        the joint limits."""
        q = self.ik_exact(x, np.asarray(q_near, float))
        if q is not None:
            return q
        q = np.array(q_near, float)
        x = np.asarray(x, float)
        for _ in range(iters):
            e = x - self.fk(q)
            if np.max(np.abs(e)) < 1e-6:
                break
            J = self.jacobian(q)
            W = np.diag([1, 1, 1, 0.05])  # metres matter more than radians
            JW = J.T @ W
            dq = np.linalg.solve(JW @ J + 1e-6 * np.eye(4), JW @ e)
            q = np.clip(q + dq, self.q_min, self.q_max)
        return q

    # --- actions to impedance ---------------------------------------------------------

    def clamp_q(self, q):
        return np.clip(q, self.q_min, self.q_max)


def damping(kp: np.ndarray) -> np.ndarray:
    return np.maximum(2 * ZETA * np.sqrt(kp * INERTIA), KD_MIN)


@dataclass
class Command:
    """What goes to obot-rtd for the ARM joints, Impedance mode."""

    q: np.ndarray
    qd: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray


class JointSpace:
    """Joint space impedance: the target and stiffness are the policy's, per joint."""

    name = "joint"

    def __init__(self, arm: Arm):
        self.arm = arm
        self.target = np.zeros(4)
        self.kp = np.full(4, KP_JOINT[0])

    def reset(self, q_meas):
        self.target = self.arm.clamp_q(np.asarray(q_meas, float).copy())
        self.kp = np.full(4, math.sqrt(KP_JOINT[0] * KP_JOINT[1]))

    def act(self, a, q_meas):
        """At the policy rate."""
        a = np.clip(a, -1, 1)
        self.target = self.arm.clamp_q(self.target + self.arm.dq * a[:4])
        self.kp = log_scale(a[4:8], *KP_JOINT)

    def command(self, q_meas) -> Command:
        """At the impedance rate."""
        return Command(self.target.copy(), np.zeros(4), self.kp.copy(), damping(self.kp), self.arm.gravity(q_meas))

    def target_obs(self, q_meas) -> np.ndarray:
        """The target as the policy sees it: in its own space, relative to now."""
        return self.target - q_meas


class TaskSpace:
    """Task space impedance at the finger tips (x, y, z, pitch), along the robot's axes."""

    name = "task"

    def frame(self, q) -> np.ndarray:
        """The axes the moves and stiffnesses are along, as columns in the robot's frame."""
        return np.eye(3)

    def turned(self, q, J, e):
        """The Jacobian's rows and a pose error along those axes."""
        R = self.frame(q)
        return np.vstack([R.T @ J[:3], J[3:]]), np.r_[R.T @ e[:3], e[3]]

    def __init__(self, arm: Arm):
        self.arm = arm
        self.x_target = np.zeros(4)
        self.q_target = np.zeros(4)
        self.kx = np.array([KX[0]] * 3 + [KPITCH[0]])

    def reset(self, q_meas):
        q = self.arm.clamp_q(np.asarray(q_meas, float))
        self.q_target = q.copy()
        self.x_target = self.arm.fk(q)
        self.kx = np.array([math.sqrt(KX[0] * KX[1])] * 3 + [math.sqrt(KPITCH[0] * KPITCH[1])])

    def act(self, a, q_meas):
        a = np.clip(a, -1, 1)
        x = self.x_target + np.r_[self.frame(q_meas) @ (DX * a[:3]), DPITCH * a[3]]
        # Not further than LEASH from where the hand is: no windup against an
        # obstacle or out of reach.
        now = self.arm.fk(q_meas)
        x = now + np.clip(x - now, [-LEASH[0]] * 3 + [-LEASH[1]], [LEASH[0]] * 3 + [LEASH[1]])
        step = self.arm.ik(x, self.q_target) - self.q_target
        # No joint faster than it may go, and the others slowed with it: the hand keeps its direction.
        self.q_target = self.q_target + step / max(1.0, float(np.max(np.abs(step) / self.arm.dq)))
        self.x_target = self.arm.fk(self.q_target)  # what is reachable, and in this step
        self.kx = np.concatenate([log_scale(a[4:7], *KX), log_scale(a[7:8], *KPITCH)])

    def command(self, q_meas) -> Command:
        """The task-space spring's torque J^T K_x (x* - fk(q)) at the measured position (the
        full nonlinear error, not J dq: the joints may be far from q* on another branch
        while the hand is where it should be), as kp = diag(J^T K_x J) on q* plus a
        feed-forward for the rest. Between updates obot-rtd's kp (q* - q) then corrects
        for how far the joints have moved since."""
        q_meas = np.asarray(q_meas, float)
        J, e = self.turned(q_meas, self.arm.jacobian(q_meas), self.x_target - self.arm.fk(q_meas))
        # Keep a little stiffness on every joint toward q*: at a singularity J^T K J has a
        # null space where the joint would be free.
        k_null = 0.05
        tau_task = J.T @ (self.kx * e) + k_null * (self.q_target - q_meas)
        kp = np.einsum("ik,i,ik->k", J, self.kx, J) + k_null
        tau = tau_task - kp * (self.q_target - q_meas) + self.arm.gravity(q_meas)
        return Command(self.q_target.copy(), np.zeros(4), kp, damping(kp), tau)

    def target_obs(self, q_meas) -> np.ndarray:
        q_meas = np.asarray(q_meas, float)
        return self.turned(q_meas, np.zeros((4, 4)), self.x_target - self.arm.fk(q_meas))[1]


def hand_frame(arm: Arm, q) -> np.ndarray:
    """The gripper's own axes as columns in the robot's frame: along the way the hand points,
    out the way the moving jaw opens (the two jaw_tips is laid out in), and across the jaws."""
    psi = arm.turn_sign * q[0]
    phi = arm.fk(q)[3] + HAND_LEAN
    c, s, cp, sp = math.cos(phi), math.sin(phi), math.cos(psi), math.sin(psi)
    return np.array([[c * cp, -s * cp, sp], [c * sp, -s * sp, -cp], [s, c, 0.0]])


class HandSpace(TaskSpace):
    """Task space impedance at the finger tips along the gripper's axes: a[0:3] moves the target
    along the hand, the way the jaws open, and across them; a[4:7] is the stiffness along each.
    With the hand down on a floor that is soft or stiff into the floor, along the slide of the
    jaws, and sideways, wherever the arm is turned to."""

    name = "hand"

    def frame(self, q) -> np.ndarray:
        return hand_frame(self.arm, np.asarray(q, float))


def make_space(name: str, arm: Arm):
    return {"joint": JointSpace, "task": TaskSpace, "hand": HandSpace}[name](arm)


OBS_DIM = 34


def observe(arm: Arm, space, q, qd, current, goal, press: bool, force_goal: float, prev_a) -> np.ndarray:
    """The policy's observation, from what obot-rtd reports for the ARM joints (q, qd, and
    its tau, which for these servos is their current in A), the goal (x, y, z, pitch in the
    task frame), whether to press and how hard (N), and the previous action."""
    q = np.asarray(q, float)
    x = arm.fk(q)
    return np.concatenate([
        q, qd, np.asarray(current, float) * 0.5,
        x[:3] / 0.3, x[3:],
        (goal[:3] - x[:3]) / 0.1, goal[3:] - x[3:],
        [float(press), force_goal / 3.0],
        space.target_obs(q) * np.array([10, 10, 10, 2.0]),
        prev_a,
    ]).astype(np.float32)


# --- the gripper, and the sweep task: both jaw tips sliding on the floor while it closes -------

GRIPPER = "gripper"
SWEEP_ACTION_DIM = ACTION_DIM + 2  # and the gripper's target and stiffness
SWEEP_OBS_DIM = 44
KP_GRIPPER = (1.0, 8.0)  # N m / rad
# N, each tip. The shoulder's friction alone is 1.6 N at the tips: lighter than that they touch or not
# by chance, and no policy carried from one simulator to another.
SWEEP_FORCE = (1.5, 4.0)
SWEEP_TIME = (1.5, 3.5)  # s to shut in: the servos' damping makes less than that a struggle
GRIPPER_MIN = -0.23  # rad, r1's stop
SHUT = -0.2  # rad: r1's jaws meet here, the tips 2 mm apart by jaw_tips
GRIPPER_INERTIA = 0.004
# Where the jaws touch a floor, in the hand's plane (mm matter here; from the collision hulls of
# the URDF's jaws, test_arm.py checks them): along = the way the hand points, out = the way the
# moving jaw opens, which with the wrist roll at 0 and the hand down is away from the robot.
HAND_LEAN = 0.05  # rad: the hand's own axis over the wrist-to-finger-tips line that pitch is
FIXED_TIP = (0.006, 0.0)  # along, out from the finger tip frame, m
JAW_PIVOT = (-0.0747, 0.0281)
JAW_RADIUS = 0.083
JAW_ZERO = 0.12  # the moving tip is straight ahead of its pivot with the gripper at this angle
ROLL_AXIS = 0.0079  # m out from the finger tip frame: the line along the hand that the wrist roll turns about
ROLL = math.pi / 2  # rad either way: the jaws then shut along any line on the floor
LEVEL = 0.012  # m: how wide apart along the arm the tips have to be for a lean of the hand to level them


def in_hand(q_gripper: float, roll: float) -> np.ndarray:
    """(along, out, across) of the fixed and the moving jaw's tips (2, 3) in hand_frame's axes, from the
    finger tip frame. A positive roll turns the way the jaws open from out towards minus across, which
    with the hand down is counter-clockwise from above: they shut along the pan's bearing + roll."""
    b, c, s = q_gripper - JAW_ZERO, math.cos(roll), math.sin(roll)
    tips = (FIXED_TIP, (JAW_PIVOT[0] + JAW_RADIUS * math.cos(b), JAW_PIVOT[1] + JAW_RADIUS * math.sin(b)))
    return np.array([[a, ROLL_AXIS + (o - ROLL_AXIS) * c, -(o - ROLL_AXIS) * s] for a, o in tips])


def jaw_tips(arm: Arm, q, q_gripper: float, roll: float = 0.0) -> np.ndarray:
    """(x, y, z) of the fixed and the moving jaw's tips (2, 3), task frame."""
    x = arm.fk(q)
    psi = arm.turn_sign * q[0]
    c, s = math.cos(x[3] + HAND_LEAN), math.sin(x[3] + HAND_LEAN)
    along, out = np.array([c, s]), np.array([-s, c])  # radial, up
    tips = []
    for a, o, w in in_hand(q_gripper, roll):
        r, z = a * along + o * out
        tips.append([x[0] + r * math.cos(psi) + w * math.sin(psi), x[1] + r * math.sin(psi) - w * math.cos(psi), x[2] + z])
    return np.array(tips)


def sweep_pose(arm: Arm, xy, z: float, q_gripper: float, roll: float = 0.0) -> np.ndarray:
    """The hand's (x, y, z, pitch) that has the jaw tips' middle at xy and height z, and the two on one
    level as far as a lean in the arm's plane can do that: with the wrist rolled a quarter turn it
    cannot, and the moving tip is 7 mm up with the gripper at 0.6, 1 mm down at 0.3."""
    tips = in_hand(q_gripper, roll)
    along, out, _ = tips[1] - tips[0]
    lean = -math.pi / 2 + along * out / (out**2 + LEVEL**2)
    c, s = math.cos(lean), math.sin(lean)
    ma, mo, mw = tips.mean(0)
    ahead = math.sqrt(xy[0] ** 2 + xy[1] ** 2 - mw**2)  # the middle is mw to the right of the arm's plane
    r = ahead - (ma * c - mo * s)
    psi = math.atan2(xy[1], xy[0]) + math.atan2(mw, ahead)
    return np.array([r * math.cos(psi), r * math.sin(psi), z - (ma * s + mo * c), lean - HAND_LEAN])


@dataclass
class SweepGoal:
    """Put both tips on the floor with their middle at xy, then close the gripper from q_open
    to q_closed between t_down and t_down + t_close, each tip pressing with `force`."""

    xy: np.ndarray
    floor_z: float  # as far as is known
    force: float  # N, each tip
    q_open: float
    q_closed: float
    t_down: float
    t_close: float
    roll: float = 0.0  # rad, where the wrist roll is held

    def gripper_at(self, t: float) -> float:
        u = min(max((t - self.t_down) / self.t_close, 0.0), 1.0)
        return self.q_open + u * (self.q_closed - self.q_open)

    def closing(self, t: float) -> bool:
        return t >= self.t_down


class Gripper:
    """The gripper's impedance, beside either space: target and stiffness, as JointSpace."""

    def __init__(self, q_min: float, q_max: float):
        self.q_min, self.q_max = q_min, q_max
        self.reset(0.0)

    def reset(self, q_meas: float):
        self.target = float(np.clip(q_meas, self.q_min, self.q_max))
        self.kp = math.sqrt(KP_GRIPPER[0] * KP_GRIPPER[1])

    def act(self, a):
        self.target = float(np.clip(self.target + DQ * np.clip(a[0], -1, 1), self.q_min, self.q_max))
        self.kp = float(log_scale(a[1], *KP_GRIPPER))

    @property
    def kd(self) -> float:
        return 2 * ZETA * math.sqrt(self.kp * GRIPPER_INERTIA)


def observe_sweep(arm: Arm, space, gripper: Gripper, q, qd, current, goal: SweepGoal, t: float, prev_a) -> np.ndarray:
    """q, qd, current: the four ARM joints and then the gripper."""
    q = np.asarray(q, float)
    qa, qg = q[:4], q[4]
    x = arm.fk(qa)
    tips = jaw_tips(arm, qa, qg, goal.roll)
    ref = goal.gripper_at(t)
    return np.concatenate([
        qa, qd[:4], np.asarray(current[:4], float) * 0.5, [qg, qd[4], current[4] * 0.5],
        x[:3] / 0.3, x[3:],
        space.target_obs(qa) * np.array([10, 10, 10, 2.0]), [(gripper.target - qg) * 10],
        (goal.xy - tips[:, :2].mean(0)) / 0.05, (tips[:, 2] - goal.floor_z) / 0.02,
        [ref, (ref - qg) * 5, goal.force / 3.0, float(goal.closing(t))],
        prev_a,
        [math.sin(goal.roll), 1 - math.cos(goal.roll)],  # last, and 0 at 0: see train.grow
    ]).astype(np.float32)


# --- memory ---------------------------------------------------------------------------------

HISTORY_FRAMES, HISTORY_STRIDE = 12, 3  # 0.72 s at the policy rate


class History:
    """The last 0.72 s of what was measured and done, every third policy step, newest first,
    behind the observation. One moment does not tell where the floor is or how far off the
    joints' zeros are; how the arm answered over the last moments does. Until there is that much
    to look back on, the oldest frame is repeated."""

    def __init__(self):
        self.frames: list[np.ndarray] = []

    def reset(self):
        self.frames.clear()

    def add(self, q, qd, current, action) -> np.ndarray:
        """At every policy step, before the network runs. Returns the history's part of the input."""
        f = np.concatenate([q, np.asarray(qd) * 0.5, np.asarray(current) * 0.5, action]).astype(np.float32)
        self.frames.insert(0, f)
        del self.frames[HISTORY_FRAMES * HISTORY_STRIDE + 1:]
        last = len(self.frames) - 1
        return np.concatenate([self.frames[min((i + 1) * HISTORY_STRIDE, last)] for i in range(HISTORY_FRAMES)])


def with_history(obs_dim: int, joints: int, action_dim: int) -> int:
    return obs_dim + HISTORY_FRAMES * (3 * joints + action_dim)
