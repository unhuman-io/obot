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

- joint: a[0:4] moves the joint target by up to DQ per policy step; a[4:8] sets each
  joint's stiffness kp on a log scale between KP_JOINT. Damping is kd = 2 zeta sqrt(kp I).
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
KP_JOINT = (0.3, 12.0)  # N m / rad
# Task space action scales.
DX = 0.008  # m per policy step (0.4 m/s)
DPITCH = 0.04  # rad per policy step
KX = (30.0, 1500.0)  # N / m
KPITCH = (0.2, 6.0)  # N m / rad
ZETA = 0.7
# Inertia each joint sees with the arm half stretched (kg m^2), for the damping only.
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
        self.target = self.arm.clamp_q(self.target + DQ * a[:4])
        self.kp = log_scale(a[4:8], *KP_JOINT)

    def command(self, q_meas) -> Command:
        """At the impedance rate."""
        return Command(self.target.copy(), np.zeros(4), self.kp.copy(), damping(self.kp), np.zeros(4))

    def target_obs(self, q_meas) -> np.ndarray:
        """The target as the policy sees it: in its own space, relative to now."""
        return self.target - q_meas


class TaskSpace:
    """Task space impedance at the finger tips (x, y, z, pitch)."""

    name = "task"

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
        x = self.x_target + np.array([DX, DX, DX, DPITCH]) * a[:4]
        # Not further than 2 cm (and 0.2 rad) from where the hand is: no windup against an
        # obstacle or out of reach.
        now = self.arm.fk(q_meas)
        x = now + np.clip(x - now, [-0.02] * 3 + [-0.2], [0.02] * 3 + [0.2])
        self.q_target = self.arm.ik(x, self.q_target)
        self.x_target = self.arm.fk(self.q_target)  # what is reachable
        self.kx = np.concatenate([log_scale(a[4:7], *KX), log_scale(a[7:8], *KPITCH)])

    def command(self, q_meas) -> Command:
        """The task-space spring's torque J^T K_x (x* - fk(q)) at the measured position (the
        full nonlinear error, not J dq: the joints may be far from q* on another branch
        while the hand is where it should be), as kp = diag(J^T K_x J) on q* plus a
        feed-forward for the rest. Between updates obot-rtd's kp (q* - q) then corrects
        for how far the joints have moved since."""
        q_meas = np.asarray(q_meas, float)
        J = self.arm.jacobian(q_meas)
        e = self.x_target - self.arm.fk(q_meas)
        # Keep a little stiffness on every joint toward q*: at a singularity J^T K J has a
        # null space where the joint would be free.
        k_null = 0.05
        tau_task = J.T @ (self.kx * e) + k_null * (self.q_target - q_meas)
        kp = np.einsum("ik,i,ik->k", J, self.kx, J) + k_null
        tau = tau_task - kp * (self.q_target - q_meas)
        return Command(self.q_target.copy(), np.zeros(4), kp, damping(kp), tau)

    def target_obs(self, q_meas) -> np.ndarray:
        return self.x_target - self.arm.fk(q_meas)


def make_space(name: str, arm: Arm):
    return {"joint": JointSpace, "task": TaskSpace}[name](arm)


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
