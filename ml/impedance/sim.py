"""r1's SO-101 in MuJoCo with the servos, their serial bus and obot-rtd's impedance as they
are on the robot, and a first task for a learned impedance policy.

The chain from a policy's action to a joint's torque, at the rates the robot has them:

    policy (POLICY_HZ)  ->  arm.py space (joint or task)  ->  Impedance command (IMPEDANCE_HZ)
    ->  obot-rtd: q follows the command at up to qd_max; goal = q_meas + clamp(kp (q - q_meas) + kd (qd - qd_meas) + tau, tau_max) / K_nominal
        (rt/src/actuator/obot_driver.cpp, servo_stiffness in the config)
    ->  the Feetech bus thread: every BUS_PERIOD the newest goal out, positions back after a latency
    ->  the STS3215's own loop: tau = clamp(K (goal - q) outside its dead band - D qd, torque limit)
    ->  MuJoCo (2 ms), with friction in each joint

Everything the policy observes comes back through the same bus: positions quantised to the
encoder's 4096 steps, velocities and currents with noise, all a little late. Per episode the
servo stiffness, dead band, friction, latency, payload and pushes on the hand are drawn at
random (DomainRandom), and a joint faster than 1.5 times its qd_max ends the episode, as it
faults obot-rtd. So a policy works on servos we have not measured precisely: see
docs/impedance_learning.md for what to measure on r1 to narrow these.

Task ("touch"): bring the finger tips to a goal, and in half the episodes press the floor
there with a given force and hold it. Pressing with a force needs compliance (a stiff
position controller against the floor either does not touch or saturates), and the policy
has no force sensor: only the servos' currents and how far the joints are from their goals.
"""

from __future__ import annotations

import copy
import sys
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lego"))
import arm as armlib  # noqa: E402

STALL = 2.94  # N m, STS3215 at 12 V
KT = 1.09  # N m / A, stall torque over stall current (2.7 A)
STEP = 2 * np.pi / 4096  # encoder step, rad
TIMESTEP = 0.002
SUBSTEPS = int(round(1 / (armlib.POLICY_HZ * TIMESTEP)))  # physics steps per policy step
IMP_EVERY = int(round(1 / (armlib.IMPEDANCE_HZ * TIMESTEP)))  # physics steps per impedance update
EPISODE_S = 3.0
JOINTS = armlib.ARM + armlib.HELD  # model actuator order is scene.ARM_JOINTS, the same

# What obot-rtd is configured with (servo_stiffness); the real servos differ (DomainRandom).
K_NOMINAL = np.array([100.0, 100.0, 100.0, 60.0, 30.0, 30.0])
TORQUE_LIMIT = 0.5  # of stall, as in the config


class _NoLibrary:
    """scene.build wants an LDraw library; with no pieces it is never asked."""


def arm_model(timestep: float = TIMESTEP) -> mujoco.MjModel:
    """r1 and its arm, no pieces or bins, the servos as plain torque motors (the servo loop
    is ours, in Servos)."""
    import scene

    model, _ = scene.build(scene.Options(pieces=0, bins=False, timestep=timestep, frictionloss=0.0), lib=_NoLibrary())
    for i in range(model.nu):
        model.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_gainprm[i, :] = 0
        model.actuator_gainprm[i, 0] = 1
        model.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_biasprm[i, :] = 0
        model.actuator_ctrlrange[i] = [-STALL, STALL]
        model.actuator_forcerange[i] = [-STALL, STALL]
    assert [model.actuator(i).name for i in range(model.nu)] == JOINTS
    return model


@dataclass
class DomainRandom:
    k_scale: tuple = (0.5, 1.6)  # true servo stiffness over K_NOMINAL
    d_servo: tuple = (0.02, 0.15)  # N m s / rad, the servo's own damping
    deadband: tuple = (0.0, 4 * STEP)  # rad
    friction: tuple = (0.01, 0.12)  # N m Coulomb in each joint (the shoulder's stiction)
    bus_period: tuple = (0.004, 0.007)  # s
    latency: tuple = (0.001, 0.006)  # s, status read to the daemon having it
    payload: tuple = (0.0, 0.03)  # kg in the hand
    push_force: float = 2.0  # N, on the wrist, now and then
    push_prob: float = 0.01  # per policy step
    qd_noise: float = 0.05  # rad/s
    current_noise: float = 0.03  # A


@cache
def _limits():
    """q_min, q_max, qd_max, tau_max of JOINTS in the robot's configuration."""
    joints = {j["name"]: j for j in tomllib.loads(armlib.CONFIG.read_text())["joint"]}
    return tuple(np.array([joints[n][k] for n in JOINTS], float) for k in ("q_min", "q_max", "qd_max", "tau_max"))


class Servos:
    """The six STS3215s, their bus thread and obot-rtd's goal shift, for one simulated arm."""

    def __init__(self, rng: np.random.Generator, dr: DomainRandom):
        n = len(JOINTS)
        u = lambda r, size=n: rng.uniform(*r, size=size)  # noqa: E731
        self.k = K_NOMINAL * u(dr.k_scale)
        self.d = u(dr.d_servo)
        self.deadband = u(dr.deadband)
        self.tau_lim = TORQUE_LIMIT * STALL * np.ones(n)
        self.bus_period = float(u(dr.bus_period, None))
        self.latency = float(u(dr.latency, None))
        self.dr = dr
        self.rng = rng
        self.goal = np.zeros(n)
        self.tau_out = np.zeros(n)
        self.next_bus = 0.0
        self.pending: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        self.meas_q = np.zeros(n)
        self.meas_qd = np.zeros(n)
        self.meas_i = np.zeros(n)
        self.q_min, self.q_max, self.qd_max, self.tau_max = _limits()
        self.tripped = False

    def reset(self, q: np.ndarray, t: float):
        self.goal = q.copy()
        self.meas_q = np.round(q / STEP) * STEP
        self.meas_qd[:] = 0
        self.meas_i[:] = 0
        self.pending.clear()
        self.next_bus = t
        self.q_set = q.copy()
        self.tripped = False
        n = len(q)
        self.command(q, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool))

    def command(self, q, qd, kp, kd, tau, impedance):
        """What the client writes, limited as runtime.cpp limits it."""
        self.cmd = (np.clip(q, self.q_min, self.q_max), np.clip(qd, -self.qd_max, self.qd_max), kp, kd,
                    np.clip(tau, -self.tau_max, self.tau_max), impedance)

    def daemon_goal(self):
        """obot_driver.cpp: Impedance through the servo's goal (Position for the held joints)."""
        _, qd, kp, kd, tau, impedance = self.cmd
        t = np.clip(kp * (self.q_set - self.meas_q) + kd * (qd - self.meas_qd) + tau, -self.tau_max, self.tau_max)
        return np.where(impedance, self.meas_q + t / K_NOMINAL, self.q_set)

    def step(self, t: float, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """One physics step at time t with true q, qd; returns the servo torques."""
        most = self.qd_max * TIMESTEP
        self.q_set = self.q_set + np.clip(self.cmd[0] - self.q_set, -most, most)
        self.tripped |= bool(np.any(np.abs(qd) > 1.5 * self.qd_max))
        if t >= self.next_bus:
            self.next_bus += self.bus_period
            self.goal = self.daemon_goal()
            qm = np.round(q / STEP) * STEP
            qdm = qd + self.rng.normal(0, self.dr.qd_noise, q.shape)
            im = self.tau_out / KT + self.rng.normal(0, self.dr.current_noise, q.shape)
            self.pending.append((t + self.latency, qm, qdm, im))
        while self.pending and self.pending[0][0] <= t:
            _, self.meas_q, self.meas_qd, self.meas_i = self.pending.pop(0)
        err = self.goal - q
        err = np.where(np.abs(err) <= self.deadband, 0.0, err - np.sign(err) * self.deadband)
        self.tau_out = np.clip(self.k * err - self.d * qd, -self.tau_lim, self.tau_lim)
        return self.tau_out


OBS_DIM = armlib.OBS_DIM


def closeness(d: float) -> float:
    """1 at the goal. The wide part leads there from across the workspace, the narrow one
    pays for the last millimetres (the narrow one alone is flat from 10 cm away: the first
    policies trained on it never found the goals on the floor)."""
    return float(0.5 * np.exp(-d / 0.1) + 0.5 * np.exp(-d / 0.01))


class TouchEnv:
    """One arm, the touch task. step() takes a policy action in [-1, 1]^8."""

    obs_dim, act_dim = armlib.OBS_DIM, armlib.ACTION_DIM

    def __init__(self, space: str = "joint", seed: int = 0, dr: DomainRandom | None = None, base_model=None):
        self.model = copy.deepcopy(base_model) if base_model is not None else arm_model()
        self.data = mujoco.MjData(self.model)
        self.arm = armlib.Arm.from_config()
        self.space = armlib.make_space(space, self.arm)
        self.dr = dr or DomainRandom()
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINTS])
        self.site = m.site("so101_gripper_frame").id
        self.hand = m.body("so101_gripper_link").id
        self.wrist = m.body("so101_wrist_link").id
        self.tip_bodies = {m.body("so101_gripper_link").id, m.body("so101_moving_jaw_link").id}
        self.floor = m.geom("floor").id
        self.base_mass = m.body_mass[self.hand]
        self.base_friction = m.dof_frictionloss.copy()
        # The task frame's origin in the world (arm.py's fk is relative to it).
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.origin = d.site_xpos[self.site] - np.r_[self.arm.fk(np.zeros(4))[:3]]
        self.floor_z = -self.origin[2]  # the floor in the task frame
        start = self._start_q()
        self.start = start
        self.impedance = np.array([True] * 4 + [False] * 2)
        self.held = np.array([0.0, 0.0])  # wrist roll, gripper (closed)
        self.prev_a = np.zeros(armlib.ACTION_DIM)
        self.steps = 0
        self.max_steps = int(EPISODE_S * armlib.POLICY_HZ)

    def _start_q(self):
        cfg = tomllib.loads(armlib.CONFIG.read_text())
        s = cfg["arm"]["start"]
        return np.array([s[n] for n in armlib.ARM])

    # --- episode --------------------------------------------------------------------

    def reset(self):
        m, d, r = self.model, self.data, self.rng
        mujoco.mj_resetData(m, d)
        self.servos = Servos(r, self.dr)
        m.dof_frictionloss[:] = self.base_friction
        m.dof_frictionloss[self.dadr] = r.uniform(*self.dr.friction, size=len(JOINTS))
        m.body_mass[self.hand] = self.base_mass + r.uniform(*self.dr.payload)
        q0 = self.arm.clamp_q(self.start + r.normal(0, 0.15, 4))
        d.qpos[self.qadr[:4]] = q0
        d.qpos[self.qadr[4:]] = self.held
        mujoco.mj_forward(m, d)
        self.servos.reset(d.qpos[self.qadr].copy(), d.time)
        self.space.reset(q0)
        # The goal: a reachable tip pose in front of and beside the robot, hand pointing down-ish.
        for _ in range(100):
            qg = np.array([r.uniform(-1.2, 0.4), r.uniform(-0.2, 0.9), r.uniform(-0.6, 0.9), r.uniform(0.3, 1.5)])
            g = self.arm.fk(qg)
            if g[2] > self.floor_z + 0.02 and -1.75 < g[3] < -0.6 and np.hypot(g[0], g[1]) > 0.12:
                break
        self.press = r.random() < 0.5
        self.force_goal = r.uniform(0.5, 3.0) if self.press else 0.0
        if self.press:
            g[2] = self.floor_z
        self.goal = g
        self.prev_a[:] = 0
        self.steps = 0
        self.push = np.zeros(3)
        self.push_left = 0
        return self.obs()

    def tip_force(self):
        """Normal force between the hand and the floor, and whether anything else of the arm
        touches the floor or the robot."""
        m, d = self.model, self.data
        f = 0.0
        bad = False
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            tip = b1 in self.tip_bodies or b2 in self.tip_bodies
            floor = c.geom1 == self.floor or c.geom2 == self.floor
            if tip and floor:
                mujoco.mj_contactForce(m, d, i, c6)
                f += c6[0]
            elif m.body_rootid[b1] == m.body_rootid[b2] or floor:
                bad = True
        return f, bad

    def obs(self):
        s = self.servos
        return armlib.observe(self.arm, self.space, s.meas_q[:4], s.meas_qd[:4], s.meas_i[:4], self.goal, self.press,
                              self.force_goal, self.prev_a)

    def step(self, a):
        m, d, s = self.model, self.data, self.servos
        a = np.clip(np.asarray(a, float), -1, 1)
        self.space.act(a, s.meas_q[:4])
        if self.push_left <= 0 and self.rng.random() < self.dr.push_prob:
            v = self.rng.normal(size=3)
            self.push = self.dr.push_force * v / np.linalg.norm(v)
            self.push_left = self.rng.integers(5, 15)
        force_sum, bad_steps, sat = 0.0, 0, 0.0
        for k in range(SUBSTEPS):
            if k % IMP_EVERY == 0:
                c = self.space.command(s.meas_q[:4])
                cq = np.r_[c.q, self.held]
                zero2 = np.zeros(2)
                s.command(cq, np.r_[c.qd, zero2], np.r_[c.kp, zero2], np.r_[c.kd, zero2], np.r_[c.tau, zero2], self.impedance)
            d.xfrc_applied[self.wrist, :3] = self.push if self.push_left > 0 else 0
            tau = s.step(d.time, d.qpos[self.qadr], d.qvel[self.dadr])
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            f, bad = self.tip_force()
            force_sum += f
            bad_steps += bad
            sat += float(np.mean(np.abs(tau[:4]) >= s.tau_lim[:4] * 0.99))
        self.push_left -= 1
        f = force_sum / SUBSTEPS
        x = d.site_xpos[self.site] - self.origin
        pitch = self.arm.fk(d.qpos[self.qadr[:4]])[3]
        if self.press:
            dxy = np.linalg.norm(x[:2] - self.goal[:2])
            dz = max(0.0, x[2] - self.floor_z - 0.005)
            r_pos = closeness(dxy + dz)
            r_force = 0.5 + 0.5 * np.exp(-abs(f - self.force_goal)) if f > 0.05 else 0.0
            r = r_pos + 2 * r_force * r_pos - 0.1 * max(0.0, f - self.force_goal - 1.0)
        else:
            r_pos = closeness(np.linalg.norm(x - self.goal[:3]))
            r = 2 * r_pos - 0.2 * f
        r += 0.1 * np.exp(-abs(pitch - self.goal[3]) / 0.2)
        r -= 0.05 * float(np.sum((a - self.prev_a) ** 2))
        r -= 0.5 * bad_steps / SUBSTEPS + 0.2 * sat / SUBSTEPS
        self.prev_a = a
        self.steps += 1
        done = self.steps >= self.max_steps
        bad = s.tripped or not np.all(np.isfinite(d.qpos))
        info = {"force": f, "dist": float(np.linalg.norm((x - self.goal[:3])[: 2 if self.press else 3])), "press": self.press,
                "force_goal": self.force_goal}
        if done or bad:
            info["log"] = {"press_m": info["dist"], "force_err_N": abs(f - self.force_goal)} if self.press else {"reach_m": info["dist"]}
        return self.obs(), float(r) - (10.0 if bad else 0.0), done or bad, info


class SweepEnv(TouchEnv):
    """Both jaw tips go down on the floor and slide along it, staying on it, while the gripper
    closes around a point: how a hand picks a thin thing up off a floor. The moving jaw swings
    on an arc, so the hand has to lean back by half a radian with the gripper open and come
    upright and forward as it closes. Wrist roll stays at 0 (the jaws open in the arm's plane).
    The floor's height and the joints' zeros are only known to a few mm / a degree."""

    obs_dim, act_dim = armlib.SWEEP_OBS_DIM, armlib.SWEEP_ACTION_DIM
    FLOOR_ERROR = 0.005  # m, either way
    ZERO_ERROR = 0.015  # rad, either way, each joint
    FLOOR_FRICTION = (0.35, 1.0)
    HOLD_S = 0.4  # after closing
    TIP_SIZE = 0.02  # m: a floor contact farther than this from a jaw's tip is not the tip's

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        m = self.model
        self.impedance = np.array([True] * 4 + [False, True])
        j = m.joint("gripper").id
        self.gripper = armlib.Gripper(max(m.jnt_range[j][0], -0.15), m.jnt_range[j][1])
        self.jaws = [self.hand, m.body("so101_moving_jaw_link").id]
        self.meas = np.array([0, 1, 2, 3, 5])  # arm and gripper among JOINTS
        self.prev_a = np.zeros(self.act_dim)

    def reset(self):
        m, d, r = self.model, self.data, self.rng
        mujoco.mj_resetData(m, d)
        self.servos = Servos(r, self.dr)
        m.dof_frictionloss[self.dadr] = r.uniform(*self.dr.friction, size=len(JOINTS))
        m.body_mass[self.hand] = self.base_mass + r.uniform(*self.dr.payload)
        m.geom_friction[self.floor, 0] = r.uniform(*self.FLOOR_FRICTION)
        self.true_floor = self.floor_z + r.uniform(-self.FLOOR_ERROR, self.FLOOR_ERROR)
        m.geom_pos[self.floor, 2] = self.true_floor - self.floor_z
        self.bias = np.r_[r.uniform(-self.ZERO_ERROR, self.ZERO_ERROR, 4), 0.0, r.uniform(-self.ZERO_ERROR, self.ZERO_ERROR)]
        pan, radius = r.uniform(-1.2, 0.4), r.uniform(0.17, 0.23)
        psi = self.arm.turn_sign * pan
        self.goal = armlib.SweepGoal(xy=radius * np.array([np.cos(psi), np.sin(psi)]), floor_z=self.floor_z, force=r.uniform(0.3, 1.5),
                                     q_open=r.uniform(0.4, 1.0), q_closed=0.0, t_down=1.0, t_close=r.uniform(0.8, 2.5))
        g = self.goal
        # Begins some centimetres above the goal, the hand down, the gripper open.
        above = np.r_[(radius - 0.04) * np.array([np.cos(psi), np.sin(psi)]), self.floor_z + r.uniform(0.04, 0.09), -1.7]
        q0 = self.arm.clamp_q(self.arm.ik(above, np.array([pan, 0.6, 0.4, 0.4]), iters=50) + r.normal(0, 0.05, 4))
        d.qpos[self.qadr] = np.r_[q0, 0.0, g.q_open]
        mujoco.mj_forward(m, d)
        self.servos.reset(d.qpos[self.qadr] + self.bias, d.time)
        self.space.reset(self.servos.meas_q[:4])
        self.gripper.reset(self.servos.meas_q[5])
        self.prev_a = np.zeros(self.act_dim)
        self.steps, self.push, self.push_left = 0, np.zeros(3), 0
        self.max_steps = int((g.t_down + g.t_close + self.HOLD_S) * armlib.POLICY_HZ)
        self.stats = []
        return self.obs()

    def jaw_forces(self):
        """Normal force on the floor of each jaw's tip, and whether anything else touches."""
        m, d = self.model, self.data
        f, bad, c6 = np.zeros(2), False, np.zeros(6)
        tips = None
        for i in range(d.ncon):
            c = d.contact[i]
            if self.floor not in (c.geom1, c.geom2):
                bad = True
                continue
            b = m.geom_bodyid[c.geom2 if c.geom1 == self.floor else c.geom1]
            if b not in self.jaws:
                bad = True
                continue
            if tips is None:
                tips = self.true_tips()
            k = self.jaws.index(b)
            if np.linalg.norm(c.pos[:2] - tips[k, :2] - self.origin[:2]) > self.TIP_SIZE:
                bad = True
            mujoco.mj_contactForce(m, d, i, c6)
            f[k] += c6[0]
        return f, bad

    def true_tips(self):
        q = self.data.qpos[self.qadr]
        return armlib.jaw_tips(self.arm, q[:4], q[5])

    def obs(self):
        s, t = self.servos, self.steps / armlib.POLICY_HZ
        i = self.meas
        return armlib.observe_sweep(self.arm, self.space, self.gripper, s.meas_q[i], s.meas_qd[i], s.meas_i[i], self.goal, t, self.prev_a)

    def step(self, a):
        m, d, s, g = self.model, self.data, self.servos, self.goal
        a = np.clip(np.asarray(a, float), -1, 1)
        self.space.act(a[:8], s.meas_q[:4])
        self.gripper.act(a[8:])
        if self.push_left <= 0 and self.rng.random() < self.dr.push_prob:
            v = self.rng.normal(size=3)
            self.push = self.dr.push_force * v / np.linalg.norm(v)
            self.push_left = self.rng.integers(5, 15)
        f, bad_steps, sat = np.zeros(2), 0, 0.0
        for k in range(SUBSTEPS):
            if k % IMP_EVERY == 0:
                c, h = self.space.command(s.meas_q[:4]), self.gripper
                s.command(np.r_[c.q, 0.0, h.target], np.zeros(6), np.r_[c.kp, 0, h.kp], np.r_[c.kd, 0, h.kd], np.r_[c.tau, 0, 0],
                          self.impedance)
            d.xfrc_applied[self.wrist, :3] = self.push if self.push_left > 0 else 0
            d.ctrl[:] = s.step(d.time, d.qpos[self.qadr] + self.bias, d.qvel[self.dadr])
            mujoco.mj_step(m, d)
            fk, bad = self.jaw_forces()
            f += fk / SUBSTEPS
            bad_steps += bad
            sat += float(np.mean(np.abs(s.tau_out[:4]) >= s.tau_lim[:4] * 0.99))
        self.push_left -= 1
        self.steps += 1
        t = self.steps / armlib.POLICY_HZ
        tips = self.true_tips()
        mid = float(np.linalg.norm(tips[:, :2].mean(0) - g.xy))
        high = np.maximum(tips[:, 2] - self.true_floor - 0.002, 0)
        off = abs(d.qpos[self.qadr[5]] - g.gripper_at(t))
        on = f > 0.05
        # Touching at all earns half: with only the force to go by, policies hovered 1 mm up.
        press = np.where(on, 0.5 + 0.5 * np.exp(-np.abs(f - g.force)), 0.0)
        follow = np.exp(-off / 0.1)
        r = 0.5 * closeness(mid) + 0.25 * sum(0.5 * closeness(z) + 0.5 * np.exp(-z / 0.004) for z in high) + 0.5 * follow
        r += 0.4 * press.sum() + 1.5 * press.min() * follow
        r -= 0.1 * np.maximum(f - g.force - 1.0, 0).sum() + 0.05 * float(np.sum((a - self.prev_a) ** 2))
        r -= 0.5 * bad_steps / SUBSTEPS + 0.2 * sat / SUBSTEPS
        self.prev_a = a
        if g.closing(t):
            self.stats.append([on.all(), np.abs(f - g.force).mean(), mid, off, f.max()])
        broken = s.tripped or not np.all(np.isfinite(d.qpos))
        done = broken or self.steps >= self.max_steps
        info = {"force": f, "tips": tips, "fault": broken}
        if done:
            z = np.array(self.stats, float).reshape(-1, 5)
            info["log"] = {"both_down": z[:, 0].mean(), "force_err_N": z[:, 1].mean(), "peak_N": z[:, 4].max(), "middle_m": z[:, 2].mean(),
                           "grip_err": z[:, 3].mean()} if len(z) else {}
            info["log"]["fault"] = float(broken)
        return self.obs(), float(r) - (10.0 if broken else 0.0), done, info


class VecEnv:
    """N environments stepped one after another, each reset when its episode ends."""

    def __init__(self, n: int, space: str, seed: int = 0, dr: DomainRandom | None = None, task: str = "touch"):
        base = arm_model()
        self.envs = [TASKS[task](space, seed + i, dr, base) for i in range(n)]

    def reset(self):
        return np.stack([e.reset() for e in self.envs])

    def step(self, actions):
        obs, rew, done, infos = [], [], [], []
        for e, a in zip(self.envs, actions, strict=True):
            o, r, dn, info = e.step(a)
            if dn:
                info["final_obs"] = o
                o = e.reset()
            obs.append(o)
            rew.append(r)
            done.append(dn)
            infos.append(info)
        return np.stack(obs), np.array(rew, np.float32), np.array(done), infos


TASKS = {"touch": TouchEnv, "sweep": SweepEnv}
