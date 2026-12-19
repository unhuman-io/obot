"""r1's SO-101 in MuJoCo with the servos, their serial bus and obot-rtd's impedance as they
are on the robot, and a first task for a learned impedance policy.

The chain from a policy's action to a joint's torque, at the rates the robot has them:

    policy (POLICY_HZ)  ->  arm.py space (joint or task)  ->  Impedance command (IMPEDANCE_HZ)
    ->  obot-rtd: q follows the command at up to qd_max; goal = q_meas + clamp(kp (q - q_meas) + kd (qd - qd_meas) + tau, tau_max) / K_nominal
        (rt/src/actuator/obot_driver.cpp, servo_stiffness in the config)
    ->  the Feetech bus thread: every BUS_PERIOD the newest goal out, positions back after a latency
    ->  the STS3215's own loop, 8 to 35 ms later: tau = clamp(K (goal - q) outside its dead band, torque limit) - D qd
    ->  MuJoCo (2 ms), with friction in each joint

Everything the policy observes comes back through the same bus: positions quantised to the
encoder's 4096 steps, speeds and currents in coarse steps, all a little late. Per episode the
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
# Measured on r1 on 2026-12-17 (servo_id.py, servo_fit.py): with these a joint driven by the recorded
# goals stays within 2 mrad rms of the real one, the shoulder lift within 6. JOINTS order.
K_SERVO = np.array([19.0, 28.0, 34.0, 28.0, 50.0, 10.0])  # N m / rad
D_SERVO = np.array([0.8, 0.9, 1.6, 1.4, 2.2, 0.5])  # N m s / rad
FRICTION = np.array([0.045, 0.40, 0.30, 0.13, 0.06, 0.025])  # N m, more where the gears carry more
# What a servo reports as its current is its supply's: no sign, about as the torque squared.
CURRENT = (0.063, 0.023)  # A for torque^2 and |torque|
CURRENT_STEP, SPEED_STEP = 0.0065, 50 * 2 * np.pi / 4096  # A, rad/s: what is reported comes in steps
STEP = 2 * np.pi / 4096  # encoder step, rad
TIMESTEP = 0.002
SUBSTEPS = int(round(1 / (armlib.POLICY_HZ * TIMESTEP)))  # physics steps per policy step
IMP_EVERY = int(round(1 / (armlib.IMPEDANCE_HZ * TIMESTEP)))  # physics steps per impedance update
EPISODE_S = 3.0
JOINTS = armlib.ARM + armlib.HELD  # model actuator order is scene.ARM_JOINTS, the same

# What obot-rtd is configured with (servo_stiffness, and kp_max); each servo differs (DomainRandom).
K_NOMINAL = K_SERVO
TORQUE_LIMIT = 0.5  # of stall, as in the config


class _NoLibrary:
    """scene.build wants an LDraw library; with no pieces it is never asked."""


def arm_model(timestep: float = TIMESTEP, plate: bool = False) -> mujoco.MjModel:
    """r1 and its arm, no pieces or bins, the servos as plain torque motors (the servo loop
    is ours, in Servos)."""
    import scene

    def add_plate(spec):
        b = spec.worldbody.add_body(name="plate", pos=[1, 1, 0.01])
        b.add_freejoint()
        b.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.008, 0.0016], density=600, friction=[0.35, 0.005, 0.0001],
                   condim=4, priority=2, rgba=[0.9, 0.2, 0.1, 1], **scene.PLASTIC)

    bins, scene._add_bins = scene._add_bins, add_plate  # where scene.py would add its bins
    try:
        model, _ = scene.build(scene.Options(pieces=0, bins=plate, timestep=timestep, frictionloss=0.0), lib=_NoLibrary())
    finally:
        scene._add_bins = bins
    for i in range(model.nu):
        model.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_gainprm[i, :] = 0
        model.actuator_gainprm[i, 0] = 1
        model.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_biasprm[i, :] = 0
        model.actuator_ctrlrange[i] = [-STALL, STALL]
        model.actuator_forcerange[i] = [-STALL, STALL]
    assert [model.actuator(i).name for i in range(model.nu)] == JOINTS
    # scene.py gives the jaws' contacts priority over what they touch, and makes them all but rigid, for
    # Lego pieces. Here it is the floor they touch, and the floor's friction and hardness that are to count
    # (until 2026-12-18 they did not: the jaws slid on every floor with a friction of 0.1).
    for i in range(model.ngeom):
        if model.geom_priority[i] and model.geom(i).name != "plate":
            model.geom_priority[i] = 0
            model.geom_solref[i] = [0.02, 1.0]
            model.geom_solimp[i] = [0.9, 0.95, 0.001, 0.5, 2.0]
    return model


@dataclass
class DomainRandom:
    k_scale: tuple = (0.75, 1.3)  # servo stiffness over K_SERVO
    d_scale: tuple = (0.6, 1.5)  # damping over D_SERVO
    deadband: tuple = (0.0, 0.004)  # rad
    friction_scale: tuple = (0.5, 1.6)  # Coulomb friction in each joint over FRICTION
    delay: tuple = (0.008, 0.035)  # s, from a goal on the bus to the servo acting on it
    bus_period: tuple = (0.004, 0.007)  # s
    latency: tuple = (0.001, 0.006)  # s, status read to the daemon having it
    payload: tuple = (0.0, 0.03)  # kg in the hand
    push_force: float = 2.0  # N, on the wrist, now and then
    push_prob: float = 0.01  # per policy step
    current_noise: float = 0.004  # A, and 15 % of the current
    current_scale: tuple = (0.75, 1.3)
    tau_scale: tuple = (0.7, 1.1)  # the servo's torque limit: supply voltage, heat
    backlash: tuple = (0.0, 0.01)  # rad of free play in each gearbox (the encoder is after it)
    armature: tuple = (0.01, 0.04)  # kg m2
    # The arm and the floor, against what arm.py and the URDF say. The policy does not see these.
    zero: float = 0.035  # rad, either way, each joint (r1's are known to 1 to 2 degrees)
    link: float = 0.002  # m, either way along each axis, where each link sits on the one before
    link_scale: float = 0.01  # and each link's length, either way
    link_angle: float = 0.009  # rad, either way: printed parts and screws
    mass: tuple = (0.8, 1.2)  # each link
    floor_height: float = 0.005  # m, either way
    floor_tilt: float = 0.017  # rad, either way, about x and y
    floor_friction: tuple = (0.15, 1.0)
    floor_time: tuple = (0.005, 0.02)  # s, contact time constant: hard floor to gym mat

    @classmethod
    def exact(cls) -> DomainRandom:
        """The robot as configured, nothing drawn."""
        return cls(k_scale=(1, 1), d_scale=(1, 1), deadband=(0, 0), friction_scale=(1, 1), delay=(0.02, 0.02), bus_period=(0.005, 0.005),
                   latency=(0.002, 0.002), payload=(0, 0), push_prob=0, current_noise=0, current_scale=(1, 1), tau_scale=(1, 1),
                   backlash=(0, 0), armature=(0.02, 0.02), zero=0, link=0, link_scale=0, link_angle=0, mass=(1, 1), floor_height=0,
                   floor_tilt=0, floor_friction=(0.6, 0.6), floor_time=(0.01, 0.01))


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
        self.d = D_SERVO * u(dr.d_scale)  # into the joint's own damping: see TouchEnv.draw
        self.deadband = u(dr.deadband)
        self.tau_lim = TORQUE_LIMIT * STALL * u(dr.tau_scale)
        self.per_tau = u(dr.current_scale)
        self.delay = float(u(dr.delay, None))
        self.backlash = u(dr.backlash)
        self.play = np.zeros(n)  # where in it the motor's side is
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
        self.sent = [(t, q.copy())]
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
        kp = np.minimum(kp, K_NOMINAL)  # kp_max
        t = np.clip(kp * (self.q_set - self.meas_q) + kd * (qd - self.meas_qd) + tau, -self.tau_max, self.tau_max)
        return np.where(impedance, self.meas_q + t / K_NOMINAL, self.q_set)

    def step(self, t: float, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """One physics step at time t with true q, qd; returns the servo torques."""
        most = self.qd_max * TIMESTEP
        self.q_set = self.q_set + np.clip(self.cmd[0] - self.q_set, -most, most)
        self.tripped |= bool(np.any(np.abs(qd) > 1.5 * self.qd_max))
        if t >= self.next_bus:
            self.next_bus += self.bus_period
            self.sent.append((t + self.delay, self.daemon_goal()))
            qm = np.round(q / STEP) * STEP
            qdm = np.round(qd / SPEED_STEP) * SPEED_STEP
            push = np.abs(self.tau_out - self.d * qd)
            im = self.per_tau * (CURRENT[0] * push**2 + CURRENT[1] * push)
            im += (self.dr.current_noise + (0.15 * im if self.dr.current_noise else 0)) * self.rng.normal(size=q.shape)
            im = np.round(np.abs(im) / CURRENT_STEP) * CURRENT_STEP
            self.pending.append((t + self.latency, qm, qdm, im))
        while self.pending and self.pending[0][0] <= t:
            _, self.meas_q, self.meas_qd, self.meas_i = self.pending.pop(0)
        while self.sent and self.sent[0][0] <= t:
            self.goal = self.sent.pop(0)[1]
        err = self.goal - q
        err = np.where(np.abs(err) <= self.deadband, 0.0, err - np.sign(err) * self.deadband)
        self.tau_out = np.clip(self.k * err, -self.tau_lim, self.tau_lim)
        # Through the gears: the motor crosses the free play (at about 4 rad/s) before it pushes.
        self.play = np.clip(self.play + np.sign(self.tau_out) * 4.0 * TIMESTEP, -self.backlash / 2, self.backlash / 2)
        return np.where(self.play * np.sign(self.tau_out) >= self.backlash / 2, self.tau_out, 0.0)




def closeness(d: float) -> float:
    """1 at the goal. The wide part leads there from across the workspace, the narrow one
    pays for the last millimetres (the narrow one alone is flat from 10 cm away: the first
    policies trained on it never found the goals on the floor)."""
    return float(0.5 * np.exp(-d / 0.1) + 0.5 * np.exp(-d / 0.01))


class TouchEnv:
    """One arm, the touch task. step() takes a policy action in [-1, 1]^8."""

    act_dim = armlib.ACTION_DIM
    obs_dim = armlib.with_history(armlib.OBS_DIM, 4, act_dim)
    priv_dim = 42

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
        self.links = np.array([m.joint(n).bodyid[0] for n in JOINTS])
        self.nominal = {k: getattr(m, k).copy() for k in ("body_pos", "body_quat", "body_mass", "body_inertia")}
        self.tip_geoms = np.flatnonzero(np.isin(m.geom_bodyid, list(self.tip_bodies)) & (m.geom_contype > 0))
        m.geom_friction[self.tip_geoms, 0] = 0.1  # the floor's counts (the larger of two)
        # The task frame's origin in the world (arm.py's fk is relative to it).
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.origin = d.site_xpos[self.site] - np.r_[self.arm.fk(np.zeros(4))[:3]]
        self.floor_z = -self.origin[2]  # the floor in the task frame
        # The jaws' tips (arm.jaw_tips), fixed to the bodies they are part of.
        self.jaws = [self.hand, m.body("so101_moving_jaw_link").id]
        self.tips_local = [d.xmat[b].reshape(3, 3).T @ (t + self.origin - d.xpos[b])
                           for b, t in zip(self.jaws, armlib.jaw_tips(self.arm, np.zeros(4), 0.0), strict=True)]
        start = self._start_q()
        self.start = start
        self.history = armlib.History()
        self.forces = np.zeros(2)  # on the floor, each jaw's tip, in the last policy step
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

    def draw(self):
        """This episode's robot and floor."""
        m, r, dr = self.model, self.rng, self.dr
        mujoco.mj_resetData(m, self.data)
        self.servos = Servos(r, dr)
        for k, v in self.nominal.items():
            getattr(m, k)[:] = v
        n = len(JOINTS)
        m.dof_frictionloss[self.dadr] = FRICTION * r.uniform(*dr.friction_scale, size=n)
        m.dof_damping[self.dadr] = self.servos.d  # here the integrator takes it implicitly
        m.dof_armature[self.dadr] = r.uniform(*dr.armature, size=n)
        scale = r.uniform(*dr.mass, size=n)
        m.body_mass[self.links] *= scale
        m.body_inertia[self.links] *= scale[:, None]
        m.body_mass[self.hand] += r.uniform(*dr.payload)
        m.body_pos[self.links] *= 1 + r.uniform(-dr.link_scale, dr.link_scale, size=(n, 1))
        m.body_pos[self.links] += r.uniform(-dr.link, dr.link, size=(n, 3))
        for b in self.links:
            dq, q = np.zeros(4), np.zeros(4)
            mujoco.mju_euler2Quat(dq, r.uniform(-dr.link_angle, dr.link_angle, size=3), "xyz")
            mujoco.mju_mulQuat(q, m.body_quat[b], dq)
            m.body_quat[b] = q
        # The floor tilts about the point below the pan axis.
        tilt = r.uniform(-dr.floor_tilt, dr.floor_tilt, size=2)
        self.floor_slope = np.array([-np.tan(tilt[1]), np.tan(tilt[0])])  # dz/dx, dz/dy, near enough
        self.floor_true = self.floor_z + r.uniform(-dr.floor_height, dr.floor_height)
        normal = np.array([-self.floor_slope[0], -self.floor_slope[1], 1.0])
        quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(quat, normal / np.linalg.norm(normal))
        m.geom_quat[self.floor] = quat
        m.geom_pos[self.floor] = [self.origin[0], self.origin[1], self.floor_true - self.floor_z]
        m.geom_friction[self.floor, 0] = r.uniform(*dr.floor_friction)
        hard = r.uniform(*dr.floor_time)
        m.geom_solref[np.r_[self.floor, self.tip_geoms], 0] = hard  # the two are averaged
        self.bias = r.uniform(-dr.zero, dr.zero, size=n)
        self.bias[4] = 0.0
        self.history.reset()
        self.forces = np.zeros(2)
        mujoco.mj_setConst(m, self.data)
        mujoco.mj_resetData(m, self.data)

    def floor_at(self, xy) -> float:
        """The floor's real height at a point, task frame."""
        return self.floor_true + float(self.floor_slope @ np.asarray(xy)[:2])

    def true_tips(self):
        """Where the jaws' tips really are, task frame."""
        d = self.data
        return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ t for b, t in zip(self.jaws, self.tips_local, strict=True)]) - self.origin

    def believed_q(self):
        """The joint angles as the robot has them (its zeros are off)."""
        return self.data.qpos[self.qadr] + self.bias

    def reset(self):
        m, d, r = self.model, self.data, self.rng
        self.draw()
        q0 = self.arm.clamp_q(self.start + r.normal(0, 0.15, 4))
        d.qpos[self.qadr[:4]] = q0
        d.qpos[self.qadr[4:]] = self.held
        mujoco.mj_forward(m, d)
        self.servos.reset(self.believed_q(), d.time)
        self.space.reset(self.servos.meas_q[:4])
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
        now = s.meas_q[:4], s.meas_qd[:4], s.meas_i[:4]
        return np.concatenate([armlib.observe(self.arm, self.space, *now, self.goal, self.press, self.force_goal, self.prev_a),
                               self.history.add(*now, self.prev_a)])

    def privileged(self) -> np.ndarray:
        """What only the simulation knows: for the critic while training, never for the policy."""
        s, d, m = self.servos, self.data, self.model
        tips = self.true_tips()
        high = np.array([t[2] - self.floor_at(t) for t in tips])
        return np.concatenate([
            high / 0.02, np.exp(-np.maximum(high, 0) / 0.003), self.forces / 3.0,
            d.qvel[self.dadr] * 0.5, self.bias / 0.03, np.log(s.k / K_NOMINAL), m.dof_frictionloss[self.dadr] * 10,
            (s.goal - s.meas_q) * 20, [(self.floor_true - self.floor_z) / 0.005], self.floor_slope / 0.02,
            [m.geom_friction[self.floor, 0], m.geom_solref[self.floor, 0] * 100, self.steps / self.max_steps],
        ]).astype(np.float32)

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
            tau = s.step(d.time, self.believed_q(), d.qvel[self.dadr])
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            f, bad = self.tip_force()
            force_sum += f
            bad_steps += bad
            sat += float(np.mean(np.abs(tau[:4]) >= s.tau_lim[:4] * 0.99))
        self.push_left -= 1
        f = force_sum / SUBSTEPS
        # Where the hand is in the plane and where it points is judged as the robot believes: it
        # cannot know better without a camera. What touches the floor is judged by the truth.
        x = self.arm.fk(self.believed_q()[:4])
        pitch, x = x[3], x[:3]
        if self.press:
            dxy = np.linalg.norm(x[:2] - self.goal[:2])
            tips = self.true_tips()
            self.forces[:] = f / 2
            dz = max(0.0, min(t[2] - self.floor_at(t) for t in tips) - 0.002)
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
    upright and forward as it closes. The wrist roll is held at some angle (arm.ROLL either way).
    Where the floor is and what the joints' zeros are it only knows roughly (DomainRandom)."""

    act_dim = armlib.SWEEP_ACTION_DIM
    obs_dim = armlib.with_history(armlib.SWEEP_OBS_DIM, 5, act_dim)
    HOLD_S = 0.4  # after closing
    RADIUS = (0.155, 0.24)  # m, the goal from the pan axis
    ROLL = armlib.ROLL  # rad either way; a test may set it to 0
    plate = -1  # PickEnv's
    TIP_SIZE = 0.02  # m: a floor contact farther than this from a jaw's tip is not the tip's

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        m = self.model
        self.impedance = np.array([True] * 4 + [False, True])
        j = m.joint("gripper").id
        m.jnt_range[j][0] = armlib.GRIPPER_MIN - 0.02  # the URDF stops short of r1's
        self.gripper = armlib.Gripper(armlib.GRIPPER_MIN, m.jnt_range[j][1])
        self.meas = np.array([0, 1, 2, 3, 5])  # arm and gripper among JOINTS
        self.prev_a = np.zeros(self.act_dim)

    def reset(self):
        m, d, r = self.model, self.data, self.rng
        self.draw()
        pan, radius = r.uniform(-1.2, 0.4), r.uniform(*self.RADIUS)
        roll = r.uniform(-self.ROLL, self.ROLL) * (r.random() > 0.15)
        psi = self.arm.turn_sign * pan
        self.goal = armlib.SweepGoal(xy=radius * np.array([np.cos(psi), np.sin(psi)]), floor_z=self.floor_z, force=r.uniform(*armlib.SWEEP_FORCE),
                                     # Less open the more it is rolled: no lean of the hand levels the tips then.
                                     q_open=0.4 + r.uniform(0, 0.6) * (0.3 + 0.7 * np.cos(roll) ** 2), q_closed=armlib.SHUT, t_down=1.0,
                                     t_close=r.uniform(*armlib.SWEEP_TIME), roll=roll)
        g = self.goal
        # Begins some centimetres above the goal, the hand down, the gripper open.
        above = armlib.sweep_pose(self.arm, g.xy, self.floor_z + r.uniform(0.035, 0.085), g.q_open, roll)
        near = np.arctan2(above[1], above[0]) / self.arm.turn_sign
        q0 = self.arm.clamp_q(self.arm.ik(above, np.array([near, 0.6, 0.4, 0.4]), iters=50) + r.normal(0, 0.05, 4))
        d.qpos[self.qadr] = np.r_[q0, roll, g.q_open]
        mujoco.mj_forward(m, d)
        self.servos.reset(self.believed_q(), d.time)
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
        self.grip = [False, False]  # each jaw on the plate, if there is one
        for i in range(d.ncon):
            c = d.contact[i]
            if self.plate in (c.geom1, c.geom2):
                b = m.geom_bodyid[c.geom2 if c.geom1 == self.plate else c.geom1]
                if b in self.jaws:
                    self.grip[self.jaws.index(b)] = True
                continue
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

    def obs(self):
        s, t = self.servos, self.steps / armlib.POLICY_HZ
        i = self.meas
        now = s.meas_q[i], s.meas_qd[i], s.meas_i[i]
        return np.concatenate([armlib.observe_sweep(self.arm, self.space, self.gripper, *now, self.goal, t, self.prev_a),
                               self.history.add(*now, self.prev_a)])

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
                s.command(np.r_[c.q, g.roll, h.target], np.zeros(6), np.r_[c.kp, 0, h.kp], np.r_[c.kd, 0, h.kd], np.r_[c.tau, 0, 0],
                          self.impedance)
            d.xfrc_applied[self.wrist, :3] = self.push if self.push_left > 0 else 0
            d.ctrl[:] = s.step(d.time, self.believed_q(), d.qvel[self.dadr])
            mujoco.mj_step(m, d)
            fk, bad = self.jaw_forces()
            f += fk / SUBSTEPS
            bad_steps += bad
            sat += float(np.mean(np.abs(s.tau_out[:4]) >= s.tau_lim[:4] * 0.99))
        self.push_left -= 1
        self.steps += 1
        t = self.steps / armlib.POLICY_HZ
        tips = self.true_tips()
        q = self.believed_q()  # for the middle, as in the touch task
        mid = float(np.linalg.norm(armlib.jaw_tips(self.arm, q[:4], q[5], g.roll)[:, :2].mean(0) - g.xy))
        high = np.array([max(x[2] - self.floor_at(x) - 0.002, 0) for x in tips])
        off = abs(q[5] - g.gripper_at(t))
        on = f > 0.05
        self.forces = f
        if all(self.grip):  # a plate between them: the jaws can shut no further and may leave the floor
            off, on, high, f = 0.0, np.array([True, True]), np.zeros(2), np.full(2, g.force)
        # Touching at all earns half: with only the force to go by, policies hovered 1 mm up.
        press = np.where(on, 0.5 + 0.5 * np.exp(-np.abs(f - g.force) / 2), 0.0)
        # Without the narrow part policies stayed on the floor and left the jaws 3 cm open.
        follow = 0.5 * np.exp(-off / 0.3) + 0.5 * np.exp(-off / 0.05)
        # Contact only counts in full around the point: paid for anywhere, one policy closed 8 cm away.
        there = np.exp(-mid / 0.03)
        r = 1.0 * closeness(mid) + 0.25 * sum(0.5 * closeness(z) + 0.5 * np.exp(-z / 0.004) for z in high) + 1.5 * follow
        r += there * (0.4 * press.sum() + 1.5 * press.min()) * follow
        if g.closing(t):  # a tip in the air: two policies hovered a millimetre up, one of them on r1
            r -= 0.5 * float((~on).sum())
        r -= 0.1 * np.maximum(f - g.force - 2.0, 0).sum() + 0.05 * float(np.sum((a - self.prev_a) ** 2))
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


class PickEnv(SweepEnv):
    """The sweep with a Lego plate lying where it closes, 3.2 mm thick, of many sizes, turned and off
    the middle. Once the jaws hold it, shutting and the floor count as done; when the time is up the
    hand goes up 5 cm, the jaws pressed together (lift(), the same for every policy), and the plate
    being up there too is most of the reward. The policy is not told of the plate: the same inputs
    as the sweep's, so that it can go on from one."""

    THICK = 0.0032
    ASIDE = 0.009  # m: the jaws' tips are this far left, seen along the way they open, of where arm.jaw_tips has them
    ALONG, ACROSS = (0.012, 0.032), (0.012, 0.032)  # m, along the jaws' way and across
    TURN, OFF = 0.3, 0.004  # rad either way, m (standard deviation)

    def __init__(self, space="joint", seed=0, dr=None, base_model=None):
        super().__init__(space, seed, dr, base_model if base_model is not None else arm_model(plate=True))
        m = self.model
        self.plate = m.geom("plate").id
        self.plate_body = m.body("plate").id
        j = m.body_jntadr[self.plate_body]
        self.plate_q, self.plate_v = m.jnt_qposadr[j], m.jnt_dofadr[j]

    def reset(self):
        m, d, r, g = self.model, self.data, self.rng, None
        super().reset()
        g = self.goal
        size = np.array([r.uniform(*self.ALONG), r.uniform(*self.ACROSS), self.THICK])
        m.geom_size[self.plate] = size / 2
        m.geom_rbound[self.plate] = np.linalg.norm(size) / 2
        m.geom_aabb[self.plate, 3:] = size / 2
        mass = 600 * np.prod(size)
        m.body_mass[self.plate_body] = mass
        m.body_inertia[self.plate_body] = mass / 12 * (np.sum(size**2) - size**2)
        mujoco.mj_setConst(m, mujoco.MjData(m))
        x = armlib.sweep_pose(self.arm, g.xy, self.floor_z, 0.2, g.roll)
        side = np.arctan2(x[1], x[0]) + g.roll  # the way the jaws open
        xy = g.xy + r.normal(0, self.OFF, 2) + self.ASIDE * np.array([-np.sin(side), np.cos(side)])
        a = (side + r.uniform(-self.TURN, self.TURN)) / 2
        d.qpos[self.plate_q:self.plate_q + 7] = [*(xy + self.origin[:2]), self.floor_at(xy) + self.origin[2] + self.THICK / 2 + 0.001,
                                                 np.cos(a), 0, 0, np.sin(a)]
        d.qvel[self.plate_v:self.plate_v + 6] = 0
        mujoco.mj_forward(m, d)
        self.history.reset()
        return self.obs()

    def lift(self, height=0.05, seconds=0.8):
        s, arm, m, d = self.servos, self.arm, self.model, self.data
        x0, q = arm.fk(s.meas_q[:4]), s.meas_q[:4].copy()
        kp = np.full(4, armlib.KP_JOINT[1])
        for k in range(int((seconds + 0.3) / TIMESTEP)):
            if k % IMP_EVERY == 0:
                q = arm.ik(x0 + np.array([0, 0, height * min(1, k * TIMESTEP / seconds), 0]), q)
                s.command(np.r_[q, self.goal.roll, armlib.GRIPPER_MIN], np.zeros(6), np.r_[kp, 0, armlib.KP_GRIPPER[1]], np.r_[armlib.damping(kp), 0, 0.2],
                          np.r_[arm.gravity(s.meas_q[:4]), 0, 0], self.impedance)
            d.ctrl[:] = s.step(d.time, self.believed_q(), d.qvel[self.dadr])
            mujoco.mj_step(m, d)

    def step(self, a):
        o, r, done, info = super().step(a)
        if all(self.grip):
            r += 1.0
        if done:
            got = False
            if not info["fault"]:
                self.lift()
                # Up in the air between the two jaws. (Not how far it rose in the lift: a sweep that had
                # it 1 to 2 cm up by then, held fast, counted as having lost it.)
                p = self.data.xpos[self.plate_body] - self.origin
                self.jaw_forces()
                got = all(self.grip) and p[2] - self.floor_at(p) > 0.015
            r += 60.0 * got
            info["log"]["picked"] = float(got)
        return o, r, done, info


class VecEnv:
    """N environments stepped one after another, each reset when its episode ends. What it
    hands out is the policy's observation followed by the critic's privileged one."""

    def __init__(self, n: int, space: str, seed: int = 0, dr: DomainRandom | None = None, task: str = "touch"):
        base = arm_model(plate=task == "pick")
        self.envs = [TASKS[task](space, seed + i, dr, base) for i in range(n)]

    def reset(self):
        return np.stack([np.r_[e.reset(), e.privileged()] for e in self.envs])

    def step(self, actions):
        obs, rew, done, infos = [], [], [], []
        for e, a in zip(self.envs, actions, strict=True):
            o, r, dn, info = e.step(a)
            if dn:
                o = e.reset()
            obs.append(np.r_[o, e.privileged()])
            rew.append(r)
            done.append(dn)
            infos.append(info)
        return np.stack(obs), np.array(rew, np.float32), np.array(done), infos


TASKS = {"touch": TouchEnv, "sweep": SweepEnv, "pick": PickEnv}
