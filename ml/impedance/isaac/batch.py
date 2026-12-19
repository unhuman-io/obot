"""arm.py and sim.py's servo model for thousands of arms at once, in torch, for Isaac Lab.

The same numbers and the same order of things as the numpy originals, which stay the
reference (the robot runs those): test_batch.py holds the two together. The first dimension
is always the environment. Nothing here knows about Isaac Lab.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm as ref  # noqa: E402


def log_scale(a, lo, hi):
    return torch.exp(math.log(lo) + (a.clamp(-1, 1) + 1) * 0.5 * (math.log(hi) - math.log(lo)))


class Arm:
    def __init__(self, a: ref.Arm, device):
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.lengths, self.zero, self.q_min, self.q_max, self.dq = t(a.lengths), t(a.zero), t(a.q_min), t(a.q_max), t(a.dq)
        self.sign, self.turn_sign, self.turn_ahead = a.sign, a.turn_sign, a.turn_ahead
        self.weight = t([1, 1, 1, 0.05])
        self.eye = torch.eye(4, device=device)
        self.weights = t(ref.GRAVITY)

    def fk(self, q):
        ang = self.zero + torch.cumsum(self.sign * q[:, 1:4], 1)
        r = self.turn_ahead + (self.lengths * torch.cos(ang)).sum(1)
        z = (self.lengths * torch.sin(ang)).sum(1)
        psi = self.turn_sign * q[:, 0]
        return torch.stack([r * torch.cos(psi), r * torch.sin(psi), z, ang[:, 2]], 1)

    def gravity(self, q):
        ang = self.zero + torch.cumsum(self.sign * q[:, 1:4], 1)
        m = self.sign * (self.weights[:, 1] * torch.cos(ang) - self.weights[:, 0] * torch.sin(ang))
        return torch.cat([torch.zeros_like(m[:, :1]), m.flip(1).cumsum(1).flip(1)], 1)

    def jacobian(self, q):
        ang = self.zero + torch.cumsum(self.sign * q[:, 1:4], 1)
        lc, ls = self.lengths * torch.cos(ang), self.lengths * torch.sin(ang)
        r = self.turn_ahead + lc.sum(1)
        psi = self.turn_sign * q[:, 0]
        cp, sp = torch.cos(psi), torch.sin(psi)
        J = torch.zeros(len(q), 4, 4, device=q.device)
        J[:, 0, 0], J[:, 1, 0] = -r * sp * self.turn_sign, r * cp * self.turn_sign
        for k in range(1, 4):
            dr, dz = -self.sign * ls[:, k - 1:].sum(1), self.sign * lc[:, k - 1:].sum(1)
            J[:, 0, k], J[:, 1, k], J[:, 2, k], J[:, 3, k] = dr * cp, dr * sp, dz, self.sign
        return J

    def ik(self, x, q_near, iters: int = 8):
        # Closed form, both ways of the elbow.
        l1, l2, l3 = self.lengths
        pan = torch.atan2(x[:, 1], x[:, 0]) / self.turn_sign
        r = torch.hypot(x[:, 0], x[:, 1]) - self.turn_ahead
        wx, wz = r - l3 * torch.cos(x[:, 3]), x[:, 2] - l3 * torch.sin(x[:, 3])
        c = (wx * wx + wz * wz - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        best = torch.full_like(c, math.inf)
        out = q_near.clone()
        for way in (1.0, -1.0):
            bend = way * torch.acos(c.clamp(-1, 1))
            a1 = torch.atan2(wz, wx) - torch.atan2(l2 * torch.sin(bend), l1 + l2 * torch.cos(bend))
            q, total = [pan], torch.zeros_like(pan)
            for angle, zero in zip((a1, a1 + bend, x[:, 3]), self.zero, strict=True):
                qi = self.sign * (torch.remainder(angle - zero - total + math.pi, 2 * math.pi) - math.pi)
                q.append(qi)
                total = total + self.sign * qi
            q = torch.stack(q, 1)
            ok = (c.abs() <= 1) & (q >= self.q_min).all(1) & (q <= self.q_max).all(1)
            cost = torch.where(ok, ((q - q_near) ** 2).sum(1), math.inf)
            take = cost < best
            out = torch.where(take[:, None], q, out)
            best = torch.minimum(cost, best)
        far = torch.isinf(best)
        # Otherwise damped Newton toward the nearest pose there is.
        q = q_near
        for _ in range(iters):
            J = self.jacobian(q)
            JW = J.transpose(1, 2) * self.weight
            dq = torch.linalg.solve(JW @ J + 1e-6 * self.eye, (JW @ (x - self.fk(q))[:, :, None]))[:, :, 0]
            q = torch.minimum(torch.maximum(q + dq, self.q_min), self.q_max)
        return torch.where(far[:, None], q, out)


class Space:
    """JointSpace, TaskSpace or HandSpace, and the gripper beside it."""

    def turned(self, q, J, e):
        """arm.TaskSpace.turned: the Jacobian's rows and a pose error along the space's axes."""
        if self.name != "hand":
            return J, e
        psi, phi = self.arm.turn_sign * q[:, 0], self.arm.fk(q)[:, 3] + ref.HAND_LEAN
        c, s, cp, sp, o = torch.cos(phi), torch.sin(phi), torch.cos(psi), torch.sin(psi), torch.zeros_like(phi)
        Rt = torch.stack([torch.stack([c * cp, c * sp, s], 1), torch.stack([-s * cp, -s * sp, c], 1), torch.stack([sp, -cp, o], 1)], 1)
        return torch.cat([Rt @ J[:, :3], J[:, 3:]], 1), torch.cat([(Rt @ e[:, :3, None])[:, :, 0], e[:, 3:]], 1)

    def moved(self, q, d):
        """A move along the space's axes, in the robot's."""
        if self.name != "hand":
            return d
        back = self.turned(q, torch.eye(4, device=q.device).expand(len(q), -1, -1), d)[0]  # R^T, and 1
        return (back.transpose(1, 2) @ d[:, :, None])[:, :, 0]

    def __init__(self, name: str, arm: Arm, n: int, device, gripper_range):
        self.name, self.arm = name, arm
        z = lambda *s: torch.zeros(n, *s, device=device)  # noqa: E731
        self.q_target, self.x_target, self.k = z(4), z(4), z(4)
        self.g_target, self.g_kp = z(), z()
        self.g_range = gripper_range
        self.inertia = torch.tensor(ref.INERTIA, dtype=torch.float32, device=device)
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.dx, self.leash = t([ref.DX] * 3 + [ref.DPITCH]), t([ref.LEASH[0]] * 3 + [ref.LEASH[1]])
        self.mid = t([math.sqrt(ref.KP_JOINT[0] * ref.KP_JOINT[1])] * 4) if name == "joint" else \
            t([math.sqrt(ref.KX[0] * ref.KX[1])] * 3 + [math.sqrt(ref.KPITCH[0] * ref.KPITCH[1])])

    def reset(self, ids, q, g):
        q = torch.minimum(torch.maximum(q, self.arm.q_min), self.arm.q_max)
        self.q_target[ids], self.x_target[ids], self.k[ids] = q, self.arm.fk(q), self.mid
        self.g_target[ids] = g.clamp(*self.g_range)
        self.g_kp[ids] = math.sqrt(ref.KP_GRIPPER[0] * ref.KP_GRIPPER[1])

    def act(self, a, q_meas):
        a = a.clamp(-1, 1)
        lo, hi = self.arm.q_min, self.arm.q_max
        if self.name == "joint":
            self.q_target = torch.minimum(torch.maximum(self.q_target + self.arm.dq * a[:, :4], lo), hi)
            self.k = log_scale(a[:, 4:8], *ref.KP_JOINT)
        else:
            now = self.arm.fk(q_meas)
            x = now + torch.minimum(torch.maximum(self.x_target + self.moved(q_meas, self.dx * a[:, :4]) - now, -self.leash), self.leash)
            step = self.arm.ik(x, self.q_target) - self.q_target
            self.q_target = self.q_target + step / (step.abs() / self.arm.dq).amax(1, keepdim=True).clamp(min=1.0)
            self.x_target = self.arm.fk(self.q_target)
            self.k = torch.cat([log_scale(a[:, 4:7], *ref.KX), log_scale(a[:, 7:8], *ref.KPITCH)], 1)
        self.g_target = (self.g_target + ref.DQ * a[:, 8]).clamp(*self.g_range)
        self.g_kp = log_scale(a[:, 9], *ref.KP_GRIPPER)

    def command(self, q_meas):
        """q, kp, kd, tau (n, 4) for the ARM joints, and the same for the gripper (n,)."""
        if self.name == "joint":
            kp, tau = self.k, self.arm.gravity(q_meas)
        else:
            J, e = self.turned(q_meas, self.arm.jacobian(q_meas), self.x_target - self.arm.fk(q_meas))
            off = self.q_target - q_meas
            kp = (J * J * self.k[:, :, None]).sum(1) + 0.05
            tau = (J * (self.k * e)[:, :, None]).sum(1) + 0.05 * off - kp * off + self.arm.gravity(q_meas)
        kd = (2 * ref.ZETA * torch.sqrt(kp * self.inertia)).clamp(min=ref.KD_MIN)
        g_kd = 2 * ref.ZETA * torch.sqrt(self.g_kp * ref.GRIPPER_INERTIA)
        return (self.q_target, kp, kd, tau), (self.g_target, self.g_kp, g_kd)

    def target_obs(self, q_meas):
        if self.name == "joint":
            return self.q_target - q_meas
        return self.turned(q_meas, torch.zeros(len(q_meas), 4, 4, device=q_meas.device), self.x_target - self.arm.fk(q_meas))[1]


def in_hand(qg, roll):
    """(n, 2, 3), as arm.in_hand."""
    b, c, s, up = qg - ref.JAW_ZERO, torch.cos(roll), torch.sin(roll), ref.ROLL_AXIS
    tips = ((torch.full_like(b, ref.FIXED_TIP[0]), torch.full_like(b, ref.FIXED_TIP[1])),
            (ref.JAW_PIVOT[0] + ref.JAW_RADIUS * torch.cos(b), ref.JAW_PIVOT[1] + ref.JAW_RADIUS * torch.sin(b)))
    return torch.stack([torch.stack([a, up + (o - up) * c, -(o - up) * s], 1) for a, o in tips], 1)


def sweep_pose(xy, z, qg, roll):
    """(n, 4), as arm.sweep_pose."""
    tips = in_hand(qg, roll)
    along, out, _ = (tips[:, 1] - tips[:, 0]).unbind(1)
    lean = -math.pi / 2 + along * out / (out**2 + ref.LEVEL**2)
    c, s = torch.cos(lean), torch.sin(lean)
    ma, mo, mw = tips.mean(1).unbind(1)
    ahead = torch.sqrt((xy**2).sum(1) - mw**2)
    r = ahead - (ma * c - mo * s)
    psi = torch.atan2(xy[:, 1], xy[:, 0]) + torch.atan2(mw, ahead)
    return torch.stack([r * torch.cos(psi), r * torch.sin(psi), z - (ma * s + mo * c), lean - ref.HAND_LEAN], 1)


def jaw_tips(arm: Arm, q, qg, roll=None):
    """(n, 2, 3), as arm.jaw_tips."""
    x = arm.fk(q)
    psi = arm.turn_sign * q[:, 0]
    c, s = torch.cos(x[:, 3] + ref.HAND_LEAN), torch.sin(x[:, 3] + ref.HAND_LEAN)
    a, o, w = in_hand(qg, torch.zeros_like(qg) if roll is None else roll).unbind(2)
    c, s, cp, sp = c[:, None], s[:, None], torch.cos(psi)[:, None], torch.sin(psi)[:, None]
    r, z = a * c - o * s, a * s + o * c
    return torch.stack([x[:, :1] + r * cp + w * sp, x[:, 1:2] + r * sp - w * cp, x[:, 2:3] + z], 2)


class SweepGoal:
    """arm.SweepGoal for every environment."""

    def __init__(self, n, floor_z, device):
        z = lambda *s: torch.zeros(n, *s, device=device)  # noqa: E731
        self.xy, self.force, self.q_open, self.q_closed, self.t_down, self.t_close, self.roll = z(2), z(), z(), z(), z(), z(), z()
        self.floor_z = floor_z

    def gripper_at(self, t):
        u = ((t - self.t_down) / self.t_close).clamp(0, 1)
        return self.q_open + u * (self.q_closed - self.q_open)

    def closing(self, t):
        return t >= self.t_down


def observe_sweep(arm: Arm, space: Space, q, qd, current, goal: SweepGoal, t, prev_a):
    """q, qd, current (n, 5): the ARM joints, then the gripper."""
    qa, qg = q[:, :4], q[:, 4:]
    x = arm.fk(qa)
    tips = jaw_tips(arm, qa, q[:, 4], goal.roll)
    want = goal.gripper_at(t)[:, None]
    return torch.cat([
        qa, qd[:, :4], current[:, :4] * 0.5, qg, qd[:, 4:], current[:, 4:] * 0.5,
        x[:, :3] / 0.3, x[:, 3:],
        space.target_obs(qa) * torch.tensor([10, 10, 10, 2.0], device=q.device), (space.g_target[:, None] - qg) * 10,
        (goal.xy - tips[:, :, :2].mean(1)) / 0.05, (tips[:, :, 2] - goal.floor_z) / 0.02,
        want, (want - qg) * 5, goal.force[:, None] / 3.0, goal.closing(t).float()[:, None],
        prev_a, torch.sin(goal.roll)[:, None], 1 - torch.cos(goal.roll)[:, None],
    ], 1)


class History:
    def __init__(self, n, joints, action_dim, device):
        self.keep = ref.HISTORY_FRAMES * ref.HISTORY_STRIDE + 1
        self.frames = torch.zeros(n, self.keep, 3 * joints + action_dim, device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.at = (torch.arange(ref.HISTORY_FRAMES, device=device) + 1) * ref.HISTORY_STRIDE

    def reset(self, ids):
        self.count[ids] = 0

    def add(self, q, qd, current, action):
        self.frames = torch.roll(self.frames, 1, 1)
        self.frames[:, 0] = torch.cat([q, qd * 0.5, current * 0.5, action], 1)
        self.count = (self.count + 1).clamp(max=self.keep)
        i = torch.minimum(self.at[None], self.count[:, None] - 1)
        return self.frames.gather(1, i[:, :, None].expand(-1, -1, self.frames.shape[2])).flatten(1)


class Servos:
    """sim.Servos for every environment: obot-rtd's limits and goal shift, the bus, the STS3215s.
    `dr` is a sim.DomainRandom, `sim` the module. The damping d is for the joint itself."""

    def __init__(self, n, dr, sim, device):
        self.n, self.dr, self.dt, self.step_rad, self.device, self.sim = n, dr, sim.TIMESTEP, sim.STEP, device, sim
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.q_min, self.q_max, self.qd_max, self.tau_max = (t(x) for x in sim._limits())
        self.k_nominal, self.k_servo, self.d_servo, self.base_lim = t(sim.K_NOMINAL), t(sim.K_SERVO), t(sim.D_SERVO), sim.STALL * sim.TORQUE_LIMIT
        j = len(sim.K_NOMINAL)
        z = lambda *s: torch.zeros(n, *s, device=device)  # noqa: E731
        self.k, self.d, self.deadband, self.tau_lim, self.per_tau, self.backlash, self.play = (z(j) for _ in range(7))
        self.bus_period, self.latency, self.next_bus, self.time = z(), z(), z(), z()
        # The goals on their way to the servos, by the physics step they get there at.
        self.way = int(round(dr.delay[1] / sim.TIMESTEP)) + 1
        self.sent, self.delay, self.now = z(self.way, j), torch.zeros(n, dtype=torch.long, device=device), 0
        self.goal, self.tau_out, self.q_set, self.meas_q, self.meas_qd, self.meas_i = (z(j) for _ in range(6))
        self.cmd = [z(j) for _ in range(5)]
        self.impedance = torch.zeros(n, j, dtype=torch.bool, device=device)
        # Two statuses can be under way at once (the latency can exceed the bus period).
        self.due = torch.full((n, 2), math.inf, device=device)
        self.under_way = z(2, 3, j)
        self.slot = torch.zeros(n, dtype=torch.long, device=device)
        self.tripped = torch.zeros(n, dtype=torch.bool, device=device)

    def draw(self, r, ids, j=None):
        size = (len(ids), j) if j else (len(ids),)
        return r[0] + (r[1] - r[0]) * torch.rand(size, device=self.device)

    def reset(self, ids, q):
        dr, j = self.dr, len(self.k_nominal)
        self.k[ids] = self.k_servo * self.draw(dr.k_scale, ids, j)
        self.d[ids] = self.d_servo * self.draw(dr.d_scale, ids, j)
        self.delay[ids] = torch.ceil(self.draw(dr.delay, ids) / self.dt - 1e-4).long()
        self.sent[ids] = q[:, None]
        self.deadband[ids] = self.draw(dr.deadband, ids, j)
        self.tau_lim[ids] = self.base_lim * self.draw(dr.tau_scale, ids, j)
        self.per_tau[ids] = self.draw(dr.current_scale, ids, j)
        self.backlash[ids] = self.draw(dr.backlash, ids, j)
        self.bus_period[ids] = self.draw(dr.bus_period, ids)
        self.latency[ids] = self.draw(dr.latency, ids)
        self.play[ids] = 0
        self.next_bus[ids] = self.time[ids] = 0
        self.goal[ids] = self.q_set[ids] = q
        self.meas_q[ids] = torch.round(q / self.step_rad) * self.step_rad
        self.meas_qd[ids] = self.meas_i[ids] = self.tau_out[ids] = 0
        self.due[ids] = math.inf
        self.slot[ids] = 0
        self.tripped[ids] = False
        self.cmd[0][ids] = q
        for c in self.cmd[1:]:
            c[ids] = 0
        self.impedance[ids] = False

    def command(self, q, qd, kp, kd, tau, impedance):
        clip = lambda x, m: torch.minimum(torch.maximum(x, -m), m)  # noqa: E731
        self.cmd = [torch.minimum(torch.maximum(q, self.q_min), self.q_max), clip(qd, self.qd_max), kp, kd, clip(tau, self.tau_max)]
        self.impedance = impedance.expand(self.n, -1).clone()

    def step(self, q, qd):
        """One physics step with the joints at q, qd (zero errors included); the torques."""
        clip = lambda x, m: torch.minimum(torch.maximum(x, -m), m)  # noqa: E731
        cq, cqd, kp, kd, ff = self.cmd
        self.q_set = self.q_set + clip(cq - self.q_set, self.qd_max * self.dt)
        self.tripped |= (qd.abs() > 1.5 * self.qd_max).any(1)
        bus = self.time >= self.next_bus - 1e-6
        kp = torch.minimum(kp, self.k_nominal)
        want = clip(kp * (self.q_set - self.meas_q) + kd * (cqd - self.meas_qd) + ff, self.tau_max)
        goal = torch.where(self.impedance, self.meas_q + want / self.k_nominal, self.q_set)
        b = bus[:, None]
        # From the step it arrives at on, until a newer one does.
        ahead = torch.remainder(torch.arange(self.way, device=q.device) - self.now, self.way)
        late = b & (ahead[None] >= self.delay[:, None])
        self.sent = torch.where(late[:, :, None], goal[:, None], self.sent)
        self.goal = self.sent[:, self.now % self.way].clone()
        # This place is the farthest ahead now: the newest goal there is.
        newest = torch.where(b, goal, self.sent[:, (self.now - 1) % self.way])
        self.sent[:, self.now % self.way] = newest
        self.now += 1
        self.next_bus = torch.where(bus, self.next_bus + self.bus_period, self.next_bus)
        s, noise = self.sim, self.dr.current_noise
        push = (self.tau_out - self.d * qd).abs()
        amp = self.per_tau * (s.CURRENT[0] * push**2 + s.CURRENT[1] * push)
        amp = amp + (noise + (0.15 * amp if noise else 0)) * torch.randn_like(q)
        sample = torch.stack([torch.round(q / self.step_rad) * self.step_rad, torch.round(qd / s.SPEED_STEP) * s.SPEED_STEP,
                              torch.round(amp.abs() / s.CURRENT_STEP) * s.CURRENT_STEP], 1)
        for k in range(2):
            into = bus & (self.slot == k)
            self.under_way[:, k] = torch.where(into[:, None, None], sample, self.under_way[:, k])
            self.due[:, k] = torch.where(into, self.time + self.latency, self.due[:, k])
        self.slot = torch.where(bus, 1 - self.slot, self.slot)
        # The older one first: it is the one the next status will overwrite, at `slot`.
        for older in (True, False):
            k = self.slot if older else 1 - self.slot
            due = self.due.gather(1, k[:, None])[:, 0]
            come = due <= self.time + 1e-6
            new = self.under_way.gather(1, k[:, None, None, None].expand(-1, 1, 3, q.shape[1]))[:, 0]
            self.meas_q = torch.where(come[:, None], new[:, 0], self.meas_q)
            self.meas_qd = torch.where(come[:, None], new[:, 1], self.meas_qd)
            self.meas_i = torch.where(come[:, None], new[:, 2], self.meas_i)
            self.due.scatter_(1, k[:, None], torch.where(come, math.inf, due)[:, None])
        err = self.goal - q
        err = torch.where(err.abs() <= self.deadband, 0.0, err - torch.sign(err) * self.deadband)
        self.tau_out = clip(self.k * err, self.tau_lim)
        side = torch.sign(self.tau_out)
        self.play = clip(self.play + side * 4.0 * self.dt, self.backlash / 2)
        self.time = self.time + self.dt
        return torch.where(self.play * side >= self.backlash / 2 - 1e-9, self.tau_out, 0.0)
