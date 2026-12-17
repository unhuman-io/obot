"""From servo_id.py's recording to the simulation's servo: for each joint the stiffness, damping, dead
band, friction, inertia of the gears and delay with which a joint on its own, driven by the recorded
goals, moves as the real one did.    python servo_fit.py r1.npz [OUT.json]

The model is sim.Servos' (K (goal - q) outside a dead band, - D qd, torque limit) with Coulomb
friction, on the joint's own inertia and gravity torque from the MuJoCo model at that pose. One
set of numbers per joint for all the poses. The search is by the cross-entropy method.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

import servo_id
import sim

DT = 0.002
# stiffness, damping, dead band, friction, armature, delay
NAMES = ["k", "d", "deadband", "friction", "armature", "delay"]
LOW = np.array([5.0, 0.02, 0.0002, 0.002, 0.0005, 0.0])
HIGH = np.array([200.0, 12.0, 0.015, 1.0, 0.10, 0.12])


def load_of(env, pose, j, reach=0.15):
    """Gravity torque on joint j over its moves from the pose (value, slope), and the arm's inertia."""
    m, d = env.model, env.data
    g = []
    for off in (-reach, 0, reach):
        d.qpos[env.qadr] = pose
        d.qpos[env.qadr[j]] += off
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        g.append(d.qfrc_bias[env.dadr[j]])
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    return g[1], (g[2] - g[0]) / (2 * reach), M[env.dadr[j], env.dadr[j]] - m.dof_armature[env.dadr[j]]


def replay(p, goal, q0, at, load):
    """The joint's positions (steps, candidates) for candidates p (n, 6)."""
    k, d, dead, fric, arm, delay = p.T
    n = len(p)
    q, v = np.full(n, q0), np.zeros(n)
    g0, slope, inertia = load
    lag = np.round(delay / DT).astype(int)
    out = np.empty((len(goal), n), np.float32)
    lim = sim.TORQUE_LIMIT * sim.STALL
    for i in range(len(goal)):
        e = goal[np.maximum(i - lag, 0)] - q
        e = np.where(np.abs(e) <= dead, 0.0, e - np.sign(e) * dead)
        f = np.clip(k * e, -lim, lim) - g0 - slope * (q - at)
        # Damping implicitly, then friction: as much as stops the joint, at most `fric`.
        v1 = (v * (inertia + arm) + DT * f) / (inertia + arm + DT * d)
        most = DT * fric / (inertia + arm + DT * d)
        v = np.sign(v1) * np.maximum(np.abs(v1) - most, 0.0)
        q = q + DT * v
        out[i] = q
    return out


def main():
    rec = np.load(Path(sys.argv[1]).expanduser())
    t, label = rec["t_mono_ns"] * 1e-9, rec["label"]
    env = sim.SweepEnv("joint", 0, sim.DomainRandom.exact())
    env.draw()
    rng = np.random.default_rng(0)
    result = {}
    for j, name in enumerate(servo_id.JOINTS):
        runs = []
        for pose, q in servo_id.POSES.items():
            at = np.flatnonzero(label == f"{pose}:{name}")
            if len(at):
                grid = np.arange(t[at[0]], t[at[-1]], DT)
                i = np.searchsorted(t, grid).clip(max=len(t) - 1)
                runs.append((rec["q_cmd"][i, j].astype(float), rec["q"][i, j].astype(float), q[j], load_of(env, q, j)))

        def miss(p):
            return np.sqrt(np.mean([np.mean((replay(p, g, q[0], at, load) - q[:, None])[200:] ** 2, 0) for g, q, at, load in runs], 0))

        mu, sd = 0.5 * (np.log(LOW + 1e-4) + np.log(HIGH)), 0.25 * (np.log(HIGH) - np.log(LOW + 1e-4))
        best = (9, None)
        for _ in range(14):
            p = np.clip(np.exp(mu + sd * rng.normal(size=(240, 6))), LOW, HIGH)
            if best[1] is not None:
                p[0] = best[1]
            e = miss(p)
            top = np.argsort(e)[:24]
            if e[top[0]] < best[0]:
                best = (e[top[0]], p[top[0]])
            mu, sd = np.log(p[top]).mean(0), np.log(p[top]).std(0) + 0.02
        near = np.exp(mu[None] + np.array([[-1], [1]]) * 2 * sd)  # how well each is pinned down
        old = miss(np.array([[sim.K_SERVO[j], sim.D_SERVO[j], 0.0015, sim.FRICTION[j], 0.02, 0.02]]))[0]
        result[name] = {n: float(x) for n, x in zip(NAMES, best[1], strict=True)} | {
            "rms_mrad": float(best[0] * 1000), "rms_sim_mrad": float(old * 1000)}
        print(f"{name:14s} " + "  ".join(f"{n} {x:.4g} ({a:.3g}-{b:.3g})" for n, x, a, b in zip(NAMES, best[1], *near, strict=True))
              + f"   off by {best[0] * 1000:.1f} mrad rms (with sim.py's numbers: {old * 1000:.1f})", flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
