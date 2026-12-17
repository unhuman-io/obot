"""Measure the arm's servos: small moves of one joint at a time in the air, recorded at obot-rtd's
1 kHz. servo_fit.py turns the recording into the simulation's numbers.

    python servo_id.py plan PLAN.json               # on a PC with MuJoCo: makes and checks the moves
    python servo_id.py run PLAN.json OUT.npz        # on the robot (needs arm_run.py beside it or in ~/lego)
    python servo_id.py home PLAN.json               # on the robot: back from wherever `run` stopped, and folded

At each of a few poses, for each joint: slow ramps up and down (friction, stiffness and what a torque
takes in current), sine waves from 0.5 to 2.5 Hz (delay, damping) and small steps. Everything goes
through obot-rtd's Position mode, with its limits, and arm_run.py's Runner, which stops and holds
when a joint is held back, a servo is warm, somebody else commands or the connection is gone. It
does not enable the robot. `plan` goes through every move in the simulator first and refuses one
that comes within 13 cm of the floor (bins stand there, 7.6 cm high) or touches the robot.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DT = 0.02  # arm_run.DT
SPEED = 0.4  # rad/s between poses
CLEAR = 0.13  # m over the floor
WARM = 52.0  # deg C: stop there (obot-rtd faults at 65)

# pan, lift, elbow, wrist flex, roll, gripper. The shoulder carries little in the first, most in the last.
# The middle one is last: the pan is measured there.
POSES = {
    "tucked": [0.0, -0.50, 0.75, 1.10, 0.0, 0.5],
    "reaching": [0.0, 0.55, -0.45, 0.60, 0.0, 0.5],
    "ready": [0.0, 0.10, 0.10, 0.90, 0.0, 0.5],
}


def excite(j: int) -> np.ndarray:
    """Offsets of joint j from the pose, every DT."""
    a = [0.08, 0.06, 0.06, 0.08, 0.10, 0.12][j]
    v = 0.06  # rad/s: slow enough that only friction and gravity count
    n = int(round(a / v / DT))
    up = np.linspace(0, a, n + 1)[1:]
    tri = np.r_[up, up[::-1][1:], 0, -up, -up[::-1][1:], 0]
    rest = np.zeros(int(0.4 / DT))
    out = [rest, tri, tri, rest]
    for hz, amp in ((0.5, 0.06), (1.0, 0.05), (1.7, 0.03), (2.5, 0.02)):
        t = np.arange(0, 2.0 if hz < 1 else 3 / hz, DT)
        out += [amp * np.sin(2 * np.pi * hz * t), rest[:10]]
    for s in (0.03, -0.03, 0.06, 0.0):
        out.append(np.full(int(0.5 / DT), s))
    return np.concatenate([*out, rest])


def between(a, b) -> np.ndarray:
    n = max(1, int(np.ceil(np.abs(np.subtract(b, a)).max() / SPEED / DT)))
    return np.asarray(a) + np.subtract(b, a) * (np.arange(1, n + 1)[:, None] / n)


def plan(path: str) -> int:
    import tomllib

    import mujoco

    import arm as armlib
    import sim

    cfg = tomllib.loads(armlib.CONFIG.read_text())
    limits = {j["name"]: (j["q_min"], j["q_max"]) for j in cfg["joint"] if j["name"] in JOINTS}
    home = [[p[n] for n in JOINTS[:5]] + [0.15] for p in cfg["arm"]["home"]]  # over the deck's edge, pulled in, folded
    out = [home[-1], home[-2], home[-3]]
    moves, label, at = [], [], np.array(home[-1])

    def go(b, name):
        nonlocal at
        m = between(at, b)
        moves.append(m)
        label.extend([name] * len(m))
        at = np.array(b, float)

    for p in out:
        go(p, "out")
    for name, pose in POSES.items():
        go(pose, "way")
        # The pan servo sits warm on r1: once, and last.
        for j in [1, 2, 3, 4, 5] + ([0] if name == list(POSES)[-1] else []):
            m = np.tile(np.array(pose), (len(e := excite(j)), 1))
            m[:, j] += e
            moves.append(m)
            label.extend([f"{name}:{JOINTS[j]}"] * len(m))
    go(POSES["ready"], "way")
    for p in home:
        go(p, "home")
    q = np.concatenate(moves)
    lo, hi = np.array([limits[n] for n in JOINTS]).T
    assert np.all(q >= lo + 0.005) and np.all(q <= hi - 0.005), "outside the joints' range"
    # Through all of it in the simulator's geometry: nothing near the floor, nothing touching.
    env = sim.SweepEnv("joint", 0, sim.DomainRandom.exact())
    env.draw()
    m, d = env.model, env.data
    arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in env.links and m.geom_contype[g]]
    away = np.array([x == "out" or x == "home" for x in label])
    worst = 9.0
    for k in range(0, len(q), 3):
        d.qpos[env.qadr] = q[k]
        mujoco.mj_forward(m, d)
        low = min(mujoco.mj_geomDistance(m, d, g, env.floor, 0.5, None) for g in arm_geoms)
        worst = min(worst, low) if not away[k] else worst
        if low < CLEAR and not away[k]:
            sys.exit(f"{label[k]}: {low * 1000:.0f} mm over the floor")
        if d.ncon and not away[k]:
            c = d.contact[0]
            sys.exit(f"{label[k]}: {m.body(m.geom_bodyid[c.geom1]).name} touches {m.body(m.geom_bodyid[c.geom2]).name}")
    Path(path).write_text(json.dumps({"joints": JOINTS, "q": q.round(5).tolist(), "label": label, "home": home}))
    print(f"{len(q) * DT:.0f} s, lowest {worst * 1000:.0f} mm over the floor")
    return 0


def runner(shm="obot"):
    sys.path += [str(Path(__file__).parent), str(Path.home() / "lego"), str(Path(__file__).resolve().parents[1] / "lego")]
    import arm_run
    from arm_run import Runner, Stopped

    from obot.client import Robot

    arm_run.WARM = WARM
    r = Robot(shm)
    return r, Runner(r, JOINTS, tether=True), Stopped


def run(path: str, out: str, shm: str) -> int:
    p = json.loads(Path(path).read_text())
    q, label = np.array(p["q"]), p["label"]
    r, go, Stopped = runner(shm)
    keep = ["t_mono_ns", "q_cmd", "q", "qd", "tau", "temperature", "bus_voltage", "rx_age_us"]
    rec, marks, why = [], [], "done"
    try:
        go.begin(dict(name="servo_id", start=q[0][:5].tolist(), loose=0.15))
        go.go(q[0].tolist(), 0.2)
        r.read()
        for k in range(len(q)):
            go.tgt = q[k].copy()
            go.tick()
            s = r.read()
            rec.append([s[n][:, go.at] if s[n].ndim == 2 else s[n].copy() for n in keep])
            marks += [k] * len(s)
    except Stopped as e:
        why = f"STOPPED: {e}"
    if rec:
        np.savez_compressed(out, label=np.array(label)[np.array(marks, int)], joints=JOINTS,
                            **{n: np.concatenate([x[i] for x in rec]) for i, n in enumerate(keep)})
    s = r.state()
    print(json.dumps(dict(result=why, samples=len(marks), q=s["q"][go.at].round(3).tolist(), temperature=s["temperature"][go.at].tolist())))
    return 0 if why == "done" else 1


def home(path: str, shm: str) -> int:
    p = json.loads(Path(path).read_text())
    r, go, Stopped = runner(shm)
    try:
        go.begin(dict(name="home", start=[0.0] * 5, loose=10.0))
        for x in ([POSES["ready"]] if go.tgt[1] > -0.6 else []) + p["home"]:
            go.go(x, SPEED)
        go.wait(0.5)
        why = "home"
    except Stopped as e:
        why = f"STOPPED: {e}"
    print(json.dumps(dict(result=why, q=go.measured().round(3).tolist())))
    return 0 if why == "home" else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    shm = a.pop(a.index("--shm") + 1) if "--shm" in a else "obot"
    a = [x for x in a if x != "--shm"]
    sys.exit(plan(a[1]) if a[0] == "plan" else run(a[1], a[2], shm) if a[0] == "run" else home(a[1], shm))
