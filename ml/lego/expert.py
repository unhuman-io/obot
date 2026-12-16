"""A scripted picker that knows where every piece is: the teacher in simulation.

It reads each piece's pose from the simulator (privileged), plans a top-down grasp with the
jaws closing across the piece's narrow side, moves there with inverse kinematics, closes,
lifts and drops the piece in a bin. Its runs are the demonstrations the camera policy
learns from; its success rate is the bar the policy has to reach.

Gripper geometry (measured from the jaw hulls in scene.py, in the gripper_frame site):
the jaws close along +x, the fixed jaw's inner face is at x = -2.5 mm, the finger is
16 mm wide from y = -1 to +15 mm, the tips reach 6-8 mm past the site along +z (the
approach direction). Tip gap = about 15.6 mm + 73 mm/rad x gripper angle; closed at -0.17.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

import scene

SITE = "so101_gripper_frame"
FIXED_FACE = -0.0025
FINGER_Y = 0.007
TIP_REACH = 0.0065
TIP_CLEAR = 0.0005  # m, jaw tips above the floor at the grasp (0.5 mm beat 1.5 and 3 in a sweep)
GRASP_DEPTH = 0.012  # m, how far below a piece's top the tips go at most
CLOSED = -0.17
IK_JOINTS = scene.ARM_JOINTS[:5]


def gripper_for_gap(gap: float, pad: float = 0.0) -> float:
    return float(np.clip(((gap + 2 * pad) * 1000 - 15.6) / 73.0, CLOSED, 0.7))


def pad_of(model) -> float:
    try:
        return float(model.numeric("pad").data[0])
    except KeyError:
        return 0.0


@dataclass
class Grasp:
    site_pos: np.ndarray
    closing: np.ndarray  # world, horizontal unit vector the jaws close along
    width: float  # m, across the jaws
    top: float  # m, highest point of the piece


class Arm:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, offset=None):
        """offset: the servos' calibration error per arm joint (rad), unknown to the planner:
        a servo commanded or read as q is really at q + offset."""
        self.m, self.d = model, data
        self.offset = np.zeros(6) if offset is None else np.append(np.asarray(offset, float), 0.0)
        self.calib = np.zeros(6)  # the planner's estimate of offset (calibrate.py), taken off what it sends
        self.site = model.site(SITE).id
        self.jnt = [model.joint(n).id for n in scene.ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jnt])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.jnt])
        self.act = np.array([model.actuator(n).id for n in scene.ARM_JOINTS])
        self.lo = model.jnt_range[self.jnt, 0]
        self.hi = model.jnt_range[self.jnt, 1]
        self._scratch = mujoco.MjData(model)
        names = [model.body(i).name for i in range(model.nbody)]
        self.arm_bodies = {i for i, n in enumerate(names) if n.startswith("so101_") and n != "so101_base_link"}
        self.base_bodies = {i for i, n in enumerate(names) if n in ("base_link", "left_wheel", "right_wheel", "caster_fork", "caster_wheel")
                            or n.startswith(("left_wheel", "right_wheel", "caster"))}
        self.on_step = None  # called after every physics step (recording, rendering)
        self.eyes = None  # a seeing.Eyes: the jaws are found in the wide camera's picture
        self.last_ray = None  # the camera ray the jaws were last seen along
        self.last_grasp = None  # (planned, true) site where the last grasp closed

    # -- kinematics on a scratch copy, so planning never disturbs the simulation --
    def site_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self._scratch
        s.qpos[:] = self.d.qpos
        s.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, s)
        mujoco.mj_comPos(self.m, s)
        return s.site_xpos[self.site].copy(), s.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, pos, x_axis, z_axis, q0=None, iters=200) -> tuple[np.ndarray, float]:
        """Joint angles putting the site at pos with its x and z axes as given.
        Returns (q, error); error mixes metres and radians (0.01 rad ~ 1 cm)."""
        x_axis = np.asarray(x_axis, float) / np.linalg.norm(x_axis)
        z_axis = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
        target = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        q = (self.measured() if q0 is None else np.asarray(q0, float)).copy()
        s = self._scratch
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        err_n = 1e9
        for _ in range(iters):
            p, r = self.site_pose(q)
            ep = np.asarray(pos) - p
            qe = np.zeros(4)
            mujoco.mju_mat2Quat(qe, (target @ r.T).flatten())
            er = np.zeros(3)
            mujoco.mju_quat2Vel(er, qe, 1.0)
            e = np.concatenate([ep, 0.1 * er])
            err_n = float(np.linalg.norm(e))
            if err_n < 2e-4:
                break
            mujoco.mj_jacSite(self.m, s, jacp, jacr, self.site)
            j = np.vstack([jacp[:, self.dadr[:5]], 0.1 * jacr[:, self.dadr[:5]]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), e)
            q[:5] = np.clip(q[:5] + np.clip(dq, -0.2, 0.2), self.lo[:5] + 1e-3, self.hi[:5] - 1e-3)
        return q, err_n

    # -- moving the simulated servos --
    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.on_step:
                self.on_step()

    def target(self) -> np.ndarray:
        """The servo targets, as the planner sees them."""
        return self.d.ctrl[self.act] - (self.offset - self.calib)

    def measured(self) -> np.ndarray:
        """The servo positions as read back (in the planner's frame, calibration error and all)."""
        return self.d.qpos[self.qadr] - (self.offset - self.calib)

    def load(self) -> np.ndarray:
        """The servos' load (N m), as a Feetech reports it (present load ~ motor current)."""
        return self.d.actuator_force[self.act].copy()

    def seen_site(self, noise: float = 0.001, rng=None) -> np.ndarray | None:
        """Where a camera sees the point between the jaw tips, or None if it can't.

        With eyes: the detector's jaw pixel, put on the camera ray at the height the arm
        thinks the jaws are at (one camera can't tell how far along the ray they are).
        Without: the true position, give or take `noise`."""
        if self.eyes is not None:
            believed = self.site_pose(self.measured())[0]
            got = self.eyes.jaws(believed[2], believed)
            if got is None:
                return None
            p, self.last_ray = got
            return p
        rng = rng or np.random.default_rng()
        return self.d.site_xpos[self.site] + rng.normal(0, noise, 3)

    def move(self, q, speed=1.5, settle=0.15):
        """Ramp the servo targets to q at `speed` rad/s on the fastest joint, then wait."""
        q = np.asarray(q, float)
        q0 = self.target()
        dt = self.m.opt.timestep
        n = max(1, int(np.abs(q - q0).max() / speed / dt))
        for k in range(1, n + 1):
            self.d.ctrl[self.act] = q0 + (q - q0) * k / n + (self.offset - self.calib)
            self.step()
        self.step(int(settle / dt))

    def move_line(self, pos, x_axis, z_axis, speed=0.08, gripper=None):
        """Straight line of the site to pos, solving IK along the way."""
        p0, _ = self.site_pose(self.measured())
        n = max(1, int(np.linalg.norm(np.asarray(pos) - p0) / 0.005))
        q = self.target()
        for k in range(1, n + 1):
            qk, err = self.ik(p0 + (np.asarray(pos) - p0) * k / n, x_axis, z_axis, q0=q)
            if gripper is not None:
                qk[5] = gripper
            else:
                qk[5] = q[5]
            self.move(qk, speed=speed / 0.12, settle=0.0)
            q = qk
        self.step(int(0.1 / self.m.opt.timestep))
        return err

    def set_gripper(self, g, t=0.4):
        q = self.target()
        q[5] = g
        self.move(q, speed=2.0, settle=t)


def plan_grasp(model, data, body: str, across_long=False) -> Grasp | None:
    gid = model.body(body).geomadr[0]
    r = data.geom_xmat[gid].reshape(3, 3)
    c_local, half = model.geom_aabb[gid][:3], model.geom_aabb[gid][3:]
    centre = data.geom_xpos[gid] + r @ c_local
    k = int(np.argmax(np.abs(r[2, :])))  # the axis nearest vertical
    others = sorted((i for i in range(3) if i != k), key=lambda a: half[a])
    i = others[1] if across_long else others[0]  # close across the narrower side, or the other
    closing = r[:, i].copy()
    closing[2] = 0
    if np.linalg.norm(closing) < 1e-6:
        return None
    closing /= np.linalg.norm(closing)
    top = centre[2] + np.abs(r[2, :]) @ half
    width = 2 * float(np.abs(closing @ r) @ half)  # across the jaws, tilted pieces included
    if width > 0.045:
        return None
    return Grasp(centre, closing, width, top)


def grasp_frames(g: Grasp, pad: float = 0.0, depth: float = GRASP_DEPTH):
    """Site position for a grasp, for both ways round the jaws can face."""
    down = np.array([0.0, 0, -1])
    tip_bottom = max(TIP_CLEAR, g.top - depth)
    z = tip_bottom + TIP_REACH
    for sign in (1.0, -1.0):
        x = sign * g.closing
        y = np.cross(down, x)
        site = g.site_pos - x * (FIXED_FACE - pad - g.width / 2 - 0.0015) - y * FINGER_Y
        site = np.array([site[0], site[1], z])
        yield site, x, down


SEEDS = [np.array([0, 1.0, -1.0, 1.2, 0, 0]), np.array([0, 0.5, 0.5, 1.2, 0, 0]), np.array([0, 1.4, -1.5, 1.0, 0, 0])]


def solve(arm: Arm, pos, x, z, tol=0.0015):
    best = (None, 1e9)
    for s in [arm.target(), *SEEDS]:
        q, e = arm.ik(pos, x, z, q0=s, iters=120)
        if e < best[1]:
            best = (q, e)
        if e < tol:
            break
    return best


def hits_robot(arm: Arm, q) -> bool:
    """Whether the arm at q touches the robot's own base, wheels or caster."""
    arm.site_pose(q)
    s = arm._scratch
    mujoco.mj_collision(arm.m, s)
    arm_bodies, base_bodies = arm.arm_bodies, arm.base_bodies
    for c in s.contact[: s.ncon]:
        b1, b2 = arm.m.geom_bodyid[c.geom1], arm.m.geom_bodyid[c.geom2]
        if c.dist < 0.002 and ((b1 in arm_bodies and b2 in base_bodies) or (b2 in arm_bodies and b1 in base_bodies)):
            return True
    return False


def clearance(arm: Arm, q, body: str, jaw_geoms: list[int], piece_geoms: dict[str, int]) -> float:
    """Smallest gap between the open jaws at q and any other piece (m, capped at 2 cm)."""
    arm.site_pose(q)  # puts q into the scratch data
    s = arm._scratch
    ft = np.zeros(6)
    gap = 0.02
    for name, pg in piece_geoms.items():
        if name == body:
            continue
        if np.linalg.norm(s.geom_xpos[pg][:2] - s.site_xpos[arm.site][:2]) > 0.08:
            continue
        for jg in jaw_geoms:
            gap = min(gap, mujoco.mj_geomDistance(arm.m, s, jg, pg, 0.02, ft))
    return gap


def choose(arm: Arm, body: str, piece_geoms: dict[str, int]):
    """The reachable grasp with room round the jaws, deepest first, or None.

    In a pile the jaws cannot always go 12 mm down the piece's side without landing on
    the pieces under it, so shallower grasps are tried too."""
    m, d = arm.m, arm.d
    jaw_geoms = [i for i in range(m.ngeom) if "_print_hull" in (m.geom(i).name or "") and m.geom_bodyid[i] in
                 (m.body("so101_gripper_link").id, m.body("so101_moving_jaw_link").id)]
    pad = pad_of(m)
    best = None
    for across_long in (False, True):
        g = plan_grasp(m, d, body, across_long)
        if g is None:
            continue
        g_open = gripper_for_gap(g.width + 0.010, pad)
        for depth in (GRASP_DEPTH, 0.008, 0.005):
            for site, x, z in grasp_frames(g, pad, depth):
                q, e = solve(arm, site, x, z)
                if e > 0.0015:
                    continue
                qh, eh = solve(arm, site + [0, 0, 0.06], x, z)
                if eh > 0.0015:
                    continue
                if hits_robot(arm, q) or hits_robot(arm, qh):
                    continue
                q[5] = g_open
                room = clearance(arm, q, body, jaw_geoms, piece_geoms)
                if room < 0.0005:
                    continue
                depth_got = g.top - (site[2] - TIP_REACH)
                score = min(room, 0.006) + 0.5 * depth_got - 0.01 * across_long
                if best is None or score > best[0]:
                    best = (score, g, site, x, z, qh, g_open, room)
    return best


def in_hand(arm: Arm, body: str) -> bool:
    """Whether the piece is between the jaws: near the gripper, not merely high (a piece the
    simulation's contacts throw away is high too)."""
    return float(np.linalg.norm(arm.d.body(body).xpos - arm.d.site_xpos[arm.site])) < 0.05


TOUCH_STEP = 0.0005  # m per step when feeling for the floor
TOUCH_LOAD = 0.04  # N m: a jump in the elbow or wrist load this big in one step is contact
PRE_TOUCH = 0.015  # m above the planned grasp: where the camera centres the jaws again


def centre(arm: Arm, want, x, z, corr, gripper: float, rng, iters: int = 2):
    """Move the jaws to `want`, then let the camera say where they really are and shift by
    the difference, `iters` times. Returns the correction (x, y only: one camera can't give
    height; the floor touch does that)."""
    corr = np.array(corr, float)
    for _ in range(iters):
        q, _ = solve(arm, want + corr, x, z)
        q[5] = gripper
        arm.move(q, speed=1.0, settle=0.15)
        seen = arm.seen_site(rng=rng)
        if seen is None:  # out of the picture or hidden
            continue
        err = seen - want
        corr -= [err[0], err[1], 0.0]
    return corr


def lowest_jaw_z(arm: Arm, q) -> float:
    """The model's lowest point of the jaws (floor height 0) with the arm at q."""
    m = arm.m
    arm.site_pose(q)
    s = arm._scratch
    low = np.inf
    for b in ("so101_gripper_link", "so101_moving_jaw_link"):
        bid = m.body(b).id
        for g in range(m.body_geomadr[bid], m.body_geomadr[bid] + m.body_geomnum[bid]):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or "_print_hull" not in (m.geom(g).name or ""):
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            low = min(low, float((s.geom_xpos[g] + v @ s.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
    return low


def touch_down(arm: Arm, start, x, z, gripper: float, depth: float = 0.025):
    """Lower the jaws from `start` until the servo loads jump (the tips meet the floor or a
    piece), at most `depth`. Returns the commanded height at contact, or None."""
    q = arm.target()
    chunk = max(1, round(0.02 / arm.m.opt.timestep))
    arm.step(int(0.25 / arm.m.opt.timestep))  # let the loads settle from the last move
    # and wait until they have: a load still swinging from the move looked like a touch at
    # the first steps down, and the jaws closed 11 mm over the piece
    last = arm.load()[1:4]
    for _ in range(50):
        arm.step(chunk)
        now = arm.load()[1:4]
        if np.abs(now - last).max() < 0.005:
            break
        last = now
    prev = None
    for k in range(int(depth / TOUCH_STEP)):
        p = np.asarray(start) - [0, 0, TOUCH_STEP * k]
        qk, _ = arm.ik(p, x, z, q0=q)
        qk[5] = gripper
        arm.move(qk, speed=0.08, settle=0.0)
        arm.step(chunk)  # 20 ms, whatever the step
        q = qk
        load = arm.load()[1:4]  # shoulder lift, elbow, wrist
        # from 2 mm down: starting to move adds the servos' damping to the load, and a joint
        # setting off flips its friction (0.03 N m each way), which alone jumped past TOUCH_LOAD
        if k >= 4 and np.abs(load - prev).max() > TOUCH_LOAD:
            return p[2]
        prev = load
    return None


def pick(arm: Arm, body: str | None, bin_pos, piece_geoms: dict[str, int], log=print, feel: bool = False, rng=None, chosen=None) -> bool:
    """Pick one piece and drop it over bin_pos. True if it was still held over the bin.

    feel: don't trust the arm's model to millimetres. The camera centres the jaws over the
    piece (from 6 cm and again from 1.5 cm above), and the jaws are lowered until the servo
    loads say they touch, then lifted TIP_CLEAR before closing.

    chosen: a grasp from choose() or seeing.choose_seen(); body is then only for the log
    and the score (None if the piece seen matches none)."""
    d = arm.d
    rng = rng or np.random.default_rng(0)
    c = chosen if chosen is not None else choose(arm, body, piece_geoms)
    if c is None:
        log(f"{body}: no reachable grasp")
        return False
    _, g, site, x, z, qh, g_open, room = c
    qh[5] = g_open
    arm.move(qh, speed=1.5)
    if feel:
        arm.last_ray = None
        corr = centre(arm, site + [0, 0, 0.06], x, z, np.zeros(3), g_open, rng)
        arm.move_line(site + corr + [0, 0, PRE_TOUCH], x, z, speed=0.06, gripper=g_open)
        # a camera aimed at the floor sees the jaws best low down
        corr = centre(arm, site + [0, 0, PRE_TOUCH], x, z, corr, g_open, rng, iters=1 if arm.eyes is None else 2)
        start = site + corr + [0, 0, PRE_TOUCH]
        # where the open jaws should meet the floor if the arm's model were right
        q_g, _ = solve(arm, site, x, z)
        q_g[5] = g_open
        expect = site[2] - lowest_jaw_z(arm, q_g)
        touched = touch_down(arm, start, x, z, g_open, depth=PRE_TOUCH + 0.012)
        grasp = start.copy()
        # the model is off by (touched - expect) in height: shift the planned grasp by that.
        # The load jumps a step after the jaw meets the floor, so the step before is where
        # it met it: taken a step too low, the moving jaw (whose tip swings 2 mm below the
        # fixed one) dragged on the mat while closing and stalled half shut
        dz = (touched + TOUCH_STEP - expect) if touched is not None else -0.012
        grasp[2] = site[2] + dz
        if arm.last_ray is not None and touched is not None:
            # the jaws were seen on their ray at the height the arm thought they were at;
            # they were really dz lower, further along the ray
            r = arm.last_ray
            grasp[:2] += r[:2] / r[2] * dz
        arm.move_line(grasp, x, z, speed=0.02, gripper=g_open)
    else:
        grasp = site
        arm.move_line(site, x, z, speed=0.06, gripper=g_open)
    arm.last_grasp = (np.array(site), d.site_xpos[arm.site].copy())  # planned and true, for diagnosis
    arm.set_gripper(CLOSED, t=0.5)
    arm.move_line(grasp + [0, 0, 0.08], x, z, speed=0.08, gripper=CLOSED)
    lifted = body is not None and d.body(body).xpos[2] > g.top + 0.03 and in_hand(arm, body)
    if callable(bin_pos):  # the bin may be chosen only once the piece is in the jaws
        bin_pos = bin_pos(bool(arm.measured()[5] > CLOSED + 0.03))  # the jaws stopped short of closing: holding something
    q_bin, _ = solve(arm, np.asarray(bin_pos) + [0, 0, 0.11], [1, 0, 0], [0, 0, -1])
    q_bin[5] = CLOSED
    arm.move(q_bin, speed=1.5)
    held = body is not None and d.body(body).xpos[2] > 0.06 and in_hand(arm, body)
    arm.set_gripper(0.4, t=0.6)
    log(f"{body}: width {g.width * 1000:.0f} mm, room {room * 1000:.0f} mm, lifted {lifted}, carried {held}")
    return held


def bin_for(category: str) -> int:
    """Sorting rule for now: bricks, plates, tiles, everything else."""
    return {"Brick": 0, "Plate": 1, "Tile": 2}.get(category, 3)


def in_bin(data, body: str, k: int) -> bool:
    x, y = scene.BINS[k]
    sx, sy, h = scene.BIN_SIZE
    p = data.body(body).xpos
    return abs(p[0] - x) < sx / 2 and abs(p[1] - y) < sy / 2 and p[2] < h


def sort_all(arm: Arm, pieces, lib, log=print, tries=2, feel: bool = False) -> list[dict]:
    """Clear the floor: highest piece first (the top of a pile), each into its bin.
    Returns the inventory, one entry per piece that landed in a bin."""
    m, d = arm.m, arm.d
    piece_geoms = {p.body: m.body(p.body).geomadr[0] for p in pieces}
    left = {p.body: p for p in pieces}
    attempts = {p.body: 0 for p in pieces}
    inventory = []
    while True:
        def top(b):
            g = piece_geoms[b]
            r = d.geom_xmat[g].reshape(3, 3)
            return d.geom_xpos[g][2] + np.abs(r[2, :]) @ m.geom_aabb[g][3:]
        order = sorted((b for b in left if attempts[b] < tries), key=top, reverse=True)
        chosen = next((b for b in order if choose(arm, b, piece_geoms) is not None), None)
        if chosen is None:
            break
        p = left[chosen]
        attempts[chosen] += 1
        title, category = lib.header(p.part)
        k = bin_for(category)
        pick(arm, chosen, scene.BINS[k] + (0.0,), piece_geoms, log=log, feel=feel, rng=np.random.default_rng(len(inventory) * 7 + attempts[chosen]))
        arm.step(int(0.5 / m.opt.timestep))
        if in_bin(d, chosen, k):
            inventory.append({"part": p.part, "name": title, "category": category, "colour": lib.colours[p.colour].name, "bin": k})
            del left[chosen]
        # pieces knocked into a bin on the way count where they land
        for b in list(left):
            for kk in range(len(scene.BINS)):
                if in_bin(d, b, kk):
                    q = left.pop(b)
                    t2, c2 = lib.header(q.part)
                    inventory.append({"part": q.part, "name": t2, "category": c2, "colour": lib.colours[q.colour].name, "bin": kk, "knocked": True})
                    break
    log(f"binned {len(inventory)} of {len(pieces)}; left on the floor: {sorted(left)}")
    return inventory


if __name__ == "__main__":
    import json
    import sys
    import time
    from pathlib import Path

    from PIL import Image

    import ldraw

    out = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else None
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pile = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    lib = ldraw.Library()
    model, pieces = scene.build(scene.Options(pieces=12, pile=pile, seed=seed), lib)
    data = mujoco.MjData(model)
    for n, q in scene.rest_pose(model).items():
        data.joint(n).qpos = q
        data.actuator(n).ctrl = q
    arm = Arm(model, data)
    arm.step(int(1.0 / model.opt.timestep))
    frames = []
    if out:
        out.mkdir(parents=True, exist_ok=True)
        r = mujoco.Renderer(model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.17, -0.17, 0.04]
        cam.distance, cam.azimuth, cam.elevation = 0.75, 200, -38
        count = [0]

        def grab():
            count[0] += 1
            if count[0] % 50 == 0:  # 10 fps
                r.update_scene(data, camera=cam)
                frames.append(Image.fromarray(r.render()))

        arm.on_step = grab
    t = time.time()
    inventory = sort_all(arm, pieces, lib)
    print(f"simulated {data.time:.1f} s in {time.time() - t:.1f} s")
    for k in range(len(scene.BINS)):
        got = [f"{i['colour']} {i['name'].strip()} ({i['part']})" for i in inventory if i["bin"] == k]
        print(f"bin {k}: {len(got)}: " + "; ".join(got))
    if out:
        (out / "inventory.json").write_text(json.dumps(inventory, indent=1))
        if frames:
            frames[0].save(out / "sort.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
