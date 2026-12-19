"""r1's real wide camera and SO-101, as measured on 2026-12-16 (the simulator's are nominal).

Camera: fitted to the floor's tile seams, for the 1280 x 960 picture the page server gives
(sensor mode 3, turned the right way up). Arm: the finger tips were put at places in that
picture; the joint zeros found are in config/obot1_so101.toml (zero_offset), so joint angles
here are those of the installed obot-rtd. What is left over is here: where the arm stands
against the CAD model and the shape of the finger tips. Good to about 3 mm at the floor.

Robot frame: x forward, y left, z up, origin on the floor between the wheels. Metres, radians.
The fit holds as long as nobody touches the camera's mount.
"""

from __future__ import annotations

import os

os.environ["LEGO_CAMERA_H"] = "960"  # before camera.py is imported: r1's picture is 4:3

import mujoco
import numpy as np
from scipy.optimize import least_squares

import expert
import scene

W, H = 1280, 960
CAMERA = dict(f=613.508, k1=-0.017551, k2=-0.003579, cx=655.501, cy=480.107,
              yaw=0.771506, pitch=0.884345, roll=0.001759, pos=(0.137630, 0.075000, 0.145763))
ARM_BASE = np.array([-0.006180, 0.006071, -0.001464])  # the arm against the CAD model
# finger tips against the model's: further out along the fingers (fixed, moving), half width,
# centre across, and along the closing direction (fixed, moving)
TIP_OUT = (-0.005324, -0.002040)
TIP_HALF, TIP_ACROSS = 0.005486, -0.006607
TIP_CLOSING = (-0.000433, 0.001331)
FIX, MOV = "so101_gripper_link", "so101_moving_jaw_link"
SHOULDER = np.array([0.088, -0.095])  # the pan axis, x and y
TILT = np.radians(20)  # fingers further off straight down than this do not count as pointing down
LEVEL_OFF = 0.005  # m, more than this between the fingers' heights (over `level`) is no grasp
# what config/obot1_so101.toml allows, 0.02 rad inside; the wrist roll stays well short of its
# stop (about 2.91), where it pushed and overheated on 2026-12-16
Q_MIN = np.array([-1.89, -1.80, -1.66, -1.62, -2.42, -0.23]) + 0.02
Q_MAX = np.array([1.89, 1.80, 1.54, 1.62, 2.42, 1.93]) - 0.02


class Camera:
    """Fisheye r = f (t + k1 t^3 + k2 t^5), t the angle off the axis."""

    def __init__(self, f, k1, k2, cx, cy, yaw, pitch, roll, pos):
        self.f, self.k1, self.k2, self.cx, self.cy, self.pos = f, k1, k2, cx, cy, np.asarray(pos, float)
        cw, sw, cp, sp, c, s = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
        ahead = np.array([cp * cw, -cp * sw, -sp])
        right = np.cross(ahead, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(ahead, right)
        self.rot = np.column_stack([c * right + s * down, -s * right + c * down, ahead])

    def ray(self, px) -> np.ndarray:
        px = np.atleast_2d(np.asarray(px, float))
        u, v = (px[:, 0] - self.cx) / self.f, (px[:, 1] - self.cy) / self.f
        r = np.hypot(u, v)
        t = r.copy()
        for _ in range(30):
            t -= (t + self.k1 * t**3 + self.k2 * t**5 - r) / (1 + 3 * self.k1 * t**2 + 5 * self.k2 * t**4)
        k = np.sin(t) / np.maximum(r, 1e-9)
        return np.column_stack([u * k, v * k, np.cos(t)]) @ self.rot.T

    def on_plane(self, px, z=0.0) -> np.ndarray:
        """Where the rays through pixels px meet the horizontal plane at height z."""
        d = self.ray(px)
        return self.pos + ((z - self.pos[2]) / d[:, 2])[:, None] * d

    def project(self, p) -> np.ndarray:
        c = (np.atleast_2d(p) - self.pos) @ self.rot
        r = np.hypot(c[:, 0], c[:, 1])
        t = np.arctan2(r, c[:, 2])
        g = self.f * (t + self.k1 * t**3 + self.k2 * t**5) / np.maximum(r, 1e-12)
        return np.column_stack([self.cx + c[:, 0] * g, self.cy + c[:, 1] * g])

    def height_over(self, px, ground) -> float:
        """Height at which the ray through px passes nearest the upright line over floor point ground."""
        d, g = self.ray([px])[0], np.asarray(ground, float)
        s = (g - self.pos)[:2] @ d[:2] / (d[:2] @ d[:2])
        return float(self.pos[2] + s * d[2])


def camera() -> Camera:
    return Camera(**CAMERA)


class Arm:
    """Where the real finger tips are for joint angles q (pan, lift, elbow, wrist flex, wrist roll, gripper)."""

    def __init__(self):
        self.m, _ = scene.build(scene.Options(pieces=0, bins=False))
        self.sim = expert.Arm(self.m, mujoco.MjData(self.m))
        self.sim.lo, self.sim.hi = np.maximum(self.sim.lo, Q_MIN), np.minimum(self.sim.hi, Q_MAX)
        self.lo, self.hi = self.sim.lo, self.sim.hi
        self.links = {FIX: 0, MOV: 1}
        self._tip = self._tips()

    def _tips(self):
        """Each jaw's tip in its own body frame, and the hand's axes there, from the mesh hulls."""
        self.sim.site_pose(np.array([0, 0, 0, 0, 0, 0.3]))
        s, out = self.sim._scratch, {}
        hand = s.site_xmat[self.sim.site].reshape(3, 3)
        for link in (FIX, MOV):
            b = self.m.body(link).id
            v = np.concatenate([self._verts(g) for g in self._geoms(b) if "hull" in (self.m.geom(g).name or "")])
            along = v @ hand[:, 2]
            rot = s.xmat[b].reshape(3, 3)
            out[link] = (rot.T @ (v[along > along.max() - 0.0015].mean(0) - s.xpos[b]), rot.T @ hand)
        return out

    def _geoms(self, body):
        a = self.m.body_geomadr[body]
        return [g for g in range(a, a + self.m.body_geomnum[body]) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]

    def _verts(self, g):
        me, s = self.m.geom_dataid[g], self.sim._scratch
        a = self.m.mesh_vertadr[me]
        return self.m.mesh_vert[a:a + self.m.mesh_vertnum[me]] @ s.geom_xmat[g].reshape(3, 3).T + s.geom_xpos[g]

    def tip(self, link, q) -> np.ndarray:
        """The two corners of a finger's tip."""
        self.sim.site_pose(np.asarray(q, float))
        s, k, b = self.sim._scratch, self.links[link], self.m.body(link).id
        at, ax = self._tip[link]
        c = at + ax[:, 2] * TIP_OUT[k] + ax[:, 1] * TIP_ACROSS + ax[:, 0] * TIP_CLOSING[k]
        rot = s.xmat[b].reshape(3, 3)
        return np.array([s.xpos[b] + rot @ (c + ax[:, 1] * e * TIP_HALF) for e in (-1, 1)]) + ARM_BASE

    def gap(self, q) -> float:
        return float(np.linalg.norm(self.tip(FIX, q).mean(0) - self.tip(MOV, q).mean(0)))

    def middle(self, q) -> np.ndarray:
        return (self.tip(FIX, q).mean(0) + self.tip(MOV, q).mean(0)) / 2

    def lowest_tip(self, q) -> float:
        return float(min(self.tip(FIX, q)[:, 2].min(), self.tip(MOV, q)[:, 2].min()))

    def body_points(self, q) -> np.ndarray:
        """Every mesh vertex of the moving arm, for keeping clear of things."""
        self.sim.site_pose(np.asarray(q, float))
        return np.concatenate([self._verts(g) for b in self.sim.arm_bodies for g in self._geoms(b)]) + ARM_BASE

    def hits_robot(self, q) -> bool:
        return bool(expert.hits_robot(self.sim, np.asarray(q, float)))

    def gripper_for(self, gap) -> float:
        """Gripper angle at which the tips are gap apart."""
        lo, hi = self.lo[5], 1.2
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.gap([0, 0, 0, 0, 0, mid]) < gap else (lo, mid)
        return (lo + hi) / 2

    def tilt(self, q) -> float:
        """Angle (rad) between the fingers and straight down."""
        self.sim.site_pose(np.asarray(q, float))
        return float(np.arccos(np.clip(-self.sim._scratch.site_xmat[self.sim.site].reshape(3, 3)[2, 2], -1, 1)))

    def reach(self, at, closing, grip, low, level=0.003, q0=None):
        """Joint angles with the tips' middle over at (x, y), closing along `closing` (fixed to moving
        finger), the lowest tip corner at height low, pointing down. The moving finger hangs lower when
        open; the hand leans to leave only `level` of that where its five joints can do so.
        Returns (q, worst miss in m; 1 or more: not a grasp)."""
        closing = np.array([closing[0], closing[1], 0.0]) / np.hypot(closing[0], closing[1])
        side = np.array([-closing[1], closing[0], 0])

        def miss(q5):
            q = np.r_[q5, grip]
            f, v = self.tip(FIX, q), self.tip(MOV, q)
            d, mid = v.mean(0) - f.mean(0), (f.mean(0) + v.mean(0)) / 2
            s = self.sim._scratch  # (as tip() left it)
            lean = s.site_xmat[self.sim.site].reshape(3, 3)[:2, 2]
            return np.r_[(mid[:2] - np.asarray(at)[:2]) / 3e-4, (min(f[:, 2].min(), v[:, 2].min()) - low) / 3e-4,
                         d @ side / np.linalg.norm(d) / 0.02, (-d[2] - level) / 2e-3, lean / 0.15]

        if q0 is None:
            yaw = np.arctan2(closing[1], closing[0]) + np.pi
            first = expert.solve(self.sim, np.array([at[0], at[1], low + 0.005]) - ARM_BASE,
                                 [np.cos(yaw), np.sin(yaw), 0], [0, 0, -1])[0]
            pan = -np.arctan2(at[1] - SHOULDER[1], at[0] - SHOULDER[0])
            starts = [first] + [np.array([pan, 0.7, 0.6, 0.25, roll, grip]) for roll in np.arange(-2.6, 2.7, 0.65)]
        else:
            starts = [np.asarray(q0, float)]
        lo, hi = self.lo[:5], self.hi[:5]
        best = None
        for s in starts:
            o = least_squares(miss, np.clip(s[:5], lo + 1e-3, hi - 1e-3), bounds=(lo, hi), x_scale=0.1, diff_step=1e-5)
            e, q = miss(o.x), np.r_[o.x, grip]
            worst = float(max(np.abs(e[:3]).max() * 3e-4, abs(e[3]) * 5e-4))
            turned = (self.tip(MOV, q).mean(0) - self.tip(FIX, q).mean(0)) @ closing < 0
            if self.tilt(q) > TILT or abs(e[4]) * 2e-3 > LEVEL_OFF or turned:
                worst = max(worst, 1.0)
            if best is None or worst < best[1]:
                best = q, worst
            if worst < 3e-4:
                break
        return best
