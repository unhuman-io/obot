"""Empties a bin onto the floor with the real arm: pulls it near by its front lip, tips it by its back rim.

    python tip_bin.py pull "x,y x,y" [--go]     # the pixels of its two front floor corners, left then right
    python tip_bin.py tip  "x,y x,y" [--go]     # on the floor, 50 degrees: little comes over the lip
    python tip_bin.py pour "x,y x,y" --lean 10 --most 110 --r 0.25 --z 0.32 [--go]   # in the air: nearly all

Without --go it only plans, and says how well the arm can do it. Look at a picture between the two:
where the bin ends up is not known beforehand. The sorting loop has to be stopped. Like every way of
the arm it stops when a joint is held back, a servo gets warm or somebody else commands.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import least_squares

import brick_test
import real

HIGH, LIP, DEPTH = 0.071, 0.030, 0.134  # m, the yellow bins: back wall, front lip, front to back
SHUT = -0.225
UP = np.array([0, 0, 1.0])
SH = np.array([*real.SHOULDER, 0.0])


class Hand:
    def __init__(self):
        self.arm = real.Arm()

    def parts(self, q5, grip):
        q = np.r_[q5, grip]
        f, v = self.arm.tip(real.FIX, q).mean(0), self.arm.tip(real.MOV, q).mean(0)
        hand = self.arm.sim._scratch.site_xmat[self.arm.sim.site].reshape(3, 3)
        return (f + v) / 2, hand[:, 2], (v - f) / max(np.linalg.norm(v - f), 1e-6)

    def solve(self, p, point, close, grip, q0=None, sign=None):
        """Joints for the tips' middle at p, the fingers pointing along `point` and closing along +-close."""
        lo, hi = self.arm.lo[:5] + 1e-3, self.arm.hi[:5] - 1e-3
        pan = -np.arctan2(p[1] - SH[1], p[0] - SH[0])
        starts = [q0] if q0 is not None else [np.array([pan, a, b, c, r]) for a, b, c in
                                              ((0.7, 0.6, 0.25), (1.0, -0.3, 0.8), (0.9, 0.0, 0.0)) for r in (-1.6, 0.0, 1.6)]
        best = None
        for s in (sign,) if sign else (1, -1):
            for q in starts:
                def miss(q5):
                    m, z, d = self.parts(q5, grip)
                    return np.r_[(m - p) / 1e-3, np.cross(z, point) / 0.08, 3 * (z @ point < 0), (d - s * close) / 0.25]
                o = least_squares(miss, np.clip(q, lo, hi), bounds=(lo, hi), max_nfev=120)
                if best is None or o.cost < best[0]:
                    best = o.cost, o.x, s
        m, z, d = self.parts(best[1], grip)
        turn = [np.degrees(np.arccos(np.clip(c, -1, 1))) for c in (z @ point, abs(d @ close))]
        return best[1], best[2], (np.linalg.norm(m - p) * 1000, *turn)

    def way(self, poses, grip, after=None, sign=None):
        """Joints along poses [(p, point, close)], each solved from the one before, and the worst misses.
        after: the joints it goes on from. Without them the hand may be solved the other way round, half a
        turn off, which the grip does not survive (on 2026-12-17 it swung a full bin round)."""
        out, q, worst, why = [], None, np.zeros(3), []
        if after is not None:
            q, c = after, poses[0][2] / np.linalg.norm(poses[0][2])
            sign = 1 if self.parts(after, grip)[2] @ c > 0 else -1
            poses = [poses[0], *poses]
        for k, (p, point, close) in enumerate(poses):
            q, sign, e = self.solve(p, point / np.linalg.norm(point), close / np.linalg.norm(close), grip, q, sign)
            worst = np.maximum(worst, e)
            if self.arm.hits_robot(np.r_[q, grip]):
                why.append(f"{k}: touches the robot")
            if out and np.abs(q - out[-1]).max() > 0.5:
                why.append(f"{k}: jumps {np.abs(q - out[-1]).max():.2f} rad")
            out.append(q)
        return out[1:] if after is not None else out, worst, why


def rot(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def pull(hand, b, along, to_r):
    """Grips the lip and brings the bin to stand square to the arm, its front to_r from the pan axis."""
    u, v = np.array([*b.u, 0]), np.array([*b.v, 0])
    front = np.array([*b.a, 0]) + u * b.width / 2
    out = (front - SH) / np.linalg.norm(front - SH)
    turn = np.degrees(np.arctan2(out[1], out[0]) - np.arctan2(v[1], v[0]))
    goal = SH + out * to_r
    poses = []
    for k in np.linspace(0, 1, 13):
        mid, uu = front + (goal - front) * k, rot(u, turn * k)
        poses.append((mid + uu * (along - b.width / 2) - rot(v, turn * k) * 0.002 + UP * 0.016, -UP, rot(v, turn * k)))
    wide = hand.arm.gripper_for(0.030)
    first = poses[0]
    down = [(first[0] + UP * h, *first[1:]) for h in (0.080, 0.050, 0.030, 0.010, 0.0)]
    a, e1, w1 = hand.way(down, wide)
    c, e2, w2 = hand.way([first, *poses[1:]], hand.arm.gripper_for(0.003), a[-1])
    last = poses[-1]
    d, e3, w3 = hand.way([last, *((last[0] + UP * h, *last[1:]) for h in (0.03, 0.08, 0.12))], wide, c[-1])
    print(f"pull: front now {np.linalg.norm(front - SH) * 1000:.0f} mm out, to {to_r * 1000:.0f}, turned {turn:.0f} deg; "
          f"worst miss mm, deg, deg: down {e1.round(1)}, pull {e2.round(1)}, off {e3.round(1)}", w1 + w2 + w3)
    return wide, a, c, d


def tip(hand, b, lean, most, bite=0.016):
    """Over the back rim, shut on it, and round the front's lower edge toward the robot."""
    u, out = np.array([*b.u, 0]), np.array([*b.v, 0])
    foot = np.array([*b.a, 0]) + u * b.width / 2

    def pose(tilt, off=0.0):
        t, n = np.radians(tilt), np.radians(lean)
        w, dep = np.cos(t) * UP - np.sin(t) * out, np.cos(t) * out + np.sin(t) * UP
        point = -np.cos(n) * w + np.sin(n) * dep
        return foot + dep * (DEPTH - 0.002) + w * (HIGH - bite) - point * off, point, dep

    wide = hand.arm.gripper_for(0.034)
    a, e1, w1 = hand.way([pose(0, h) for h in (0.06, 0.04, 0.025, 0.012, 0.0)], wide)
    tilts = np.arange(0, most + 1, 5)
    c, e2, w2 = hand.way([pose(t) for t in tilts], hand.arm.gripper_for(0.004), a[-1])
    d, e3, w3 = hand.way([pose(0, h) for h in (0.0, 0.02, 0.05, 0.08)], wide, c[0])
    print(f"tip: front {np.linalg.norm(foot - SH) * 1000:.0f} mm out, leaning {lean}, to {most} deg; "
          f"worst miss mm, deg, deg: on {e1.round(1)}, tip {e2.round(1)}, off {e3.round(1)}", w1 + w2 + w3)
    return wide, a, c, d


def pour(hand, b, lean, bearing, most, r=0.25, z=0.30, back=24, front_r=0.19, rim=None, bite=0.016, nearer=0.0, up=0.10):
    """Takes the bin by its back rim, lifts it, turns it over at `bearing` (deg, left of ahead from the
    pan axis) so that it pours out there, and puts it down again at bearing `back`, square to the arm."""
    u, out0 = np.array([*b.u, 0]), np.array([*b.v, 0])
    foot = np.array([*b.a, 0]) + u * b.width / 2

    def at(rim, yaw, tilt, off=0.0):
        out = np.array([np.cos(yaw), np.sin(yaw), 0])
        t, n = np.radians(tilt), np.radians(lean)
        w, dep = np.cos(t) * UP - np.sin(t) * out, np.cos(t) * out + np.sin(t) * UP
        point = -np.cos(n) * w + np.sin(n) * dep
        return rim - w * bite - point * off, point, dep

    yaw0 = np.arctan2(out0[1], out0[0])
    rim0 = foot + out0 * (DEPTH - 0.002) + UP * HIGH
    if rim is not None:  # seen: it may stand on something, higher and askew
        rim0 = rim.mean(0)
        left = rim[0] - rim[1]
        yaw0 = np.arctan2(-left[0], left[1])
        rim0 = rim0 - np.array([np.cos(yaw0), np.sin(yaw0), 0]) * nearer
    high = rim0[2]
    r0, c0 = np.linalg.norm((rim0 - SH)[:2]), np.arctan2(*(rim0 - SH)[:2][::-1])
    c1, c2 = np.radians(bearing), np.radians(back)
    wide, shut = hand.arm.gripper_for(0.045), hand.arm.gripper_for(0.004)

    def held(rr, c, zz, yaw, tilt):
        return at(SH + [rr * np.cos(c), rr * np.sin(c), zz], yaw, tilt)
    poses = [held(r0, c0, high + h, yaw0, 0) for h in (0, 0.01, 0.02, 0.04, 0.06, up)]  # straight up
    n_tip = len(poses)
    for k in np.linspace(0, 1, 13)[1:]:  # square to the arm, over to where it pours, the front going down a little
        c = c0 + (c1 - c0) * k
        poses.append(held(r0 + (r - r0) * k, c, high + up + (z - high - up) * k, yaw0 + (c1 - yaw0) * k, 35 * k))
    n_carry = len(poses)
    poses += [held(r, c1, z, c1, t) for t in np.arange(40, most + 1, 5)]
    n_pour = len(poses)
    stand = front_r + DEPTH
    poses += [held(r, c1, z, c1, t) for t in np.arange(most - 10, 34, -10)]
    poses += [held(r + (stand - r) * k, c1 + (c2 - c1) * k, z + (HIGH + 0.06 - z) * k, c1 + (c2 - c1) * k, 35 - 25 * k)
              for k in np.linspace(0, 1, 11)[1:]]
    poses += [held(stand, c2, HIGH + h, c2, t) for h, t in ((0.04, 7), (0.02, 4), (0.008, 2), (0.002, 0))]
    # the hand can take the rim either way round; only one may have the turns left that the way needs
    tries = []
    for sign in (1, -1):
        on, e1, w1 = hand.way([at(rim0, yaw0, 0, h) for h in (0.06, 0.04, 0.025, 0.012, 0.0)], wide, sign=sign)
        work, e2, w2 = hand.way(poses, shut, on[-1])
        tries.append((max(e1[0], e2[0]) + (e1[1:].max() + e2[1:].max()) / 10 + 5 * len(w1 + w2), sign, on, e1, w1, work, e2, w2))
    _, _, on, e1, w1, work, e2, w2 = min(tries, key=lambda t: t[:2])
    check = brick_test.Checker(hand.arm, real.camera(), [], rim0)
    for k, q in enumerate([*on, *work]):
        if "camera" in check.look(np.r_[q, wide], 0):
            w2.append(f"{k}: near the wide camera")
    off, e3, w3 = hand.way([at(SH + [stand * np.cos(c2), stand * np.sin(c2), HIGH], c2, 0, h) for h in (0.0, 0.02, 0.05, 0.08)], wide, work[-1])
    for name, e in (("on", e1), ("lift and pour", e2), ("off", e3)):
        print(f"{name}: worst miss mm, deg, deg {e.round(1)}")
    lag = [np.abs(np.diff(work, axis=0)).max().round(2)]
    print("bin's front", (np.linalg.norm(foot - SH) * 1000).round(), "mm out, bearing", np.degrees(c0).round(), "heading",
          np.degrees(yaw0).round(), "largest step", lag, w1 + w2 + w3)
    return wide, on, work, off, n_tip, n_carry, n_pour


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["pull", "tip", "pour"])
    a.add_argument("front", type=brick_test.pixels)
    a.add_argument("--along", type=float, default=0.078, help="m along the lip where it is gripped")
    a.add_argument("--to", type=float, default=0.225, help="m from the pan axis the front is pulled to")
    a.add_argument("--lean", type=float, default=15)
    a.add_argument("--most", type=float, default=70)
    a.add_argument("--bearing", type=float, default=-6, help="pour: where, deg left of straight ahead of the pan axis")
    a.add_argument("--back", type=float, default=24, help="pour: where the bin is put down, deg")
    a.add_argument("--rim", type=brick_test.pixels, help="pour: pixels of the back rim top corners, left then right, if the bin does not stand flat")
    a.add_argument("--rim-z", type=float, default=HIGH, help="... and how high the rim is, m (it is 0.107 wide)")
    a.add_argument("--bite", type=float, default=0.024, help="pour: m the finger tips go below the rim (at 0.016 a full bin slipped off)")
    a.add_argument("--nearer", type=float, default=0.0, help="pour: m nearer than --rim says (at the picture right edge it is seen 2 cm too far)")
    a.add_argument("--front-r", type=float, default=0.19, help="pour: m from the pan axis its front is then")
    a.add_argument("--r", type=float, default=0.25, help="pour: m from the pan axis the rim is held")
    a.add_argument("--z", type=float, default=0.30, help="pour: m over the floor")
    a.add_argument("--go", action="store_true")
    o = a.parse_args()
    hand, b = Hand(), brick_test.Bin(real.camera(), o.front)
    if o.what == "pour":
        wide, on, work, off, n_tip, n_carry, n_pour = pour(hand, b, o.lean, o.bearing, o.most, o.r, o.z, o.back, o.front_r,
                                                          None if o.rim is None else real.camera().on_plane(o.rim, o.rim_z), o.bite, o.nearer)
    else:
        wide, on, work, off = pull(hand, b, o.along, o.to) if o.what == "pull" else tip(hand, b, o.lean, o.most)
    if not o.go:
        return
    import sort_loop as s

    def go(qs, grip, speed):
        return s.goto([[*map(float, q), None if grip is None else float(grip)] for q in qs], speed)
    s.ready()
    s.to_start()
    go([s.START], wide, 0.6)
    print("over it:", go(on[:1], wide, 0.4)["result"])
    print("down:", go(on[1:], wide, 0.15)["result"])
    r = go([on[-1]], SHUT, 0.5)
    print("shut, gripper at", r["q"][5])
    if o.what == "pour":
        shot = lambda n: s.subprocess.run(["curl", "-s", "-m", "6", "-o", f"/tmp/pour{n}.jpg", s.CAMERA], check=False)
        print("up:", go(work[1:n_tip], None, 0.1)["result"])
        time.sleep(0.3)
        shot(0)
        print("carry:", go(work[n_tip:n_carry], None, 0.15)["result"])
        print("pour:", go(work[n_carry:n_pour], None, 0.3)["result"])
        for _ in range(4):
            go([work[n_pour - 3], work[n_pour - 1]], None, 0.7)
        time.sleep(0.3)
        shot(1)
        print("down again:", go(work[n_pour:], None, 0.25)["result"])
    elif o.what == "pull":
        print("pull:", go(work[1:], None, 0.12)["result"])
    else:
        print("tip:", go(work[1:], None, 0.25)["result"])
        for k in range(3):  # shake it a little
            go([work[-3], work[-1]], None, 0.6)
        time.sleep(0.5)
        s.subprocess.run(["curl", "-s", "-m", "6", "-o", "/tmp/tipped.jpg", s.CAMERA], check=False)
        print("back:", go(work[::-1][1:], None, 0.25)["result"])
    go([off[0]], wide, 0.5)
    print("off:", go(off[1:], None, 0.2)["result"])
    go([s.HOME[0]], None, 0.4)
    s.to_look()


if __name__ == "__main__":
    main()
