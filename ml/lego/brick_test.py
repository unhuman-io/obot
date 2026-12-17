"""Plans one brick from the floor into one bin for the real arm, from r1's wide picture.

Nothing here moves anything: it writes a plan (joint angles, stage by stage) that arm_run.py
carries out on the robot, and a picture to check it by.

    python brick_test.py FRONT.jpg OUT_DIR --brick "x,y x,y x,y x,y" --bins "x,y x,y; x,y x,y" --to 1

--brick: pixels of the corners of the brick's top face (without the studs), in order round it.
--bins:  for every bin the pixels of its two front corners on the floor, left then right.
--to:    which of them (0 the first) the brick goes in.

The arm begins and ends at the starting position ([arm] start in config/obot1_so101.toml), where
the person with the controller brings it and takes it home from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import real
from find import OPEN, OPEN_LEAST

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
START = np.array([-0.521, 0.315, 0.326, 0.881, -0.521])
BIN_DEPTH, BIN_HEIGHT, BIN_WALL = 0.110, 0.076, 0.006  # m, the yellow bins as the picture shows them (lip 0.03)
OVER = 0.125  # m, finger tips this high on the way
DROP = 0.055  # m, and this high over the floor when they let go in the bin
CLEAR = 0.012  # m, between the arm and anything it passes
PILE_TOP, PILE_STEP = 0.055, 0.0015  # m: a pile is felt for from this high, in steps of this


def pixels(text: str) -> np.ndarray:
    return np.array([[float(v) for v in p.split(",")] for p in text.split()])


class Bin:
    def __init__(self, cam, px):
        a, b = cam.on_plane(px)[:, :2]
        self.width = float(np.linalg.norm(b - a))
        self.u = (b - a) / self.width  # along the front
        self.v = np.array([-self.u[1], self.u[0]])  # to the back: away from the camera
        if self.v @ (a - cam.pos[:2]) < 0:
            self.v = -self.v
        self.a = a
        self.drop = a + self.u * self.width / 2 + self.v * 0.52 * BIN_DEPTH

    def local(self, p):
        d = np.atleast_2d(p)[:, :2] - self.a
        return d @ self.u, d @ self.v

    def holds(self, p, grow=0.0):
        s, t = self.local(p)
        return (s > -grow) & (s < self.width + grow) & (t > -grow) & (t < BIN_DEPTH + grow)

    def outline(self, z):
        c = [self.a, self.a + self.u * self.width]
        c += [c[1] + self.v * BIN_DEPTH, self.a + self.v * BIN_DEPTH]
        return np.array([[*p, z] for p in c])


class Checker:
    """Keeps the arm's mesh off the robot, the camera, the bins and what lies on the floor."""

    def __init__(self, arm, cam, bins, brick_at):
        self.arm, self.cam, self.bins, self.brick_at = arm, cam, bins, brick_at
        self.least = {}

    def look(self, q, inside=None):
        p = self.arm.body_points(q)
        if self.arm.hits_robot(q):
            return "touches the robot"
        near = np.hypot(*(p[:, :2] - self.cam.pos[:2]).T) < 0.025 + CLEAR
        if np.any(near & (np.abs(p[:, 2] - self.cam.pos[2]) < 0.03 + CLEAR)):
            return "touches the wide camera"
        low = p[:, 2] < BIN_HEIGHT + CLEAR
        for k, b in enumerate(self.bins):
            if k == inside:
                s, t = b.local(p)
                edge = BIN_WALL + 0.004
                ok = (s > edge) & (s < b.width - edge) & (t > edge) & (t < BIN_DEPTH - edge)
                if np.any(low & b.holds(p, CLEAR) & ~ok):
                    return f"touches the wall of bin {k}"
            elif np.any(low & b.holds(p, CLEAR)):
                return f"touches bin {k}"
        far = np.hypot(*(p[:, :2] - self.brick_at[:2]).T) > 0.055
        if inside is None and np.any(far & (p[:, 2] < 0.045)):
            return "low over the floor away from the brick"
        return ""

    def way(self, name, points, inside=None):
        for a, b in zip(points, points[1:], strict=False):
            for k in np.linspace(0, 1, max(3, int(np.abs(np.subtract(b, a)).max() / 0.04))):
                q = np.add(a, np.subtract(b, a) * k)
                why = self.look(q, inside)
                if why:
                    raise SystemExit(f"no plan: in stage {name} the arm {why}, at {q.round(2).tolist()}")


def follow(arm, at0, at1, closing, grip, z0, z1, q0, n):
    """Straight line of the finger tips from at0 at height z0 to at1 at z1, n points."""
    out, q = [], q0
    for k in np.linspace(0, 1, n + 1)[1:]:
        q, miss = arm.reach(np.add(at0, np.subtract(at1, at0) * k), closing, grip, z0 + (z1 - z0) * k, q0=q)
        if miss > 0.0015:
            return None
        out.append(q)
    return out


def plan(cam, arm, top_px, bins, to, height, longways=False):
    """A plan for the brick whose top face has these corners."""
    top = cam.on_plane(top_px, height)
    at, (a, b) = top.mean(0), (top[1] - top[0] + top[2] - top[3], top[2] - top[1] + top[3] - top[0])
    sides = np.linalg.norm(a) / 2, np.linalg.norm(b) / 2
    across, width = (a, sides[0]) if (sides[0] < sides[1]) != longways else (b, sides[1])
    print(f"brick: middle x {at[0]:.3f} y {at[1]:.3f} m, {max(sides) * 1000:.1f} x {min(sides) * 1000:.1f} mm seen")
    return plan_at(cam, arm, at, across[:2], width, bins, to)


def plan_at(cam, arm, at, across, width, bins, to, pile=False):
    """A plan for something at `at` (x, y in m), gripped across `across` where it is `width` wide.
    pile: it lies on or among others, nobody knows how high: the fingers come down slowly from
    PILE_TOP until they feel something, and shut there on what is between them."""
    at, across = np.asarray(at, float), np.asarray(across, float) / np.linalg.norm(across)
    if not 0.004 < width < 0.034:
        raise SystemExit("no plan: that is not a width the gripper is meant for (4 to 34 mm)")
    target = bins[to]
    wide, touch = arm.gripper_for(max(width + OPEN, OPEN_LEAST)), arm.gripper_for(width)
    check, reasons = Checker(arm, cam, bins, at), []
    for sign in (1, -1):
        c = across * sign
        hover, miss = arm.reach(at, c, wide, 0.08)
        if miss > 0.0015:
            reasons.append("cannot point down over the brick")
            continue
        if pile:
            down = follow(arm, at, at, c, wide, 0.08, PILE_TOP, hover, 3)
            feel = down and follow(arm, at, at, c, wide, PILE_TOP - PILE_STEP, -0.006, down[-1],
                                   round((PILE_TOP + 0.006) / PILE_STEP) - 1)
            top = feel and arm.reach(at, c, wide, OVER, q0=hover)
            up = feel and top[1] <= 0.0015 and [hover, top[0]]  # straight up again from wherever it stopped
        else:
            down = follow(arm, at, at, c, wide, 0.08, 0.010, hover, 5)
            feel = down and follow(arm, at, at, c, wide, 0.009, -0.007, down[-1], 16)
            up = down and follow(arm, at, at, c, wide, 0.012, OVER, down[-1], 6)
        if not (down and feel and up):
            reasons.append("cannot go straight down to the brick")
            continue
        best = None
        for turn in np.radians(np.arange(0, 360, 15)):  # how the hand is turned over the bin
            d = np.cos(turn) * target.u + np.sin(turn) * target.v
            over, miss = arm.reach(target.drop, d, wide, OVER, q0=np.r_[up[-1][:4], up[-1][4], wide])
            if miss > 0.0015:
                continue
            into = follow(arm, target.drop, target.drop, d, wide, OVER, DROP, over, 4)
            if into and not any(check.look(q, to) for q in into):
                cost = np.abs(over - up[-1]).max()
                if best is None or cost < best[0]:
                    best = cost, over, into
        if best is None:
            reasons.append("cannot reach into that bin")
            continue
        _, over, into = best
        start = np.r_[START, wide]
        try:
            check.way("hover", [start, hover])
            check.way("down", [hover, *down, *(feel if pile else feel[:10])])
            check.way("lift", [feel[-1] if pile else down[-1], *up])
            check.way("carry", [up[-1], over])
            check.way("into the bin", [over, *into], to)
            check.way("leave", [over, start])
        except SystemExit as e:
            reasons.append(str(e))
            continue
        mid, loose = (feel[len(feel) // 2], 1.0) if pile else (feel[9], 0.15)
        def hold(qs):
            return [[*q[:5].tolist(), None] for q in qs]  # None: the gripper stays as it is
        return dict(joints=JOINTS, brick=at.tolist(), width=float(width), bin=target.drop.tolist(), stages=[
            dict(name="hover", kind="path", start=START.tolist(), points=[[*START.tolist(), wide], hover.tolist()], speed=0.4),
            dict(name="down", kind="path", start=hover[:5].tolist(), points=[q.tolist() for q in down], speed=0.25),
            dict(name="feel", kind="feel", start=down[-1][:5].tolist(), points=[q.tolist() for q in feel], speed=0.15,
                 skip=3 if pile else 0),
            dict(name="grip", kind="grip", start=mid[:5].tolist(), loose=loose, touch=float(touch),
                 least=float(max(arm.lo[5], touch - 0.40)), speed=0.4),
            dict(name="lift", kind="path", start=mid[:5].tolist(), loose=loose, points=hold(up), speed=0.25),
            dict(name="carry", kind="path", start=up[-1][:5].tolist(), points=hold([over]), speed=0.4),
            dict(name="lower", kind="path", start=over[:5].tolist(), points=hold(into), speed=0.25),
            dict(name="let_go", kind="open", start=into[-1][:5].tolist(), to=float(wide), speed=0.6),
            dict(name="leave", kind="path", start=into[-1][:5].tolist(),
                 points=hold([*into[::-1][1:], over, start]), speed=0.4),
        ])
    raise SystemExit("no plan: " + "; ".join(reasons))


def draw(src, dst, cam, arm, p, top_px, bins, to):
    import cv2
    im = src.copy() if isinstance(src, np.ndarray) else cv2.imread(str(src))
    def line(pts, colour):
        return cv2.polylines(im, [np.round(cam.project(pts)).astype(int)], True, colour, 2)
    cv2.polylines(im, [top_px.round().astype(int)], True, (0, 255, 0), 2)
    for k, b in enumerate(bins):
        for z in (0.0, BIN_HEIGHT):
            line(b.outline(z), (0, 255, 0) if k == to else (160, 160, 160))
    feel = next(s for s in p["stages"] if s["name"] == "feel")["points"][8]
    for link, colour in ((real.FIX, (0, 0, 255)), (real.MOV, (0, 255, 255))):
        line(arm.tip(link, feel), colour)
    drop = [*next(s for s in p["stages"] if s["name"] == "lower")["points"][-1][:5], feel[5]]
    for link, colour in ((real.FIX, (0, 0, 255)), (real.MOV, (0, 255, 255))):
        line(arm.tip(link, drop), colour)
    cv2.imwrite(str(dst), im)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("picture", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--brick", required=True, type=pixels)
    a.add_argument("--bins", required=True, type=lambda t: [pixels(p) for p in t.split(";")])
    a.add_argument("--to", type=int, default=0)
    a.add_argument("--height", type=float, default=0.0096, help="m, the brick's without its studs (plate 0.0032)")
    a.add_argument("--longways", action="store_true", help="grip across the longer side: something is in the way at the other")
    o = a.parse_args()
    cam, arm = real.camera(), real.Arm()
    bins = [Bin(cam, px) for px in o.bins]
    for k, b in enumerate(bins):
        print(f"bin {k}: {b.width * 1000:.0f} mm wide, drop at x {b.drop[0]:.3f} y {b.drop[1]:.3f}")
    p = plan(cam, arm, o.brick, bins, o.to, o.height, o.longways)
    o.out.mkdir(parents=True, exist_ok=True)
    (o.out / "plan.json").write_text(json.dumps(p, indent=1))
    draw(o.picture, o.out / "plan.jpg", cam, arm, p, o.brick, bins, o.to)
    print("stages: " + ", ".join(s["name"] for s in p["stages"]) + f"; written to {o.out}")


if __name__ == "__main__":
    main()
