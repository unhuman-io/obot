"""Where to sweep (trial.py --goal) to pick up a piece in r1's wide picture. Moves nothing.

    python aim.py "FRONT*.jpg" [--thin 0.006] [--out PICTURE.jpg]

The Lego sorter's eyes (ml/lego find.py, good to about 3 mm) find the pieces; a sweep can take one
that lies free, is thin and no wider than the jaws open, turned any way: the wrist rolls (--roll of
trial.py) until the jaws shut along one of its sides. The goal is in arm.py's
terms, as the policy wants it: the place for which the real tips (real.Arm, which knows that they
are 7 mm to the side and where the arm stands) come together around the piece. Prints JSON, the
nearest to what the policy was trained on first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "lego")]
import arm as armlib  # noqa: E402

RADIUS = (0.155, 0.245)  # m from the pan axis, as trained (sim.SweepEnv.RADIUS)
PAN = (-1.3, 0.5)
WIDE = (0.008, 0.036)  # m; a 32 mm plate's outline, its side in it, is up to 36 mm


def goal_for(arm: armlib.Arm, real_arm, at, width: float, way=None, floor: float = -0.2426) -> tuple[np.ndarray, float, float] | None:
    """(goal in the task frame, the wrist roll, what is left of the miss in m), the jaws `width` apart
    and shutting along the line `way` on the floor (None: wrist roll 0)."""
    import real

    grip = real_arm.gripper_for(width)
    g = np.asarray(at) - real.SHOULDER
    miss, roll = np.inf, 0.0
    for _ in range(12):
        x = armlib.sweep_pose(arm, g, floor, grip, roll)
        q = arm.ik_exact(x, np.array([0, 0.8, 0.4, 0.4]))
        if q is None:
            return None
        e = np.asarray(at) - real_arm.middle(np.r_[q, roll, grip])[:2]
        miss = float(np.linalg.norm(e))
        turn = 0.0
        if way is not None:  # either jaw on either side: a line, not a direction
            want = np.arctan2(way[1], way[0]) - np.arctan2(x[1], x[0])
            turn = (want - roll + np.pi / 2) % np.pi - np.pi / 2
            if abs(roll + turn) > armlib.ROLL:
                turn -= np.sign(roll + turn) * np.pi
        if miss < 2e-4 and abs(turn) < 0.005:
            break
        g, roll = g + e, roll + turn
    return g, roll, miss


EDGE = 95  # grey levels (Sobel): in 35 pictures of r1's floor plates had 106 to 169, the lamp's glare 68 to 84


def by_shape(mask, lens, view) -> list:
    """Plates by their outline: what is not floor, 1 to 5 cm either way, and fills its rectangle. Taken to
    be 3.2 mm high. The detector passes some over (a black one lying quite alone on 2026-12-18) and
    sees others too small: of a light tile its top only, 12.6 mm of 16, for the line between the top
    and the shaded side is floor-coloured. Such gaps are closed here first."""
    import cv2
    import find

    out = []
    smooth = cv2.GaussianBlur(view, (5, 5), 0).astype(np.float32)
    steep = np.sqrt(sum(cv2.Sobel(smooth, cv2.CV_32F, *d, ksize=3) ** 2 for d in ((1, 0), (0, 1)))).max(2)
    steep = cv2.dilate(steep, np.ones((13, 13)))
    mask = cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 400:
            continue
        edge = max(cv2.findContours((label == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
        flat = lens.on_plane(edge.astype(float), 0.0016)[:, :2].astype(np.float32) * 1000
        (x, y), (a, b), turn = cv2.minAreaRect(flat)
        if not (10 < min(a, b) and max(a, b) < 52) or cv2.contourArea(cv2.convexHull(flat)) < 0.8 * a * b:
            continue
        hull = cv2.polylines(np.zeros_like(mask), [cv2.convexHull(edge)], True, 1, 1)
        if np.median(steep[hull > 0]) < EDGE:  # the lamp's glare on the floor fades out
            continue
        at, t = np.array([x, y]) / 1000, np.radians(turn)
        c = np.array([np.cos(t), np.sin(t)])
        piece = find.Piece(at, 0.0032, 0.0, (a / 1000, b / 1000), [c, np.array([-c[1], c[0]])], True)
        rest = (label > 0) & (label != k) & (stats[label, cv2.CC_STAT_AREA] >= 600)  # not the floor's own specks
        for way, side in zip(piece.closing, piece.sides, strict=True):
            free = []
            for f in np.split(find.fingers(at, way, side), 2):
                u, v = np.round(lens.project(np.column_stack([f, np.zeros(len(f))]))).astype(int).T
                inside = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
                free.append(np.mean(inside & ~rest[v.clip(0, mask.shape[0] - 1), u.clip(0, mask.shape[1] - 1)]))
            piece.free.append(float(min(free)))
        out.append(piece)
    return out


def targets(pieces, arm, real_arm, thin: float):
    """(piece, goal or None, width, wrist roll, why not), of each piece's ways the one that rolls least."""
    import real

    out = []
    for p in pieces:
        if not p.alone or p.top > thin:
            out.append((p, None, min(p.sides), 0.0, "lies among others, or has no clear shape" if not p.alone else f"{p.top * 1000:.0f} mm high"))
            continue
        ways = []
        for way, width, free in zip(p.closing, p.sides, p.free, strict=True):
            why, goal, roll = "", None, 0.0
            if not WIDE[0] < width < WIDE[1]:
                why = f"{width * 1000:.0f} mm the way the jaws shut"
            elif free < 0.95:
                why = "no free floor for both jaws"
            else:
                got = goal_for(arm, real_arm, p.at, width, way)
                if got is None or got[2] > 1e-3:
                    why = "out of reach"
                else:
                    goal, roll, _ = got
                    x = armlib.sweep_pose(arm, goal, 0.0, 0.3, roll)
                    pan = np.arctan2(x[1], x[0]) / arm.turn_sign
                    if not (RADIUS[0] < np.linalg.norm(goal) < RADIUS[1] and PAN[0] < pan < PAN[1]):
                        why, goal = f"{np.linalg.norm(goal) * 100:.0f} cm out at pan {pan:.2f}: not where the policy was trained", None
            ways.append((p, goal, width, roll, why))
        out.append(min(ways, key=lambda w: (w[1] is None, abs(w[3]))))
    return sorted(out, key=lambda w: (w[1] is None, abs(w[3]) / 2 + 5 * abs(np.linalg.norm(w[0].at - real.SHOULDER) - 0.2)))


def into_bin(real_arm, cam, bins, at, width: float, sweep_q) -> tuple[list, int]:
    """The way from over `at`, where a sweep that ended at joints sweep_q (6) picked a piece up, into the
    nearest bin there is a way to: (joint angles without the gripper: up, over the bin, down into it; which bin).
    The Lego sorter's planner and its checks (brick_test.py), the gripper taken to be open, its widest."""
    import brick_test as bt
    import real

    q = np.asarray(sweep_q, float)
    way = (real_arm.tip(real.MOV, np.r_[q[:5], 0.5]).mean(0) - real_arm.tip(real.FIX, np.r_[q[:5], 0.5]).mean(0))[:2]
    way, wide = way / np.linalg.norm(way), real_arm.gripper_for(max(width + bt.OPEN, bt.OPEN_LEAST))
    check, whys = bt.Checker(real_arm, cam, bins, np.asarray(at)), []
    low, miss = real_arm.reach(at, way, wide, 0.06, q0=np.r_[q[:5], wide])
    up = None if miss > 0.0015 else bt.follow(real_arm, at, at, way, wide, 0.06, bt.OVER, low, 3)
    if not up:
        raise SystemExit("no way up from there")
    for k in np.argsort([np.linalg.norm(b.drop - real.SHOULDER) for b in bins]):
        b, best = bins[k], None
        for turn in np.radians(np.arange(0, 360, 15)):
            d = np.cos(turn) * b.u + np.sin(turn) * b.v
            over, miss = real_arm.reach(b.drop, d, wide, bt.OVER, q0=up[-1])
            into = None if miss > 0.0015 else bt.follow(real_arm, b.drop, b.drop, d, wide, bt.OVER, bt.DROP, over, 4)
            if into and not any(check.look(x, k) for x in into):
                cost = np.abs(over - up[-1]).max()
                if best is None or cost < best[0]:
                    best = cost, over, into
        if best is None:
            whys.append(f"cannot reach into bin {k}")
            continue
        _, over, into = best
        home = np.r_[-0.0, -0.88, 0.77, 1.17, 0.0, wide]  # trial.HOME's first
        try:
            check.way("lift", [low, *up])
            check.way("carry", [up[-1], over])
            check.way("into the bin", [over, *into], k)
            check.way("leave", [over, home])
        except SystemExit as err:
            whys.append(str(err))
            continue
        return [np.round(x[:5], 4).tolist() for x in (*up, over, *into)], int(k)
    raise SystemExit("; ".join(whys))


def look(pictures: str, lens, net, arm, real_arm, thin: float = 0.006, out: Path | None = None,
         plates_only: bool = False):
    """targets() of what lies in the pictures. plates_only: somebody has put out plates and nothing higher
    (the detector takes plates with studs for 10 mm bricks)."""
    import find

    pieces, view, mask = find.find(find.load(pictures), net, lens)
    plates = by_shape(mask, lens, view)
    # Of a thin piece the outline knows more than the detector; a higher one's outline is not its foot.
    pieces = [p for p in pieces if not ((plates_only or p.top <= thin) and any(np.linalg.norm(p.at - q.at) < 0.012 for q in plates))]
    pieces += [q for q in plates if not any(np.linalg.norm(p.at - q.at) < 0.012 for p in pieces)]
    if out:
        find.draw(view, mask, lens, pieces, out)
    return targets(pieces, arm, real_arm, thin)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures")
    ap.add_argument("--thin", type=float, default=0.006, help="m: no piece higher than this")
    ap.add_argument("--plates", action="store_true", help="only plates lie there, nothing higher")
    ap.add_argument("--out", type=Path, help="a picture of what was found")
    ap.add_argument("--net", default=Path.home() / "obot-data/lego/detect3/detect_net.pt")
    o = ap.parse_args()
    import find
    import real
    from detect_net import Detector

    cam = real.camera()
    found = look(o.pictures, find.Lens(cam), Detector(o.net, "cpu"), armlib.Arm.from_config(), real.Arm(), o.thin, o.out, o.plates)
    for p, goal, width, roll, why in found:
        print(json.dumps(dict(goal=None if goal is None else goal.round(4).tolist(), at=p.at.round(4).tolist(), width=round(width, 4),
                              high=round(p.top, 4), roll=round(roll, 3), score=round(float(p.score), 2), why=why)))
    return 0 if any(g is not None for _, g, *_ in found) else 1


if __name__ == "__main__":
    sys.exit(main())
