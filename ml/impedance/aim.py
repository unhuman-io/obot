"""Where to sweep (trial.py --goal) to pick up a piece in r1's wide picture. Moves nothing.

    python aim.py "FRONT*.jpg" [--thin 0.006] [--out PICTURE.jpg]

The Lego sorter's eyes (ml/lego find.py, good to about 3 mm) find the pieces; a sweep can take one
that lies free, is thin, no wider than the jaws open, and has a side square to the arm to 0.45 rad:
the wrist roll stays at 0, so the jaws shut along the line from the pan axis. The goal is in arm.py's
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

TURN = 0.45  # rad off square: the jaws turn a plate square as they shut (in sim.PickEnv 0.3 was the most)
RADIUS = (0.155, 0.245)  # m from the pan axis, a little more than trained
PAN = (-1.3, 0.5)
WIDE = (0.008, 0.034)  # m


def goal_for(arm: armlib.Arm, real_arm, at, width: float, floor: float = -0.2426) -> tuple[np.ndarray, float] | None:
    """(goal in the task frame, what is left of the miss in m), the jaws `width` apart."""
    import real

    grip = real_arm.gripper_for(width)
    g = np.asarray(at) - real.SHOULDER
    miss = np.inf
    for _ in range(8):
        q = arm.ik_exact(armlib.sweep_pose(arm, g, floor, grip), np.array([0, 0.8, 0.4, 0.4]))
        if q is None:
            return None
        e = np.asarray(at) - real_arm.middle(np.r_[q, 0.0, grip])[:2]
        miss = float(np.linalg.norm(e))
        if miss < 2e-4:
            break
        g = g + e
    return g, miss


def by_shape(mask, lens) -> list:
    """Plates by their outline: what is not floor, 1 to 5 cm either way, and fills its rectangle. Taken to
    be 3.2 mm high. The detector passes some over (a black one lying quite alone on 2026-12-18) and
    sees others too small: of a light tile its top only, 12.6 mm of 16, for the line between the top
    and the shaded side is floor-coloured. Such gaps are closed here first."""
    import cv2
    import find

    out = []
    seen = (mask > 0).astype(np.uint8)
    piece_of = cv2.connectedComponents(seen)[1]
    mask = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 400:
            continue
        # The lamp's glare on the floor is many specks, joined up; a plate is mostly one piece.
        whole = np.bincount(piece_of[label == k], minlength=2)[1:].max()
        if whole < 0.6 * stats[k, cv2.CC_STAT_AREA]:
            continue
        edge = max(cv2.findContours((label == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
        flat = lens.on_plane(edge.astype(float), 0.0016)[:, :2].astype(np.float32) * 1000
        (x, y), (a, b), turn = cv2.minAreaRect(flat)
        if not (10 < min(a, b) and max(a, b) < 52) or cv2.contourArea(cv2.convexHull(flat)) < 0.8 * a * b:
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
    """(piece, goal or None, width, turn, why not)"""
    import real

    out = []
    for p in pieces:
        line = p.at - real.SHOULDER
        line = line / np.linalg.norm(line)
        off = [float(np.arccos(np.clip(abs(c @ line), 0, 1))) for c in p.closing]
        i = int(np.argmin(off))
        why, goal = "", None
        if not p.alone:
            why = "lies among others, or has no clear shape"
        elif p.top > thin:
            why = f"{p.top * 1000:.0f} mm high"
        elif not WIDE[0] < p.sides[i] < WIDE[1]:
            why = f"{p.sides[i] * 1000:.0f} mm the way the jaws shut"
        elif off[i] > TURN:
            why = f"turned {np.degrees(off[i]):.0f} degrees from the arm"
        elif p.free[i] < 0.95:
            why = "no free floor for both jaws"
        else:
            got = goal_for(arm, real_arm, p.at, p.sides[i])
            if got is None or got[1] > 1e-3:
                why = "out of reach"
            else:
                goal = got[0]
                pan = np.arctan2(goal[1], goal[0]) / arm.turn_sign
                if not (RADIUS[0] < np.linalg.norm(goal) < RADIUS[1] and PAN[0] < pan < PAN[1]):
                    why, goal = f"{np.linalg.norm(goal) * 100:.0f} cm out at pan {pan:.2f}: not where the policy was trained", None
        out.append((p, goal, p.sides[i], off[i], why))
    return sorted(out, key=lambda x: (x[1] is None, x[3] + 5 * abs(np.linalg.norm(x[0].at - real.SHOULDER) - 0.2)))


def look(pictures: str, lens, net, arm, real_arm, thin: float = 0.006, out: Path | None = None,
         plates_only: bool = False):
    """targets() of what lies in the pictures. plates_only: somebody has put out plates and nothing higher
    (the detector takes plates with studs for 10 mm bricks)."""
    import find

    pieces, view, mask = find.find(find.load(pictures), net, lens)
    plates = by_shape(mask, lens)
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
    for p, goal, width, turn, why in found:
        print(json.dumps(dict(goal=None if goal is None else goal.round(4).tolist(), at=p.at.round(4).tolist(), width=round(width, 4),
                              high=round(p.top, 4), turned=round(turn, 3), score=round(float(p.score), 2), why=why)))
    return 0 if any(g is not None for _, g, *_ in found) else 1


if __name__ == "__main__":
    sys.exit(main())
