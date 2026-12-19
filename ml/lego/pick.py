"""Chooses a piece of Lego in r1's wide picture by itself and plans it into a bin. Moves nothing.

    python pick.py "FRONT*.jpg" OUT_DIR BINS.json [--not "x,y x,y"] [--to K]

BINS.json: for every bin the pixels of its two front corners on the floor, left then right (they
stay where they are, so they are marked once). Takes the piece it can plan for that lies freest,
nearest and fits best, into bin K, or the nearest one it can reach. --not: places (m) of pieces to leave,
which were tried before. Writes plan.json (for arm_run.py), plan.jpg and found.jpg, and found.json:
every piece seen, with its colour, size and why it was or was not taken (show.py). That is also
sent to the robot's page (--show; "" not to), which draws the pieces in its 3D view of the arm.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

import brick_test
import find
import real
import show
from detect_net import Detector


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pictures")
    a.add_argument("out", type=Path)
    a.add_argument("bins", type=Path)
    a.add_argument("--not", dest="leave", type=brick_test.pixels, default=np.empty((0, 2)))
    a.add_argument("--to", type=int)
    a.add_argument("--pile", action="store_true",
                   help="with nothing lying free, reach into a pile: down until something is felt, and shut there")
    a.add_argument("--show", default=os.environ.get("OBOT_SHOW", "http://r1:8080/api/objects"),
                   help='where to send what was found (the robot page\'s /api/objects); "": nowhere')
    a.add_argument("--net", default=Path.home() / "obot-data/lego/detect3/detect_net.pt")
    o = a.parse_args()
    cam, arm = real.camera(), real.Arm()
    bgr, lens = find.load(o.pictures), find.Lens(cam)
    bins = [brick_test.Bin(cam, np.array(b, float)) for b in json.loads(o.bins.read_text())]
    pieces, view, mask = find.find(bgr, Detector(o.net, "cpu"), lens)
    o.out.mkdir(parents=True, exist_ok=True)
    find.draw(view, mask, lens, pieces, o.out / "found.jpg")

    def worth(p):
        """Near is good, free is good, and wide is bad: there is little room between the fingers then."""
        wide = p.sides[p.ways()[0]] if p.ways() else 0.0
        return np.linalg.norm(p.at - real.SHOULDER) - 0.1 * max(p.free) + 10 * max(0.0, wide - 0.020)

    made, whys = None, {}
    for p in sorted(pieces, key=worth):
        name = f"{p.sides[0] * 1000:.0f} x {p.sides[1] * 1000:.0f} mm at x {p.at[0]:.3f} y {p.at[1]:+.3f}"
        if not p.ways():
            why = "no free floor for both fingers" if p.alone else "lies among others, or has no clear shape"
        elif any(np.linalg.norm(p.at - q) < 0.015 for q in o.leave):
            why = "tried before"
        elif any(b.holds([p.at], 0.01)[0] for b in bins):
            why = "is in a bin"
        else:
            why = ""
            for k in [o.to] if o.to is not None else np.argsort([np.linalg.norm(b.drop - real.SHOULDER) for b in bins])[:2]:
                for i in p.ways():
                    try:
                        made = brick_test.plan_at(cam, arm, p.at, p.closing[i], p.sides[i], bins, int(k)), p, int(k), i
                        break
                    except SystemExit as e:
                        why = str(e)
                if made:
                    break
        print(f"{name}: {'TAKE, into bin ' + str(made[2]) if made else why}")
        whys[next(k for k, q in enumerate(pieces) if q is p)] = why
        if made:
            break
    if not made and o.pile:
        made = from_pile(o, cam, arm, pieces, bins, whys) or into_pile(o, cam, arm, mask, lens, bins, pieces)
    tell(o, arm, pieces, view, mask, lens, whys, made)
    if not made:
        raise SystemExit("nothing here that can be picked up")
    plan, p, k, i = made
    plan["height"] = p.top
    plan["pile"] = bool(o.pile and not p.ways())
    (o.out / "plan.json").write_text(json.dumps(plan, indent=1))
    turn = np.arctan2(p.closing[0][1], p.closing[0][0])
    c, s = np.cos(turn), np.sin(turn)
    top = [[*(p.at + u * np.array([c, s]) * p.sides[0] / 2 + v * np.array([-s, c]) * p.sides[1] / 2), p.top]
           for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    brick_test.draw(bgr, o.out / "plan.jpg", cam, arm, plan, cam.project(top), bins, k)
    print(f"gripped across {p.sides[i] * 1000:.0f} mm; written to {o.out}")


def from_pile(o, cam, arm, pieces, bins, whys):
    """The piece among others the detector is surest of that the arm can come down over. Where its
    neighbours are is not known: the fingers feel their way down (brick_test.plan_at, pile)."""
    for p in sorted(pieces, key=lambda p: -p.score):
        name = f"{p.sides[0] * 1000:.0f} x {p.sides[1] * 1000:.0f} mm at x {p.at[0]:.3f} y {p.at[1]:+.3f}"
        if p.ways() or p.score < 0.4 or any(np.linalg.norm(p.at - q) < 0.015 for q in o.leave):
            continue
        if any(b.holds([p.at], 0.01)[0] for b in bins):
            continue
        why = "no side the gripper is meant for"
        for i in sorted((i for i in (0, 1) if 0.004 < p.sides[i] < 0.030), key=lambda i: p.sides[i]):
            for k in [o.to] if o.to is not None else np.argsort([np.linalg.norm(b.drop - real.SHOULDER) for b in bins])[:2]:
                try:
                    made = brick_test.plan_at(cam, arm, p.at, p.closing[i], p.sides[i], bins, int(k), pile=True), p, int(k), i
                except SystemExit as e:
                    why = str(e)
                    continue
                print(f"{name}: TAKE from the pile, into bin {k}")
                whys[next(n for n, q in enumerate(pieces) if q is p)] = ""
                return made
        print(f"{name}: not from the pile either: {why}")
    return None


def into_pile(o, cam, arm, mask, lens, bins, pieces):
    """With no piece made out: the hand goes into the thick of what is not floor, where the arm
    reaches, and takes what it gets hold of. Thickest first, a place tried before not again."""
    import cv2

    thick = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    tried = [np.asarray(q, float) for q in o.leave]
    tries = 0
    for _ in range(400):
        if tries >= 8:
            break
        v, u = np.unravel_index(np.argmax(thick), thick.shape)
        if thick[v, u] < 12:  # px: less than that is a single small piece, or the floor's shine
            break
        cv2.circle(thick, (int(u), int(v)), 45, 0, -1)
        at = lens.on_plane([(u + 0.5, v + 0.5)], 0.015)[0][:2]
        if not (0.15 < at[0] < 0.36 and -0.13 < at[1] < 0.15) or any(np.linalg.norm(at - q) < 0.02 for q in tried):
            continue
        if any(b.holds([at], 0.03)[0] for b in bins):
            continue
        if not any(np.linalg.norm(at - p.at) < 0.04 for p in pieces):
            continue  # dark, but the detector sees no piece near: a shadow (in the sun it was grabbed at for half an hour)
        tries += 1
        out = (at - real.SHOULDER) / np.linalg.norm(at - real.SHOULDER)
        closing = [np.array([-out[1], out[0]]), out]
        for i in (0, 1):
            for k in [o.to] if o.to is not None else np.argsort([np.linalg.norm(b.drop - real.SHOULDER) for b in bins])[:2]:
                try:
                    plan = brick_test.plan_at(cam, arm, at, closing[i], 0.020, bins, int(k), pile=True)
                except SystemExit:
                    continue
                print(f"into the pile at x {at[0]:.3f} y {at[1]:+.3f}: TAKE what is there, into bin {k}")
                return plan, find.Piece(at, 0.02, 0.0, (0.020, 0.020), closing, False, free=[0.0, 0.0]), int(k), i
    return None


def tell(o, arm, pieces, view, mask, lens, whys, made) -> None:
    """found.json (with the way the hand will go), and the same to the robot's page. Never in the
    way of picking."""
    try:
        plan, chosen, k = made[:3] if made else (None, None, None)
        found = show.describe(pieces, view, mask, lens, whys, chosen)
        taking = next((f["label"] for f in found if f["chosen"]), "a handful of the pile")
        note = f"taking {taking} into bin {k}" if made else "nothing to take"
        paths = show.path(arm, plan) if plan else []
        (o.out / "found.json").write_text(json.dumps({"objects": found, "note": note, "paths": paths}, indent=1))
        if o.show and not show.send(o.show, found, note, paths=paths):
            print(f"(could not send what was found to {o.show})")
    except Exception as e:  # noqa: BLE001
        print(f"(could not describe what was found: {e})")


if __name__ == "__main__":
    main()
