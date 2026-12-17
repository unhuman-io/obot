"""Chooses a piece of Lego in r1's wide picture by itself and plans it into a bin. Moves nothing.

    python pick.py "FRONT*.jpg" OUT_DIR BINS.json [--not "x,y x,y"] [--to K]

BINS.json: for every bin the pixels of its two front corners on the floor, left then right (they
stay where they are, so they are marked once). Takes the piece it can plan for that lies freest,
nearest and fits best, into bin K, or the nearest one it can reach. --not: places (m) of pieces to leave,
which were tried before. Writes plan.json (for arm_run.py), plan.jpg and found.jpg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import brick_test
import find
import real
from detect_net import Detector


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pictures")
    a.add_argument("out", type=Path)
    a.add_argument("bins", type=Path)
    a.add_argument("--not", dest="leave", type=brick_test.pixels, default=np.empty((0, 2)))
    a.add_argument("--to", type=int)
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

    made = None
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
        if made:
            break
    if not made:
        raise SystemExit("nothing here that can be picked up")
    plan, p, k, i = made
    plan["height"] = p.top
    (o.out / "plan.json").write_text(json.dumps(plan, indent=1))
    turn = np.arctan2(p.closing[0][1], p.closing[0][0])
    c, s = np.cos(turn), np.sin(turn)
    top = [[*(p.at + u * np.array([c, s]) * p.sides[0] / 2 + v * np.array([-s, c]) * p.sides[1] / 2), p.top]
           for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    brick_test.draw(bgr, o.out / "plan.jpg", cam, arm, plan, cam.project(top), bins, k)
    print(f"gripped across {p.sides[i] * 1000:.0f} mm; written to {o.out}")


if __name__ == "__main__":
    main()
