"""The bin as a broom: r1's arm takes a bin by its back rim, pours it out, and with it on end, its bottom
away from the robot, drags what lies past the arm's reach nearer. The hand alone gets to about 31 cm
from the pan axis, the bin's edge to about 43.

    python sweep.py plan "x,y x,y" RIM_Z --strokes 30,18,6      # moves nothing: PLAN.pkl, and how well it can be done
    python sweep.py grip | pour | stroke K | down | release     # one step of it; look at a picture in between

"x,y x,y": pixels of the back rim's top corners, left then right seen from the bin's front. RIM_Z (m):
so that the rim comes out 0.105 m wide (3 mm of height are 15 mm of distance at the picture's edge).
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np

import sort_loop as s

PLAN = Path("/tmp/sweep.pkl")
TILT = 88.0  # deg: on end, the lip's edge and the bottom's edge both at the floor


def make(o) -> None:
    import real
    import tip_bin as t
    hand = t.Hand()
    rim = real.camera().on_plane(o.rim, o.rim_z)
    left = rim[0] - rim[1]
    yaw0 = np.arctan2(-left[0], left[1])
    mid = rim.mean(0) - np.array([np.cos(yaw0), np.sin(yaw0), 0]) * o.nearer
    r0, c0 = np.linalg.norm((mid - t.SH)[:2]), np.arctan2(*(mid - t.SH)[:2][::-1])
    print(f"rim {np.linalg.norm(left) * 1000:.0f} mm wide, {r0 * 1000:.0f} mm out at {np.degrees(c0):.0f} deg, heading {np.degrees(yaw0):.0f}")

    def at(r, c, z, yaw, tilt, off=0.0):
        out = np.array([np.cos(yaw), np.sin(yaw), 0])
        a, n = np.radians(tilt), np.radians(o.lean)
        w, dep = np.cos(a) * t.UP - np.sin(a) * out, np.cos(a) * out + np.sin(a) * t.UP
        point = -np.cos(n) * w + np.sin(n) * dep
        return t.SH + [r * np.cos(c), r * np.sin(c), z] - w * 0.018 - point * off, point, dep

    h0, up, wide, shut = o.rim_z, 0.10, hand.arm.gripper_for(0.045), hand.arm.gripper_for(0.004)
    cp, rp, zp = np.radians(o.pour), 0.25, 0.32
    seg = {"lift": [at(r0, c0, h0 + h, yaw0, 0) for h in (0, 0.01, 0.02, 0.04)]}
    seg["carry"] = [at(r0, c0, h0 + h, yaw0, 0) for h in (0.06, up)]
    seg["carry"] += [at(r0 + (rp - r0) * k, c0 + (cp - c0) * k, h0 + up + (zp - h0 - up) * k, yaw0 + (cp - yaw0) * k, 35 * k)
                     for k in np.linspace(0, 1, 13)[1:]]
    seg["pour"] = [at(rp, cp, zp, cp, a) for a in np.arange(40, 111, 5)]
    stand, last = t.DEPTH + 0.003 + o.over, (rp, cp, zp, 110.0)
    for n, deg in enumerate(o.strokes):
        c = np.radians(deg)
        go = [tuple(a + (b - a) * k for a, b in zip(last, (o.far, c, stand + 0.07, TILT))) for k in np.linspace(0, 1, 9)[1:]]
        seg[f"over{n}"] = [at(r, b, z, b, a) for r, b, z, a in go]
        seg[f"set{n}"] = [at(o.far, c, stand + h, c, TILT) for h in (0.045, 0.02, 0.0)]
        seg[f"drag{n}"] = [at(r, c, stand, c, TILT) for r in np.linspace(o.far, o.near, 10)[1:]]
        seg[f"off{n}"] = [at(o.near, c, stand + h, c, TILT) for h in (0.02, 0.07)]
        last = (o.near, c, stand + 0.07, TILT)
    cb, rb = np.radians(o.back), 0.185 + t.DEPTH
    seg["down"] = [at(*(a + (b - a) * k for a, b in zip(last[:3], (rp, cp, zp))), last[1] + (cp - last[1]) * k, TILT + (35 - TILT) * k)
                   for k in np.linspace(0, 1, 9)[1:]]
    seg["down"] += [at(rp + (rb - rp) * k, cp + (cb - cp) * k, zp + (t.HIGH + 0.08 - zp) * k, cp + (cb - cp) * k, 35 - 25 * k)
                    for k in np.linspace(0, 1, 11)[1:]]
    seg["down"] += [at(rb, cb, t.HIGH + h, cb, a) for h, a in ((0.05, 7), (0.025, 4), (0.01, 2), (0.002, 0))]
    best = None
    for sign in (1, -1):
        on, e, why = hand.way([at(r0, c0, h0, yaw0, 0, h) for h in (0.06, 0.04, 0.025, 0.012, 0.0)], wide, sign=sign)
        q, out, rows = on[-1], {"on": on}, [("on", e, why)]
        for name, poses in seg.items():
            out[name], e, why = hand.way(poses, shut, q)
            q = out[name][-1]
            rows.append((name, e, why))
        out["off"], e, why = hand.way([at(rb, cb, t.HIGH, cb, 0, h) for h in (0.0, 0.02, 0.05, 0.08)], wide, q)
        rows.append(("off", e, why))
        bad = max(r[1][0] for r in rows) + max(r[1][1:].max() for r in rows) / 10 + 5 * sum(len(r[2]) for r in rows)
        if best is None or bad < best[0]:
            best = bad, out, rows
    for name, e, why in best[2]:
        print(f"  {name:7s} worst miss {e[0]:.1f} mm, {e[1]:.0f} and {e[2]:.0f} deg", "; ".join(why))
    PLAN.write_bytes(pickle.dumps((best[1], float(wide), t.SHUT)))


def go(qs, grip=None, speed=0.2) -> dict:
    return s.goto([[*map(float, q), grip] for q in qs], speed)


def shot(name: str) -> None:
    time.sleep(0.5)
    subprocess.run(["curl", "-s", "-m", "6", "-o", f"/tmp/sweep_{name}.jpg", s.CAMERA], check=False)


def main() -> None:
    from brick_test import pixels
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["plan", "grip", "pour", "stroke", "down", "release"])
    a.add_argument("rim", nargs="?", default="0")
    a.add_argument("rim_z", nargs="?", type=float)
    a.add_argument("--strokes", type=lambda v: [float(x) for x in v.split(",")], default=[30, 18, 6], help="deg left of ahead from the pan axis")
    a.add_argument("--far", type=float, default=0.385, help="m from the pan axis to the rim; the bin's edge is 4 to 7 cm further")
    a.add_argument("--near", type=float, default=0.265)
    a.add_argument("--over", type=float, default=0.004, help="m the edge is held over the floor")
    a.add_argument("--nearer", type=float, default=0.0)
    a.add_argument("--lean", type=float, default=10)
    a.add_argument("--pour", type=float, default=0, help="deg where it is poured out first")
    a.add_argument("--back", type=float, default=-62, help="deg where the bin is put down at the end")
    o = a.parse_args()
    if o.what == "plan":
        o.rim = pixels(o.rim)
        return make(o)
    q, wide, shut = pickle.loads(PLAN.read_bytes())
    if o.what == "grip":
        s.ready()
        s.to_start()
        go([s.START], wide, 0.6)
        go(q["on"][:1], wide, 0.4)
        go(q["on"][1:], wide, 0.15)
        print("gripper", go(q["on"][-1:], shut, 0.5)["q"][5])
        print("gripper", go(q["lift"][1:], None, 0.1)["q"][5])
        shot("grip")
    elif o.what == "pour":
        go(q["carry"], None, 0.15)
        go(q["pour"], None, 0.3)
        for _ in range(4):
            go([q["pour"][-3], q["pour"][-1]], None, 0.7)
        shot("pour")
    elif o.what == "stroke":
        k = int(o.rim)
        go(q[f"over{k}"], None, 0.25)
        go(q[f"set{k}"], None, 0.1)
        shot(f"set{k}")
        print("drag:", go(q[f"drag{k}"], None, 0.15)["result"])
        shot(f"drag{k}")
        go(q[f"off{k}"], None, 0.15)
    elif o.what == "down":
        go(q["down"], None, 0.2)
        go(q["off"][:1], wide, 0.5)
        go(q["off"][1:], None, 0.2)
        go([s.HOME[0]], None, 0.4)
        s.to_look()
        shot("end")
    else:
        go(q["lift"][::-1], None, 0.1)
        go(q["on"][-1:], wide, 0.4)
        go(q["on"][::-1], None, 0.2)
        go([s.HOME[0]], None, 0.4)
        s.to_look()


if __name__ == "__main__":
    main()
