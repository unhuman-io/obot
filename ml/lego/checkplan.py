"""checkplan.py SWEEP.pkl STROKES FAR: does the arm in this plan come near the wide camera or the robot, does the held bin
come near the camera or the other marked bins at its strokes? Moves nothing."""
import json
import os
import pickle
import sys

sys.path.insert(0, ".")
import numpy as np

import brick_test
import real

cam, arm = real.camera(), real.Arm()
q, wide, shut = pickle.load(open(sys.argv[1], "rb"))
bins = [brick_test.Bin(cam, np.array(b, float)) for b in json.load(open(os.path.expanduser("~/obot-data/r1_sort/bins_now.json")))]
check = brick_test.Checker(arm, cam, [], np.zeros(2))
bad = set()
for name, qs in q.items():
    for a in qs:
        why = check.look(np.r_[a, wide if name in ("on", "off") else 0.0], 0)
        if why:
            bad.add((name, why))
print("arm:", sorted(bad) or "clear of the robot and the wide camera")
far = float(sys.argv[3])
for deg in [float(v) for v in sys.argv[2].split(",")]:
    c = np.radians(deg)
    out, side = np.array([np.cos(c), np.sin(c)]), np.array([-np.sin(c), np.cos(c)])
    # the bin on end: from the rim 7.5 cm outward, 11 cm wide, dragged from far to 0.28
    pts = np.array([real.SHOULDER + out * r + side * w for r in np.linspace(0.27, far + 0.08, 12) for w in np.linspace(-0.057, 0.057, 7)])
    hit = [k for k, b in enumerate(bins[:3]) if np.any(b.holds(pts, 0.01))]
    near = np.linalg.norm(pts - cam.pos[:2], axis=1).min()
    print(f"stroke {deg:.0f}: {'MEETS BIN ' + str(hit) if hit else 'clear of the other bins'}, {100 * near:.0f} cm from the wide camera")
