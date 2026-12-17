"""turn_base.py DEGREES BINS_IN BINS_OUT: r1's base a little on the spot, and the bins' marks moved along
by what the floor's flecks say (run from ml/lego with the loop stopped and the arm at its look pose)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import sort_loop as s

deg, bins_in, bins_out = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
work = Path.home() / "obot-data/r1_sort/turn"
subprocess.run(["scp", "-q", "arm_run.py", "arm_goto.py", "r1:lego/"], check=True)
s.ready()
s.to_look()
before = s.pictures(work / "before")
code, out = s.ssh(f"cd {s.REMOTE} && {s.PY} arm_goto.py turn {deg}", 60)
print("turn:", s.last_json(out) or out[-300:])
after = s.pictures(work / "after")

import find  # noqa: E402 (slow to load: after the robot has moved)
import real  # noqa: E402

cam = real.camera()
lens = find.Lens(cam)
got = find.moved(find.load(before), find.load(after), lens)
if got is None:
    sys.exit("cannot tell from the floor how the base moved: bins not updated")
m, n = got
print(f"flecks {n}: floor turned {np.degrees(np.arctan2(m[1, 0], m[0, 0])):.2f} deg, shifted {(m[:, 2] * 1000).round(1)} mm")
old = np.array(json.loads(bins_in.read_text()), float)
new = np.array([cam.project(np.column_stack([cam.on_plane(q)[:, :2] @ m[:, :2].T + m[:, 2], [0, 0]])) for q in old])
bins_out.write_text(json.dumps(new.round(1).tolist()))
print("bins now:", new.round(0).tolist())
