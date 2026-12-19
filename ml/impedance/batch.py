"""Sweeps on r1, one after another, each aimed from a new picture. Runs on the PC (obot-ml's Python).

    python batch.py OUT_DIR [--tries 5] [--look]

Every try: pictures with the arm folded, aim.py picks the piece, trial.py --grasp on the robot picks it
up, shows it for 2 s and puts it back. --look only says what it would go for. The robot is enabled
only while the arm moves, and disabled at the end, whatever happens; the arm must be free (ask first). It stops
at the first try that does not end with the arm home, and when nothing lies right. OUT_DIR/N.jpg
shows each piece on the floor before, held up and after: whether it was picked up is for the eye,
the gripper does not tell.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aim  # noqa: E402  (puts ml/lego on the path)

SSH = ["ssh", "-q", "-o", "ConnectTimeout=8"]
PY = "~/obot-venv/bin/python"


def robot(host: str, command: str, timeout: float = 30) -> str:
    """Runs it with stdin held open (arm_run.py stops when that closes)."""
    p = subprocess.Popen([*SSH, host, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    t = threading.Thread(target=lambda: lines.extend(p.stdout), daemon=True)
    t.start()
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.stdin.close()  # the arm stops and holds
        p.wait(10)
        raise
    t.join(2)
    return "".join(lines)


def pictures(host: str, paths: list[Path]):
    """All in one connection: while four were made one after another obot-rtd lost the servos for a
    moment (a fault, the arm limp; it was folded; r1, 2026-12-19)."""
    raw = subprocess.run([*SSH, host, f"for i in $(seq {len(paths)}); do curl -s http://localhost:8080/camera/front.jpg | base64 -w0; echo; sleep 0.2; done"],
                         stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=True).stdout
    for path, line in zip(paths, raw.split(), strict=True):
        path.write_bytes(base64.b64decode(line))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--plates", action="store_true", help="only plates lie there, nothing higher")
    ap.add_argument("--bins", type=Path, help="the Lego sorter's bins (JSON: the front edges in the wide picture): drop it in the nearest, instead of putting it back")
    ap.add_argument("--look", action="store_true")
    ap.add_argument("--host", default="r1")
    ap.add_argument("--there", default="~/impedance2", help="trial.py, the policy and the configuration on the robot")
    ap.add_argument("--net", default=Path.home() / "obot-data/lego/detect3/detect_net.pt")
    o = ap.parse_args()
    import cv2
    import find
    import real
    from detect_net import Detector

    o.out.mkdir(parents=True, exist_ok=True)
    cam = real.camera()
    bins = []
    if o.bins:
        import brick_test

        bins = [brick_test.Bin(cam, np.array(b, float)) for b in json.loads(o.bins.read_text())]
    lens, net, arm, real_arm = find.Lens(cam), Detector(o.net, "cpu"), aim.armlib.Arm.from_config(), real.Arm()
    log, enabled = [], False
    try:
        for n in range(1, o.tries + 1):
            pictures(o.host, [o.out / f"{n}_P{k}.jpg" for k in range(4)])
            found = aim.look(str(o.out / f"{n}_P*.jpg"), lens, net, arm, real_arm, plates_only=o.plates)
            good = [f for f in found if f[1] is not None]
            if not good:
                print("nothing lies right:", "; ".join(sorted({f[4] for f in found})))
                break
            p, goal, width, roll, _ = good[0]
            opening = 0.6 if abs(roll) < 0.6 else 0.5  # see sim.SweepEnv.reset
            print(f"{n}: {width * 1000:.0f} mm at {p.at.round(3).tolist()}, wrist at {np.degrees(roll):.0f} degrees, goal {goal.round(4).tolist()}", flush=True)
            into = ""
            if bins:
                q = arm.ik_exact(aim.armlib.sweep_pose(arm, goal, -0.2426, real_arm.gripper_for(width), roll), np.array([0, 0.8, 0.4, 0.4]))
                try:
                    way, k = aim.into_bin(real_arm, cam, bins, p.at, width, np.r_[q, roll, 0.0])
                except SystemExit as e:
                    print(f"   no way into a bin: {e}")
                    break
                print(f"   then into bin {k}")
                into = f" --into '{json.dumps(way)}'"
            if o.look:
                break
            frames = f"{o.there}/batch/{n}"
            robot(o.host, f"mkdir -p {frames} && rm -f {frames}/*.jpg")
            enabled = True
            print(robot(o.host, f"{PY} ~/lego/arm_goto.py enable").strip())
            camera = threading.Thread(target=robot, args=(o.host, f"cd {o.there} && {PY} frames.py batch/{n} 40", 60), daemon=True)
            camera.start()
            said = robot(o.host, f"cd {o.there} && {PY} record.py batch/{n}.npz 38 & cd {o.there} && {PY} trial.py policy --goal {goal[0]:.4f} "
                                 f"{goal[1]:.4f} --roll {roll:.3f} --press 2.5 --open {opening} --close-time 2.5 --grasp{into}", 60)
            print("   " + said.strip().replace("\n", "\n   "), flush=True)
            home = any(x.startswith("home") for x in said.splitlines())
            if home:  # folded: idle while pictures go back and forth
                robot(o.host, f"{PY} ~/lego/arm_goto.py disable")
                enabled = False
            camera.join(50)
            pictures(o.host, [o.out / f"{n}_after.jpg"])
            subprocess.run(["rsync", "-a", "-e", "ssh -q", f"{o.host}:{o.there.replace('~/', '')}/batch/", str(o.out / "robot")], check=False)
            log.append(dict(n=n, at=p.at.tolist(), width=width, roll=roll, goal=goal.tolist(), home=home, said=said))
            (o.out / "log.json").write_text(json.dumps(log, indent=1))
            strip(o.out, n, cv2)
            if not home or "STOPPED" in said:
                print("stopping here")
                break
    finally:
        if enabled:
            time.sleep(0.5)
            print(robot(o.host, f"{PY} ~/lego/arm_goto.py disable").strip())
    return 0


def strip(out: Path, n: int, cv2) -> None:
    """Before, held up (the middle of the 2 s), after."""
    rec = np.load(out / f"robot/{n}.npz")
    t = rec["t_mono_ns"]
    swept = np.flatnonzero(rec["joint_mode"][:, 2] == 3)
    if not len(swept):
        return
    names = sorted((out / f"robot/{n}").glob("*.jpg"), key=lambda f: int(f.stem))
    when = np.array([int(f.stem) for f in names])
    up = names[int(np.abs(when - (t[swept[-1]] + 3.2e9)).argmin())]
    row = [cv2.resize(cv2.imread(str(f))[200:760, 300:1000], (560, 448)) for f in (out / f"{n}_P0.jpg", up, out / f"{n}_after.jpg")]
    cv2.imwrite(str(out / f"{n}.jpg"), np.hstack(row))


if __name__ == "__main__":
    sys.exit(main())
