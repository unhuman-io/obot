"""Picks Lego off the floor in front of r1 and drops each piece in a bin, over and over, by itself.

Runs on the PC (the detector is here), drives r1 over ssh:

    ~/venvs/obot-ml/bin/python sort_loop.py BINS.json OUT_DIR [--once] [--bin K]

Each round: the arm goes where it is out of the wide camera's view (LOOK), a few pictures are
taken, pick.py chooses a piece and plans it, the plan is copied to r1 and arm_run.py carries it
out stage by stage from the starting position. A stage that stops sends the arm up and back to
the start (arm_goto.py), and that place is not tried again for a while. With nothing to pick it
waits and looks again. When a servo gets warm the arm goes home, the robot is disabled until
every joint is cool, and then it goes on. The wheels are never moved.

Stops (arm home, robot left enabled holding it) on Ctrl-C, or when the robot is disabled by
somebody else, or another program commands it.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R1 = "r1"
PY = "~/obot-venv/bin/python"
REMOTE = "~/lego"
CAMERA = "http://r1:8080/camera/front.jpg"

START = [-0.521, 0.315, 0.326, 0.881, -0.521]
HOME = [  # config/obot1_so101.toml [arm] home
    [0.0, -0.88, 0.77, 1.17, 0.0],
    [0.0, -1.48, 1.37, 1.17, 0.0],
    [0.0, -1.68, 1.47, 1.16, 0.0],
]
# folded and turned to the right: nothing of the arm in the picture, and its shadow off the pick
# area (at pan 0 the shadow lay over the pieces and they were taken for one big thing)
# (not further right: from about 1.2 the folded arm leans on the right wheel and the pan servo warms)
LOOK = [0.9, -1.48, 1.37, 1.17, 0.0]
WARM, COOL = 52.0, 42.0  # deg C: rest at this, go on below this (arm_run stops at 58)
FORGET = 900.0  # s before a place where a pick failed is tried again
GRIP_LEAST = -0.22  # rad
WEBCAM = "/dev/video1"  # r1: a webcam on the floor in front, looking back at the robot ("" for none)
PICK_STAGES = ["hover", "down", "feel", "grip", "lift", "carry", "lower", "let_go", "leave"]

stopping = False


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ssh(cmd: str, timeout: float = 120) -> tuple[int, str]:
    """A command on r1; its ssh connection is arm_run's tether (stdin kept open while it runs)."""
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", R1, cmd], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    import threading
    timer = threading.Timer(timeout, p.kill)  # stdin stays open until the command is done
    timer.start()
    try:
        out = p.stdout.read()
        p.wait()
    finally:
        timer.cancel()
        p.stdin.close()
    return p.returncode, out


def last_json(out: str) -> dict:
    for line in reversed(out.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {}


def goto(points, speed=0.4) -> dict:
    job = json.dumps(dict(points=[[*p, None] if len(p) == 5 else p for p in points], speed=speed))
    code, out = ssh(f"cd {REMOTE} && {PY} arm_goto.py go {shlex.quote(job)}")
    r = last_json(out)
    if code != 0:
        raise RuntimeError(f"move stopped: {r.get('result', out.strip()[-300:])}")
    return r


def state() -> dict:
    return last_json(ssh(f"cd {REMOTE} && {PY} arm_goto.py state", 30)[1])


def stage(name: str) -> tuple[bool, dict]:
    code, out = ssh(f"cd {REMOTE} && {PY} arm_run.py plan.json {name}")
    r = last_json(out)
    return code == 0, r


def near(q, p, tol=0.35, n=5) -> bool:
    return float(np.abs(np.asarray(q[:n]) - np.asarray(p[:n])).max()) < tol


def folded(q) -> bool:
    """At home or limp on the stops near it (the wrist roll may be anywhere)."""
    return near(q, HOME[-1], 0.4, 4) or near(q, HOME[1], 0.2, 4)


def to_start() -> None:
    q = state()["q"]
    if near(q, START, 0.06):
        return
    if folded(q) or near(q, LOOK, 0.3):
        goto([HOME[1], HOME[0], START], 0.5)
    else:
        goto([HOME[0], START], 0.4)


def to_look() -> None:
    q = state()["q"]
    if near(q, LOOK, 0.06):
        return
    goto([LOOK] if folded(q) else [HOME[0], HOME[1], LOOK], 0.5)


def to_home() -> None:
    q = state()["q"]
    goto(HOME[1:] if folded(q) or near(q, LOOK, 0.3) else HOME, 0.5)


def ready(first: bool = False) -> None:
    """Enabled, and not warm. first: at the start of the loop half warm is warm, so that it does not set
    off just under the limit."""
    s = state()
    if s.get("mode") == "fault":  # the servo bus has timed out now and then, and a heard "stop" latches too
        code, out = ssh("obot status | head -9; obot clear", 30)
        log("fault cleared:", " | ".join(l.strip() for l in out.splitlines() if l.split()[-1:] and "_" in l.split()[-1]) or out.strip()[:200])
        time.sleep(1.0)
        s = state()
    if s.get("mode") != "active":
        code, out = ssh(f"cd {REMOTE} && {PY} arm_goto.py enable", 30)
        if code != 0:
            raise RuntimeError(f"could not enable: {out.strip()[-300:]}")
        log("enabled")
    t = max(state()["temperature"])
    if t >= (COOL if first else WARM):
        log(f"servo at {t:.0f} C: home, disabled, resting until below {COOL:.0f} C")
        to_home()
        ssh(f"cd {REMOTE} && {PY} arm_goto.py disable", 30)
        while max(state()["temperature"]) >= COOL and not stopping:
            time.sleep(20)
        ssh(f"cd {REMOTE} && {PY} arm_goto.py enable", 30)
        log("cool again, enabled")


NOISY, MANY = 6.0, 48  # grey levels a pixel differs by from frame to frame; frames taken then


def pictures(folder: Path, n=6) -> str:
    """n pictures of the floor for pick.py. In a dim room the camera's gain is up and one frame is mostly
    noise (16 grey levels in the evening of 2026-12-17, against 3 by day): then MANY frames are taken and
    written as n averages, on which the detector found what it finds by day."""
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("P*.jpg"):
        f.unlink()
    time.sleep(0.8)  # the arm settled, a new frame

    def frame():
        got = subprocess.run(["curl", "-s", "-m", "6", CAMERA], capture_output=True).stdout
        time.sleep(0.07)
        return cv2.imdecode(np.frombuffer(got, np.uint8), cv2.IMREAD_COLOR) if got else None
    frames = [f for f in (frame() for _ in range(n)) if f is not None]
    if len(frames) > 1:
        noise = float(np.mean([np.abs(a.astype(np.int16) - b).mean() for a, b in zip(frames, frames[1:])])) / 1.13
        if noise > NOISY:
            frames += [f for f in (frame() for _ in range(MANY - n)) if f is not None]
            log(f"  dim: {len(frames)} frames averaged (noise {noise:.0f})")
    for k in range(min(n, len(frames))):
        mean = np.mean(frames[k::n], 0).round().astype(np.uint8)
        cv2.imwrite(str(folder / f"P{k}.jpg"), mean, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return str(folder / "P[0-9].jpg")


def plan(pics: str, out: Path, bins: Path, leave, to) -> bool:
    args = [sys.executable, str(HERE / "pick.py"), pics, str(out), str(bins), "--pile"]
    if leave:
        args += ["--not", " ".join(f"{x:.4f},{y:.4f}" for x, y in leave)]
    if to is not None:
        args += ["--to", str(to)]
    # odd shapes (a cone, a hollow piece) fit a box worse than bricks do: tried all the same
    p = subprocess.run(args, capture_output=True, text=True, cwd=HERE, env={**os.environ, "LEGO_FITS": os.environ.get("LEGO_FITS", "0.68"),
                            "LEGO_TRUST": os.environ.get("LEGO_TRUST", "0.4")})
    took = [l for l in p.stdout.splitlines() if "TAKE" in l]
    (out / "pick.log").write_text(p.stdout + p.stderr)
    if p.returncode != 0 or not (out / "plan.json").exists():
        log("nothing to pick:", (p.stdout + p.stderr).strip().splitlines()[-1:] or "")
        return False
    log("plan:", took[0] if took else "?")
    return True


def recover(p: dict, failed: str) -> None:
    """From a stopped stage back to the start, up first."""
    st = {s["name"]: s for s in p["stages"]}
    q = state()["q"]
    up = st["lift"]["points"][-1][:5]
    over = st["carry"]["points"][-1][:5]
    if failed in ("hover",):
        goto([START], 0.3)
    elif failed in ("down", "feel", "grip", "lift"):
        # straight up the way down came, then the start
        down = [pt[:5] for pt in st["down"]["points"]][::-1]
        goto([down[0], *down[1:], up, START] if near(q, down[0], 0.3) else [up, START], 0.25)
    else:
        goto([over, START], 0.3)


def webcam(path: Path) -> bool:
    """One frame of the webcam on the floor, which sees the hand from the side."""
    if not WEBCAM:
        return False
    # (to a file and then out: streamed to stdout it stayed behind holding the camera when cut short)
    cmd = (f"rm -f /tmp/web.jpg; timeout 8 v4l2-ctl -d {WEBCAM} --set-fmt-video=width=1280,height=720,pixelformat=MJPG "
           "--stream-mmap --stream-skip=6 --stream-count=1 --stream-to=/tmp/web.jpg >/dev/null 2>&1; cat /tmp/web.jpg")
    try:
        got = subprocess.run(["ssh", "-o", "BatchMode=yes", R1, cmd], capture_output=True, timeout=20).stdout
    except subprocess.TimeoutExpired:
        return False
    if len(got) < 10000:
        return False
    path.write_bytes(got)
    return True


def has_webcam() -> bool:
    """It has dropped off r1's USB now and then: without it there is no going round by the start."""
    return bool(WEBCAM) and ssh(f"test -e {WEBCAM}", 15)[0] == 0


def show_hand(folder: Path, name: str, shut: bool = False) -> None:
    """The hand at the starting position, where the webcam sees it against the wall, and a frame of
    it: with what it holds after a lift, or shut on nothing for comparison. Only kept so far."""
    goto([[*START, GRIP_LEAST]] if shut else [START], 0.4)
    time.sleep(0.4)
    if not webcam(folder / name):
        log("  no frame from the webcam")


_seeing = None


def seen_off(folder: Path, pics: str, r: dict) -> None:
    """Where the camera sees the finger tips against where the joint angles put them, 1 cm over the
    piece. Only written down so far: to see how far off the arm is from place to place."""
    global _seeing
    try:
        import cv2
        if _seeing is None:
            import find
            import real
            import tips
            _seeing = find, tips, real.camera(), real.Arm()
        find, tips, cam, arm = _seeing
        subprocess.run(["curl", "-s", "-m", "6", "-o", str(folder / "down.jpg"), CAMERA], check=False)
        got = tips.off(find.load(pics), cv2.imread(str(folder / "down.jpg")), cam, arm, np.array(r["q"], float))
        if got is None:
            log("  fingers not made out in the picture")
        else:
            log(f"  hand seen {got[0][0] * 1000:+.1f}, {got[0][1] * 1000:+.1f} mm (x, y) from where the joints put it, by {got[1]} finger(s)")
    except Exception as e:  # noqa: BLE001
        log("  could not look at the fingers:", e)


def one_round(o, n: int, misses: list, last: dict) -> str:
    """One look and one try. Whether the try before took its piece away is seen in this look:
    the gripper does not always feel a small piece, so the whole way to the bin is gone every time."""
    ready(n == 1)
    to_look()
    folder = o.out / f"{time.strftime('%Y%m%d-%H%M%S')}"
    now = time.monotonic()
    misses[:] = [(t, xy) for t, xy in misses if now - t < FORGET]
    pics = pictures(folder)
    for _ in range(3):
        if not plan(pics, folder, o.bins, [xy for _, xy in misses], o.bin):
            if last.get("xy"):
                log("  the last piece is gone from its place")
                last["took"] = last.get("took", 0) + 1
                last["xy"] = None
            if has_webcam():  # time to spare: the empty hand, for comparison in this light
                to_start()
                show_hand(folder, "empty.jpg", shut=True)
            return "none"
        p = json.loads((folder / "plan.json").read_text())
        xy = tuple(p["brick"][:2])
        if last.get("xy") and np.hypot(xy[0] - last["xy"][0], xy[1] - last["xy"][1]) < 0.012:
            log("  the last piece is still there: left alone for a while")
            misses.append((time.monotonic(), last["xy"]))
            last["left"] = last.get("left", 0) + 1
            last["xy"] = None
            continue
        if last.get("xy"):
            last["took"] = last.get("took", 0) + 1
        break
    else:
        return "none"
    last["xy"] = xy
    # r1's gripper shuts further than the model's (-0.23 against -0.175): let it, to feel small pieces
    grip = next(s for s in p["stages"] if s["name"] == "grip")
    grip["least"] = max(GRIP_LEAST, grip["touch"] - 0.40)
    (folder / "plan.json").write_text(json.dumps(p, indent=1))
    if subprocess.run(["scp", "-q", str(folder / "plan.json"), f"{R1}:{REMOTE}/plan.json"]).returncode:
        raise RuntimeError("could not copy the plan to r1")
    to_start()
    over = next(s for s in p["stages"] if s["name"] == "carry")["points"][-1][:5]
    web = has_webcam()
    for name in PICK_STAGES:
        if name == "carry" and web:  # by way of the starting position, for the webcam to see what is held
            show_hand(folder, "held.jpg")
            goto([over], 0.4)
            log("  carry: there, shown to the webcam on the way")
            continue
        ok, r = stage(name)
        log(f"  {name}: {r.get('result', '?')}")
        why = str(r.get("result"))
        if ok and name == "down" and not p.get("pile"):
            seen_off(folder, pics, r)
        if not ok and name == "grip" and "without meeting" in why:
            continue  # it may hold a small piece all the same: on to the bin
        if not ok:
            if "not enabled" in why or "somebody else" in why or "is now" in why:
                raise KeyboardInterrupt(why)
            misses.append((time.monotonic(), xy))
            last["xy"] = None
            recover(p, name)
            return "stopped"
    return "tried"


def main() -> None:
    global stopping
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("bins", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--once", action="store_true")
    a.add_argument("--bin", type=int)
    a.add_argument("--wait", type=float, default=30.0, help="s between looks with nothing to pick")
    o = a.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    subprocess.run(["scp", "-q", str(HERE / "arm_run.py"), str(HERE / "arm_goto.py"), f"{R1}:{REMOTE}/"], check=True)
    tally, misses, n, last = {"tried": 0, "stopped": 0, "none": 0}, [], 0, {}
    try:
        while True:
            n += 1
            try:
                what = one_round(o, n, misses, last)
            except RuntimeError as e:
                log("round failed:", e)
                what = "stopped"
                last["xy"] = None
                time.sleep(5)
            tally[what] += 1
            log(f"round {n}: {what}; so far {tally}, taken away {last.get('took', 0)}, left {last.get('left', 0)}")
            if o.once:
                break
            if what == "none":
                time.sleep(o.wait)
    except KeyboardInterrupt as e:
        log("stopping:", e)
    finally:
        stopping = True
        try:
            if state().get("mode") == "active":
                to_home()
        except Exception as e:  # noqa: BLE001
            log("could not go home:", e)
        log(f"done: {tally}, taken away {last.get('took', 0)}, left {last.get('left', 0)}")


if __name__ == "__main__":
    main()
