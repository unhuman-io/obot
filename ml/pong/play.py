"""Plays pong on the rig: camera pictures in, the paddle joint's position out, through obot-rtd.

    python play.py net|track --serve
    python play.py net|track [--seconds 60] [--record DIR]

obot-rtd (config/pong.toml, started by start.sh) owns the motor: this is a client like any
other. It sends a position target with every picture; the daemon keeps the speed and
acceleration limits and the 500 Hz of CAN traffic that keeps the display in its game, and
holds the joint when this program stops sending.

With --serve it runs until stopped and does not enable the joint: it plays whenever somebody
else has, with the Enable button of page.py. Disable and Stop there end the play, and are
never answered by enabling again. Without, it enables the joint itself and plays for a while.

`track` is a hand-written player to compare with: it finds the orange ball, extrapolates
its path and puts the middle of the paddle there.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import signal
import struct
import sys
import threading
import time

import cv2
import numpy as np
from clips import Clips, small
from court import Court
from obot.client import JointMode, Request, Robot, RobotMode
from obot.ui.segment import Segd
from rally import BOTTOM, OURS, SERVED, TOP, Rally, incoming
from rally import MACHINE as MACHINES
from score import Score

HERE = os.path.dirname(os.path.abspath(__file__))
PX = 297.3  # court pixels per joint rad; a positive joint angle moves the paddle up
SHARED = "/dev/shm/pong"  # for page.py: status.json, picture.jpg; and from it: watched
# Exposure in units of 0.1 ms. 156 suits a C922, which has a gain to go with it; a LifeCam Studio,
# which has none, shows the display washed out at that and well at 39 (rig.env: PONG_EXPOSURE).
EXPOSURE = int(os.environ.get("PONG_EXPOSURE", "156"))
# Focus, in the webcam's own steps. 0 is far, which is sharp for a C922 at the display's distance, and is left alone.
# Any other (rig.env: PONG_FOCUS) is where Focus below starts from: a LifeCam Studio's lens wanders, the sharpest
# setting was 16 and half an hour later 20 with nothing moved.
FOCUS = int(os.environ.get("PONG_FOCUS", "0"))
# What the webcam is asked for, 16:9 (rig.env: PONG_CAMERA=1920x1080). The player works on 640 x 360 whatever it is.
WIDTH, HEIGHT = (int(n) for n in os.environ.get("PONG_CAMERA", "1280x720").split("x"))
CAMERA = ((0x9A090C, 0), (0x9A090A, FOCUS),  # no autofocus
          (0x9A0901, 1), (0x9A0903, 0), (0x9A0902, EXPOSURE),  # exposure by hand, the frame rate kept
          (0x980913, 130), (0x98090C, 0), (0x98091A, 4500))  # fmt: skip # gain; white balance by hand, 4500 K
PICTURES, APART = 12, 1 / 30  # what the network looks at: the last pictures 1/30 s apart, as it was trained
MACHINE = 180.0  # court pixels a second, the machine's paddle
REACH = 23.0  # court pixels off its middle where the paddle, which is 30 to either side, may be made to take the ball
STEADY = 10  # pictures on end in which the eye has to see the machine's paddle to be believed against the rule
JUMP = 60.0  # court pixels between two pictures: the ball does not fly that far, so one of the two was not it
YMIN, YMAX = 33.0, 326.0  # the paddle's middle, court pixels (the court is 640 x 360)


class Track:
    size = (640, 360)
    name, runs_on = "hand-written, finds the ball by its colour", "CPU"
    rally = None

    def __init__(self):
        self.forget()

    def forget(self):
        self.seen = []

    def __call__(self, court, t, paddle):
        d = cv2.subtract(court[..., 2], court[..., 0])
        d[:, :4] = d[:, -4:] = 0
        d[:5] = d[-5:] = 0
        _, v, _, (x, y) = cv2.minMaxLoc(d)
        if v < 22:
            self.seen = self.seen[-3:]
            return None
        x0, y0 = max(0, x - 9), max(0, y - 5)
        w = d[y0 : y + 6, x0 : x + 10].astype(np.float32)
        w[w <= 12] = 0
        ys, xs = np.mgrid[: w.shape[0], : w.shape[1]]
        bx, by = x0 + (xs * w).sum() / w.sum(), y0 + (ys * w).sum() / w.sum()
        self.seen = [p for p in self.seen if t - p[0] < 0.16] + [(t, bx, by)]
        if len(self.seen) < 4:
            return None
        a = np.array(self.seen)
        vx = np.polyfit(a[:, 0] - t, a[:, 1], 1)[0]
        vy = np.polyfit(a[:, 0] - t, a[:, 2], 1)[0]
        if vx > -40:
            return 180.0
        span = 348.0
        z = (by + vy * (bx - 14) / -vx - 6) % (2 * span)
        return (2 * span - z if z > span else z) + 6


def height(score):
    """One score for each of 64 heights: the mean of those round the best one."""
    best = int(score.argmax())
    near = slice(max(0, best - 3), best + 4)
    p = np.exp(score[near] - score[best])
    return float((p * np.linspace(YMIN, YMAX, len(score))[near]).sum() / p.sum())


class GpuEye(Segd):
    """gpu/pong_eye.cpp, which is talked to like obot-segd."""

    def __call__(self, court):
        return np.frombuffer(self._ask(3, court.tobytes()), np.float32).reshape(-1, self.rows, self.columns)


class CpuEye:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)

    def __call__(self, court):
        self.net.setInput(court.transpose(2, 0, 1)[None].astype(np.float32) / 255)
        return self.net.forward()[0]


class Net:
    """The trained network, a folder: its eye (eye.bin for the GPU, eye.onnx for the CPU) says where ball and
    paddles are in one picture; the small rest (player.npz), from the last pictures' answers, where to go.
    It answers to every picture, however many there are a second, but looks back in the steps it was trained with."""

    size = (320, 180)
    name = "neural network"

    def __init__(self, folder):
        try:
            self.eye, self.runs_on = GpuEye(os.path.join(HERE, "pong-eye"), os.path.join(folder, "eye.bin")), "GPU"
        except (OSError, RuntimeError) as e:
            print(f"no GPU, on the CPU instead: {e}", flush=True)
            self.eye, self.runs_on = CpuEye(os.path.join(folder, "eye.onnx")), "CPU"
        with np.load(os.path.join(folder, "player.npz")) as f:
            self.layers = [(f[f"f_{k}_weight"], f[f"f_{k}_bias"]) for k in (0, 2, 4, 6)]
        self.rally = Rally()
        self.forget()

    def forget(self):
        self.seen = []  # [time, the ball's x and y, the machine's paddle, ours, the joint], all -1..1
        self.machine = 0.0  # its paddle, seen or worked out
        self.sure, self.steady, self.before = True, 0, 0.0  # it was seen; for how many pictures on end; where
        self.span = 0.0, 0.0  # from where to where it was in those pictures
        self.clear = True  # the ball was seen
        self.ball, self.missed, self.still = [], 0, 0.0  # find(): where it was, pictures without it, what stays
        self.goal = 180.0
        self.rally.forget()

    def find(self, p, t):
        """The ball, in the eye's map of it. There can be more than one place there: in a dark room the M of MACHINE
        looked more like a ball than the ball. But the ball goes on from where it was, and never stays in one place,
        except in the middle before a point."""
        high, wide = p.shape
        xs, ys = np.linspace(0, 640, wide), np.linspace(0, 360, high)[:, None]
        served = np.hypot(xs - SERVED[0], ys - SERVED[1])
        self.still = self.still + 0.03 * (p * (served > 20) - self.still)
        likely = 1e-3 * 3.0**self.missed + 0.03 * np.exp(-((served / 12) ** 2))
        expected = None
        if len(self.ball) > 1:
            (t0, x0, y0), (t1, x1, y1) = self.ball[0], self.ball[-1]
            ahead = min((t - t1) / max(t1 - t0, 0.02), 4.0)
            expected = [a + ahead * (b - c) for a, b, c in ((x1, x1, x0), (y1, y1, y0))]
            for k, (low, top) in enumerate(((OURS, MACHINES), (TOP, BOTTOM))):  # thrown back
                expected[k] = low + abs(expected[k] - low)
                expected[k] = top - abs(top - expected[k])
            likely = likely + np.exp(-(np.hypot(xs - expected[0], ys - expected[1]) / 25) ** 2)
        q = p * likely / (0.02 + self.still)
        row, column = np.unravel_index(q.argmax(), q.shape)
        part = np.s_[max(0, row - 3) : row + 4, max(0, column - 3) : column + 4]
        there = float(p[part].sum())
        x, y = float((p[part] * xs[part[1]]).sum() / there), float((p[part] * ys[part[0]]).sum() / there)
        follows = expected is not None and np.hypot(x - expected[0], y - expected[1]) < 40
        self.clear = there > 0.3 or (follows and there > 0.003)
        if self.clear and (follows or expected is None or served[row, column] < 12):
            self.missed = 0
        else:
            self.missed = min(self.missed + 1, 6)
        if self.clear:
            if not follows:
                self.ball = []
            self.ball = [*self.ball[-2:], (t, x, y)]
        return x / 320 - 1, y / 180 - 1

    def look(self, court, t):
        """Where the eye sees the ball, and the middle of each of its other maps."""
        maps = self.eye(court)
        p = np.exp(maps - maps.max((1, 2), keepdims=True))
        p /= p.sum((1, 2), keepdims=True)
        there = p[1, :, -5:].sum(1)  # a paddle in view is all of its map, in one place at the court's end
        k = int(there.argmax())
        self.sure = there[max(0, k - 2) : k + 3].sum() > 0.95
        return [*self.find(p[0], t), *(p[1:].sum(2) @ np.linspace(-1, 1, p.shape[1], dtype=np.float32))]

    def follow(self, t, x, y, machine):
        """The machine's paddle. With something in front of it, what the eye says of it is noise, and that spoils our
        own aim: it is then where the machine's rule takes it, after the ball that comes to it, else to the middle.
        The eye is believed near there, or when it has seen a paddle without a break and without a jump, which moved:
        a cat's fur can look like one for minutes."""
        self.steady = self.steady + 1 if self.sure and abs(machine - self.before) < 20 / 180 else int(self.sure)
        if self.steady < 2:
            self.span = machine, machine
        self.span = min(self.span[0], machine), max(self.span[1], machine)
        steady = self.steady >= STEADY and self.span[1] - self.span[0] > 40 / 180
        self.before = machine
        if self.seen:
            goal = y if x > self.seen[max(0, len(self.seen) - 3)][1] else 0.0
            step = MACHINE / 180 * (t - self.seen[-1][0])
            moved = self.machine + np.clip(goal - self.machine, -step, step)
            self.machine = float(np.clip(moved, YMIN / 180 - 1, YMAX / 180 - 1))
        if self.sure and (steady or not self.seen or abs(machine - self.machine) < 25 / 180):
            self.machine = machine
        return self.machine

    def mend(self):
        """The ball comes out from behind something: before that the eye saw it here and there, and the player, which
        goes by the ball's last steps, would need until those are forgotten. Once it flies straight again, its way
        there is put in their place. False while there is no telling where it is."""
        a = np.float64([s[:3] for s in self.seen]) * (1, 320, 180)
        jumps = np.flatnonzero(np.hypot(*np.diff(a[:, 1:], axis=0).T) > JUMP)
        if not len(jumps):
            return self.clear
        k = jumps[-1] + 1
        new = a[k:]
        if len(new) < 4:
            return False
        t = new[:, 0] - new[-1, 0]
        (vx, x), (vy, y) = np.polyfit(t, new[:, 1], 1), np.polyfit(t, new[:, 2], 1)
        if np.abs(vx * t + x - new[:, 1]).max() > 8 or np.abs(vy * t + y - new[:, 2]).max() > 12 or abs(vx) < 150:
            return self.clear
        for s in self.seen[:k]:
            ago = s[0] - new[-1, 0]
            s[1] = float(np.clip((x + vx * ago) / 320, -0.95, 0.95))
            high = (y + vy * ago + 180 - 6) % (2 * 348)  # thrown back by the walls
            s[2] = ((2 * 348 - high if high > 348 else high) + 6) / 180 - 1
        return True

    def back(self, t):
        """What was seen now, 1/30 s ago, 2/30 s ago ...; zeros from before the play."""
        a = np.float64(self.seen)
        ago = t - APART * np.arange(PICTURES)
        near = np.abs(a[:, 0] - ago[:, None]).argmin(1)
        x = a[near, 1:].astype(np.float32)
        x[ago < a[0, 0] - APART / 2] = 0
        return x

    def __call__(self, court, t, paddle):
        self.seen = [s for s in self.seen if t - s[0] < APART * (PICTURES + 1)]
        x, y, machine, ours = self.look(court, t)
        self.seen.append([t, x, y, self.follow(t, x, y, machine), ours, (paddle - 180) / 180])
        if not self.mend():
            return self.goal
        flight = (np.float64([s[:3] for s in self.seen]) + (0, 1, 1)) * (1, 320, 180)
        easy = self.rally(flight, YMIN, YMAX)
        if easy is not None:
            self.goal = easy
            return easy
        m = self.back(t)
        x = np.concatenate([m[:1], (m[:-1] - m[1:]) * 8]).ravel()
        for k, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if k < len(self.layers) - 1:
                x = np.maximum(x, 0)
        self.goal = height(x)
        ball = incoming(*flight.T)
        if ball:  # whatever the network makes of a picture with something in front: the ball is to be hit
            self.goal = float(np.clip(self.goal, ball[0] - REACH, ball[0] + REACH))
        return self.goal


class Where:
    """Where the court is in the picture. Looked for when the court's lines and letters are no longer where they
    were, next to the game; otherwise only now and then."""

    LIKE = 0.85
    SAVED = os.path.join(HERE, "court.npy")

    def __init__(self, size):
        self.size, self.court, self.lock = size, Court(), threading.Condition()
        self.picture, self.mark, self.found, self.looks, self.moves = None, None, False, 0, 0
        self.bad, self.checked, self.looked, self.busy = 0, 0.0, 0.0, False
        try:  # where it was the last time: the camera has hardly moved since, and something may stand in front now
            self.court.corners, self.court.known = np.load(self.SAVED).astype(np.float32).reshape(4, 2), True
            self.court.shape, self.court.least = self.court.corners, 0.6
        except (OSError, ValueError):
            pass
        self._use(self.court.corners)
        threading.Thread(target=self._run, daemon=True).start()

    def _use(self, corners):
        w, h = self.size
        self.corners = np.float32(corners)
        # Averaged down from twice the size if the camera shows the court much larger than it is wanted.
        wide = np.linalg.norm(self.corners[1] - self.corners[0]) / 2
        self.ss = 2 if wide > 1.8 * w else 1
        to = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) * self.ss
        self.map = (cv2.getPerspectiveTransform(self.corners / 2, to), self.ss)

    def straight(self, picture):
        """The court from the front, of a picture 640 wide."""
        w, h = self.size
        m, ss = self.map
        court = cv2.warpPerspective(picture, m, (w * ss, h * ss))
        return cv2.resize(court, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else court

    def _edges(self, court):
        g = cv2.resize(court, (320, 180))[..., 1].astype(np.float32)
        return np.concatenate([g[:11].ravel(), g[169:].ravel()])  # the lines, the title, the names

    def check(self, picture, court, t):
        """Call with every picture: does next to nothing most of the time."""
        if t - self.checked < 0.15 or self.busy:
            return
        self.checked = t
        ok = False
        if self.mark is not None:
            e = self._edges(court)
            ok = e.std() > 1 and float(np.corrcoef(e, self.mark)[0, 1]) > self.LIKE
        self.bad = 0 if ok else self.bad + 1
        if ok:
            self.found = True
        if t - self.looked > (10 if ok else 0.25) and (ok or self.bad >= 2 or self.mark is None):
            with self.lock:
                self.looked, self.busy, self.picture = t, True, picture
                self.lock.notify()

    def _run(self):
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.picture is not None)
                picture, self.picture = self.picture, None
            self.looks += 1
            if self.court.update(picture):
                if np.abs(self.court.corners - self.corners).max() > 2.5:  # less is the finder's own noise
                    self.moves += 1
                    self._use(self.court.corners)
                    try:
                        np.save(self.SAVED, self.corners)
                    except OSError as e:
                        print("where the court is cannot be kept:", e, flush=True)
                self.mark, self.found = self._edges(self.straight(picture)), True
            elif self.bad >= 2:
                self.found = False
            self.busy = False


class Webcam:
    """The JPEGs as they come from the webcam, always the newest, each with the time it was taken. The first USB
    webcam there is; a C922 has 60 a second only at this size, others give what they have (a LifeCam Studio 30)."""

    name = f"{WIDTH} x {HEIGHT}"

    def __init__(self):
        cameras = sorted(glob.glob("/dev/v4l/by-id/usb-*index0"))
        if not cameras:
            raise OSError("no USB webcam (/dev/v4l/by-id/usb-*index0)")
        device = os.path.realpath(cameras[0])
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2, [
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"), cv2.CAP_PROP_FRAME_WIDTH, WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT, cv2.CAP_PROP_FPS, 60])  # fmt: skip
        if not self.cap.isOpened():
            raise OSError(f"{device}: cannot open the webcam")
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self.device, self.last = device, (None, 0)
        # A short exposure, for a sharp ball, with gain to make up for it.
        for control, value in CAMERA:
            self.set(control, value)
        self.new, self.jpeg, self.stop = threading.Condition(), None, False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set(self, control, value):
        try:
            with open(self.device, "rb+", buffering=0) as f:
                fcntl.ioctl(f, 0xC008561C, struct.pack("<Ii", control, value))  # VIDIOC_S_CTRL
            return True
        except OSError as e:
            print(f"webcam: control {control:#x} to {value}: {e}", flush=True)
            return False

    def _run(self):
        while not self.stop:
            ok, jpeg = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.new:
                self.jpeg = self.last = np.asarray(jpeg).ravel().copy(), self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1e3
                self.new.notify()

    def read(self, timeout=0.2):
        with self.new:
            self.new.wait_for(lambda: self.jpeg is not None, timeout)
            jpeg, self.jpeg = self.jpeg, None
        return jpeg

    def close(self):
        self.stop = True
        self.thread.join(3)
        self.cap.release()


class Focus:
    """Keeps the webcam sharp on the court's title and the machine's name: now and then it looks whether one step
    nearer or farther is sharper, and goes on that way while it is. One step off is hardly seen by the player."""

    LETTERS = np.float32([[[250, 4], [390, 4], [390, 22], [250, 22]], [[430, 338], [555, 338], [555, 354], [430, 354]]])

    def __init__(self, where):
        self.where, self.at, self.way, self.source = where, FOCUS, 1, None
        if FOCUS:
            threading.Thread(target=self._run, daemon=True).start()

    def _sharpness(self, after, letters):
        """Over three pictures taken later than `after`; None without a court to look at."""
        seen, until = {}, time.time() + 2
        while len(seen) < 3 and time.time() < until:
            jpeg, taken = self.source.last
            if jpeg is None or taken in seen or not self.where.court.known:
                time.sleep(0.01)
                continue
            if time.time() < after:
                time.sleep(0.02)
                continue
            grey = cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)
            m = cv2.getPerspectiveTransform(np.float32([[0, 0], [640, 0], [640, 360], [0, 360]]),
                                            self.where.corners * np.float32(grey.shape[1] / 1280))  # fmt: skip
            s = 0.0
            for box in cv2.perspectiveTransform(letters, m):
                (x0, y0), (x1, y1) = box.min(0).astype(int), box.max(0).astype(int)
                part = grey[max(y0, 0) : y1, max(x0, 0) : x1]
                if part.size:
                    s += cv2.Laplacian(cv2.GaussianBlur(part, (3, 3), 0), cv2.CV_32F).var() / (part.mean() + 10)
            seen[taken] = s
        return float(np.median(list(seen.values()))) if len(seen) == 3 else None

    def _try(self, at, letters):
        if at < 1 or not self.source.set(0x9A090A, at):
            return None
        return self._sharpness(time.time() + 0.35, letters)  # the lens moves, and pictures are on their way

    def _run(self):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)  # this thread only
        settled = 0
        while True:
            time.sleep(6 if settled > 1 else 0.2)
            if self.source is None or not self.where.found:
                continue
            # Whatever stands in front of the name is nearer, and not what is to be sharp.
            letters = self.LETTERS if self.where.court.like_by_piece[1, 5:7].min() > 0.6 else self.LETTERS[:1]
            try:
                here, there = self._sharpness(0, letters), self._try(self.at + self.way, letters)
            except (AttributeError, cv2.error):  # the webcam was closed meanwhile
                continue
            if here and there and there > 1.04 * here:
                self.at, settled = self.at + self.way, 0
                print(f"webcam: focus {self.at} is sharper", flush=True)
            else:
                self.way, settled = -self.way, settled + 1
                if self.source is not None:
                    self.source.set(0x9A090A, self.at)
                    time.sleep(0.4)


def decode(jpeg):
    """640 x 360: half the size costs far less to decode, and is enough. A larger 16:9 picture is brought down to it."""
    return small(cv2.imdecode(jpeg, cv2.IMREAD_REDUCED_COLOR_2))


def put(name, data):
    path = f"{SHARED}/{name}"
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


class Report:
    """What page.py shows."""

    def __init__(self, policy, where, score):
        self.policy, self.where, self.score = policy, where, score
        self.times, self.took, self.told, self.looked, self.eyes = [], [], 0.0, 0.0, False
        self.camera, self.waiting = "none", ""

    def watched(self):
        """Has page.py somebody to show the pictures to?"""
        t = time.time()
        if t - self.looked > 0.25:
            self.looked = t
            try:
                self.eyes = t - os.stat(f"{SHARED}/watched").st_mtime < 3
            except OSError:
                self.eyes = False
        return self.eyes

    def picture(self, jpeg, t, took=None):
        self.times = [x for x in self.times if t - x < 2] + [t]
        if took is not None:
            self.took = self.took[-60:] + [took]
        if self.watched():
            put("picture.jpg", memoryview(jpeg))

    def tell(self, force=False):
        t = time.time()
        if t - self.told < 0.5 and not force:
            return
        self.told, s = t, self.score
        put("status.json", json.dumps({
            "time": t, "policy": self.policy.name, "runs_on": self.policy.runs_on, "camera": self.camera,
            "fps": round(len(self.times) / 2), "ms": round(1e3 * float(np.median(self.took))) if self.took else None,
            "court": bool(self.where.found), "corners": self.where.corners.round().astype(int).tolist(),
            "waiting": self.waiting,
            "rally": self.policy.rally.tell() if self.policy.rally else None,
            "score": {"ours": s.ours, "machine": s.machine, "won": s.won, "lost": s.lost, "points": s.points},
        }).encode())  # fmt: skip


def find_home(robot, shm):
    """The display takes the joint's angle at the start of its game as the middle of the court, and the game
    starts with the daemon: so that angle is noted once for each daemon."""
    path = f"/dev/shm/{shm}.home"
    if os.path.exists(path):
        with open(path) as f:
            pid, q = f.read().split()
        if int(pid) == robot.daemon_pid:
            return float(q)
    home = float(robot.state()["q"][0])
    with open(path, "w") as f:
        f.write(f"{robot.daemon_pid} {home}")
    return home


class Player:
    def __init__(self, args):
        self.args, self.policy = args, Track() if args.policy == "track" else Net(args.policy)
        self.robot = Robot(args.shm)
        if self.robot.wait_for(lambda s: s["mode"] != RobotMode.INIT, 3) is None:
            sys.exit("the daemon is not ready")
        self.home = find_home(self.robot, args.shm)
        self.where, self.score = Where(self.policy.size), Score()
        self.report = Report(self.policy, self.where, self.score)
        self.clips = Clips()
        self.focus = Focus(self.where)
        self.source, self.command = None, self.robot.new_command()
        self.command["joint_mode"][0] = JointMode.POSITION

    def go(self, y, request=Request.NONE):
        self.command["q"][0] = self.home + (180.0 - y) / PX
        self.robot.send(self.command, request)

    def mode(self):
        """The daemon's mode; ends the program if there is no use going on."""
        if not self.robot.alive():
            sys.exit("the daemon has stopped")
        state = self.robot.state()
        if state["joint_fault"][0] & 1:
            # The board was off, and has to find its electrical zero again before it may be
            # enabled. start.sh does that.
            sys.exit("the motor does not answer: starting anew")
        return state["mode"], float(state["q"][0])

    def use(self, source):
        if self.source is not None:
            self.source.close()
        self.source = self.focus.source = source
        if source and FOCUS:
            source.set(0x9A090A, self.focus.at)
        self.report.camera = source.name if source else "none"

    def take_webcam(self):
        if self.source is None:
            try:
                self.use(Webcam())
            except (OSError, IndexError) as e:
                print("webcam:", e, flush=True)
        self.report.waiting = "" if self.source else "No webcam"
        return self.source is not None

    def look(self, jpeg, t, playing=False):
        """One picture: straightened, the score read now and then."""
        picture = decode(jpeg)
        if picture is None:
            return None
        court = self.where.straight(picture)
        self.where.check(picture, court, t)
        if t - self.score_read > 0.15 and self.where.found:
            self.score_read = t
            small = court if court.shape[0] == 180 else cv2.resize(court, (320, 180), interpolation=cv2.INTER_AREA)
            s = self.score
            before = s.won, s.lost, list(s.points)
            s.read(small, t)
            if not playing:  # the game goes on without us: those points are nobody's merit
                s.won, s.lost, s.points = before
        return court

    score_read = 0.0

    def play(self, seconds=None, record=None):
        """Until the joint is no longer enabled, or for that long."""
        if not self.take_webcam():
            time.sleep(0.5)
            return
        self.policy.forget()
        video, frames, log, states = None, [], [], []
        if record:
            os.makedirs(record, exist_ok=True)
            video = open(os.path.join(record, "frames.bin"), "wb")
        if seconds:
            self.go(180.0, Request.ENABLE)
        goal, start, last = 180.0, time.time(), time.time()
        self.robot.read()
        while not seconds or time.time() - start < seconds:
            jpeg, taken = self.source.read() or (None, 0)
            t = time.time()
            mode, q = self.mode()
            if mode != RobotMode.ACTIVE and (not seconds or t - start > 0.5):
                break
            if jpeg is None:
                if t - last > 2:  # nothing is sent, so the daemon holds the joint
                    print("no pictures: opening the webcam again", flush=True)
                    last = t
                    self.use(None)
                    if not self.take_webcam():
                        sys.exit("no webcam")
                self.report.tell()
                continue
            last = t
            lost = self.score.points[1]
            court = self.look(jpeg, t, playing=True)
            if self.score.points[1] > lost:
                self.clips.lost(t)
            paddle = float(np.clip(180.0 - PX * (q - self.home), YMIN, YMAX))
            y = None if court is None else self.policy(court, taken, paddle)
            if y is not None and np.isfinite(y):
                goal = float(np.clip(y, YMIN, YMAX))
            self.go(goal)
            s = self.score
            self.clips.add(jpeg, t, (*self.where.map, self.where.size), goal, paddle,
                           f"{s.ours} : {s.machine}" if s.ours is not None else "")  # fmt: skip
            took = time.time() - t
            self.report.picture(jpeg, t, took)
            self.report.tell()
            if video:
                log.append((t, goal, paddle, took))
                frames.append((taken, 0, video.tell(), jpeg.size))
                video.write(jpeg.tobytes())
                states.append(np.abs(self.robot.read()["qd"][:, 0]).max(initial=0))
        self.clips.forget()
        if log:
            a = np.array(log)
            print(f"{len(a)} pictures at {len(a) / (a[-1, 0] - a[0, 0]):.1f}/s, {np.median(a[:, 3]) * 1e3:.1f} ms each "
                  f"(worst {a[:, 3].max() * 1e3:.0f}), joint speed up to {max(states):.2f} rad/s")  # fmt: skip
            video.close()
            np.savez(os.path.join(record, "log.npz"), frames=np.array(frames), targets=a, home=self.home,
                     corners=self.where.corners)  # fmt: skip
        s = self.score
        print(f"points {s.points[0]} : {s.points[1]}, matches {s.won} : {s.lost}; court looked for {self.where.looks} "
              f"times, moved {self.where.moves}", flush=True)  # fmt: skip

    def serve(self):
        checked = tried = 0.0
        while True:
            mode, _ = self.mode()
            if mode == RobotMode.ACTIVE:
                print(time.strftime("%H:%M:%S"), "playing", flush=True)
                self.play()
                print(time.strftime("%H:%M:%S"), "not enabled", flush=True)
                continue
            self.report.tell()
            t = time.time()
            if self.source is None:
                if t - tried > 2:
                    tried = t
                    self.take_webcam()
                time.sleep(0.05)
                continue
            jpeg, _ = self.source.read() or (None, 0)
            if jpeg is None:
                if t - tried > 2:
                    self.use(None)  # unplugged? opened anew
                continue
            tried = t
            self.report.picture(jpeg, t)
            if t - checked > (0.2 if self.report.watched() else 3):
                checked = t
                self.look(jpeg, t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("policy")
    ap.add_argument("--serve", action="store_true", help="play whenever the joint has been enabled by somebody else")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--shm", default="obot_pong")
    args = ap.parse_args()
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *a: sys.exit(1))
    cv2.setNumThreads(1)
    os.makedirs(SHARED, exist_ok=True)
    player = Player(args)
    try:
        if args.serve:
            player.serve()
        else:
            player.play(args.seconds, args.record)
    finally:
        player.robot.disable()
        player.use(None)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
