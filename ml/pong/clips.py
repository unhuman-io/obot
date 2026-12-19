"""Videos of the points the machine wins: the last seconds of pictures are kept all the time while playing, and
written out when the score says a point was lost.

Each video (lost/YYYYmmdd-HHMMSS.webm, VP8, 15 a second) shows the webcam's picture on top and the court as the
player saw it below, with where we wanted the paddle (green) and where it was (yellow). The score is read a
little after the ball is gone, so the video ends AFTER s past that moment and starts BEFORE s ahead of it.
"""

from __future__ import annotations

import collections
import os
import queue
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "lost")
BEFORE, AFTER = 6.0, 1.5
KEEP = 300  # videos; the oldest go
RATE = 15  # every second picture: writing all 30 took a core for 22 s a video


def small(picture):
    """A decoded camera picture at the 640 x 360 the player works on, or None if it is none or not 16:9. The
    pictures are decoded at half size: a 1280 x 720 camera's are there already, a larger one's are averaged down."""
    if picture is None or picture.shape[:2] == (360, 640):
        return picture
    h, w = picture.shape[:2]
    return cv2.resize(picture, (640, 360), interpolation=cv2.INTER_AREA) if w * 9 == h * 16 and w > 640 else None


class Clips:
    def __init__(self, folder=FOLDER):
        self.folder, self.frames, self.due = folder, collections.deque(), []
        self.todo = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, jpeg, t, view, goal, paddle, score):
        """Every picture while playing. view: (perspective matrix, how many times the size, (w, h)) of the court
        picture; goal and paddle in its pixels at 640 x 360."""
        self.frames.append((t, jpeg, view, goal, paddle, score))
        while t - self.frames[0][0] > BEFORE + AFTER + 0.5:
            self.frames.popleft()
        while self.due and t >= self.due[0] + AFTER:
            point = self.due.pop(0)
            if self.todo.qsize() < 2:  # lost faster than they are written: not all of them, each holds some 80 MB
                self.todo.put((point, [f for f in self.frames if f[0] >= point - BEFORE]))

    def lost(self, t):
        self.due.append(t)

    def forget(self):
        """Play ended: what is still due is written with what there is."""
        for point in self.due:
            self.todo.put((point, [f for f in self.frames if f[0] >= point - BEFORE]))
        self.due = []
        self.frames.clear()

    def _run(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)  # this thread only: play comes first
        except OSError:
            pass
        while True:
            point, frames = self.todo.get()
            try:
                self._write(point, frames)
            except Exception as e:  # noqa: BLE001 - a video is not worth stopping the play for
                print("video of a lost point:", e, flush=True)

    def _write(self, point, frames):
        if not frames:
            return
        os.makedirs(self.folder, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(point))
        path, part = (os.path.join(self.folder, name + end) for end in (".webm", ".part.webm"))  # (ffmpeg goes by the end)
        out = cv2.VideoWriter(part, cv2.VideoWriter_fourcc(*"VP80"), RATE, (640, 720))
        if not out.isOpened():
            raise OSError("cannot write VP8")
        start = time.monotonic()
        due = frames[0][0]
        for t, jpeg, (m, ss, (w, h)), goal, paddle, score in frames:
            if t < due - 0.5 / RATE:
                continue
            due = max(due + 1 / RATE, t - 0.5 / RATE)
            camera = small(cv2.imdecode(jpeg, cv2.IMREAD_REDUCED_COLOR_2))
            if camera is None:
                continue
            court = cv2.warpPerspective(camera, m, (w * ss, h * ss))
            court = cv2.resize(court, (640, 360), interpolation=cv2.INTER_AREA if w * ss > 640 else cv2.INTER_LINEAR)
            for y, colour in ((goal, (0, 200, 0)), (paddle, (0, 220, 255))):
                if y is not None:
                    cv2.line(court, (0, round(y)), (40, round(y)), colour, 2)
            frame = np.vstack([camera, court])
            text = f"{t - point:+.1f} s   {score}"
            cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            out.write(frame)
        out.release()
        os.replace(part, path)
        print(f"lost a point: {path}, {len(frames)} pictures, written in {time.monotonic() - start:.1f} s", flush=True)
        videos = sorted(f for f in os.listdir(self.folder) if f.endswith(".webm") and ".part" not in f)
        for old in videos[:-KEEP]:
            os.remove(os.path.join(self.folder, old))
