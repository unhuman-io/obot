"""Pictures to train networks on: what the cameras saw while the robot was driven about, kept
with where it was.

While it is on, the newest picture of every camera is written to a folder each time the
base has moved or turned a little since the last ones were (and now and then while it
stands): colour pictures as JPEG, depth pictures as 16 bit PNG in millimetres, as they came
from the camera. `frames.jsonl` has a line for each such moment: when, where the base was on
the map and by the wheels alone, how it was moving, and for each picture its file and the
pose of that camera when it was taken (the same poses the map is built with). `run.json`
says once what the cameras are: sizes, what they see (fx, fy, cx, cy), where they are
mounted. If a segmentation network is running, what it said of the colour picture is kept
too, to compare a better network with later.

A run can also keep pictures only when it is told to (`auto` off, and keep_now): for
whoever drives the robot from place to place and wants them taken standing, and sharp.

A run is a folder under ~/.local/state/obot/datasets (or $OBOT_DATASETS), named by when it
began. Nothing is ever written with less than MIN_FREE_MB left on the disk: a run ends
itself there.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import threading
import time

import numpy as np


def root() -> str:
    return os.environ.get("OBOT_DATASETS") or os.path.join(
        os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")), "obot", "datasets")


class Collector:
    MOVE = 0.15          # m: the base has gone this far since the last pictures were kept,
    TURN = 0.17          # rad: or turned this far (10 degrees),
    STILL_S = 20.0       # s: or this long has passed (standing: the light changes, people walk by)
    MAX_TURN = 1.0       # rad/s: turning faster than this the pictures are blurred, and not kept
    FRESH_S = 0.5        # s: a picture older than this is not the newest one any more
    MIN_FREE_MB = 2000
    QUALITY = 95         # of the JPEGs made here (cameras that deliver JPEG are kept as they come)
    PERIOD = 0.1         # s between looks at the cameras

    def __init__(self, config, cameras: dict, view=None, labels=None, about: dict | None = None,
                 folder: str | None = None):
        """`view` is the map (WorldView) that knows where the base and the cameras are, if
        there is one; `labels` the running segmentation network, if any; `about` goes into
        run.json as it is (the robot's name, the software's version)."""
        self.config = config
        self.cameras = cameras
        self.view = view
        self.labels = labels
        self.about = about or {}
        self.root = folder or root()
        self.folder: str | None = None
        self.frames = self.pictures = self.bytes = 0
        self.auto = True
        self.stopped: str | None = None   # why the last run ended, if it did not end by being told to
        self.error: str | None = None
        self._configs = {c.name: c for c in config.cameras if c.name in cameras}
        self._last_pose: tuple[float, float, float] | None = None
        self._last_time = 0.0
        self._last_stamp: dict[str, float] = {}
        self._rows = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- on and off -----------------------------------------------------------------------

    @property
    def on(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, name: str = "", auto: bool = True) -> dict:
        """Begin a run. `name` is added to the folder's name (letters, digits, - and _).
        Without `auto`, pictures are only kept when keep_now() is called."""
        with self._lock:
            if self.on:
                return self.describe()
            free = self._free_mb(self.root)
            if free < self.MIN_FREE_MB:
                self.stopped = f"the disk has {free:.0f} MB left, and {self.MIN_FREE_MB} are kept free"
                return self.describe()
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40]
            folder = os.path.join(self.root, time.strftime("%Y%m%d-%H%M%S") + (f"-{name}" if name else ""))
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "run.json"), "w") as f:
                json.dump(self._run_info(), f, indent=1)
            self._rows = open(os.path.join(folder, "frames.jsonl"), "a")
            self.folder, self.frames, self.pictures, self.bytes = folder, 0, 0, 0
            self.stopped = self.error = None
            self.auto = auto
            self._last_pose, self._last_time, self._last_stamp = None, 0.0, {}
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="collect", daemon=True)
            self._thread.start()
        return self.describe()

    def stop(self) -> dict:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        with self._lock:
            if self._rows is not None:
                self._rows.close()
                self._rows = None
        return self.describe()

    def keep_now(self) -> dict:
        """Keep the cameras' newest pictures now, whether the base has moved or not."""
        with self._lock:
            if self.on and self._rows is not None:
                if self._free_mb(self.folder) < self.MIN_FREE_MB:
                    self.stopped = f"the disk has less than {self.MIN_FREE_MB} MB left"
                    self._stop.set()
                else:
                    self.keep()
        return self.describe()

    def describe(self) -> dict:
        return {
            "on": self.on, "auto": self.auto, "folder": self.folder, "frames": self.frames, "pictures": self.pictures,
            "mb": round(self.bytes / 1e6, 1), "free_mb": round(self._free_mb(self.root)),
            "stopped": self.stopped, "error": self.error,
        }

    @staticmethod
    def _free_mb(folder: str) -> float:
        while folder and not os.path.isdir(folder):
            folder = os.path.dirname(folder)
        return shutil.disk_usage(folder or "/").free / 1e6

    # --- what is written ------------------------------------------------------------------

    def _run_info(self) -> dict:
        cameras = []
        for name, c in self._configs.items():
            k = c.intrinsics()
            cameras.append({
                "name": name, "source": c.source, "depth": c.is_depth, "color": c.color,
                "width": c.width, "height": c.height, "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
                "link": c.link, "xyz": list(c.xyz), "rpy": list(c.rpy),
                # (fx .. cy are made of the configured field of view, not a calibration)
            })
        info = {
            "began": time.strftime("%Y-%m-%d %H:%M:%S"), "began_unix": time.time(),
            "depth_unit": "mm", "cameras": cameras, "keep": {"move_m": self.MOVE, "turn_rad": self.TURN,
                                                            "still_s": self.STILL_S},
            "pose": "x, y (m) and yaw (rad) of the base, on the floor between the wheels; a camera's "
                    "pose is its optical frame (z along the view, x right, y down) in the map, 4 x 4 by rows",
        }
        if self.labels is not None and getattr(self.labels, "ready", False):
            info["labels"] = {"names": self.labels.names, "columns": self.labels.columns, "rows": self.labels.rows,
                              "model": getattr(self.labels.config, "model", "")}
        return {**self.about, **info}

    def _where(self, t: float | None = None):
        """(base on the map, base by the wheels alone, yaw rate), or Nones without a map."""
        if self.view is None:
            return None, None, 0.0
        _, x, y, yaw, rate, _ = self.view._pose_at(t)
        return tuple(float(v) for v in self.view.base_pose(t)), (float(x), float(y), float(yaw)), float(rate)

    def _due(self, now: float) -> bool:
        base, _, rate = self._where()
        if abs(rate) > self.MAX_TURN:
            return False
        if self._last_pose is None or now - self._last_time >= self.STILL_S:
            return True
        if base is None:
            return False
        dx, dy = base[0] - self._last_pose[0], base[1] - self._last_pose[1]
        turned = (base[2] - self._last_pose[2] + math.pi) % (2 * math.pi) - math.pi
        return math.hypot(dx, dy) >= self.MOVE or abs(turned) >= self.TURN

    def _picture(self, name: str, now: float):
        """(when it was taken, what tells it from the camera's next one, file extension,
        encoded bytes) of this camera's newest picture, or None if there is no new one."""
        import cv2

        camera, c = self.cameras[name], self._configs[name]
        stamp, raw = camera.raw()
        if raw is None:   # a source that only delivers JPEG: as it comes
            sequence, jpeg = camera.latest()
            if jpeg is None or camera.age > self.FRESH_S or sequence == self._last_stamp.get(name):
                return None
            return now - camera.age, sequence, ".jpg", jpeg
        if stamp == self._last_stamp.get(name) or now - stamp > self.FRESH_S:
            return None
        if c.is_depth:
            ok, encoded = cv2.imencode(".png", np.ascontiguousarray(raw, np.uint16))
            return (stamp, stamp, ".png", encoded.tobytes()) if ok else None
        ok, encoded = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, self.QUALITY])
        return (stamp, stamp, ".jpg", encoded.tobytes()) if ok else None

    def keep(self, now: float | None = None) -> int:
        """Write the newest picture of every camera that has a new one, and their line.
        Returns how many pictures were written."""
        now = time.monotonic() if now is None else now
        base, wheels, rate = self._where()
        row: dict = {"n": self.frames, "time": time.time(), "stamp": now, "base": base, "odometry": wheels,
                     "yaw_rate": rate, "pictures": {}}
        written = 0
        for name in self._configs:
            picture = self._picture(name, now)
            if picture is None:
                continue
            stamp, mark, extension, data = picture
            file = f"{self.frames:06d}_{re.sub(r'[^A-Za-z0-9_-]+', '-', name)}{extension}"
            with open(os.path.join(self.folder, file), "wb") as f:
                f.write(data)
            entry: dict = {"file": file, "stamp": stamp}
            if self.view is not None:
                c = self._configs[name]
                taken = stamp - self.view.latency(c)
                entry["taken"] = taken
                entry["pose"] = [[round(float(v), 6) for v in line] for line in self.view.camera_pose(c, taken)]
                entry["base"] = [float(v) for v in self.view.base_pose(taken)]
            row["pictures"][name] = entry
            self._last_stamp[name] = mark
            self.bytes += len(data)
            written += 1
        if not written:
            return 0
        latest = getattr(self.labels, "latest", None) if self.labels is not None else None
        if latest is not None and now - latest[0] < 2.0:
            row["labels"] = {"stamp": latest[0], "said": latest[1].ravel().tolist(), "sure": latest[2].ravel().tolist()}
        self._rows.write(json.dumps(row) + "\n")
        self._rows.flush()
        self.frames += 1
        self.pictures += written
        self._last_pose, self._last_time = base, now
        return written

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.PERIOD):
                now = time.monotonic()
                if not self.auto or not self._due(now):
                    continue
                if self._free_mb(self.folder) < self.MIN_FREE_MB:
                    self.stopped = f"the disk has less than {self.MIN_FREE_MB} MB left"
                    break
                with self._lock:
                    if self._rows is not None:
                        self.keep(now)
        except Exception as e:   # (a full disk, a folder taken away: say so and end the run)
            self.error = self.stopped = f"{type(e).__name__}: {e}"
        finally:
            with self._lock, contextlib.suppress(Exception):
                if self._rows is not None:
                    self._rows.close()
                    self._rows = None
