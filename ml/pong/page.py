"""The page of the pong rig: the picture, the score, what runs where, and the buttons.

    python page.py [--port 8081]

A process of its own, so that Disable and Stop work whatever the player is doing: they go to
obot-rtd directly. What the player knows comes from the files it leaves in /dev/shm/pong.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import glob
import html
import json
import os
import time

from aiohttp import web
from obot.client import NotRunning, Request, Robot, RobotMode

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = "/dev/shm/pong"
LOST = os.path.join(HERE, "lost")  # clips.py's videos
GPU_LOAD = glob.glob("/sys/devices/platform/*/17000000.gpu/load")
REQUESTS = {"enable": Request.ENABLE, "disable": Request.DISABLE, "stop": Request.ESTOP, "clear": Request.CLEAR_FAULTS}
JOINT_FAULTS = ("the motor does not answer", "the drive reports a fault", "joint beyond its range",
                "joint too fast", "motor too hot")  # fmt: skip


LOST_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pong: lost points</title><style>
body { font: 15px system-ui, sans-serif; margin: 1rem; display: flex; gap: 1.5rem; flex-wrap: wrap; }
video { max-width: 100%; width: 640px; background: #000; } ul { margin: 0; padding-left: 1.2rem; }
</style></head><body>
<div><h1>Lost points</h1><p><a href="/">back</a> &middot; COUNT videos, newest first. Green: where the player
wanted the paddle; yellow: where it was.</p>FIRST</div><ul>ROWS</ul>
<script>for (const a of document.querySelectorAll("li a")) a.onclick = (e) => {
  e.preventDefault(); const v = document.querySelector("video"); v.src = a.href; v.play(); };</script>
</body></html>"""


def when(name):
    """20261209-143005.webm: 2026-12-09 14:30:05"""
    return f"{name[:4]}-{name[4:6]}-{name[6:8]} {name[9:11]}:{name[11:13]}:{name[13:15]}"


class Page:
    def __init__(self, shm):
        self.shm, self.robot, self.cpu, self.cpu_last = shm, None, [], None

    def connect(self):
        if self.robot is not None and not self.robot.alive():
            self.robot.close()
            self.robot = None
        if self.robot is None:
            with contextlib.suppress(NotRunning, OSError):
                self.robot = Robot(self.shm)
        return self.robot

    def motor(self):
        robot = self.connect()
        state = robot.state() if robot else None
        if state is None:
            return {"mode": "off"}
        bits = int(state["joint_fault"][0])
        return {
            "mode": RobotMode(int(state["mode"])).name.lower(),
            "fault": ", ".join(t for k, t in enumerate(JOINT_FAULTS) if bits >> k & 1),
            "position": round(float(state["q"][0]), 3),
            "speed": round(float(state["qd"][0]), 2),
            "rate": round(1 / robot.info.period_s),
        }

    async def watch_load(self):
        while True:
            with open("/proc/stat") as f:
                now = [[int(v) for v in line.split()[1:9]] for line in f if line[:3] == "cpu" and line[3] != " "]
            if self.cpu_last and len(self.cpu_last) == len(now):
                self.cpu = []
                for a, b in zip(self.cpu_last, now, strict=True):
                    total, idle = sum(b) - sum(a), b[3] + b[4] - a[3] - a[4]
                    self.cpu.append(round(100 * (1 - idle / total)) if total > 0 else 0)
            self.cpu_last = now
            await asyncio.sleep(2)

    async def status(self, request):
        player = None
        with contextlib.suppress(OSError, ValueError):
            with open(f"{SHARED}/status.json") as f:
                player = json.load(f)
            player["age"] = round(time.time() - player["time"], 1)
        gpu = None
        with contextlib.suppress(OSError, ValueError, IndexError), open(GPU_LOAD[0]) as f:
            gpu = round(int(f.read()) / 10)
        return web.json_response({"motor": self.motor(), "player": player, "cpu": self.cpu, "gpu": gpu},
                                 headers={"Cache-Control": "no-store"})  # fmt: skip

    async def press(self, request):
        what = REQUESTS.get(request.match_info["what"])
        robot = self.connect()
        if what is None or robot is None:
            raise web.HTTPNotFound(text="the motor's daemon is not running" if what else "no such button")
        robot.request(what)
        return web.json_response({})

    def newest(self, after):
        with contextlib.suppress(OSError):
            stamp = os.stat(f"{SHARED}/picture.jpg").st_mtime_ns
            if stamp != after:
                with open(f"{SHARED}/picture.jpg", "rb") as f:
                    return stamp, f.read()
        return after, None

    async def pictures(self, request):
        """A websocket that gets every picture as it comes. The page answers to each one it has shown; with two
        unanswered it gets no more until it does, and then the newest, so a slow link shows fewer, not older ones."""
        ws = web.WebSocketResponse(heartbeat=5, compress=False)
        await ws.prepare(request)
        shown = asyncio.Semaphore(2)

        async def send():
            stamp, told = 0, 0.0
            while True:
                await shown.acquire()
                picture = None
                while picture is None:
                    if time.monotonic() - told > 1:
                        told = time.monotonic()
                        with contextlib.suppress(OSError), open(f"{SHARED}/watched", "w"):
                            pass  # somebody is looking: the player keeps the pictures coming
                    stamp, picture = self.newest(stamp)
                    if picture is None:
                        await asyncio.sleep(0.003)
                await ws.send_bytes(picture)

        sender = asyncio.create_task(send())
        try:
            async for _ in ws:
                shown.release()
        finally:
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await sender
        return ws

    async def lost(self, request):
        """The videos of lost points, newest first."""
        names = []
        with contextlib.suppress(OSError):
            names = sorted((f for f in os.listdir(LOST) if f.endswith(".webm") and ".part" not in f), reverse=True)
        rows = "".join(f'<li><a href="lost/{html.escape(n)}">{when(n)}</a>' for n in names)
        first = (
            f'<video controls autoplay muted src="lost/{html.escape(names[0])}"></video>'
            if names
            else "<p>None yet.</p>"
        )
        text = LOST_PAGE.replace("COUNT", str(len(names))).replace("FIRST", first).replace("ROWS", rows)
        return web.Response(content_type="text/html", headers={"Cache-Control": "no-store"}, text=text)

    async def index(self, request):
        return web.FileResponse(os.path.join(HERE, "page.html"), headers={"Cache-Control": "no-cache"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--shm", default="obot_pong")
    args = ap.parse_args()
    os.makedirs(SHARED, exist_ok=True)
    page = Page(args.shm)
    app = web.Application()
    app.router.add_get("/", page.index)
    app.router.add_get("/status", page.status)
    app.router.add_get("/pictures", page.pictures)
    app.router.add_post("/press/{what}", page.press)
    app.router.add_get("/lost", page.lost)
    os.makedirs(LOST, exist_ok=True)
    app.router.add_static("/lost/", LOST)

    async def start(app):
        app["load"] = asyncio.create_task(page.watch_load())

    app.on_startup.append(start)
    web.run_app(app, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
