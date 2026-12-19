"""The operator UI: one web page with the robot's cameras and state, driven with a gamepad.

    obot ui --config /etc/obot/robot.toml          then open http://<robot>:8080/

The page reads an Xbox (or any standard layout) controller through the browser and sends
its sticks and buttons here over a WebSocket; a controller on the robot itself
(--joystick) feeds the same mapper. Commands are written only while someone is actually
operating, so other clients (a policy, a script) are not overridden by an idle page.

Whoever can reach the port can drive the robot. On a network you do not control, pass
--token and open the page as http://<robot>:8080/?token=<token>.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from .. import world as wm
from ..battery import Battery
from ..client import JointMode, NotRunning, Request, Robot, RobotMode, battery_voltages, describe
from ..config import ToolsConfig
from ..layout import COMMAND, BaseMode
from ..teleop.mapper import GamepadState, InputWatch, TeleopMapper, button_request
from . import model, plots

STATIC = Path(__file__).parent / "static"
GAMEPAD_TIMEOUT_S = 0.3  # a silent operator is treated as having let go of everything
RELEASE_S = 1.0  # an operator who touches nothing for this long gives up control
TICK_HZ = 50
STATE_HZ = 15
PLOT_BATCH_HZ = 10
ARM_SPEED = 0.5       # rad/s, of the joint with the farthest to go, on the way to the page's marker or sliders
ARM_SPEED_MOST = 1.5
ARM_SETTLE_S = 2.0    # the joints get this long to come to rest there, and to come on when held back
WHEELS_HEARD_S = 0.3  # the page's wheel sliders say again and again what they want; silent for this long, it is 0
WHEELS_AFTER_S = 0.5  # and 0 is told to the wheels for this long, then nothing
ARM_OTHERS_S = 0.25   # a command this new that is not from here: something else has the arm
SPOKEN_MOST = 1000  # characters of a spoken request, or of an answer to say
_REQUESTS = {
    "enable": Request.ENABLE,
    "disable": Request.DISABLE,
    "clear_faults": Request.CLEAR_FAULTS,
    "estop": Request.ESTOP,
}


class Operator:
    """A source of gamepad input: a browser tab or the local controller."""

    def __init__(self, label: str, controller_timeout_s: float):
        self.label = label
        self.pad = GamepadState()
        self._raw = GamepadState()  # as received, before the stuck-input filter
        self.stamp = 0.0
        self.engaged_at = 0.0
        self._watch = InputWatch(controller_timeout_s)
        self.plot_signals: list[str] = []  # what this page plots, and at what rate
        self.plot_rate = 100
        self.listens = False  # an assistant's program: what is asked by voice goes to it (obot.mcp)
        self.speaks = False   # the voice: what an assistant says goes to it (obot.voice)

    def update(self, pad: GamepadState) -> Request:
        """Take new input. Returns the request a newly pressed button stands for."""
        now = time.monotonic()
        request = button_request(self._raw, pad)
        self._raw = pad
        self.pad = self._watch.filter(pad, now)
        self.stamp = now
        if not self.pad.neutral():
            self.engaged_at = now
        return request

    @property
    def fresh(self) -> bool:
        return time.monotonic() - self.stamp < GAMEPAD_TIMEOUT_S

    def engaged(self) -> bool:
        """Is the operator doing something right now (any button, any stick off centre)?"""
        return self.fresh and not self.pad.neutral()

    def holding_control(self) -> bool:
        """Still counts as operating: input is arriving and was not neutral for long."""
        return self.fresh and time.monotonic() - self.engaged_at < RELEASE_S


class UiServer:
    def __init__(self, config: ToolsConfig, token: str | None = None, joystick_path: str | None = None,
                 cameras: bool = True):
        self.config = config
        self.token = token
        self.joystick_path = joystick_path
        self.enable_cameras = cameras
        self.robot: Robot | None = None
        self.mapper: TeleopMapper | None = None
        self.cameras: dict = {}
        self.world = None  # the 3D map of the surroundings, if there is a depth camera
        self.nav = None  # drives the base to a point on that map
        b = config.battery
        self.battery = Battery(b.low, b.empty, b.cells)  # (from the motor boards' voltage: on its charger?)
        self._battery_kept = 0.0  # time of day of the last reading written to battery_path
        self._take_up_battery()
        self.labels = None  # what a network on the GPU says the things on it are
        self.collector = None  # keeps the cameras' pictures, for training networks on
        self.objects: dict[str, dict] = {}  # what a program has found, by who said it (see _objects)
        self._nav_sent = False
        self._nav_enable = 0.0
        self._arm: dict | None = None  # the arm is on its way to the page's marker or sliders (see _arm_goto)
        self._wheels_told: dict | None = None  # the page's wheel sliders are held (see _wheels_turn)
        self._sent = -math.inf         # when this server last wrote a command
        self._map_frame: str | None = None
        self._run_started: float | None = None  # when the obot-rtd that was last connected started
        self._where: dict | None = None  # where the robot is on the map, and how its wheels stand
        self._where_saved: dict | None = None
        self._check: dict | None = None  # a map taken up again is being checked against the camera
        self._plot_t0: int | None = None
        self.sockets: dict[web.WebSocketResponse, Operator] = {}
        self.local: Operator | None = None
        self.joystick = None
        self._joystick_looked = 0.0
        self.controlling: Operator | None = None
        self.pending_requests: list[Request] = []
        self.status = {"robot": "connecting", "operator": None, "group": 0, "moving": False}

    # --- web -----------------------------------------------------------------------------

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self._auth])
        app.router.add_get("/", self._index)
        app.router.add_get("/api/info", self._info)
        app.router.add_get("/ws", self._ws)
        app.router.add_get("/camera/{name}.mjpg", self._mjpeg)
        app.router.add_get("/camera/{name}.jpg", self._jpeg)
        app.router.add_get("/api/model", self._model)
        app.router.add_get("/api/world", self._world)
        app.router.add_get("/api/grid", self._grid)
        app.router.add_get("/api/labels", self._labels)
        app.router.add_get("/api/battery", self._battery)
        app.router.add_get("/api/collect", self._collect)
        app.router.add_post("/api/collect", self._collect)
        app.router.add_get("/api/objects", self._objects)
        app.router.add_post("/api/objects", self._objects)
        app.router.add_get("/model/{path:.*}", self._mesh)
        app.router.add_static("/static", STATIC)
        app.on_startup.append(self._start)
        app.on_cleanup.append(self._stop)
        return app

    @web.middleware
    async def _auth(self, request: web.Request, handler):
        if self.token:
            given = request.query.get("token") or request.cookies.get("obot_token") or ""
            if not hmac.compare_digest(given, self.token):
                raise web.HTTPUnauthorized(text="token required: open the page with ?token=...")
        response = await handler(request)
        if self.token and request.query.get("token") and isinstance(response, web.Response):
            response.set_cookie("obot_token", self.token, httponly=True, samesite="Strict")
        return response

    async def _index(self, request: web.Request) -> web.Response:
        return web.Response(text=(STATIC / "index.html").read_text(), content_type="text/html")

    def _info_dict(self) -> dict:
        info = self.robot.info if self.robot else None
        return {
            "robot": info.name if info else None,
            "joints": list(info.joint_names) if info else [],
            "arm_joints": list(info.arm_joints) if info else [],
            "q_min": [float(x) for x in info.q_min] if info else [],
            "q_max": [float(x) for x in info.q_max] if info else [],
            "continuous": [bool(x) for x in info.continuous] if info else [],
            "has_base": bool(info and info.has_base),
            # What the page's sliders for the wheels do: which joints, how fast at most, m per rad
            "wheels": {"left": info.left_wheel, "right": info.right_wheel, "most": self._wheel_limit(),
                       "radius": info.wheel_radius} if info and info.has_base else None,
            "cameras": list(self.cameras),
            # Depth cameras' pictures come grey (nearest is brightest), and with them the
            # colours to paint them in: [r, g, b] for each of the 256 greys.
            "depth_cameras": [name for name, camera in self.cameras.items() if camera.config.is_depth],
            "depth_colours": self._depth_colours(),
            "labels": self.labels is not None,
            "sim_cameras": [
                {"name": c.name, "link": c.source.split(":")[1], "mode": (c.source.split(":") + ["color"])[2]}
                for c in self.config.cameras if c.source.startswith("sim:") and self.enable_cameras
            ],
            "model": bool(self.config.urdf and os.path.isfile(self.config.urdf)),
            "arm_home": bool(self.config.arm and self.config.arm.home),
            "world": self.world.frustums() if self.world else None,
            "plot_signals": plots.signals(info.joint_names) if info else [],
            "plot_rates": [r for r in plots.RATES if info and r <= round(1 / info.period_s)],
        }

    async def _collect(self, request: web.Request) -> web.Response:
        """Keeping pictures for training (ui/collect.py). GET: how that stands. POST
        {"on": true, "name": "...", "auto": true} begins a run (auto false: pictures only
        when asked), {"on": false} ends it, {"keep": true} keeps the pictures of this moment."""
        if self.collector is None:
            raise web.HTTPNotFound(text="there are no cameras")
        loop = asyncio.get_running_loop()
        if request.method == "POST":
            try:
                body = await request.json()
                if body.get("keep"):
                    return web.json_response(await loop.run_in_executor(None, self.collector.keep_now))
                on, name, auto = bool(body["on"]), str(body.get("name", "")), bool(body.get("auto", True))
            except (ValueError, KeyError, TypeError, AttributeError):
                raise web.HTTPBadRequest(text='expected {"on": true or false, "name": "..."}') from None
            if on:
                self.collector.labels = self.labels
                self.collector.about = {"robot": self.robot.info.name if self.robot else None}
                said = await loop.run_in_executor(None, self.collector.start, name, auto)
            else:
                said = await loop.run_in_executor(None, self.collector.stop)
            return web.json_response(said)
        return web.json_response(await loop.run_in_executor(None, self.collector.describe))

    async def _objects(self, request: web.Request) -> web.Response:
        """Things a program has found around the robot, to be drawn in the 3D views. POST
        {"source": "lego", "objects": [{"at": [x, y, z], "size": [l, w, h], "yaw": rad,
        "colour": [r, g, b] (0..1), "label": "...", "chosen": true}, ...], "note": "..."}
        replaces what that source said before (an empty list: it sees nothing now). Places are
        in metres in the robot's frame (its model's root: x forward, y left, z up, on the floor
        between the wheels) at the time it was posted. "paths": [{"name": "...", "points":
        [[x, y, z], ...]}, ...], optional: the way something is planned to go, in the same frame
        (a Lego sorter's hand). GET: every source's latest, with
        "age" in seconds."""
        if request.method == "POST":
            try:
                body = await request.json()
                source = str(body.get("source", "objects"))[:40]
                given = body.get("objects", [])
                if not isinstance(given, list) or len(given) > 500:
                    raise ValueError
                found = [self._object(o) for o in given]
                paths = body.get("paths", [])
                if not isinstance(paths, list) or len(paths) > 30:
                    raise ValueError
                paths = [self._path(p) for p in paths]
            except (ValueError, TypeError, AttributeError, KeyError):
                raise web.HTTPBadRequest(
                    text='expected {"source": "...", "objects": [{"at": [x, y, z], ...}]}') from None
            self.objects[source] = {"t": time.time(), "objects": found, "paths": paths,
                                    "note": str(body.get("note", ""))[:300]}
            return web.json_response({"source": source, "objects": len(found)})
        now = time.time()
        kept = {name: {**said, "age": round(now - said["t"], 1)} for name, said in self.objects.items()}
        return web.json_response(kept, headers={"Cache-Control": "no-store"})

    @staticmethod
    def _path(p: dict) -> dict:
        points = [[float(v) for v in at] for at in p["points"]]
        if not 0 < len(points) <= 500 or any(len(at) != 3 or not all(map(math.isfinite, at)) for at in points):
            raise ValueError("points")
        return {"name": str(p.get("name", ""))[:40], "points": points}

    @staticmethod
    def _object(o: dict) -> dict:
        def numbers(key, n, default=None):
            value = o.get(key, default)
            if value is None:
                return None
            value = [float(v) for v in value]
            if len(value) != n or not all(math.isfinite(v) for v in value):
                raise ValueError(key)
            return value

        out = {"at": numbers("at", 3, ()), "size": numbers("size", 3, [0.02, 0.02, 0.02])}
        out["size"] = [min(max(v, 0.002), 2.0) for v in out["size"]]
        yaw = float(o.get("yaw", 0.0))
        out["yaw"] = yaw if math.isfinite(yaw) else 0.0
        colour = numbers("colour", 3, [0.6, 0.6, 0.6])
        out["colour"] = [min(max(v, 0.0), 1.0) for v in colour]
        out["label"] = str(o.get("label", ""))[:80]
        out["chosen"] = bool(o.get("chosen", False))
        return out

    async def _battery(self, request: web.Request) -> web.Response:
        """The battery now, and the readings kept (?since=time of day, s)."""
        try:
            since = float(request.query.get("since", 0.0))
        except ValueError:
            raise web.HTTPBadRequest(text="since: a time of day in seconds") from None
        return web.json_response({"now": self.battery.describe(), "history": self.battery.history(since)})

    @property
    def battery_path(self) -> str:
        """Where the battery's readings are kept (one JSON line each), from run to run."""
        base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
        return os.path.join(base, "obot", f"battery-{self.config.shm_name}.jsonl")

    def _take_up_battery(self) -> None:
        readings = []
        with contextlib.suppress(OSError):
            with open(self.battery_path) as f:
                for line in f:
                    with contextlib.suppress(ValueError):
                        readings.append(json.loads(line))
        since = time.time() - self.battery.HISTORY_S
        readings = [r for r in readings if isinstance(r, dict) and r.get("t", 0) >= since]
        self.battery.take_up(readings)
        if readings:
            self._battery_kept = readings[-1]["t"]
        with contextlib.suppress(OSError):   # (kept short: only what is still wanted)
            os.makedirs(os.path.dirname(self.battery_path), exist_ok=True)
            with open(self.battery_path + ".part", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in readings)
            os.replace(self.battery_path + ".part", self.battery_path)

    def _keep_battery(self) -> None:
        new = self.battery.history(self._battery_kept + 0.05)
        if new:
            with contextlib.suppress(OSError), open(self.battery_path, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in new)
            self._battery_kept = new[-1]["t"]

    async def _labels(self, request: web.Request) -> web.Response:
        """What the segmentation network says: of the newest picture, and of the map's squares."""
        if self.labels is None:
            raise web.HTTPNotFound(text="no segmentation network is running")
        body = await asyncio.get_running_loop().run_in_executor(None, self.labels.describe)
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    def _depth_colours(self) -> list:
        if not any(camera.config.is_depth for camera in self.cameras.values()):
            return []
        from .cameras import depth_colours  # (needs OpenCV, as the cameras do)

        return depth_colours()[:, ::-1].tolist()

    async def _info(self, request: web.Request) -> web.Response:
        return web.json_response(self._info_dict())

    async def _model(self, request: web.Request) -> web.Response:
        if not self.config.urdf or not os.path.isfile(self.config.urdf):
            raise web.HTTPNotFound(text="no robot model configured ([model] urdf = ...)")
        return web.json_response({**model.load(self.config.urdf), "collisions": model.collisions(self.config.urdf)})

    async def _grid(self, request: web.Request) -> web.Response:
        """The map from above (see WorldView.grid)."""
        if self.world is None:
            raise web.HTTPNotFound(text="no depth camera configured")
        body = await asyncio.get_running_loop().run_in_executor(None, self.world.grid)
        return web.Response(body=body, content_type="application/octet-stream")

    async def _world(self, request: web.Request) -> web.Response:
        """What changed in the 3D map since the revision the page has (see WorldMap.delta)."""
        if self.world is None:
            raise web.HTTPNotFound(text="no depth camera configured")
        try:
            since, epoch, trail = (int(request.query.get(key, 0)) for key in ("since", "epoch", "trail"))
        except ValueError:
            raise web.HTTPBadRequest(text="since, epoch and trail are numbers") from None
        # Not on the event loop: this waits while the map is being updated, and the loop
        # is what passes the operator's controller on to the robot.
        body = await asyncio.get_running_loop().run_in_executor(None, self.world.map.delta, since, epoch, trail)
        return web.Response(body=body, content_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    async def _mesh(self, request: web.Request) -> web.FileResponse:
        path = model.mesh_path(self.config.urdf, request.match_info["path"]) if self.config.urdf else None
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=5)
        await ws.prepare(request)
        operator = Operator(f"browser {request.remote}", self.config.teleop.controller_timeout_s)
        self.sockets[ws] = operator
        try:
            await ws.send_json({"type": "info", **self._info_dict()})
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(message.data)
                except ValueError:
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("type") == "gamepad":
                    pad = GamepadState.from_lists(data.get("axes", []), data.get("buttons", []))
                    self._queue(operator.update(pad))
                elif data.get("type") == "request" and data.get("request") in _REQUESTS:
                    self._queue(_REQUESTS[data["request"]])
                elif data.get("type") == "plot":
                    joints = len(self.robot.info.joint_names) if self.robot else 0
                    wanted = data.get("signals") if isinstance(data.get("signals"), list) else []
                    operator.plot_signals = [s for s in wanted if isinstance(s, str) and plots.valid(s, joints)
                                             ][:plots.MAX_SIGNALS]
                    if data.get("rate") in plots.RATES:
                        operator.plot_rate = data["rate"]
                elif data.get("type") in ("listen", "speaks"):
                    setattr(operator, "listens" if data["type"] == "listen" else "speaks", True)
                elif data.get("type") in ("ask", "say") and isinstance(data.get("text"), str) and data["text"].strip():
                    # Spoken to the robot for an assistant, or the assistant's answer to be spoken:
                    # passed on to those who said they take such, and the sender told how many did.
                    asked = data["type"] == "ask"
                    message = {"type": data["type"], "text": data["text"].strip()[:SPOKEN_MOST]}
                    if asked:
                        message["heard"] = str(data.get("heard") or "")[:SPOKEN_MOST]
                    to = [w for w, o in self.sockets.items() if w is not ws and (o.listens if asked else o.speaks)]
                    for other in to:
                        with contextlib.suppress(ConnectionError, RuntimeError):
                            await other.send_json(message)
                    await ws.send_json({"type": "asked", "listeners": len(to)} if asked else
                                       {"type": "said", "speakers": len(to)})
                elif data.get("type") == "world" and self.world is not None:
                    if data.get("action") == "clear":
                        self.world.clear()
                        if self.labels:
                            self.labels.clear()
                    elif data.get("action") == "level":   # fits a plane: not on the event loop
                        await asyncio.get_running_loop().run_in_executor(None, self.world.level)
                    elif data.get("action") == "save":
                        await asyncio.get_running_loop().run_in_executor(None, self._save_map)
                elif data.get("type") == "nav" and self.nav is not None:
                    if data.get("action") == "goto" and self._number(data.get("x")) and self._number(data.get("y")):
                        self.nav.goto(float(data["x"]), float(data["y"]))
                    elif data.get("action") == "look":
                        turns = data.get("turns")
                        if turns is None:
                            self.nav.look_around()
                        elif self._number(turns) and 0.01 <= abs(turns) <= 10:
                            self.nav.look_around(float(turns))
                    elif data.get("action") == "back":
                        distance = data.get("distance")
                        if self._number(distance) and 0.02 <= distance <= 0.5:   # (navigate.MAX_BACK)
                            self.nav.back(float(distance))
                    elif data.get("action") == "manual":   # by the wheels alone, whatever the map says
                        distance, degrees = data.get("distance", 0.0), data.get("degrees", 0.0)
                        if self._number(distance) and self._number(degrees) and (
                                0.01 <= abs(distance) <= 0.5 or (not distance and 1.0 <= abs(degrees) <= 360)):
                            self.nav.manual(float(distance), math.radians(float(degrees)))
                    elif data.get("action") == "explore":
                        radius = data.get("radius", 4.0)
                        if self._number(radius) and 0.5 <= radius <= 20:
                            self.nav.explore(float(radius))
                    elif data.get("action") == "cancel":
                        self.nav.cancel("stopped")
                elif data.get("type") == "arm":
                    if data.get("action") == "goto":
                        problem = self._arm_goto(data.get("q"), data.get("speed", ARM_SPEED), operator)
                        await ws.send_json({"type": "arm", "error": problem})
                    elif data.get("action") == "stop":
                        self._arm_end("stopped")
                elif data.get("type") == "wheels":
                    problem = self._wheels_turn(data.get("left"), data.get("right"), operator)
                    if problem:
                        await ws.send_json({"type": "wheels", "error": problem})
        finally:
            self.sockets.pop(ws, None)
            if self._wheels_told is not None and self._wheels_told["from"] is operator:
                self._wheels_told["speeds"] = (0.0, 0.0)
            if self._arm is not None and self._arm["from"] is operator:
                self._arm_end("stopped: the page that moved it has gone")
            if self.controlling is operator:
                self.controlling = None
        return ws

    async def _jpeg(self, request: web.Request) -> web.Response:
        camera = self.cameras.get(request.match_info["name"])
        if camera is None:
            raise web.HTTPNotFound()
        _, jpeg = camera.latest()
        for _ in range(30):   # (pictures are only encoded once somebody asks: the next one, then)
            if jpeg is not None or camera.error:
                break
            await asyncio.sleep(0.05)
            _, jpeg = camera.latest()
        if jpeg is None:
            raise web.HTTPServiceUnavailable(text=camera.error or "no frame yet")
        return web.Response(body=jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def _mjpeg(self, request: web.Request) -> web.StreamResponse:
        camera = self.cameras.get(request.match_info["name"])
        if camera is None:
            raise web.HTTPNotFound()
        response = web.StreamResponse(headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store",
        })
        await response.prepare(request)
        last = -1
        period = 1.0 / max(1, camera.config.fps)
        with contextlib.suppress(ConnectionError, asyncio.CancelledError):
            while True:
                sequence, jpeg = camera.latest()
                if jpeg is not None and sequence != last:
                    last = sequence
                    await response.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(period / 2)
        return response

    # --- control loop ----------------------------------------------------------------------

    async def _start(self, app: web.Application) -> None:
        if self.enable_cameras and self.config.cameras:
            from .cameras import Camera

            for camera_config in self.config.cameras:
                if not camera_config.drawn_by_page:
                    self.cameras[camera_config.name] = Camera(camera_config)
            if self.config.world.enabled and any(c.is_depth and c.name in self.cameras for c in self.config.cameras):
                from .worldview import WorldView

                self.world = WorldView(self.config, self.cameras)
                self.world.start()
                from .navigate import Navigator

                self.nav = Navigator(self.world)
                self.nav.may_not_go = self.battery.refuse
                self.world.driving = lambda: self.nav.active
                self._start_labels()
            if self.cameras:
                from .collect import Collector

                self.collector = Collector(self.config, self.cameras, self.world, self.labels)
        self._task = asyncio.create_task(self._keep_looping())

    def _start_labels(self) -> None:
        """The network that says what things are, if one is configured and can run here."""
        wanted = self.config.segmentation
        if not wanted.model:
            return
        from . import segment

        program = segment.find()
        if program is None or not os.path.exists(wanted.model):
            print("obot ui: [segmentation] is configured but "
                  + ("there is no obot-segd" if program is None else f"{wanted.model} is not there")
                  + ": going without", file=sys.stderr)
            return
        self.labels = segment.Labels(self.config, self.cameras, self.world, program)
        self.labels.start()

    async def _stop(self, app: web.Application) -> None:
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        if self.collector:
            self.collector.stop()
        if self.labels:
            self.labels.stop()
        if self.world:
            self.world.stop()
            self._save_map()
            self.world.close()
        for camera in self.cameras.values():
            camera.stop()
        if self.robot:
            self.robot.close()

    @staticmethod
    def _number(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) < 1000

    @property
    def map_path(self) -> str:
        """Where the map is kept between runs."""
        base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
        return os.path.join(base, "obot", f"map-{self.config.shm_name}.npz")

    @property
    def where_path(self) -> str:
        """Next to the map: where on it the robot is, and how its wheels stand."""
        return self.map_path[:-len(".npz")] + ".where.json"

    def _save_map(self) -> None:
        if self.world is not None and self._map_frame is not None and len(self.world.map):
            with contextlib.suppress(OSError):
                self.world.save(self.map_path, self._map_frame)
            self._save_where(force=True)

    def _save_where(self, force: bool = False) -> None:
        """Where the robot is on its map, to a file: often, because it is what lets the map
        be taken up again when the robot is started the next time (see _take_up_map)."""
        where = self._where
        if where is None or (not force and where == self._where_saved):
            return
        self._where_saved = where
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(self.where_path), exist_ok=True)
            with open(self.where_path + ".part", "w") as f:
                json.dump(where, f)
            os.replace(self.where_path + ".part", self.where_path)

    def _note_where(self, state) -> None:
        if self.world is None or self._map_frame is None:
            return
        pose = [round(float(v), 4) for v in self.world.base_pose()]
        self._where = {"run": self._map_frame, "pose": pose, "wheels": self._wheels(state),
                       "correction": [round(float(v), 6) for v in self.world.correction]}

    def _wheels(self, state) -> list[float]:
        """How the wheels stand: the angle of every joint that turns without end, within a turn."""
        turning = self.robot.info.continuous
        return [round(math.remainder(float(q), 2 * math.pi), 4) for q, endless in zip(state["q"], turning, strict=False)
                if endless]

    def _wheels_as(self, before, state) -> bool:
        """Do the wheels stand as they did (to 0.03 rad, 4 mm of a 250 mm wheel's way)?"""
        now = self._wheels(state)
        return bool(now) and len(now) == len(before) and all(
            abs(math.remainder(a - b, 2 * math.pi)) < 0.03 for a, b in zip(now, before, strict=True))

    def _take_up_map(self, state) -> None:
        """Once the daemon is there: how does its odometry relate to the map?

        The map is in the frame of the odometry it was made with, and the odometry starts
        at zero with every run of obot-rtd. But a robot whose wheels stand exactly as they
        did when it was last heard of has not driven anywhere in between: it is where it
        was, and the map is taken up again from there (and then checked against what the
        camera sees, in case the robot was carried: _check_place). Otherwise there is no
        telling where on the old map the robot is, and a new one is started."""
        started = (int(state["t_real_ns"]) - int(state["cycle"]) * round(self.robot.info.period_s * 1e9)) / 1e9
        run = str(round(started))
        same = self._run_started is not None and abs(started - self._run_started) <= 2.0
        first = self._run_started is None
        self._run_started = started
        self._map_frame = run
        if self.world is None or same:
            return
        odom = (float(state["odom_x"]), float(state["odom_y"]), float(state["odom_yaw"]))
        if first:
            # The page server has just started: what does the file say?
            try:
                with open(self.where_path) as f:
                    where = json.load(f)
                pose, wheels, correction = where["pose"], where["wheels"], where["correction"]
                before = float(where["run"])
            except (OSError, ValueError, KeyError, TypeError):
                return
            if len(self.world.map):
                return
            if abs(before - started) <= 2.0:   # the same run of obot-rtd: nothing has changed
                if self.world.load(self.map_path, "*"):
                    self.world.correction = tuple(float(v) for v in correction)
                    self.world.note = ""
                return
        else:
            # obot-rtd was started again under this page server (every deploy does that).
            where = self._where
            if where is None:
                self.world.clear()
                return
            pose, wheels = where["pose"], where["wheels"]
            if self.nav is not None:
                self.nav.cancel("stopped: the robot's odometry started again")
        if self._wheels_as(wheels, state) and (not first or self.world.load(self.map_path, "*")):
            # where it was on the map, with the odometry as it is now
            self.world.correction = wm.compose(tuple(float(v) for v in pose), wm.inverse(odom))
            self.world.note = "took up the map from before: checking it against what the camera sees"
            self._check = {"until": time.monotonic() + 45.0, "from": list(self.world.agree)}
        else:
            if not first:
                self.world.clear()
            with contextlib.suppress(OSError):   # (the old map is kept once, in case)
                os.replace(self.map_path, self.map_path + ".previous")
            self.world.correction = (0.0, 0.0, 0.0)
            self.world.note = ("new map: the wheels have turned since the last one was made, so where the robot "
                               "is on it is not known")

    def _check_place(self) -> None:
        """After taking up a map on the strength of the wheels: do the pictures agree with
        it? If the robot was carried somewhere else, they show things where the map has
        none, and the map is of no use here."""
        check = self._check
        if check is None or self.world is None:
            return
        things, remembered = (self.world.agree[k] - check["from"][k] for k in (0, 1))
        if things >= 150:
            self._check = None
            if remembered < 0.4 * things:
                self.world.clear()
                self.world.correction = (0.0, 0.0, 0.0)
                with contextlib.suppress(OSError):
                    os.replace(self.map_path, self.map_path + ".previous")
                self.world.note = "new map: the robot is not where it was when the last one was made"
                if self.nav is not None:
                    self.nav.cancel("stopped: the map did not fit")
            else:
                self.world.note = "took up the map from before"
        elif self.world.paused:   # (no pictures are looked at: the time for it starts after that)
            check["until"] = time.monotonic() + 45.0
        elif time.monotonic() > check["until"]:
            self._check = None
            self.world.note = "took up the map from before (nothing in view to check it against)"

    def _drive_to_point(self, operator, request: Request, state, command, dt: float) -> bool:
        """While the base is being driven to a point on the map: put the speeds for that
        into the command. Returns whether the command is to be sent."""
        nav = self.nav
        if nav is None:
            return False
        mode = int(state["mode"])
        if nav.active:
            if operator is not None:
                nav.cancel("stopped: someone took the controls")
            elif request in (Request.DISABLE, Request.ESTOP):
                nav.cancel("stopped")
            elif mode in (RobotMode.FAULT, RobotMode.ESTOP):
                nav.cancel("stopped: the robot is not ready")
        if not nav.active:
            if self._nav_sent and operator is None:   # once more, with the speeds at zero
                self._nav_sent = False
                command["base_mode"], command["base_v"], command["base_omega"] = BaseMode.TWIST, 0.0, 0.0
                return True
            return False
        v = w = 0.0
        if mode == RobotMode.ACTIVE:
            v, w = nav.step(dt)
        elif mode == RobotMode.IDLE and time.monotonic() - self._nav_enable > 1.0:
            self._nav_enable = time.monotonic()
            self._queue(Request.ENABLE)
        command["base_mode"], command["base_v"], command["base_omega"] = BaseMode.TWIST, v, w
        self._nav_sent = True
        return True

    def _arm_goto(self, q, speed, operator) -> str | None:
        """Set out for these arm joint angles ({name: rad}), all joints arriving together. Asked
        again on the way, it goes on from where it is (the page's marker or sliders, followed while it is
        dragged). Returns why not, or None. What may be in the way is for the one who asks to
        look at: only the joints' limits are checked here."""
        if self.robot is None:
            return "the robot is not connected"
        info = self.robot.info
        if not isinstance(q, dict) or not q:
            return "no joint named"
        if not self._number(speed) or speed <= 0:
            return "the speed is not a number above 0"
        goals = {}
        for name, value in q.items():
            if name not in info.joint_names or info.index(name) not in info.arm_joints:
                return f"no arm joint called {name}"
            i = info.index(name)
            if not self._number(value):
                return f"the angle for {name} is not a number"
            if not info.continuous[i] and not float(info.q_min[i]) - 1e-4 <= value <= float(info.q_max[i]) + 1e-4:
                return f"{name} does not go to {value:.3f} rad"
            goals[i] = float(value) if info.continuous[i] else min(
                float(info.q_max[i]), max(float(info.q_min[i]), float(value)))
        state = self.robot.state()
        if state is None or int(state["mode"]) != RobotMode.ACTIVE:
            return "the robot is not enabled"
        if self.nav is not None and self.nav.active:
            return "the robot is driving"
        if self.controlling is not None:
            return "someone is at the controls"
        if self._arm is not None:
            targets, since = self._arm["targets"], self._arm["since"]
        else:
            since = time.monotonic()
            if self._others_move(state):
                return "something else is moving the robot (a program)"
            n = info.num_joints
            modes = state["joint_mode"][:n]
            held = (modes == JointMode.POSITION) | (modes == JointMode.IMPEDANCE)
            targets = np.where(held, state["q_cmd"][:n], state["q"][:n]).astype(float)
            if not np.all(np.isfinite(targets[list(info.arm_joints)])):
                return "a joint does not say where it is"
        limits = [float(info.qd_max[i]) for i in goals if info.qd_max[i] > 0]
        self._arm = {"targets": targets, "goals": goals, "speed": min([float(speed), ARM_SPEED_MOST, *limits]),
                     "from": operator, "since": since, "moved": time.monotonic()}
        self.status["arm"] = "on its way"
        return None

    def _others_move(self, state) -> bool:
        """Does something other than this server command the robot now?"""
        return (0 <= int(state["command_age_us"]) < ARM_OTHERS_S * 1e6
                and time.monotonic() - self._sent > 2 * ARM_OTHERS_S)

    def _wheel_limit(self) -> float:
        """The fastest the page's sliders turn a wheel, rad/s: the base's speed at full stick, without boost."""
        info = self.robot.info
        fastest = self.config.teleop.base_speed * self.config.base_v_max / info.wheel_radius
        wheels = [float(info.qd_max[i]) for i in (info.left_wheel, info.right_wheel)]
        return min([fastest, *(qd_max for qd_max in wheels if qd_max > 0)])

    def _wheels_turn(self, left, right, operator) -> str | None:
        """The wheels at these speeds (rad/s, forward is positive) for as long as it is said again
        within WHEELS_HEARD_S. Returns why not, or None."""
        if self.robot is None or not self.robot.info.has_base:
            return "there are no wheels"
        if not self._number(left) or not self._number(right):
            return "a speed is not a number"
        told = self._wheels_told
        if not left and not right:                 # (letting go is always heard)
            if told is not None and told["from"] is operator:
                told["speeds"] = (0.0, 0.0)
            return None
        state = self.robot.state()
        if state is None or int(state["mode"]) != RobotMode.ACTIVE:
            return "the robot is not enabled"
        if self.nav is not None and self.nav.active:
            return "the robot is driving by itself"
        if self.controlling is not None:
            return "someone is at the controls"
        if told is not None and told["from"] is not operator and any(told["speeds"]):
            return "another page moves the wheels"
        if told is None and self._arm is None and self._others_move(state):
            return "something else is moving the robot (a program)"
        most = self._wheel_limit()
        speeds = [min(most, max(-most, float(v))) for v in (left, right)]
        c = self.config
        turn = c.teleop.base_speed if c.teleop.base_turn_speed is None else c.teleop.base_turn_speed
        turning = abs(speeds[1] - speeds[0]) * self.robot.info.wheel_radius / self.robot.info.track_width
        if turning > turn * c.base_omega_max:      # the same way, but no faster than a stick turns it
            speeds = [v * turn * c.base_omega_max / turning for v in speeds]
        now = time.monotonic()
        if told is None and self._arm is None:
            self.mapper.resync()                   # the arm is to be held where it is now
        self._wheels_told = {"speeds": tuple(speeds), "from": operator, "heard": now, "turning": now,
                             "since": told["since"] if told else now}
        return None

    def _wheels_step(self, operator, request: Request, state, command) -> bool:
        """Put the sliders' wheel speeds into the command. Returns whether it is to be sent."""
        told, now = self._wheels_told, time.monotonic()
        if told is None:
            return False
        if (operator is not None or request in (Request.DISABLE, Request.ESTOP)
                or int(state["mode"]) != RobotMode.ACTIVE or (self.nav is not None and self.nav.active)
                or (now - told["since"] > ARM_OTHERS_S and int(state["command_source"]) != self.robot.source)):
            self._wheels_told = None               # (obot-rtd stops wheels that nobody commands)
            return False
        if now - told["heard"] > WHEELS_HEARD_S:
            told["speeds"] = (0.0, 0.0)
        if any(told["speeds"]):
            told["turning"] = now
        elif now - told["turning"] > WHEELS_AFTER_S:
            self._wheels_told = None
        info = self.robot.info
        command["base_mode"], command["base_v"], command["base_omega"] = BaseMode.JOINTS, 0.0, 0.0
        for i, speed in zip((info.left_wheel, info.right_wheel), told["speeds"], strict=True):
            command["joint_mode"][i], command["qd"][i] = JointMode.VELOCITY, speed
        return True

    def _arm_end(self, words: str) -> None:
        """No more commands from here: obot-rtd holds the arm where it was last told to be."""
        if self._arm is None:
            return
        self._arm = None
        self.status["arm"] = words
        if self.mapper is not None:
            self.mapper.resync()

    def _arm_step(self, operator, request: Request, state, dt: float):
        """The command for the next step of the way to the page's marker or sliders, or None."""
        arm = self._arm
        if arm is None:
            return None
        if operator is not None:
            self._arm_end("stopped: someone took the controls")
        elif request in (Request.DISABLE, Request.ESTOP) or int(state["mode"]) != RobotMode.ACTIVE:
            self._arm_end("stopped: the robot is not enabled")
        elif self.nav is not None and self.nav.active:
            self._arm_end("stopped: the robot drives")
        elif (time.monotonic() - arm["since"] > ARM_OTHERS_S
              and int(state["command_source"]) != self.robot.source):
            self._arm_end("stopped: something else moves the robot (a program)")
        if self._arm is None:
            return None
        info, targets, goals, now = self.robot.info, arm["targets"], arm["goals"], time.monotonic()
        to_go = {i: goal - targets[i] for i, goal in goals.items()}
        farthest = max(abs(d) for d in to_go.values())
        part = 1.0 if farthest <= arm["speed"] * dt else arm["speed"] * dt / farthest
        after = {i: goals[i] if part == 1.0 else targets[i] + part * d for i, d in to_go.items()}
        # No farther ahead of a joint than a controller's stick may be: an arm that has met
        # something is not pushed on against it.
        lead = self.mapper.config.max_lead
        ahead = [i for i in goals if abs(after[i] - float(state["q"][i])) > max(
            lead, abs(targets[i] - float(state["q"][i])))]
        if farthest > 0 and not ahead:
            arm["moved"] = now
            for i, value in after.items():
                targets[i] = value
        elif now - arm["moved"] > ARM_SETTLE_S:
            self._arm_end("stopped: " + ", ".join(info.joint_names[i] for i in ahead) + " is held back by something"
                          if ahead else "there, as near as it gets")
        elif not ahead and all(abs(float(state["q_cmd"][i]) - goals[i]) < 0.005
                               and abs(float(state["qd"][i])) < 0.05 for i in goals):
            self._arm_end("there")
        command = np.zeros((), COMMAND)
        if info.has_base:
            command["base_mode"] = BaseMode.TWIST   # (at no speed)
        for i in info.arm_joints:
            command["joint_mode"][i] = JointMode.POSITION
            command["q"][i] = targets[i]
        return command

    def _connect(self) -> None:
        try:
            self.robot = Robot(self.config.shm_name)
        except NotRunning as e:
            self.status["robot"] = str(e)
            return
        self.mapper = TeleopMapper(self.robot.info, self.config.teleop, self.config.base_v_max,
                                   self.config.base_omega_max, self.config.arm)
        self.status["robot"] = "connected"

    def _poll_joystick(self) -> None:
        if not self.joystick_path:
            return
        from ..teleop.joystick import Joystick, find_joystick

        if self.joystick is None or not self.joystick.connected:
            now = time.monotonic()
            if now - self._joystick_looked < 1.0:   # looking is a directory scan: not on every tick
                return
            self._joystick_looked = now
            path = find_joystick() if self.joystick_path == "auto" else self.joystick_path
            if not path:
                return
            try:
                if self.joystick:
                    self.joystick.close()
                self.joystick = Joystick(path)
                self.local = Operator(f"controller {path}", self.config.teleop.controller_timeout_s)
            except OSError:
                return
        self._queue(self.local.update(self.joystick.poll()))

    def _queue(self, request: Request) -> None:
        """Requests come from any operator's buttons and any page, not only from whoever drives."""
        if request != Request.NONE:
            self.pending_requests.append(request)

    def _next_request(self) -> Request:
        if not self.pending_requests:
            return Request.NONE
        if Request.ESTOP in self.pending_requests:  # a stop is never queued behind anything
            self.pending_requests.clear()
            return Request.ESTOP
        return self.pending_requests.pop(0)

    def _choose_operator(self) -> Operator | None:
        """One operator at a time: whoever is in control keeps it until they let go of everything."""
        if self.controlling and self.controlling.holding_control():
            return self.controlling
        candidates = ([self.local] if self.local else []) + list(self.sockets.values())
        self.controlling = next((o for o in candidates if o.engaged()), None)
        if self.controlling is not None and self.mapper is not None:
            # Something else may have moved the arm since this page last drove it.
            self.mapper.resync()
        return self.controlling

    async def _broadcast(self, payload: dict) -> None:
        text = json.dumps(payload)
        for ws in list(self.sockets):
            with contextlib.suppress(ConnectionError, RuntimeError):
                await ws.send_str(text)

    async def _send_plots(self) -> None:
        """Each page's chosen signals from the state records published since the last batch."""
        plotting = [(ws, o) for ws, o in self.sockets.items() if o.plot_signals]
        records = self.robot.read()   # also when nobody plots: a plot starts with now, not with old data
        if not plotting or not len(records):
            return
        loop_hz = 1 / self.robot.info.period_s
        joints = len(self.robot.info.joint_names)
        if self._plot_t0 is None:
            self._plot_t0 = int(records["t_mono_ns"][0])
        for ws, operator in plotting:
            stride = max(1, round(loop_hz / operator.plot_rate))
            message = plots.batch(records, operator.plot_signals, stride, joints, self._plot_t0)
            if message is not None:
                with contextlib.suppress(ConnectionError, RuntimeError):
                    await ws.send_str(json.dumps(message))

    async def _keep_looping(self) -> None:
        """The control loop, begun again if something in it fails: without it the page gets no
        state and no controller reaches the robot, and nothing would say so."""
        while True:
            try:
                await self._loop()
            except Exception:
                traceback.print_exc()
                print("obot ui: the control loop failed (above); it starts again", file=sys.stderr, flush=True)
                if self.robot is not None:
                    self.robot.close()
                self._arm_end("stopped: an error in obot ui")
                self._wheels_told = None
                self.robot = self.mapper = None
                self.pending_requests.clear()
                await asyncio.sleep(1.0)

    async def _loop(self) -> None:
        dt = 1.0 / TICK_HZ
        tick = 0
        told_clients = False
        while True:
            await asyncio.sleep(dt)
            tick += 1
            if self.robot is not None and not self.robot.alive():
                self.robot.close()
                self._arm_end("stopped: obot-rtd has stopped")
                self._wheels_told = None
                self.robot = self.mapper = None
                self._map_frame = None
                self.status["robot"] = "daemon stopped"
                told_clients = False
            if self.robot is None:
                if tick % TICK_HZ == 1:
                    self._connect()
                if self.robot is None:
                    if tick % (TICK_HZ // 2) == 0:   # cameras and the map work without the daemon
                        await self._broadcast({"type": "state", "status": self.status,
                                               "world": self.world.describe() if self.world else None})
                    self.pending_requests.clear()
                    continue
            if not told_clients:
                await self._broadcast({"type": "info", **self._info_dict()})
                told_clients = True

            self._poll_joystick()
            state = self.robot.state()
            if state is None:      # obot-rtd has just started: its first cycle is still to come
                continue
            if self.joystick is not None:
                self.joystick.robot_active = int(state["mode"]) == RobotMode.ACTIVE
            if state is not None and self._map_frame is None:
                self._take_up_map(state)
            if tick % (TICK_HZ * 120) == 0:
                await asyncio.get_running_loop().run_in_executor(None, self._save_map)
            if tick % TICK_HZ == 0 and state is not None:
                volts = battery_voltages(state, self.robot.info)
                # (motors off is still; on, the wheels' speeds read up to 0.2 rad/s standing: a drive is 1 and more)
                still = int(state["mode"]) != RobotMode.ACTIVE or all(abs(float(qd)) < 0.5 for qd in state["qd"])
                self.battery.update(time.monotonic(), sum(volts) / len(volts) if volts else None, still,
                                    wall=time.time(), enabled=int(state["mode"]) == RobotMode.ACTIVE)
                if tick % (TICK_HZ * 30) == 0:
                    asyncio.get_running_loop().run_in_executor(None, self._keep_battery)
            if tick % TICK_HZ == 0:
                self._check_place()
                asyncio.get_running_loop().run_in_executor(None, self._save_where)
            if self.world is not None and state is not None:
                self.world.joint_names = self.robot.info.joint_names
                self.world.update_pose(float(state["odom_x"]), float(state["odom_y"]), float(state["odom_yaw"]),
                                       float(state["base_omega"]), state["q"], int(state["t_mono_ns"]) * 1e-9)
                self._note_where(state)
            operator = self._choose_operator()
            pad = operator.pad if operator else GamepadState(unheard=True)
            if operator is None and self.nav is not None and self.nav.active and not self._nav_sent:
                # A drive begins, and with the base's speeds goes where the arm is to be held: where it
                # is now, not where this page last had it (obot.mcp's move_joints, a program moved it).
                self.mapper.resync()
            out = self.mapper.step(pad, state, dt)
            request = self._next_request()
            driving = self._drive_to_point(operator, request, state, out.command, dt)
            arm = self._arm_step(operator, request, state, dt)
            command = out.command if arm is None else arm
            turning = self._wheels_step(operator, request, state, command)
            if operator is not None or request != Request.NONE or driving or arm is not None or turning:
                self.robot.send(command, request)
                self._sent = time.monotonic()
            self.status.update(operator=operator.label if operator else None, group=out.group, moving=out.moving,
                               cartesian=out.cartesian, sideways=out.sideways, homing=out.homing)

            if tick % (TICK_HZ // PLOT_BATCH_HZ) == 0:
                await self._send_plots()

            if tick % (TICK_HZ // STATE_HZ) == 0 and state is not None:
                cameras = {name: {"age": None if c.age == float("inf") else round(c.age, 2), "error": c.error,
                                  "fps": round(c.fps, 1), "capture_time": c.stamps_capture}
                           for name, c in self.cameras.items()}
                await self._broadcast({"type": "state", "status": self.status, "cameras": cameras,
                                       "nav": self.nav.describe() if self.nav else None,
                                       "battery": self.battery.describe(),
                                       # Where the cameras are does not need the state's rate.
                                       "world": self.world.describe() if self.world and tick % 9 == 0 else None,
                                       **describe(state, self.robot.info)})


def run(config: ToolsConfig, host: str = "0.0.0.0", port: int = 8080, token: str | None = None,
        joystick: str | None = None, cameras: bool = True) -> None:
    server = UiServer(config, token=token, joystick_path=joystick, cameras=cameras)
    # Camera and map threads spend their time in OpenCV and numpy and only briefly need the
    # interpreter. With the default of 5 ms a thread that asks for it can wait that long
    # every time; on a small computer that made each of them several times slower.
    sys.setswitchinterval(0.001)
    # Camera streams are responses that never end by themselves; do not wait a minute for
    # them when asked to stop.
    web.run_app(server.app(), host=host, port=port, print=lambda *_: None, shutdown_timeout=1.0)
