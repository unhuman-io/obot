"""`obot mcp`: the robot as tools for an AI assistant (the Model Context Protocol), on stdin and stdout.

    ssh robot obot mcp          what the assistant's program is told to run (claude mcp add r1 -- ssh r1 obot mcp)
    obot mcp --tools            the tools and what they say of themselves, for a person to read

There is no port and no service: the assistant's program starts this over ssh when it starts,
and ssh is the lock. It ends when that connection does, and a drive begun through it is then given up.

It asks for what an operator can ask for, and by the same ways, so the same limits hold:

- the state, and enable, disable, clear faults, emergency stop: obot-rtd's shared memory
  (obot.client), like `obot status` and `obot enable`. They work without the page server.
- the cameras' pictures, the map, and driving the base: the page server (`obot ui`), like a
  browser or `obot voice`. A move is the page's drive to a point on the map, with its plan, its
  margins and its stopping for what is in the way. Nothing here sets a wheel's speed.
- an arm joint to a position: commands to obot-rtd, a little at a time, like the page's
  controller mapping; obot-rtd keeps the joint's limits and holds it when the commands stop.

Where the robot has a voice (obot voice), a sentence said to it that begins "<name> ask claude"
goes to the assistant, and the assistant's `say` is spoken. That takes an assistant's program
which lets a server tell it things it did not ask for: Claude Code's channels (a research preview;
the session is started with `claude --dangerously-load-development-channels server:r1`). To
others the sentence is said into the void, and the robot says "Claude is not listening" only
when no such program is connected at all.

What moves the robot does not enable it: the assistant has to ask for that by itself, with
`enable`, so that the program it runs in (and through it the person) can say no to that one
thing. A rig that is not a robot of this kind adds its own tools to a `Rig` (ml/pong/mcp.py).

The protocol is JSON-RPC 2.0, one message a line; of it this does what tools need (initialize,
ping, tools/list, tools/call, notifications/cancelled) with the standard library alone. Each
call runs in a thread of its own, so that a `stop` is not kept waiting by a drive.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass

import numpy as np

from .battery import text as battery_text
from .client import NotRunning, Robot, RobotMode, describe
from .layout import BaseMode, JointMode
from .voice.announce import NAV_ACTIVE
from .voice.commands import MAX_BACK, MAX_FORWARD, MAX_TURN, MIN_BACK, MIN_FORWARD, MIN_TURN

MIN_MANUAL, MAX_MANUAL = 0.01, 0.5   # m: a move with override (obot.ui.navigate.Navigator.manual)
OVERRIDE = ("true: by the wheels alone, slowly, without asking the map whether there is room (forward still stops "
            "for what the camera sees right ahead). For when the map has the base hemmed in and a look at the "
            "pictures shows there is room: what is beside or behind the base, nothing checks.")

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # the newest first
UNITS = ("obot-rtd", "obot-ui", "obot-voice", "obot-segd")
TEXT_MOST = 30000    # characters of a log in one answer
WAIT_DEFAULT, WAIT_MOST = 60.0, 120.0   # s: how long a move is waited for before the call answers
JOINT_SPEED, JOINT_TICK = 0.3, 0.02   # rad/s if none is given; s
JOINT_NEAR, JOINT_STILL, JOINT_SETTLE_S = 0.005, 0.03, 3.0   # rad, rad/s: there, and at rest; s to come to that
STREAMING_S = 0.25   # a command this new, twice in a row: somebody else is commanding
SAY_MOST = 400       # characters the robot says in one go: half a minute of speech


class ToolError(Exception):
    """What went wrong, in words for the assistant: the tool's answer, marked as an error."""


@dataclass
class Picture:
    data: bytes
    mime: str = "image/jpeg"


class Call:
    """A tools/call that is running. `cancelled` is set when the assistant's program gives it
    up, and when that program is gone."""

    def __init__(self):
        self.cancelled = threading.Event()


@dataclass
class Tool:
    name: str
    description: str
    run: object          # run(call, **arguments) -> str, Picture, or a list of them
    properties: dict
    required: tuple
    read_only: bool

    def describe(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {"type": "object", "properties": self.properties, "required": list(self.required),
                            "additionalProperties": False},
            # (nothing said of the rest: what moves a robot is to be taken as carefully as the program likes)
            "annotations": {"readOnlyHint": self.read_only},
        }

    def check(self, arguments) -> dict:
        """The arguments as given, if they are what the tool takes; ToolError says what is not."""
        if not isinstance(arguments, dict):
            raise ToolError("the arguments are not an object")
        for name in self.required:
            if name not in arguments:
                raise ToolError(f"{self.name} needs \"{name}\"")
        kinds = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,), "object": (dict,)}
        for name, value in arguments.items():
            schema = self.properties.get(name)
            if schema is None:
                raise ToolError(f"{self.name} takes no \"{name}\": it takes "
                                + (", ".join(self.properties) or "nothing"))
            kind = schema.get("type")
            is_kind = isinstance(value, kinds.get(kind, object)) and (kind == "boolean" or not isinstance(value, bool))
            if not is_kind:
                raise ToolError(f"\"{name}\" is to be a {kind}")
            if kind in ("number", "integer") and not math.isfinite(value):
                raise ToolError(f"\"{name}\" is not a number")
            if "enum" in schema and value not in schema["enum"]:
                raise ToolError(f"\"{name}\" is one of: {', '.join(map(str, schema['enum']))}")
            if "minimum" in schema and value < schema["minimum"]:
                raise ToolError(f"\"{name}\" is {schema['minimum']:g} at least")
            if "maximum" in schema and value > schema["maximum"]:
                raise ToolError(f"\"{name}\" is {schema['maximum']:g} at most")
        return arguments


class Server:
    """The protocol: tools by name, asked for a line at a time."""

    def __init__(self, name: str, instructions: str = "", version: str = "0.1.0"):
        self.name, self.instructions, self.version = name, instructions, version
        self.tools: dict[str, Tool] = {}
        self._calls: dict = {}   # request id -> Call
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._sink = None
        self.at_end: list = []   # what to do when the other side is gone, after the calls have ended
        self.at_start: list = []   # what to do once the other side has said it is ready
        self.experimental: dict = {}   # capabilities beyond the protocol's own (a channel: see Rig.listen)
        self._started = False

    def add(self, name: str, description: str, run, properties: dict | None = None, required=(),
            read_only: bool = False) -> None:
        self.tools[name] = Tool(name, " ".join(description.split()), run, properties or {}, tuple(required), read_only)

    # --- messages ------------------------------------------------------------------------

    def _send(self, message: dict) -> None:
        line = json.dumps({"jsonrpc": "2.0", **message}, separators=(",", ":")).encode() + b"\n"
        with self._lock:
            try:
                self._sink.write(line)
                self._sink.flush()
            except (OSError, ValueError):
                pass   # nobody there any more: the calls are being given up (serve)

    def notify(self, method: str, params: dict) -> None:
        """Something said to the other side that it did not ask for."""
        self._send({"method": method, "params": params})

    def _error(self, id, code: int, text: str) -> None:
        self._send({"id": id, "error": {"code": code, "message": text}})

    def answer(self, tool: Tool, arguments, call: Call) -> dict:
        """A tool's result as the protocol wants it."""
        try:
            said = tool.run(call, **tool.check(arguments))
            wrong = False
        except ToolError as e:
            said, wrong = str(e), True
        except Exception as e:   # a mistake in here: said, and the next call is still answered
            said, wrong = f"{tool.name} failed: {type(e).__name__}: {e}", True
        content = []
        for part in said if isinstance(said, (list, tuple)) else [said]:
            if isinstance(part, Picture):
                content.append({"type": "image", "data": base64.b64encode(part.data).decode(), "mimeType": part.mime})
            else:
                content.append({"type": "text", "text": str(part)})
        return {"content": content, "isError": wrong}

    def _call(self, id, tool: Tool, arguments, call: Call) -> None:
        result = self.answer(tool, arguments, call)
        with self._lock:
            self._calls.pop(id, None)
        if id is not None:
            self._send({"id": id, "result": result})

    def handle(self, message) -> None:
        if not isinstance(message, dict):
            return self._error(None, -32600, "not a request")
        method, id, params = message.get("method"), message.get("id"), message.get("params")
        params = params if isinstance(params, dict) else {}
        if not isinstance(method, str):
            return None   # an answer to something: nothing is asked of the other side
        if method == "initialize":
            wanted = params.get("protocolVersion")
            result = {"protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
                      "capabilities": {"tools": {}, **({"experimental": self.experimental}
                                                        if self.experimental else {})},
                      "serverInfo": {"name": self.name, "version": self.version}}
            if self.instructions:
                result["instructions"] = self.instructions
            return self._send({"id": id, "result": result})
        if method == "ping":
            return self._send({"id": id, "result": {}})
        if method == "tools/list":
            return self._send({"id": id, "result": {"tools": [t.describe() for t in self.tools.values()]}})
        if method == "tools/call":
            tool = self.tools.get(params.get("name"))
            if tool is None:
                return self._error(id, -32602, f"no tool called {params.get('name')!r}")
            call = Call()
            with self._lock:
                self._calls[id] = call
            thread = threading.Thread(target=self._call, args=(id, tool, params.get("arguments") or {}, call),
                                      daemon=True)
            self._threads = [t for t in self._threads if t.is_alive()] + [thread]
            thread.start()
            return None
        if method == "notifications/initialized":
            if not self._started:
                self._started = True
                for do in self.at_start:
                    do()
            return None
        if method == "notifications/cancelled":
            with self._lock:
                call = self._calls.get(params.get("requestId"))
            if call is not None:
                call.cancelled.set()
            return None
        if id is not None:   # (what is not known and wants no answer gets none)
            self._error(id, -32601, f"{method}: not done here")
        return None

    def serve(self, source=None, sink=None) -> None:
        """Answer until the other side closes. Then what is still running is given up (a drive
        is cancelled) and waited for a little."""
        source = sys.stdin.buffer if source is None else source
        if sink is None:
            # Whatever prints from here on (a library, a mistake) must not land among the messages.
            sink, sys.stdout = sys.stdout.buffer, sys.stderr
        self._sink = sink
        try:
            for line in source:
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    self._error(None, -32700, "not JSON")
                    continue
                for one in message if isinstance(message, list) else [message]:
                    self.handle(one)
        finally:
            with self._lock:
                calls = list(self._calls.values())
            for call in calls:
                call.cancelled.set()
            for thread in self._threads:
                thread.join(timeout=5)
            for do in self.at_end:
                do()


# --- pictures ------------------------------------------------------------------------------


def png(rgb: np.ndarray) -> bytes:
    """A PNG file of height x width x 3 bytes."""
    height, width, _ = rgb.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = np.concatenate([np.zeros((height, 1), np.uint8), rgb.reshape(height, width * 3)], axis=1)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b""))


GRID_MAGIC = 0x3147424F   # (obot.ui.worldview.WorldView.grid, which says what the bytes are)
# not seen, free floor, something there, free but too close to something for the base, something remembered
_GRID_COLOURS = np.array([(40, 40, 46), (235, 235, 230), (20, 20, 20), (200, 200, 170), (120, 110, 100)], np.uint8)


def map_picture(grid: bytes, here=None, goal=None, path=(), most: int = 900):
    """The map from above as a picture, and what it shows in words. x is to the right and y up;
    a line every metre, a darker one where x or y is 0. `here`: x, y, yaw of the base (red, with
    a line the way it faces); `goal` (green) and `path` (blue) of a drive."""
    magic, i0, j0, width, height, cell = struct.unpack_from("<IiiIIf", grid)
    if magic != GRID_MAGIC:
        raise ToolError("the page server's map is of a kind this does not know")
    if not width or not height:
        return None, "the map is empty: nothing has been seen yet"
    cells = np.frombuffer(grid, np.uint8, width * height, struct.calcsize("<IiiIIf")).reshape(height, width)
    k = max(1, min(10, most // max(width, height)))
    picture = _GRID_COLOURS[np.minimum(cells, len(_GRID_COLOURS) - 1)][::-1].repeat(k, axis=0).repeat(k, axis=1)
    x0, y0, x1, y1 = i0 * cell, j0 * cell, (i0 + width) * cell, (j0 + height) * cell
    scale = k / cell   # pixels a metre

    def at(x: float, y: float) -> tuple[int, int]:
        return round((x - x0) * scale), round((y1 - y) * scale)

    def dot(x: float, y: float, colour, radius: float) -> None:
        u, v = at(x, y)
        r = max(2, round(radius * scale))
        rows, columns = np.ogrid[: picture.shape[0], : picture.shape[1]]
        picture[(columns - u) ** 2 + (rows - v) ** 2 <= r * r] = colour

    def line(a, b, colour) -> None:
        (ua, va), (ub, vb) = at(*a), at(*b)
        for t in np.linspace(0.0, 1.0, max(abs(ub - ua), abs(vb - va), 1) + 1):
            u, v = round(ua + t * (ub - ua)), round(va + t * (vb - va))
            if 0 <= v < picture.shape[0] and 0 <= u < picture.shape[1]:
                picture[max(0, v - 1) : v + 1, max(0, u - 1) : u + 1] = colour

    for metre in range(math.ceil(x0), math.floor(x1) + 1):
        u = at(metre, 0)[0]
        if 0 <= u < picture.shape[1]:
            picture[:, u] = (90, 120, 160) if metre == 0 else (150, 170, 190)
    for metre in range(math.ceil(y0), math.floor(y1) + 1):
        v = at(0, metre)[1]
        if 0 <= v < picture.shape[0]:
            picture[v, :] = (90, 120, 160) if metre == 0 else (150, 170, 190)
    points = [tuple(p) for p in path]
    for a, b in zip(points, points[1:], strict=False):
        line(a, b, (40, 90, 220))
    if goal is not None:
        dot(goal[0], goal[1], (30, 160, 60), 0.08)
    if here is not None:
        x, y, yaw = here
        dot(x, y, (220, 40, 40), 0.12)
        line((x, y), (x + 0.4 * math.cos(yaw), y + 0.4 * math.sin(yaw)), (220, 40, 40))
    said = (f"The map from above: x from {x0:.2f} to {x1:.2f} m (left to right), y from {y0:.2f} to {y1:.2f} m "
            f"(bottom to top), {scale:.0f} pixels a metre, a line every metre (darker at 0). White: floor seen to "
            "be free. Pale yellow: free, but too close to something for the middle of the base. Black: something "
            "there. Brown: remembered to be there. Dark grey: not seen.")
    if here is not None:
        said += (f" The base (red, the line is the way it faces) is at x {here[0]:.2f}, y {here[1]:.2f}, "
                 f"facing {math.degrees(here[2]):.0f} degrees (0 is along x, 90 along y).")
    if goal is not None:
        said += f" Green: where it is going, x {goal[0]:.2f}, y {goal[1]:.2f}; blue: the way there."
    return Picture(png(picture), "image/png"), said


# --- the robot -----------------------------------------------------------------------------


def base_pose(state: dict, world: dict | None) -> tuple[float, float, float] | None:
    """Where the base is on the map: x, y (m), yaw (rad). (obot.voice.service.pose)"""
    odom = state.get("odom")
    if not odom:
        return None
    cx, cy, cyaw = (world or {}).get("correction", (0.0, 0.0, 0.0))
    x, y, yaw = odom
    c, s = math.cos(cyaw), math.sin(cyaw)
    return cx + c * x - s * y, cy + s * x + c * y, math.remainder(yaw + cyaw, 2 * math.pi)


def state_text(d: dict, joint_limits=None) -> list[str]:
    """Lines for a state as obot.client.describe gives it."""
    flags = ", ".join(d["faults"] + d["warnings"]) or "none"
    words = {"idle": "idle (not enabled)", "active": "active (enabled)", "estop": "emergency stop",
             "init": "starting"}
    lines = [f"mode: {words.get(d['mode'], d['mode'])}; faults and warnings: {flags}",
             f"control loop: woken {d['wake_latency_us']:.0f} us late, {d['exec_us']:.0f} us a cycle, "
             f"{d['overruns']} overruns; newest command "
             + ("none" if d["command_age_ms"] is None else f"{d['command_age_ms']:.0f} ms old")]
    lines.append("joints (rad, rad/s, Nm, deg C, V):")
    for i, joint in enumerate(d["joints"]):
        def number(values, digits, i=i):
            return "-" if values[i] is None else format(values[i], f".{digits}f")

        limits = ""
        if joint_limits is not None:
            low, high, continuous = joint_limits[i]
            limits = "  turns freely" if continuous else f"  range {low:.2f} to {high:.2f}"
        lines.append(f"  {joint['name']}: {joint['mode']}, q {number(d['q'], 3)}, qd {number(d['qd'], 2)}, "
                     f"tau {number(d['tau'], 2)}, {number(d['temperature'], 0)} C, {number(d['bus_voltage'], 1)} V"
                     + limits + (f"  FAULTS {', '.join(joint['faults'])}" if joint["faults"] else ""))
    return lines


class Rig:
    """What the tools act on: a daemon's shared memory, and its page server if it has one.

    `page`: the page server's address, None if there is none (then nothing that needs one is
    offered). `picture`: what gives a picture where there is no page server: picture(call) ->
    Picture or a list. `units`: the systemd units `logs` and `system` know of; `files`: log
    files, by the name they are asked for with."""

    def __init__(self, shm: str = "obot", page: str | None = "http://127.0.0.1:8080", token: str | None = None,
                 units=UNITS, files: dict | None = None, picture=None, name: str | None = None, overhead=None):
        self.shm, self.page, self.token = shm, page.rstrip("/") if page else None, token
        self.units, self.files, self.picture_source = tuple(units), dict(files or {}), picture
        self.name = name or os.uname().nodename
        self._robot: Robot | None = None
        self._lock = threading.Lock()
        self._drove = False   # a drive was asked for through here
        self.overhead = overhead  # config.OverheadConfig: fixed cameras that look down on the robot, or None

    # --- obot-rtd ------------------------------------------------------------------------

    def robot(self) -> Robot:
        with self._lock:
            if self._robot is not None and not self._robot.alive():
                self._robot.close()
                self._robot = None
            if self._robot is None:
                try:
                    self._robot = Robot(self.shm)
                except NotRunning as e:
                    raise ToolError(f"the control program is not running here: {e}") from None
            return self._robot

    def _mode(self, robot: Robot) -> str:
        state = robot.wait_for(lambda s: True, timeout=1.0)
        if state is None:
            raise ToolError("the control program gives no state")
        return RobotMode(int(state["mode"])).name.lower()

    def status(self, call: Call) -> str:
        lines = [f"{self.name}:"]
        try:
            robot = self.robot()
            state = robot.wait_for(lambda s: True, timeout=1.0)
        except ToolError as e:
            lines.append(str(e))
        else:
            if state is None:
                lines.append("the control program gives no state")
            else:
                info = robot.info
                d = describe(state, info)
                limits = [(float(info.q_min[i]), float(info.q_max[i]), bool(info.continuous[i]))
                          for i in range(info.num_joints)]
                lines += [f"robot \"{info.name}\", control loop {1 / info.period_s:.0f} Hz"] + state_text(d, limits)
                if info.has_base:
                    lines.append(f"base: {d['base_v']:.2f} m/s, {math.degrees(d['base_omega']):.0f} deg/s; "
                                 f"wheels count x {d['odom'][0]:.2f}, y {d['odom'][1]:.2f} m, "
                                 f"{math.degrees(math.remainder(d['odom'][2], 2 * math.pi)):.0f} deg")
        if self.page:
            try:
                lines += self._page(self._page_status)
            except ToolError as e:
                lines.append(f"page server: {e}")
        return "\n".join(lines)

    def request(self, call: Call, what: str) -> str:
        robot = self.robot()
        before = self._mode(robot)
        if what == "enable":
            if before in ("fault", "estop"):
                raise ToolError(("emergency stop is on" if before == "estop" else "there is a fault")
                                + ": clear_faults first, and see status for what it was")
            ok = robot.enable()
        elif what == "disable":
            if self.page:
                # First, for a drive that goes on would enable the robot again (ui.server._drive_to_point);
                # but a page server that does not answer is not waited for.
                try:
                    self._page(self._cancel_drive, within=2.0)
                except ToolError:
                    pass   # no page server, no drive
            ok = robot.disable()
        elif what == "clear_faults":
            ok = robot.clear_faults()
        else:
            robot.estop()
            ok = robot.wait_mode(RobotMode.ESTOP, 1.0) is not None
        after = self._mode(robot)
        if not ok:
            raise ToolError(f"asked, and the robot is {after} (see status)")
        return f"{robot.info.name}: was {before}, now {after}"

    def move_joints(self, call: Call, positions: dict, speed: float = JOINT_SPEED) -> str:
        robot = self.robot()
        info = robot.info
        n = info.num_joints
        arm = info.arm_joints
        goals: dict[int, float] = {}
        for name, value in positions.items():
            if name not in info.joint_names or info.index(name) not in arm:
                raise ToolError(f"no arm joint called \"{name}\": there are "
                                + (", ".join(info.joint_names[i] for i in arm) or "none"))
            i = info.index(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ToolError(f"the position for {name} is not a number")
            if not info.continuous[i] and not float(info.q_min[i]) <= value <= float(info.q_max[i]):
                raise ToolError(f"{name} goes from {info.q_min[i]:.3f} to {info.q_max[i]:.3f} rad, not to {value:g}")
            goals[i] = float(value)
        if not goals:
            raise ToolError("no joint named")
        if speed <= 0:
            raise ToolError("\"speed\" is more than 0")
        fastest = min(float(info.qd_max[i]) for i in goals)
        speed = min(speed, fastest) if fastest > 0 else speed
        state = robot.state()
        if state is None or int(state["mode"]) != RobotMode.ACTIVE:
            raise ToolError(f"the robot is {self._mode(robot)}, not enabled: this does not enable it (enable does)")
        for _ in range(2):   # (once may be a request somebody sent; twice in a row is somebody commanding)
            state = robot.state()
            if not 0 <= int(state["command_age_us"]) < STREAMING_S * 1e6:
                break
            time.sleep(1.2 * STREAMING_S)
        else:
            raise ToolError("something else is commanding the robot now (the page, a controller, a program)")
        modes = state["joint_mode"][:n]
        held = (modes == JointMode.POSITION) | (modes == JointMode.IMPEDANCE)
        targets = np.where(held, state["q_cmd"][:n], state["q"][:n]).astype(float)
        if not np.all(np.isfinite(targets[list(arm)])):
            raise ToolError("a joint does not say where it is (see status)")
        command = robot.new_command()
        if info.has_base:
            command["base_mode"] = BaseMode.TWIST   # (at no speed: the wheels are not this tool's)
        farthest = max(abs(goals[i] - targets[i]) for i in goals)
        give_up = time.monotonic() + farthest / speed + JOINT_SETTLE_S
        ended, tick = "", time.monotonic()
        while True:
            for i, goal in goals.items():
                targets[i] += max(-speed * JOINT_TICK, min(speed * JOINT_TICK, goal - targets[i]))
            for i in arm:
                command["joint_mode"][i] = JointMode.POSITION
                command["q"][i] = targets[i]
            robot.send(command)
            state = robot.state()
            if state is None or int(state["mode"]) != RobotMode.ACTIVE:
                ended = f"it stopped on the way: the robot is now {self._mode(robot)}"
                break
            # There: obot-rtd, which smooths what it is told, has the joint's setpoint at the goal, and the
            # joint is at rest. (Where the joint itself is then is another matter: under load it is off by
            # what its controller gives way, and that is in the answer.)
            if all(targets[i] == goals[i] and abs(float(state["q_cmd"][i]) - goals[i]) < JOINT_NEAR
                   and abs(float(state["qd"][i])) < JOINT_STILL for i in goals):
                break
            if call.cancelled.is_set():
                ended = "given up on the way"
                break
            if time.monotonic() > give_up:
                ended = "it did not come to rest there in the time that should take"
                break
            tick += JOINT_TICK
            time.sleep(max(0.0, tick - time.monotonic()))
        # No more commands from here: obot-rtd holds the arm where it was last told to be.
        time.sleep(0.1)
        state = robot.state()
        lines = [ended or "there, and held"]
        for i, goal in goals.items():
            lines.append(f"  {info.joint_names[i]}: at {float(state['q'][i]):.3f} rad, asked for {goal:.3f}")
        if ended:
            raise ToolError("\n".join(lines))
        return "\n".join(lines)

    # --- the page server -----------------------------------------------------------------

    def _url(self, path: str) -> str:
        return self.page + path + (("&" if "?" in path else "?") + "token=" + urllib.parse.quote(self.token)
                                   if self.token else "")

    def _get(self, path: str, timeout: float = 8.0) -> bytes:
        try:
            with urllib.request.urlopen(self._url(path), timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            said = e.read().decode(errors="replace").strip()[:300]
            raise ToolError(f"the page server says: {e.code} {said}") from None
        except OSError as e:
            raise ToolError(f"no answer from the page server at {self.page} (is obot-ui running?): {e}") from None

    def _page(self, do, *args, within: float | None = None):
        """Run `do(states, ...)` with the page server's websocket (see _States). `within`: s it
        may take, connecting included (as long as it takes, if None)."""
        try:
            import aiohttp
        except ImportError:
            raise ToolError("this needs the page server's Python packages (aiohttp), which are not here") from None

        async def run():
            async with aiohttp.ClientSession() as session, session.ws_connect(self._url("/ws"), heartbeat=10) as ws:
                return await do(_States(ws), *args)

        try:
            return asyncio.run(asyncio.wait_for(run(), within))
        except aiohttp.WSServerHandshakeError as e:
            raise ToolError(f"the page server refuses: {e.status} {e.message} (does it want a token?)") from None
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
            raise ToolError(f"no answer from the page server at {self.page} (is obot-ui running?)"
                            + (f": {e}" if str(e) else "")) from None

    @staticmethod
    def _nav_text(nav: dict) -> str:
        said = "mapping by itself, " + nav["state"] if nav.get("exploring") else nav.get("state", "?")
        if nav.get("note"):
            said += f" ({nav['note']})"
        if nav.get("note") == "mapped all it can reach" and nav.get("why"):
            said += " [" + ", ".join(f"{k} {v}" for k, v in nav["why"].items()) + "]"
        if nav.get("goal") and nav.get("state") in NAV_ACTIVE:
            said += f", to x {nav['goal'][0]:.2f}, y {nav['goal'][1]:.2f}"
        return said

    async def _page_status(self, states) -> list[str]:
        state = await states.settled()
        status = state.get("status") or {}
        lines = [f"page server: {status.get('robot', '?')}; "
                 + (f"driven by {status['operator']}" if status.get("operator") else "nobody at the controls")]
        cameras = state.get("cameras") or {}
        if cameras:
            lines.append("cameras: " + "; ".join(
                f"{name} " + (f"ERROR {c['error']}" if c.get("error") else
                              "no picture yet" if c.get("age") is None else f"{c['fps']:g}/s")
                for name, c in cameras.items()))
        if state.get("battery"):
            lines.append(battery_text(state["battery"]))
        if state.get("nav"):
            lines.append("drive: " + self._nav_text(state["nav"]))
            here = base_pose(state, states.world)
            if here is not None:
                lines.append(f"on the map: x {here[0]:.2f}, y {here[1]:.2f} m, facing {math.degrees(here[2]):.0f} deg")
        world = states.world
        if world:
            lines.append(f"map: {world.get('voxels', 0)} voxels"
                         + (f", ERROR {world['error']}" if world.get("error") else "")
                         + (f", {world['note']}" if world.get("note") else "")
                         + (", paused while the arm works" if world.get("paused") else ""))
            loops = world.get("loops")
            if loops:
                lines.append(f"loops: {loops['keyframes']} keyframes, {loops['loops']} loops found "
                             f"({loops['kept']} kept), last moved the base {loops['moved'] * 100:.0f} cm; "
                             f"map built again {loops['rebuilt']} times"
                             + (f"; ERROR {loops['error']}" if loops.get("error") else ""))
        return lines

    async def _cancel_drive(self, states) -> str:
        await states.ws.send_json({"type": "nav", "action": "cancel"})
        state = await states.next()
        return "drive: " + self._nav_text(state.get("nav") or {"state": "none"})

    def cancel(self, call: Call) -> str:
        return self._page(self._cancel_drive)

    # --- the voice -----------------------------------------------------------------------

    def listen(self, server: Server) -> None:
        """For as long as this runs: what is said to the robot for the assistant ("<name> ask
        claude ...") is passed to the assistant's program as a channel event. On a thread of
        its own; without the page server's packages, or the page server, nothing is passed."""
        async def follow():
            import aiohttp

            while True:
                try:
                    async with aiohttp.ClientSession() as session, \
                            session.ws_connect(self._url("/ws"), heartbeat=10) as ws:
                        await ws.send_json({"type": "listen"})
                        async for message in ws:
                            if message.type != aiohttp.WSMsgType.TEXT:
                                continue
                            data = json.loads(message.data)
                            if data.get("type") == "ask" and isinstance(data.get("text"), str):
                                server.notify("notifications/claude/channel", {
                                    "content": data["text"],
                                    "meta": {"robot": self.name, "heard": str(data.get("heard") or "")}})
                except (aiohttp.ClientError, OSError, asyncio.TimeoutError, ValueError):
                    pass
                await asyncio.sleep(3.0)

        def run():
            try:
                asyncio.run(follow())
            except ImportError:
                pass

        threading.Thread(target=run, daemon=True, name="obot-mcp-listen").start()

    async def _say(self, states, text: str) -> str:
        await states.ws.send_json({"type": "say", "text": text})
        began = time.monotonic()
        while time.monotonic() - began < 5.0:
            message = await states.ws.receive(timeout=5.0)
            data = json.loads(message.data) if isinstance(message.data, str) else {}
            if data.get("type") == "said":
                if not data.get("speakers"):
                    raise ToolError("the robot's voice is not running (obot-voice): nothing was said")
                return "said"
        raise ToolError("the page server did not say whether it was passed on")

    def say(self, call: Call, text: str) -> str:
        text = " ".join(text.split())
        if not text:
            raise ToolError("nothing to say")
        if len(text) > SAY_MOST:
            raise ToolError(f"{SAY_MOST} characters at most ({len(text)} given): say it shorter")
        return self._page(self._say, text, within=10.0)

    def end(self) -> None:
        """The assistant's program is gone: a drive asked for through here does not go on without it."""
        async def give_up(states):
            nav = (await states.next()).get("nav") or {}
            if nav.get("state") in NAV_ACTIVE or nav.get("exploring"):
                await self._cancel_drive(states)

        if self._drove:
            try:
                self._page(give_up, within=4.0)
            except ToolError:
                pass

    async def _drive(self, states, call: Call, message, wait_s: float) -> str:
        """Ask the page for a drive and follow it to its end. `message(here)`: what to send,
        given where the base is on the map."""
        state = await states.settled()
        if "mode" not in state:
            raise ToolError("the control program (obot-rtd) is not running")
        if state["mode"] != "active":
            raise ToolError(f"the robot is {state['mode']}, not enabled: a move does not enable it (enable does)")
        if (state.get("status") or {}).get("operator"):
            raise ToolError(f"somebody is driving: {state['status']['operator']}")
        if state.get("nav") is None:
            raise ToolError("this robot has no map to drive on (no depth camera is configured)")
        here = base_pose(state, states.world)
        if here is None:
            raise ToolError("the robot does not know where it is")
        await states.ws.send_json(message(here))
        self._drove = True
        began, going, said = time.monotonic(), False, ""
        while True:
            state = await states.next()
            nav = state.get("nav") or {}
            now = nav.get("state") in NAV_ACTIVE or bool(nav.get("exploring"))
            going = going or now
            if going and not now:
                break
            waited = time.monotonic() - began
            if not going and (nav.get("state") in ("arrived", "failed") or waited > 2.0):
                break   # over before it was seen to begin: refused, or there already
            if call.cancelled.is_set() or waited > wait_s:
                if call.cancelled.is_set():
                    await states.ws.send_json({"type": "nav", "action": "cancel"})
                    state = await states.next()
                    said = "given up: "
                else:
                    said = f"still going after {wait_s:.0f} s (status shows how it goes on, cancel ends it): "
                break
        nav = state.get("nav") or {}
        here = base_pose(state, states.world)
        said += self._nav_text(nav) + (f"; the base is at x {here[0]:.2f}, y {here[1]:.2f} m, facing "
                                       f"{math.degrees(here[2]):.0f} deg" if here else "")
        if nav.get("state") == "failed" or state.get("mode") != "active":
            raise ToolError(said + ("" if state.get("mode") == "active" else f"; the robot is now {state.get('mode')}"))
        return said

    def _move(self, call: Call, message, wait_s: float = WAIT_DEFAULT) -> str:
        return self._page(self._drive, call, message, min(wait_s, WAIT_MOST))

    def forward(self, call: Call, distance: float, wait_s: float = WAIT_DEFAULT, override: bool = False) -> str:
        if override:
            return self._manual(call, distance=distance, wait_s=wait_s)
        if distance < MIN_FORWARD:
            raise ToolError(f"{MIN_FORWARD:g} m at least (or with override, {MIN_MANUAL:g})")
        return self._move(call, lambda here: {"type": "nav", "action": "goto",
                                              "x": here[0] + distance * math.cos(here[2]),
                                              "y": here[1] + distance * math.sin(here[2])}, wait_s)

    def _manual(self, call: Call, distance: float = 0.0, degrees: float = 0.0, wait_s: float = WAIT_DEFAULT) -> str:
        if distance and not MIN_MANUAL <= abs(distance) <= MAX_MANUAL:
            raise ToolError(f"with override: {MIN_MANUAL:g} to {MAX_MANUAL:g} m")
        if not distance and not 1.0 <= abs(degrees) <= MAX_TURN:
            raise ToolError(f"with override: 1 to {MAX_TURN:g} degrees, to either side")
        return self._move(call, lambda here: {"type": "nav", "action": "manual", "distance": distance,
                                              "degrees": degrees}, wait_s)

    def back(self, call: Call, distance: float, wait_s: float = WAIT_DEFAULT, override: bool = False) -> str:
        if override:
            return self._manual(call, distance=-distance, wait_s=wait_s)
        if distance < MIN_BACK:
            raise ToolError(f"{MIN_BACK:g} m at least (or with override, {MIN_MANUAL:g})")
        return self._move(call, lambda here: {"type": "nav", "action": "back", "distance": distance}, wait_s)

    def turn(self, call: Call, degrees: float, wait_s: float = WAIT_DEFAULT, override: bool = False) -> str:
        if override:
            return self._manual(call, degrees=degrees, wait_s=wait_s)
        if abs(degrees) < MIN_TURN:
            raise ToolError(f"{MIN_TURN:g} degrees at least, to either side")
        return self._move(call, lambda here: {"type": "nav", "action": "look", "turns": degrees / 360.0}, wait_s)

    def go_to(self, call: Call, x: float, y: float, wait_s: float = WAIT_DEFAULT) -> str:
        return self._move(call, lambda here: {"type": "nav", "action": "goto", "x": x, "y": y}, wait_s)

    def explore(self, call: Call, radius: float = 4.0, wait_s: float = WAIT_DEFAULT) -> str:
        return self._move(call, lambda here: {"type": "nav", "action": "explore", "radius": radius}, wait_s)

    def picture(self, call: Call, camera: str | None = None):
        if self.page is None:
            return self.picture_source(call)
        info = json.loads(self._get("/api/info"))
        names, depth = info.get("cameras") or [], info.get("depth_cameras") or []
        if not names:
            raise ToolError("the page server has no cameras")
        if camera is not None and camera not in names:
            raise ToolError(f"no camera called \"{camera}\": there are " + ", ".join(names))
        # None named: the first colour camera that gives a picture, and failing those a depth camera.
        wanted = [camera] if camera else [n for n in names if n not in depth] + [n for n in names if n in depth]
        failed = []
        for name in wanted:
            try:
                jpeg = self._get("/camera/" + urllib.parse.quote(name, safe="") + ".jpg")
                break
            except ToolError as e:
                failed.append(f"camera \"{name}\" gives no picture: {e}")
        else:
            raise ToolError("; ".join(failed))
        others = [n for n in names if n != name]
        return [Picture(jpeg), f"camera \"{name}\""
                + (": distance, nearest is brightest, black is not measured" if name in depth else "")
                + (f". Other cameras: {', '.join(others)}" if others else "")
                + "".join(f". But {text}" for text in failed)]

    def overhead_picture(self, call: Call, camera: str | None = None):
        cameras = self.overhead.cameras
        name = camera or next(iter(cameras))
        if name not in cameras:
            raise ToolError(f"no overhead camera called \"{name}\": there are " + ", ".join(cameras))
        frame = grab_stream(expand_url(cameras[name], self.overhead.credentials))
        others = [n for n in cameras if n != name]
        return [Picture(frame), f"overhead camera \"{name}\"" + (f". Others: {', '.join(others)}" if others else "")]

    def map(self, call: Call):
        grid = self._get("/api/grid", timeout=20.0)

        async def where(states):
            state = await states.settled()
            return base_pose(state, states.world), state.get("nav") or {}

        here, nav = self._page(where)
        driving = nav.get("state") in NAV_ACTIVE
        picture, said = map_picture(grid, here, nav.get("goal") if driving else None,
                                    nav.get("path") or [] if driving else [])
        return said if picture is None else [picture, said]

    # --- the computer --------------------------------------------------------------------

    def logs(self, call: Call, of: str, lines: int = 60) -> str:
        if of in self.files:
            try:
                with open(self.files[of], "rb") as f:
                    f.seek(0, os.SEEK_END)
                    f.seek(max(0, f.tell() - 400 * lines))
                    text = "\n".join(f.read().decode(errors="replace").splitlines()[-lines:])
            except OSError as e:
                raise ToolError(f"{self.files[of]}: {e.strerror}") from None
        else:
            try:
                done = subprocess.run(["journalctl", "-u", of, "-n", str(lines), "--no-pager", "-o", "short-iso"],
                                      capture_output=True, text=True, errors="replace", timeout=20)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise ToolError(f"journalctl: {e}") from None
            text = (done.stdout + done.stderr).strip()
        return text[-TEXT_MOST:] or "nothing"

    def system(self, call: Call) -> str:
        lines = [f"{self.name}: {os.uname().sysname} {os.uname().release} {os.uname().machine}"]
        try:
            with open("/proc/uptime") as f:
                up = float(f.read().split()[0])
            with open("/proc/loadavg") as f:
                load = f.read().split()[:3]
            with open("/proc/meminfo") as f:
                memory = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line}
            lines.append(f"up {up / 3600:.1f} h; load {' '.join(load)} on {os.cpu_count()} CPUs; memory "
                         f"{memory['MemAvailable'] / 2**20:.1f} of {memory['MemTotal'] / 2**20:.1f} GB free")
        except (OSError, ValueError, KeyError, IndexError):
            pass
        disk = shutil.disk_usage("/")
        lines.append(f"disk /: {disk.free / 2**30:.1f} of {disk.total / 2**30:.1f} GB free")
        hottest = None
        for zone in sorted(os.listdir("/sys/class/thermal")) if os.path.isdir("/sys/class/thermal") else []:
            try:
                with open(f"/sys/class/thermal/{zone}/temp") as f:
                    degrees = int(f.read()) / 1000
                with open(f"/sys/class/thermal/{zone}/type") as f:
                    kind = f.read().strip()
            except (OSError, ValueError):
                continue
            # (a Jetson Nano's PMIC-Die is no measurement: it says 100 always)
            if 0 < degrees < 150 and kind != "PMIC-Die" and (hottest is None or degrees > hottest[0]):
                hottest = (degrees, kind)
        if hottest:
            lines.append(f"hottest: {hottest[0]:.0f} C ({hottest[1]})")
        if self.units and shutil.which("systemctl"):
            done = subprocess.run(["systemctl", "is-active", *self.units], capture_output=True, text=True, timeout=20)
            states = done.stdout.split()
            if len(states) == len(self.units):
                lines.append("services: " + ", ".join(f"{u} {s}" for u, s in zip(self.units, states, strict=True)))
        return "\n".join(lines)

    # --- the tools -----------------------------------------------------------------------

    def server(self, about: str = "") -> Server:
        """A Server with the tools this rig has. `about`: what else the assistant is told of it."""
        has_base = has_arm = True
        try:
            has_base, has_arm = self.robot().info.has_base, bool(self.robot().info.arm_joints)
        except ToolError:
            pass   # not running now: offered, and it says so when asked
        moves = self.page is not None and has_base
        server = Server(f"obot {self.name}", " ".join(" ".join((
            f"The robot computer \"{self.name}\": a real machine with motors, and people may be near it.",
            "Ask for status first. Nothing moves unless the robot is enabled, and only `enable` does that:"
            " it puts power on the motors, so ask for it when the person wants the robot to move, not to try"
            " something out. `disable` takes the power off again; `stop` is the emergency stop, for when"
            " something goes wrong, and is undone by clear_faults.",
            "The base is driven on its own map: x and y in metres from where the map began, 0 degrees along x,"
            " 90 along y (to the left). Each move looks for room on the map and ends by itself; it answers when"
            " it is over. A move that fails says why: read it before trying again." if moves else "",
            "Joints are in radians." if has_arm else "",
            "Somebody near the robot can speak to you through it: a sentence they begin with the robot's name"
            " and \"ask Claude\" arrives here as a <channel> event (if this session takes such), with the"
            " sentence as a small recogniser on the robot made it out, so words may be wrong: take the"
            " likeliest sense, and where it could mean two things that matter, ask back. The attribute"
            " `heard` is what a second, coarser recogniser made of the same sound. The person cannot see"
            " this session: answer with `say`, in a sentence or two of plain speech, and before anything"
            " that takes long or moves the robot, say what you are about to do." if self.page else "",
            about)).split()))
        server.at_end.append(self.end)
        if self.page is not None:
            server.experimental["claude/channel"] = {}
            server.at_start.append(lambda: self.listen(server))
            server.add("say", f"""Say something aloud through the robot's loudspeaker, to the people near it:
                       plain sentences as one would speak them, no lists or symbols, {SAY_MOST} characters at
                       most. The way to answer what was asked by voice.""", self.say,
                       {"text": {"type": "string", "description": "what to say"}}, ("text",))
        wait = {"wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MOST, "description":
                           f"How long to wait for the move to end before answering (default {WAIT_DEFAULT:.0f} s). "
                           "It goes on if this runs out; cancel ends it."}}
        server.add("status", """The robot's state: mode (idle = not enabled, active = enabled, fault, emergency
                   stop), faults, every joint (position, speed, torque, temperature, supply voltage, range), the
                   base's speed, and from the page server who is driving, the cameras, the drive in progress and
                   where the base is on the map.""", self.status, read_only=True)
        server.add("enable", """Put power on the motors: the robot then follows commands (mode active). Refused
                   while there is a fault or an emergency stop.""", lambda call: self.request(call, "enable"))
        server.add("disable", """Take the power off the motors (mode idle), and give up a drive in progress.
                   The ordinary way to end.""", lambda call: self.request(call, "disable"))
        server.add("stop", """Emergency stop: at once, whatever else is going on. The robot stays stopped until
                   clear_faults.""", lambda call: self.request(call, "stop"))
        server.add("clear_faults", """Clear latched faults and an emergency stop. The robot is then idle, not
                   enabled.""", lambda call: self.request(call, "clear_faults"))
        if self.page is not None or self.picture_source is not None:
            server.add("picture", "What a camera sees now, as a picture."
                       + (" Without a camera named: the first colour camera." if self.page else ""), self.picture,
                       {"camera": {"type": "string", "description": "A camera's name, as status lists them."}}
                       if self.page else {}, read_only=True)
        if self.overhead is not None and self.overhead.cameras:
            names = ", ".join(f'"{n}"' for n in self.overhead.cameras)
            server.add("overhead", f"""What a fixed camera that looks down on where the robot drives sees now
                       ({names}), as a picture: for seeing the robot and what is around it from outside. Takes a few
                       seconds. Without a camera named: the first.""", self.overhead_picture,
                       {"camera": {"type": "string", "description": "One of " + names + "."}}, read_only=True)
        if moves:
            server.add("map", """The robot's map from above as a picture, with the base, and the goal and path
                       of a drive in progress; and its extent in metres, for choosing a point for go_to.""",
                       self.map, read_only=True)
            override = {"override": {"type": "boolean", "description": OVERRIDE}}
            server.add("forward", f"""Drive straight ahead by a distance, {MIN_FORWARD:g} to {MAX_FORWARD:g} m
                       ({MIN_MANUAL:g} to {MAX_MANUAL:g} with override). Stops for what is in the way. The robot
                       must be enabled.""", self.forward,
                       {"distance": {"type": "number", "minimum": MIN_MANUAL, "maximum": MAX_FORWARD,
                                     "description": "metres"}, **wait, **override}, ("distance",))
            server.add("back", f"""Drive straight backwards, slowly, {MIN_BACK:g} to {MAX_BACK:g} m ({MIN_MANUAL:g}
                       with override). The camera does not look that way: only what the map has behind the base is
                       known. The robot must be enabled.""", self.back,
                       {"distance": {"type": "number", "minimum": MIN_MANUAL, "maximum": MAX_BACK,
                                     "description": "metres"}, **wait, **override}, ("distance",))
            server.add("turn", f"""Turn on the spot: positive is to the left (counterclockwise from above),
                       {MIN_TURN:g} to {MAX_TURN:g} degrees either way (1 with override). The robot must be
                       enabled.""", self.turn,
                       {"degrees": {"type": "number", "minimum": -MAX_TURN, "maximum": MAX_TURN}, **wait, **override},
                       ("degrees",))
            server.add("go_to", """Drive to a point on the map (see map): it plans a way over floor seen to be
                       free and follows it. The robot must be enabled.""", self.go_to,
                       {"x": {"type": "number", "minimum": -15, "maximum": 15, "description": "metres"},
                        "y": {"type": "number", "minimum": -15, "maximum": 15, "description": "metres"}, **wait},
                       ("x", "y"))
            server.add("explore", """Map the surroundings by itself: drives to where it has not seen yet, within
                       a radius of where it is, until there is nothing more it can reach. Takes minutes. The
                       robot must be enabled.""", self.explore,
                       {"radius": {"type": "number", "minimum": 0.5, "maximum": 20, "description":
                                   "metres (default 4)"}, **wait})
            server.add("cancel", "Give up the drive in progress. The robot stays enabled.", self.cancel)
        if has_arm:
            server.add("move_joints", """Move arm joints to positions and hold them there; the other arm joints
                       are held where they are. Answers when they are there. The robot must be enabled, and nothing
                       else may be commanding it. Positions outside a joint's range (see status) are refused.""",
                       self.move_joints,
                       {"positions": {"type": "object", "additionalProperties": {"type": "number"}, "description":
                                      "joint name: position in rad, for example {\"elbow_joint\": 0.5}"},
                        "speed": {"type": "number", "minimum": 0.01, "maximum": 3.0, "description":
                                  f"rad/s (default {JOINT_SPEED:g}; never more than the joint's own limit)"}},
                       ("positions",))
        sources = list(self.units) + list(self.files)
        if sources:
            server.add("logs", "The last lines a service or program wrote.", self.logs,
                       {"of": {"type": "string", "enum": sources},
                        "lines": {"type": "integer", "minimum": 1, "maximum": 400, "description": "default 60"}},
                       ("of",), read_only=True)
        server.add("system", "The computer: uptime, load, memory, disk, temperature, which services run.",
                   self.system, read_only=True)
        return server


class _States:
    """The page server's state messages off a websocket, and the newest of what comes only
    now and then (where the map says the base is)."""

    def __init__(self, ws):
        self.ws, self.world = ws, None

    async def next(self, timeout: float = 5.0) -> dict:
        import aiohttp

        while True:
            message = await self.ws.receive(timeout=timeout)
            if message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR):
                raise ConnectionError("the page server closed the connection")
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(message.data)
            if data.get("type") == "state":
                if data.get("world"):
                    self.world = data["world"]
                return data

    async def settled(self, within: float = 1.5) -> dict:
        """A state, and with it the map's word on where the base is if the page has a map
        (that comes with every ninth state)."""
        began = time.monotonic()
        while True:
            state = await self.next()
            if self.world is not None or state.get("nav") is None or time.monotonic() - began > within:
                return state


def expand_url(url: str, credentials: str) -> str:
    """`url` with ${NAME} taken from the credentials file (NAME=value lines), quoted for a URL."""
    values = {}
    if credentials:
        try:
            with open(credentials) as f:
                for line in f:
                    key, eq, value = line.strip().partition("=")
                    if eq and not key.startswith("#"):
                        values[key.strip()] = value.strip().strip('"\'')
        except OSError as e:
            raise ToolError(f"cannot read the overhead cameras' login ({credentials}): {e.strerror}") from None
    out, rest = "", url
    while "${" in rest:
        before, _, rest = rest.partition("${")
        key, _, rest = rest.partition("}")
        if key not in values:
            raise ToolError(f"the overhead cameras' login has no {key}")
        out += before + urllib.parse.quote(values[key], safe="")
    return out + rest


def grab_stream(url: str, width: int = 1600, timeout_s: float = 15.0) -> bytes:
    """One frame of a camera stream, as a JPEG at most `width` wide. (The URL holds a login: it
    goes into no message.)"""
    import cv2

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", f"rtsp_transport;tcp|timeout;{int(timeout_s * 1e6)}")
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
    finally:
        capture.release()
    if not ok or frame is None:
        raise ToolError("the camera gives no picture (not reachable, or the login is refused)")
    if frame.shape[1] > width:
        frame = cv2.resize(frame, (width, frame.shape[0] * width // frame.shape[1]), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ToolError("could not make a picture of the frame")
    return jpeg.tobytes()


def tools_text(server: Server) -> str:
    lines = [server.instructions, ""]
    for tool in server.tools.values():
        takes = ", ".join(name + ("" if name in tool.required else "?") for name in tool.properties)
        lines.append(f"{tool.name}({takes}){'  [reads only]' if tool.read_only else ''}\n    {tool.description}")
    return "\n".join(lines)
