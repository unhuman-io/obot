"""`obot mcp`: the protocol by itself, the tools on a simulated robot, and the ones that go
through the page server."""

import asyncio
import base64
import io
import json
import math
import struct
import threading
import time
import zlib

import pytest

from obot import JointMode, RobotMode, mcp


def talk(server, *messages, keep_open=None):
    """What the server says to these messages, in the order it said it. `keep_open`: an event
    the input waits for before it ends."""

    class Source:
        def __iter__(self):
            for message in messages:
                yield (message if isinstance(message, bytes) else json.dumps(message).encode()) + b"\n"
            if keep_open is not None:
                keep_open.wait(5)

    sink = io.BytesIO()
    server.serve(Source(), sink)
    return [json.loads(line) for line in sink.getvalue().splitlines()]


def ask(id, method, **params):
    return {"jsonrpc": "2.0", "id": id, "method": method, "params": params}


def make_server():
    server = mcp.Server("test", "be careful")
    server.add("echo", "says  it\n  back", lambda call, text, times=1: text * times,
               {"text": {"type": "string"}, "times": {"type": "integer", "minimum": 1, "maximum": 3}}, ("text",),
               read_only=True)

    def refuse(call):
        raise mcp.ToolError("no")

    server.add("refuse", "never works", refuse)
    server.add("broken", "has a mistake in it", lambda call: 1 / 0)
    server.add("show", "a picture and a word", lambda call: [mcp.Picture(b"\xff\xd8jpeg"), "that"])
    return server


def test_the_protocol():
    said = talk(
        make_server(),
        ask(1, "initialize", protocolVersion="2025-03-26", capabilities={}, clientInfo={"name": "t", "version": "0"}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        ask(2, "ping"),
        ask(3, "tools/list"),
        ask(4, "resources/list"),
        b"this is not JSON",
        {"jsonrpc": "2.0", "method": "notifications/whatever"},
        {"jsonrpc": "2.0", "id": 9, "result": {}},
    )
    by_id = {m["id"]: m for m in said}
    assert len(said) == 5 and all(m["jsonrpc"] == "2.0" for m in said)
    start = by_id[1]["result"]
    assert start["protocolVersion"] == "2025-03-26" and start["capabilities"] == {"tools": {}}
    assert start["serverInfo"]["name"] == "test" and start["instructions"] == "be careful"
    assert by_id[2]["result"] == {}
    tools = {t["name"]: t for t in by_id[3]["result"]["tools"]}
    assert list(tools) == ["echo", "refuse", "broken", "show"]
    assert tools["echo"]["description"] == "says it back"
    assert tools["echo"]["inputSchema"]["required"] == ["text"] and tools["echo"]["annotations"]["readOnlyHint"]
    assert not tools["refuse"]["annotations"]["readOnlyHint"]
    assert by_id[4]["error"]["code"] == -32601
    assert by_id[None]["error"]["code"] == -32700

    # A version this does not know: answered with the newest it does.
    start = talk(make_server(), ask(1, "initialize", protocolVersion="1999-01-01"))[0]["result"]
    assert start["protocolVersion"] == mcp.PROTOCOLS[0]


def test_calls_and_what_goes_wrong_in_them():
    def call(id, name, **arguments):
        return ask(id, "tools/call", name=name, arguments=arguments)

    said = talk(make_server(), call(1, "echo", text="ab", times=2), call(2, "refuse"), call(3, "broken"),
                call(4, "show"), call(5, "echo"), call(6, "echo", text=3), call(7, "echo", text="a", times=9),
                call(8, "echo", text="a", loud=True), call(9, "nope"), call(10, "echo", text="a", times=True))
    by_id = {m["id"]: m for m in said}
    assert by_id[1]["result"] == {"content": [{"type": "text", "text": "abab"}], "isError": False}
    assert by_id[2]["result"] == {"content": [{"type": "text", "text": "no"}], "isError": True}
    assert by_id[3]["result"]["isError"] and "ZeroDivisionError" in by_id[3]["result"]["content"][0]["text"]
    picture, word = by_id[4]["result"]["content"]
    assert picture == {"type": "image", "data": base64.b64encode(b"\xff\xd8jpeg").decode(), "mimeType": "image/jpeg"}
    assert word == {"type": "text", "text": "that"}
    for id, why in ((5, 'needs "text"'), (6, "is to be a string"), (7, "3 at most"), (8, 'takes no "loud"'),
                    (10, "is to be a integer")):
        assert by_id[id]["result"]["isError"] and why in by_id[id]["result"]["content"][0]["text"], by_id[id]
    assert by_id[9]["error"]["code"] == -32602


def test_a_stop_is_not_kept_waiting_and_a_call_can_be_given_up():
    server, order, release = mcp.Server("test"), [], threading.Event()

    def long(call):
        order.append("long began")
        assert call.cancelled.wait(5)
        order.append("long given up")
        release.set()
        return "given up"

    def quick(call):
        while "long began" not in order:
            time.sleep(0.01)
        order.append("quick")
        return "done"

    server.add("long", "", long)
    server.add("quick", "", quick)
    ended = []
    server.at_end.append(lambda: ended.append(True))
    said = talk(server, ask(1, "tools/call", name="long"), ask(2, "tools/call", name="quick"),
                {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}, keep_open=release)
    assert order == ["long began", "quick", "long given up"]
    assert [m["id"] for m in said] == [2, 1] and ended == [True]

    # The other side going away gives up what is running, too.
    server, order = mcp.Server("test"), []
    server.add("long", "", long)
    talk(server, ask(1, "tools/call", name="long"))
    assert order == ["long began", "long given up"]


def test_png_and_the_map_picture():
    width, height, cell = 30, 20, 0.06
    cells = bytearray(width * height)
    for i in range(width):
        cells[5 * width + i] = 1      # a row of free floor, the sixth from the bottom (y is up)
    cells[5 * width + 3] = 2
    grid = struct.pack("<IiiIIf", mcp.GRID_MAGIC, -10, -5, width, height, cell) + bytes(cells)
    picture, said = mcp.map_picture(grid, here=(0.0, 0.0, math.pi / 2), goal=(0.5, 0.2), path=[(0.0, 0.0), (0.5, 0.2)])
    assert picture.mime == "image/png" and picture.data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", picture.data[16:24])
    assert (w, h) == (width * 10, height * 10)
    length = struct.unpack(">I", picture.data[33:37])[0]
    assert picture.data[37:41] == b"IDAT"
    rows = zlib.decompress(picture.data[41 : 41 + length])
    assert len(rows) == h * (1 + 3 * w)

    def pixel(x, y):
        """The colour at a point of the map (m)."""
        u, v = round((x + 10 * cell) / cell * 10), round(((-5 + height) * cell - y) / cell * 10)
        start = v * (1 + 3 * w) + 1 + 3 * u
        return tuple(rows[start : start + 3])

    assert pixel(0.33, 0.03) == (235, 235, 230)       # free floor: the row y 0 to 0.06
    assert pixel(-0.39, 0.03) == (20, 20, 20)         # the thing on it
    assert pixel(0.33, 0.45) == (40, 40, 46)          # not seen
    assert pixel(0.0, 0.0) == (220, 40, 40)           # the base
    assert pixel(0.0, 0.3) == (220, 40, 40)           # ... facing along y
    assert pixel(0.5, 0.2) == (30, 160, 60)           # where it is going
    assert "x from -0.60 to 1.20 m" in said and "y from -0.30 to 0.90 m" in said and "facing 90 degrees" in said
    empty, said = mcp.map_picture(struct.pack("<IiiIIf", mcp.GRID_MAGIC, 0, 0, 0, 0, cell))
    assert empty is None and "empty" in said
    with pytest.raises(mcp.ToolError):
        mcp.map_picture(struct.pack("<IiiIIf", 1, 0, 0, 0, 0, cell))


# --- on a simulated robot --------------------------------------------------------------------


def test_state_and_requests(robot, daemon):
    rig = mcp.Rig(daemon, page=None, name="rig")
    server = rig.server()
    assert "forward" not in server.tools and "picture" not in server.tools and "move_joints" in server.tools
    call = mcp.Call()
    said = rig.status(call)
    assert said.startswith("rig:\nrobot \"obot3\"") and "mode: idle (not enabled)" in said
    assert "shoulder_pitch_joint: idle, q 0.000" in said and "left_wheel_joint" in said and "turns freely" in said
    assert "page server" not in said

    with pytest.raises(mcp.ToolError, match="not enabled"):
        rig.move_joints(call, {"elbow_pitch_joint": 0.3})
    assert rig.request(call, "enable") == "obot3: was idle, now active"
    assert rig.request(call, "stop") == "obot3: was active, now estop"
    with pytest.raises(mcp.ToolError, match="emergency stop is on: clear_faults first"):
        rig.request(call, "enable")
    assert rig.request(call, "clear_faults") == "obot3: was estop, now idle"
    assert rig.request(call, "enable").endswith("now active")
    assert rig.request(call, "disable") == "obot3: was active, now idle"
    assert "obot3" in rig.system(call) or "rig:" in rig.system(call)

    gone = mcp.Rig(daemon + "_gone", page=None)
    assert "the control program is not running here" in gone.status(call)
    with pytest.raises(mcp.ToolError, match="not running"):
        gone.request(call, "enable")
    assert "move_joints" in gone.server().tools     # (offered while it cannot tell: it says so when asked)


def test_moving_joints(robot, daemon):
    rig, call = mcp.Rig(daemon, page=None), mcp.Call()
    rig.request(call, "enable")
    for bad, why in (({"left_wheel_joint": 1.0}, "no arm joint"), ({"elbow": 1.0}, "no arm joint"),
                     ({"elbow_pitch_joint": 5.0}, "goes from"), ({"elbow_pitch_joint": "far"}, "not a number"),
                     ({}, "no joint named")):
        with pytest.raises(mcp.ToolError, match=why):
            rig.move_joints(call, bad)

    began = time.monotonic()
    said = rig.move_joints(call, {"elbow_pitch_joint": 0.4, "wrist_roll_joint": -0.3}, speed=1.0)
    took = time.monotonic() - began
    assert said.startswith("there, and held") and "elbow_pitch_joint: at 0." in said and "asked for 0.400" in said
    assert 0.4 <= took < 3.0                       # at the speed asked for, not at once
    state = robot.state()
    elbow, roll, shoulder = (robot.info.index(n) for n in ("elbow_pitch_joint", "wrist_roll_joint",
                                                           "shoulder_pitch_joint"))
    assert state["q"][elbow] == pytest.approx(0.4, abs=0.02) and state["q"][roll] == pytest.approx(-0.3, abs=0.02)
    assert state["joint_mode"][shoulder] == JointMode.POSITION and abs(state["q"][shoulder]) < 0.05   # held
    time.sleep(0.5)                                # no more commands: obot-rtd holds it there
    state = robot.state()
    assert state["mode"] == RobotMode.ACTIVE and state["q"][elbow] == pytest.approx(0.4, abs=0.02)

    # Slower than asked where the joint's own limit is lower; and given up when the call is.
    call = mcp.Call()
    threading.Timer(0.5, call.cancelled.set).start()
    with pytest.raises(mcp.ToolError, match="given up on the way"):
        rig.move_joints(call, {"elbow_pitch_joint": 2.5}, speed=0.5)
    time.sleep(0.6)
    state = robot.state()
    assert 0.5 < state["q"][elbow] < 1.0 and abs(state["qd"][elbow]) < 0.05

    # Not while something else commands the robot.
    streaming = threading.Event()

    def other():
        command = robot.new_command()
        while not streaming.is_set():
            robot.send(command)
            time.sleep(0.02)

    thread = threading.Thread(target=other)
    thread.start()
    try:
        time.sleep(0.1)
        with pytest.raises(mcp.ToolError, match="something else is commanding"):
            rig.move_joints(mcp.Call(), {"elbow_pitch_joint": 0.0})
    finally:
        streaming.set()
        thread.join()

    # The robot stopped on the way: said, and nothing more is sent.
    call = mcp.Call()
    threading.Timer(0.4, robot.estop).start()
    with pytest.raises(mcp.ToolError, match="the robot is now estop"):
        rig.move_joints(call, {"elbow_pitch_joint": 0.0}, speed=0.2)


def test_the_command_over_a_pipe(robot, daemon):
    """`obot mcp` as the assistant's program runs it."""
    import subprocess
    import sys

    process = subprocess.Popen([sys.executable, "-m", "obot.cli", "--shm-name", daemon, "mcp", "--no-page"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        lines = [ask(1, "initialize", protocolVersion="2025-06-18"), ask(2, "tools/list"),
                 ask(3, "tools/call", name="status", arguments={})]
        out, _ = process.communicate(b"".join(json.dumps(m).encode() + b"\n" for m in lines), timeout=20)
    finally:
        process.kill()
    said = {m["id"]: m for m in map(json.loads, out.splitlines())}
    assert said[1]["result"]["protocolVersion"] == "2025-06-18" and "real machine" in said[1]["result"]["instructions"]
    assert {"status", "enable", "disable", "stop", "clear_faults", "move_joints", "system"} <= {
        t["name"] for t in said[2]["result"]["tools"]}
    assert "robot \"obot3\"" in said[3]["result"]["content"][0]["text"] and not said[3]["result"]["isError"]


# --- through the page server -----------------------------------------------------------------


def page_server(daemon, token=None):
    pytest.importorskip("aiohttp")
    pytest.importorskip("cv2")
    from conftest import CONFIG

    from obot.config import CameraConfig, load
    from obot.ui.server import UiServer

    tools = load(str(CONFIG))
    tools.shm_name = daemon
    mount = {"xyz": (0.15, 0.0, 0.5), "rpy": (0.0, 0.5, 0.0), "width": 320, "height": 240, "fps": 10}
    tools.cameras = [CameraConfig(name="room", source="scene:color", **mount),
                     CameraConfig(name="room depth", source="scene:depth", color="room", **mount)]
    return UiServer(tools, token=token)


async def test_pictures_the_map_and_driving(robot, daemon, tmp_path, monkeypatch):
    from aiohttp.test_utils import TestServer

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))     # (where the page keeps its map)
    async with TestServer(page_server(daemon).app()) as web:
        rig = mcp.Rig(daemon, page=str(web.make_url("")), name="rig")
        assert {"picture", "map", "forward", "back", "turn", "go_to", "explore", "cancel"} <= set(rig.server().tools)

        def do(what, *args, call=None, **more):
            return asyncio.to_thread(what, call or mcp.Call(), *args, **more)

        await asyncio.sleep(3.0)        # the page finds the robot, and has seen the room from where it stands
        said = await do(rig.status)
        assert "page server: connected; nobody at the controls" in said and "cameras: room " in said
        assert "drive: idle" in said and "on the map: x 0.00, y 0.00 m, facing 0 deg" in said

        picture, words = await do(rig.picture)
        assert picture.data[:2] == b"\xff\xd8" and words == "camera \"room\". Other cameras: room depth"
        picture, words = await do(rig.picture, "room depth")
        assert picture.data[:2] == b"\xff\xd8" and "nearest is brightest" in words
        with pytest.raises(mcp.ToolError, match="there are room, room depth"):
            await do(rig.picture, "kitchen")
        # A camera that gives nothing: with none named, the next one, and it is said.
        real = rig._get

        def without_room(path, timeout=8.0):
            if path == "/camera/room.jpg":
                raise mcp.ToolError("the page server says: 503 gone")
            return real(path, timeout)

        rig._get = without_room
        picture, words = await do(rig.picture)
        assert picture.data[:2] == b"\xff\xd8" and words.startswith("camera \"room depth\": distance")
        assert words.endswith("But camera \"room\" gives no picture: the page server says: 503 gone")
        with pytest.raises(mcp.ToolError, match="503 gone"):
            await do(rig.picture, "room")
        rig._get = real
        picture, words = await do(rig.map)
        assert picture.data[:4] == b"\x89PNG" and "The base (red" in words

        # A move does not enable the robot, and says so.
        with pytest.raises(mcp.ToolError, match="idle, not enabled: a move does not enable it"):
            await do(rig.turn, 45.0)
        assert robot.state()["mode"] == RobotMode.IDLE
        with pytest.raises(mcp.ToolError, match="5 degrees at least"):
            await do(rig.turn, 1.0)

        await do(rig.request, "enable")
        said = await do(rig.move_joints, {"elbow_pitch_joint": 0.6}, speed=1.5)
        assert said.startswith("there")
        said = await do(rig.turn, 45.0)
        assert said.startswith("arrived; the base is at x 0.00, y 0.00 m, facing 4") or "facing 5" in said, said
        state = robot.state()
        assert math.degrees(state["odom_yaw"]) == pytest.approx(45, abs=8)
        # (the page had the arm where it was when it began; it now holds it where it is)
        assert state["q"][robot.info.index("elbow_pitch_joint")] == pytest.approx(0.6, abs=0.03)

        # With override: by the wheels alone, as little as a degree or a centimetre.
        said = await do(rig.turn, -3.0, override=True)
        assert said.startswith("arrived"), said
        yaw = math.degrees(robot.state()["odom_yaw"])
        before = robot.state()
        said = await do(rig.back, 0.01, override=True)
        assert said.startswith("arrived"), said
        after = robot.state()
        assert math.hypot(after["odom_x"] - before["odom_x"], after["odom_y"] - before["odom_y"]) == pytest.approx(
            0.01, abs=0.006)
        assert math.degrees(after["odom_yaw"]) == pytest.approx(yaw, abs=1.0)
        with pytest.raises(mcp.ToolError, match="0.02 m at least"):
            await do(rig.back, 0.01)
        with pytest.raises(mcp.ToolError, match="with override: 0.01 to 0.5 m"):
            await do(rig.forward, 1.0, override=True)

        # Not waited for to the end: it goes on, and cancel ends it.
        said = await do(rig.turn, -180.0, wait_s=0.3)
        assert said.startswith("still going after 0 s") and "looking" in said
        assert (await do(rig.cancel)).startswith("drive: idle")
        await asyncio.sleep(0.5)
        assert abs(robot.state()["base_omega"]) < 0.05

        # Given up by the assistant's program: the drive is, too.
        call = mcp.Call()
        asyncio.get_running_loop().call_later(0.5, call.cancelled.set)
        said = await do(rig.turn, 180.0, call=call)
        assert said.startswith("given up: idle")

        # The program gone with a drive still on: the drive ends.
        await do(rig.turn, 180.0, wait_s=0.2)
        await asyncio.to_thread(rig.end)
        await asyncio.sleep(0.3)
        assert "drive: idle" in await do(rig.status)

        # Disable ends a drive for good (a drive left on would enable the robot again).
        await do(rig.turn, 180.0, wait_s=0.2)
        assert (await do(rig.request, "disable")).endswith("now idle")
        await asyncio.sleep(1.5)
        assert robot.state()["mode"] == RobotMode.IDLE


async def test_a_page_server_with_a_token_or_none(robot, daemon, tmp_path, monkeypatch):
    from aiohttp.test_utils import TestServer

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    async with TestServer(page_server(daemon, token="s3cret").app()) as web:
        url = str(web.make_url(""))
        await asyncio.sleep(1.5)
        said = await asyncio.to_thread(mcp.Rig(daemon, page=url).status, mcp.Call())
        assert "robot \"obot3\"" in said and "page server: the page server refuses: 401" in said
        with pytest.raises(mcp.ToolError, match="401"):
            await asyncio.to_thread(mcp.Rig(daemon, page=url).picture, mcp.Call())
        rig = mcp.Rig(daemon, page=url, token="s3cret")
        assert "page server: connected" in await asyncio.to_thread(rig.status, mcp.Call())
        assert (await asyncio.to_thread(rig.picture, mcp.Call()))[0].data[:2] == b"\xff\xd8"
    said = await asyncio.to_thread(mcp.Rig(daemon, page=url).status, mcp.Call())
    assert "robot \"obot3\"" in said and "no answer from the page server" in said


async def test_what_is_said_to_the_robot_reaches_the_assistant_and_back(robot, daemon, tmp_path, monkeypatch):
    """The voice (obot.voice) and the assistant's program meet at the page server."""
    import aiohttp
    from aiohttp.test_utils import TestServer

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))

    class Sink:
        """What the server writes to the assistant's program."""

        def __init__(self):
            self.lines = []

        def write(self, line):
            self.lines.append(json.loads(line))

        def flush(self):
            pass

    async def next_of(ws, kind, timeout=5.0):
        async def wait():
            while True:
                message = json.loads((await ws.receive()).data)
                if message.get("type") == kind:
                    return message

        return await asyncio.wait_for(wait(), timeout)

    async with TestServer(page_server(daemon).app()) as web:
        url = str(web.make_url(""))
        rig = mcp.Rig(daemon, page=url, name="r1")
        server = rig.server()
        assert server.experimental == {"claude/channel": {}} and "say" in server.tools
        assert "ask Claude" in server.instructions and "<channel>" in server.instructions
        assert mcp.Rig(daemon, page=None).server().experimental == {}          # no page server: no voice
        sink = Sink()
        server._sink = sink
        started = [m for m in talk(server, ask(1, "initialize", protocolVersion="2025-06-18"))]
        assert started[0]["result"]["capabilities"] == {"tools": {}, "experimental": {"claude/channel": {}}}

        async with aiohttp.ClientSession() as session, session.ws_connect(url + "/ws") as voice, \
                session.ws_connect(url + "/ws") as page:
            await voice.send_json({"type": "speaks"})
            # Nobody listens yet: the voice is told so.
            await voice.send_json({"type": "ask", "text": "count the boxes", "heard": "robot ask claude"})
            assert (await next_of(voice, "asked"))["listeners"] == 0
            # The assistant's program says it is ready: from then on it is told.
            server._sink = sink
            server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
            server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})   # (twice: one listener)
            for _ in range(50):
                await voice.send_json({"type": "ask", "text": " R1, ask Claude to count the boxes. ",
                                       "heard": "r one ask claude [unk]"})
                if (await next_of(voice, "asked"))["listeners"]:
                    break
                await asyncio.sleep(0.1)
            else:
                raise AssertionError("the listener did not connect")
            for _ in range(50):
                if sink.lines:
                    break
                await asyncio.sleep(0.05)
            assert sink.lines == [{"jsonrpc": "2.0", "method": "notifications/claude/channel", "params": {
                "content": "R1, ask Claude to count the boxes.",
                "meta": {"robot": "r1", "heard": "r one ask claude [unk]"}}}]
            # Its answer is passed to the voice, and to nobody else.
            assert await asyncio.to_thread(rig.say, mcp.Call(), "I count   four boxes.") == "said"
            assert await next_of(voice, "say") == {"type": "say", "text": "I count four boxes."}
            await page.send_json({"type": "request", "request": "nothing"})
            with pytest.raises(asyncio.TimeoutError):
                await next_of(page, "say", timeout=0.3)
            for bad, why in (("  ", "nothing to say"), ("x" * 401, "400 characters at most")):
                with pytest.raises(mcp.ToolError, match=why):
                    await asyncio.to_thread(rig.say, mcp.Call(), bad)
        # The voice gone: said, not swallowed.
        with pytest.raises(mcp.ToolError, match="voice is not running"):
            await asyncio.to_thread(rig.say, mcp.Call(), "anybody there?")


def test_overhead_camera_login_comes_from_its_own_file(tmp_path):
    from obot.mcp import ToolError, expand_url

    login = tmp_path / "overhead.env"
    login.write_text("# view only\nLOREX_USER=viewer\nLOREX_PASS=\"p@ss/word*\"\n")
    url = "rtsp://${LOREX_USER}:${LOREX_PASS}@192.0.2.1:554/cam/realmonitor?channel=5&subtype=0"
    assert expand_url(url, str(login)) == "rtsp://viewer:p%40ss%2Fword%2A@192.0.2.1:554/cam/realmonitor?channel=5&subtype=0"
    with pytest.raises(ToolError, match="no OTHER"):
        expand_url("rtsp://${OTHER}@host", str(login))
    with pytest.raises(ToolError, match="cannot read"):
        expand_url(url, str(tmp_path / "missing.env"))
