"""The `obot` command.

    obot status                 one-line summary and the joints
    obot watch                  the same, continuously
    obot enable | disable | clear | stop
    obot services               what runs on this robot; start, stop, restart NAME; logs NAME (obot.services)
    obot ui                     operator web page: cameras, state, gamepad driving
    obot teleop                 drive with a controller plugged into the robot, no web page
    obot record out.mcap        log every state record to an MCAP file
    obot viz                    live plots in the Rerun viewer
    obot mcp                    the robot as tools for an AI assistant, on stdin and stdout (obot.mcp)
    obot oled                   the robot's state on a small display on the computer's header (obot.oled)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from . import config as config_module
from .client import NotRunning, Request, Robot, RobotMode, describe


def _robot(args) -> Robot:
    name = args.shm_name or config_module.load(args.config).shm_name
    return Robot(name)


def _print_status(robot: Robot, state) -> None:
    d = describe(state, robot.info)
    flags = ", ".join(d["faults"] + d["warnings"]) or "ok"
    print(f"{robot.info.name}: {d['mode']} [{flags}]  loop late {d['wake_latency_us']:.0f} us, "
          f"cycle {d['exec_us']:.0f} us, overruns {d['overruns']}")
    print(f"  {'joint':<24}{'mode':<10}{'q':>9}{'qd':>9}{'tau':>9}{'temp':>7}  faults")
    for i, joint in enumerate(d["joints"]):
        temp = d["temperature"][i]
        print(f"  {joint['name']:<24}{joint['mode']:<10}{d['q'][i]:>9.3f}{d['qd'][i]:>9.3f}{d['tau'][i]:>9.2f}"
              f"{'-' if temp is None else format(temp, '.0f'):>7}  {', '.join(joint['faults'])}")
    if robot.info.has_base:
        x, y, yaw = d["odom"]
        print(f"  base: {d['base_v']:.2f} m/s, {d['base_omega']:.2f} rad/s, odometry x {x:.2f} y {y:.2f} "
              f"yaw {np.degrees(yaw):.0f} deg")


def cmd_status(args) -> int:
    with _robot(args) as robot:
        state = robot.wait_for(lambda s: True, timeout=1.0)
        if state is None:
            print("no state yet", file=sys.stderr)
            return 1
        _print_status(robot, state)
        return 0 if state["mode"] in (RobotMode.IDLE, RobotMode.ACTIVE) else 3


def cmd_services(args) -> int:
    from . import services

    def mode() -> str | None:
        try:
            with _robot(args) as robot:
                state = robot.state() if robot.alive() else None
                return None if state is None else RobotMode(int(state["mode"])).name.lower()
        except NotRunning:
            return None

    return services.main(args, mode)


def cmd_watch(args) -> int:
    with _robot(args) as robot:
        while robot.alive():
            state = robot.state()
            if state is not None:
                print("\033[2J\033[H", end="")
                _print_status(robot, state)
            time.sleep(0.2)
    return 0


def cmd_request(args) -> int:
    with _robot(args) as robot:
        if args.command == "enable":
            ok = robot.enable()
        elif args.command == "disable":
            ok = robot.disable()
        elif args.command == "clear":
            ok = robot.clear_faults()
        else:
            robot.estop()
            ok = robot.wait_mode(RobotMode.ESTOP, 1.0) is not None
        state = robot.state()
        mode = RobotMode(int(state["mode"])).name.lower() if state is not None else "unknown"
        print(f"{robot.info.name}: {mode}")
        return 0 if ok else 1


def cmd_ui(args) -> int:
    from .ui import server

    tools = config_module.load(args.config)
    if args.shm_name:
        tools.shm_name = args.shm_name
    if args.test_camera:
        tools.cameras = [config_module.CameraConfig(name="test", source="test")]
    if args.replay_cameras:
        # The cameras as configured (names, sizes, where they are mounted), fed from a file.
        for camera in tools.cameras:
            camera.source = f"replay:{args.replay_cameras}:{'depth' if camera.is_depth else 'color'}"
    if args.sim_cameras:
        tools.cameras = [
            config_module.CameraConfig(name=f"{where} {mode}", source=f"sim:{link}:{mode}")
            for where, link in (("base", "base_camera_link"), ("gripper", "wrist_camera_link"))
            for mode in ("color", "depth")
        ]
        # The same kind of room drawn on this side as real pictures, which is what the 3D
        # world view is built from.
        mount = {"xyz": (0.15, 0.0, 0.5), "rpy": (0.0, 0.5, 0.0), "width": 320, "height": 240, "fps": 10}
        tools.cameras += [
            config_module.CameraConfig(name="room", source="scene:color", **mount),
            config_module.CameraConfig(name="room depth", source="scene:depth", color="room", **mount),
        ]
    where = f"http://{'<this machine>' if args.host == '0.0.0.0' else args.host}:{args.port}/"
    print(f"obot ui: {where}{'?token=...' if args.token else ''}", file=sys.stderr)
    if not args.token and args.host == "0.0.0.0":
        print("obot ui: anyone who can reach this port can drive the robot; see --token", file=sys.stderr)
    server.run(tools, host=args.host, port=args.port, token=args.token, joystick=args.joystick,
               cameras=not args.no_cameras)
    return 0


def cmd_voice(args) -> int:
    import asyncio

    from .voice import audio

    audio.use_newer_runtime()   # (may start this program again: before anything else)
    tools = config_module.load(args.config)
    if args.say:
        speaker = audio.Speaker(args.device or tools.voice.device or audio.find_device(), tools.voice.voice,
                                tools.voice.rate, piper=tools.voice.piper)
        speaker.wait_for_piper()
        speaker.say(args.say, urgent=True)
        time.sleep(0.2)
        speaker.wait()
        for error in (speaker.error, speaker.piper_error):
            if error:
                print(f"obot voice: {error}", file=sys.stderr)
        return 1 if speaker.error else 0
    from .voice import service

    try:
        return asyncio.run(service.run(tools.voice, args.url, args.device, args.hear, args.keep_sound))
    except KeyboardInterrupt:
        return 0


def cmd_teleop(args) -> int:
    from .teleop.joystick import Joystick
    from .teleop.mapper import InputWatch, TeleopMapper

    tools = config_module.load(args.config)
    joystick = Joystick(args.joystick)
    print(f"obot teleop: {joystick.path}", file=sys.stderr)
    if args.show:
        while joystick.connected:
            pad = joystick.poll()
            axes = " ".join(f"{a:+.2f}" for a in pad.axes)
            buttons = "".join("1" if b > 0.5 else "." for b in pad.buttons)
            print(f"\raxes {axes}  buttons {buttons}  LT {pad.buttons[6]:.2f} RT {pad.buttons[7]:.2f}", end="")
            time.sleep(0.05)
        return 1
    with Robot(args.shm_name or tools.shm_name) as robot:
        mapper = TeleopMapper(robot.info, tools.teleop, tools.base_v_max, tools.base_omega_max, tools.arm)
        dt = 0.02
        next_tick = time.monotonic()
        watch = InputWatch(tools.teleop.controller_timeout_s)
        while robot.alive() and joystick.connected:
            state = robot.state()
            joystick.robot_active = state is not None and int(state["mode"]) == RobotMode.ACTIVE
            out = mapper.step(watch.filter(joystick.poll(), time.monotonic()), state, dt)
            robot.send(out.command, out.request)
            next_tick += dt
            time.sleep(max(0.0, next_tick - time.monotonic()))
        # A neutral command on the way out; the daemon's command timeout covers a crash.
        robot.send(None, Request.NONE)
    print("obot teleop: controller or daemon gone", file=sys.stderr)
    return 1


def cmd_record(args) -> int:
    from .log import record

    with _robot(args) as robot:
        return record(robot, args.output, duration=args.duration, decimate=args.decimate)


def cmd_viz(args) -> int:
    from .viz import run

    with _robot(args) as robot:
        return run(robot, save=args.save, connect=args.connect, urdf=args.urdf, duration=args.duration)


def cmd_map_test(args) -> int:
    import asyncio

    from .ui import maptest

    if not args.yes:
        print(f"The robot will forget its map, turn on the spot {args.turns + 3} times"
              + ("" if args.no_drive else ", drive about a metre and back, and turn once more")
              + ",\nby itself. It needs room to turn. Have a controller or the page at hand to stop it. Go on? [y/N] ",
              end="", flush=True)
        if sys.stdin.readline().strip().lower() not in ("y", "yes"):
            return 2
    limits = {name: getattr(args, name) for name in maptest.LIMITS if getattr(args, name) is not None}
    out = args.out or os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "obot",
                                   "map-test-" + time.strftime("%Y%m%d-%H%M%S"))
    return asyncio.run(maptest.run(args.url, args.turns, not args.no_drive, out, limits))


def cmd_collect(args) -> int:
    """Tell the page server to keep the cameras' pictures (ui/collect.py), or to stop."""
    import json
    import urllib.error
    import urllib.request

    url = args.url.rstrip("/") + "/api/collect" + (f"?token={args.token}" if args.token else "")
    body = None
    if args.what != "status":
        body = json.dumps({"on": args.what == "start", "name": args.name or ""}).encode()
    try:
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as response:
            said = json.load(response)
    except urllib.error.HTTPError as e:
        print(f"obot collect: the page server says: {e.code} {e.read().decode(errors='replace').strip()}",
              file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(f"obot collect: no answer from the page server at {args.url} ({e})", file=sys.stderr)
        return 2
    if said["folder"] is None:
        print("not keeping pictures" + (f": {said['stopped']}" if said["stopped"] else ""))
    else:
        print(("keeping pictures in " if said["on"] else "kept in ") + said["folder"]
              + f": {said['frames']} moments, {said['pictures']} pictures, {said['mb']:g} MB"
              + (f" (it ended by itself: {said['stopped']})" if said["stopped"] else ""))
    print(f"{said['free_mb']} MB free on that disk")
    return 0 if said["on"] == (args.what == "start") or args.what == "status" else 1


def cmd_oled(args) -> int:
    from . import oled

    tools = config_module.load(args.config)
    c = tools.oled
    return oled.run(args.shm_name or tools.shm_name, c.bus if args.bus is None else args.bus,
                    c.address if args.address is None else int(args.address, 0),
                    c.height if args.height is None else args.height, c.flip != args.flip, c.contrast,
                    picture=args.png, seconds=args.seconds)


def cmd_mcp(args) -> int:
    from . import mcp

    tools = config_module.load(args.config)
    rig = mcp.Rig(args.shm_name or tools.shm_name, None if args.no_page else args.page, args.token,
                  overhead=tools.overhead)
    server = rig.server()
    if args.tools:
        print(mcp.tools_text(server))
        return 0
    server.serve()
    return 0


def cmd_cpu_test(args) -> int:
    import asyncio

    from .ui import cputest

    limits = {name: getattr(args, name) for name in cputest.LIMITS if getattr(args, name) is not None}
    return asyncio.run(cputest.run(args.url, args.seconds, args.out, limits))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="obot", description=__doc__.split("\n")[0])
    parser.add_argument("--config", help="robot configuration (default: $OBOT_CONFIG or /etc/obot/robot.toml)")
    parser.add_argument("--shm-name", help="shared memory name of the daemon (default: from the configuration)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="print the robot's state").set_defaults(func=cmd_status)
    sub.add_parser("watch", help="print the robot's state continuously").set_defaults(func=cmd_watch)
    for name, text in (("enable", "start following commands"), ("disable", "stop following commands"),
                       ("clear", "clear latched faults"), ("stop", "emergency stop")):
        sub.add_parser(name, help=text).set_defaults(func=cmd_request)

    services = sub.add_parser(
        "services", aliases=["sv"], help="what runs on this robot: show, start, stop, restart, logs",
        description="The robot's services: rtd (the control program), ui (the operator page), voice, oled. "
                    "`obot services` shows them; `obot services restart ui`, `obot services stop voice`, "
                    "`obot services restart all`; `obot services logs rtd -f` follows what it writes.")
    services.add_argument("action", nargs="?", default="status", metavar="status | start | stop | restart | logs")
    services.add_argument("names", nargs="*", metavar="NAME", help="rtd, ui, voice, oled, or all")
    services.add_argument("-n", "--lines", type=int, default=30, help="logs: how many lines (default 30)")
    services.add_argument("-f", "--follow", action="store_true", help="logs: go on as more is written")
    services.add_argument("--force", action="store_true", help="stop or restart rtd even with the robot enabled")
    services.set_defaults(func=cmd_services)

    ui = sub.add_parser("ui", help="operator web page")
    ui.add_argument("--host", default="0.0.0.0")
    ui.add_argument("--port", type=int, default=8080)
    ui.add_argument("--token", help="require this token (?token=...) to open the page")
    ui.add_argument("--joystick", nargs="?", const="auto",
                    help="also accept a controller connected to this machine (default device: first found)")
    ui.add_argument("--no-cameras", action="store_true")
    ui.add_argument("--test-camera", action="store_true", help="show a test pattern instead of real cameras")
    ui.add_argument("--sim-cameras", action="store_true",
                    help="simulated base and gripper cameras (colour and depth) rendered from the robot model")
    ui.add_argument("--replay-cameras", metavar="STORE",
                    help="instead of the cameras, for a computer that has none: 'room' plays pictures of a made-up "
                         "room as the cameras would see it turning on the spot; FILE.npz plays depth pictures "
                         "recorded on a robot (and a test pattern for colour)")
    ui.set_defaults(func=cmd_ui)

    voice = sub.add_parser("voice", help="spoken commands, and what happens said aloud (with obot ui running)")
    voice.add_argument("--url", default="http://127.0.0.1:8080", help="the page server (http://127.0.0.1:8080)")
    voice.add_argument("--device", help="ALSA device of the microphone and loudspeaker (default: [voice] device, "
                                        "or the first USB sound card)")
    voice.add_argument("--say", metavar="TEXT", help="say this and end: is the loudspeaker heard?")
    voice.add_argument("--hear", metavar="FILE.wav", help="take this recording for the microphone, do what it "
                                                          "says, and end")
    voice.add_argument("--keep-sound", metavar="FOLDER", help="keep what the microphone hears there (2 MB a "
                                                              "minute, 300 MB at most), with what was heard, "
                                                              "said and how the base moved: to find out why "
                                                              "something was not understood")
    voice.set_defaults(func=cmd_voice)

    teleop = sub.add_parser("teleop", help="drive with a controller connected to this machine")
    teleop.add_argument("--joystick", help="device, e.g. /dev/input/js0 (default: first found)")
    teleop.add_argument("--show", action="store_true", help="print what the controller reports and do nothing else")
    teleop.set_defaults(func=cmd_teleop)

    rec = sub.add_parser("record", help="log states to an MCAP file")
    rec.add_argument("output")
    rec.add_argument("--duration", type=float, help="seconds (default: until interrupted)")
    rec.add_argument("--decimate", type=int, default=1, help="keep every Nth record")
    rec.set_defaults(func=cmd_record)

    viz = sub.add_parser("viz", help="live plots in the Rerun viewer")
    viz.add_argument("--save", help="write a .rrd recording instead of opening a viewer")
    viz.add_argument("--connect", help="stream to a viewer at this URL")
    viz.add_argument("--urdf", help="robot model to show (logged once)")
    viz.add_argument("--duration", type=float, help="seconds (default: until interrupted)")
    viz.set_defaults(func=cmd_viz)

    from .ui.maptest import LIMITS

    map_test = sub.add_parser(
        "map-test", help="system test on the real robot: it turns and drives by itself, and its maps are compared",
        description="Needs the operator page's server running (obot ui) and room for the robot to turn. The robot "
                    "forgets its map, makes maps of its surroundings turning left and right, drives about a metre "
                    "and back, and the maps are laid over each other: that gives how far off the odometry's turning "
                    "is, how far off the time of the pictures, and what driving adds. "
                    "Exit status 0: passed, 1: failed, 2: could not be made.")
    map_test.add_argument("--url", default="http://127.0.0.1:8080", help="the page server (default: this machine's)")
    map_test.add_argument("--turns", type=int, default=3, choices=range(1, 10), metavar="N",
                          help="turns between the two maps that give the odometry's error (default 3)")
    map_test.add_argument("--no-drive", action="store_true", help="only turn on the spot, do not drive anywhere")
    map_test.add_argument("--out", help="directory for the report and a picture of the maps "
                                        "(default: ~/.local/state/obot/map-test-<time>)")
    map_test.add_argument("--yes", action="store_true", help="do not ask before moving the robot")
    for name, (value, text) in LIMITS.items():
        map_test.add_argument("--" + name.replace("_", "-"), type=float, dest=name, metavar="LIMIT",
                              help=f"{text} (default {value:g})")
    map_test.set_defaults(func=cmd_map_test)

    from .ui.cputest import LIMITS as CPU_LIMITS

    collect = sub.add_parser(
        "collect", help="keep the cameras' pictures while the robot is driven about, to train networks on",
        description="Tells the running page server to write the cameras' pictures to a folder each time the "
                    "base has moved or turned a little, with where it was (start), to end that (stop), or "
                    "says how it stands (status). The folder is ~/.local/state/obot/datasets/<time>[-NAME] on "
                    "the page server's computer. Moves nothing.")
    collect.add_argument("what", choices=("start", "stop", "status"))
    collect.add_argument("name", nargs="?", help="start: a word to add to the folder's name")
    collect.add_argument("--url", default="http://127.0.0.1:8080", help="the page server (default: this machine's)")
    collect.add_argument("--token", help="the page server's token, if it has one")
    collect.set_defaults(func=cmd_collect)

    cpu_test = sub.add_parser(
        "cpu-test", help="on the robot: how much of a processor the page server, obot-navd and obot-rtd use",
        description="To be run on the robot, with the page server running. Measures the processor time of the "
                    "page server and what belongs to it, and of obot-rtd: with nobody on the page, and with a "
                    "page open (as a browser has it, without the browser). Moves nothing. "
                    "Exit status 0: passed, 1: failed, 2: could not be made.")
    cpu_test.add_argument("--url", default="http://127.0.0.1:8080", help="the page server (default: this machine's)")
    cpu_test.add_argument("--seconds", type=float, default=15.0, help="how long each of the two is measured")
    cpu_test.add_argument("--out", help="file for the report (JSON)")
    for name, (value, text) in CPU_LIMITS.items():
        cpu_test.add_argument("--" + name.replace("_", "-"), type=float, dest=name, metavar="LIMIT",
                              help=f"{text} (default {value:g})")
    cpu_test.set_defaults(func=cmd_cpu_test)

    mcp = sub.add_parser(
        "mcp", help="the robot as tools for an AI assistant (Model Context Protocol) on stdin and stdout",
        description="What an assistant's program runs to use the robot, over ssh: `claude mcp add r1 -- ssh r1 "
                    "obot mcp`. State, enable and stop, the cameras' pictures, the map, driving the base to "
                    "places on it, arm joints to positions, logs. A move does not enable the robot: that is a "
                    "tool of its own, for the assistant's program to ask the person about.")
    mcp.add_argument("--page", default="http://127.0.0.1:8080", help="the page server (default: this machine's)")
    mcp.add_argument("--no-page", action="store_true", help="there is no page server: no cameras, map or driving")
    mcp.add_argument("--token", help="the page server's token, if it has one")
    mcp.add_argument("--tools", action="store_true", help="print the tools and end")
    mcp.set_defaults(func=cmd_mcp)

    oled = sub.add_parser(
        "oled", help="the robot's state on a small OLED (SSD1306 on I2C) on the computer's header",
        description="Draws obot-rtd's mode, the battery's voltage, what is wrong and this computer's name and "
                    "address, like the status screen of the power board. What is not given here comes from "
                    "[oled] in the configuration.")
    oled.add_argument("--bus", type=int, help="I2C bus number (default 1)")
    oled.add_argument("--address", help="the display's I2C address (default 0x3c)")
    oled.add_argument("--height", type=int, choices=(32, 64), help="rows of the display (default 32)")
    oled.add_argument("--flip", action="store_true", help="the other way up than the configuration says")
    oled.add_argument("--png", metavar="FILE", help="write the picture to this file and end; nothing is shown")
    oled.add_argument("--seconds", type=float, help="end after this long (default: run until stopped)")
    oled.set_defaults(func=cmd_oled)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except NotRunning as e:
        print(f"obot: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"obot: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
