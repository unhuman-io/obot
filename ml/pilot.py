"""Driving the robot a step at a time, by looking: for whoever cannot steer it continuously
(somebody far away, or a language model) but can look at a picture, decide and wait.

    python ml/pilot.py URL look [--out FILE.jpg]     one picture of everything, and where it stands
    python ml/pilot.py URL forward 0.6               drive that far ahead (m), then stand
    python ml/pilot.py URL turn 45                   turn on the spot (degrees, left is positive; 36 at least)
    python ml/pilot.py URL goto 1.2 -0.4             drive to a place on the map
    python ml/pilot.py URL newmap                    forget the map and start a new one from here
    python ml/pilot.py URL begin NAME                keep pictures only when told to (`keep`)
    python ml/pilot.py URL keep                      keep the cameras' pictures of this moment
    python ml/pilot.py URL end                       stop, disable, end the run

URL is the robot's page server, http://robot:8080. Every move is one the page server makes
by itself (its "drive to a click" and "look around"): it plans on its map, keeps its
margins, stops for what the depth camera sees ahead, and does not go where it has not seen
the floor to be free. So a move may be refused or end early; what it says is printed.
`forward`, `turn` and `goto` return when the robot stands again, and `--keep` then keeps the
pictures (standing, so sharp). `look` puts the cameras' pictures and the map from above,
with the robot on it and a grid of metres, into one picture to be looked at.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
import sys
import time

import numpy as np

ACTIVE = ("planning", "driving", "looking")


class Robot:
    def __init__(self, session, ws, url: str):
        self.session, self.ws, self.url = session, ws, url
        self.state: dict = {}
        self.world: dict = {}
        self._fresh = asyncio.Event()

    async def read(self) -> None:
        import aiohttp

        async for message in self.ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(message.data)
                if data.get("type") == "state" and "mode" in data and data.get("nav"):
                    self.state = data
                    if data.get("world"):
                        self.world = data["world"]
                    self._fresh.set()

    async def next(self, timeout: float = 10.0) -> dict:
        self._fresh.clear()
        await asyncio.wait_for(self._fresh.wait(), timeout)
        return self.state

    def pose(self) -> tuple[float, float, float]:
        """Where the base is on the map: x, y (m), yaw (rad)."""
        cx, cy, cyaw = self.world.get("correction", (0.0, 0.0, 0.0))
        x, y, yaw = self.state["odom"]
        c, s = math.cos(cyaw), math.sin(cyaw)
        return cx + c * x - s * y, cy + s * x + c * y, yaw + cyaw

    async def collect(self, body: dict | None = None) -> dict:
        if body is None:
            async with self.session.get(self.url + "/api/collect") as response:
                return await response.json()
        async with self.session.post(self.url + "/api/collect", json=body) as response:
            response.raise_for_status()
            return await response.json()

    async def move(self, message: dict, timeout: float) -> str:
        """Ask for a move and wait until the robot stands again. Returns how it ended."""
        await self.ws.send_json({"type": "nav", **message})
        began, started = time.monotonic(), False
        while time.monotonic() - began < timeout:
            nav = (await self.next())["nav"]
            if nav["state"] in ACTIVE:
                started = True
            elif started or time.monotonic() - began > 3.0:
                await asyncio.sleep(0.6)   # (standing: the next pictures are of here)
                return nav["state"] + (f" ({nav['note']})" if nav["note"] else "")
        await self.ws.send_json({"type": "nav", "action": "cancel"})
        return f"not over after {timeout:.0f} s: stopped"

    async def picture(self, name: str):
        import cv2

        async with self.session.get(f"{self.url}/camera/{name}.jpg") as response:
            if response.status != 200:
                return None
            return cv2.imdecode(np.frombuffer(await response.read(), np.uint8), cv2.IMREAD_COLOR)

    async def map_from_above(self, reach: float = 3.0, size: int = 480) -> np.ndarray:
        """The map around the robot, north (the map's y) up, a metre grid with its numbers,
        the robot with the way it faces: free floor light, floor too close to things for
        the middle of the base shaded, things red, remembered things dark red, unseen dark."""
        import cv2

        async with self.session.get(self.url + "/api/grid") as response:
            raw = await response.read()
        _, i0, j0, width, height, cell = struct.unpack_from("<IiiIIf", raw)
        x, y, yaw = self.pose()
        scale = size / (2 * reach)
        out = np.full((size, size, 3), 45, np.uint8)
        if width and height:
            cells = np.frombuffer(raw, np.uint8, width * height, 24).reshape(height, width)
            colours = np.array([(45, 45, 45), (235, 235, 235), (40, 40, 220), (175, 205, 240), (60, 60, 130)], np.uint8)
            # which square of the grid each pixel of the picture is in
            px, py = np.meshgrid(np.arange(size), np.arange(size))
            mx, my = x + (px - size / 2) / scale, y - (py - size / 2) / scale
            i, j = np.floor(mx / cell).astype(np.int64) - i0, np.floor(my / cell).astype(np.int64) - j0
            inside = (i >= 0) & (i < width) & (j >= 0) & (j < height)
            out[inside] = colours[np.minimum(cells[j[inside], i[inside]], 4)]

        def at(mx: float, my: float) -> tuple[int, int]:
            return int(round(size / 2 + (mx - x) * scale)), int(round(size / 2 - (my - y) * scale))

        for metre in range(math.floor(x - reach), math.ceil(x + reach) + 1):
            cv2.line(out, at(metre, y - reach), at(metre, y + reach), (120, 160, 120), 1)
            cv2.putText(out, f"x{metre}", (at(metre, 0)[0] + 2, size - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 110, 0), 1)
        for metre in range(math.floor(y - reach), math.ceil(y + reach) + 1):
            cv2.line(out, at(x - reach, metre), at(x + reach, metre), (120, 160, 120), 1)
            cv2.putText(out, f"y{metre}", (2, at(0, metre)[1] - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 110, 0), 1)
        # the base: 0.45 m wide at the wheels, the tail behind, an arrow the way it faces
        c, s = math.cos(yaw), math.sin(yaw)
        outline = [(0.125, 0.224), (0.125, -0.224), (-0.125, -0.224), (-0.375, -0.05), (-0.375, 0.05), (-0.125, 0.224)]
        corners = np.array([at(x + c * bx - s * by, y + s * bx + c * by) for bx, by in outline], np.int32)
        cv2.polylines(out, [corners], True, (0, 140, 255), 2)
        cv2.arrowedLine(out, at(x, y), at(x + 0.5 * c, y + 0.5 * s), (0, 140, 255), 2, tipLength=0.3)
        for step in self.state["nav"].get("path") or []:
            cv2.circle(out, at(*step), 2, (0, 160, 0), -1)
        return out


async def look(robot: Robot, out: str) -> None:
    import cv2

    await robot.next()
    info = await (await robot.session.get(robot.url + "/api/info")).json()
    tiles = []
    for name in info["cameras"]:
        picture = await robot.picture(name)
        if picture is None:
            continue
        picture = cv2.resize(picture, (round(300 * picture.shape[1] / picture.shape[0]), 300))
        cv2.putText(picture, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(picture)
    above = await robot.map_from_above(size=560)
    cv2.putText(above, "map, 3 m each way", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(above)
    rows, row = [], []
    for tile in tiles:   # two rows, about as wide as each other
        row.append(tile)
        if sum(t.shape[1] for t in row) > 1000:
            rows.append(np.hstack(row))
            row = []
    if row:
        rows.append(np.hstack(row))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    x, y, yaw = robot.pose()
    nav, kept = robot.state["nav"], await robot.collect()
    print(f"{out}\nat x {x:.2f} y {y:.2f} m, facing {math.degrees(yaw) % 360:.0f} degrees (0 is along x, 90 along y); "
          f"mode {robot.state['mode']}; navigation {nav['state']}{' (' + nav['note'] + ')' if nav['note'] else ''}; "
          + (f"keeping pictures: {kept['frames']} moments" if kept["on"] else "not keeping pictures"))


async def run(args) -> int:
    import aiohttp

    url = args.url.rstrip("/")
    async with aiohttp.ClientSession() as session, session.ws_connect(url + "/ws", heartbeat=10) as ws:
        robot = Robot(session, ws, url)
        reader = asyncio.create_task(robot.read())
        try:
            await robot.next()
            # Where the base is on the map is the odometry and the map's correction of it,
            # and the correction comes with only some of the states: not before one has.
            waited = time.monotonic()
            while not robot.world and time.monotonic() - waited < 8.0:
                await robot.next()
            if not robot.world:
                print("the page server says nothing about its map: is there a depth camera?")
                return 2
            if args.what == "look":
                await look(robot, args.out)
            elif args.what == "newmap":
                await ws.send_json({"type": "world", "action": "clear"})
                await asyncio.sleep(1.5)
                print("a new map, from here")
            elif args.what == "begin":
                kept = await robot.collect({"on": True, "name": args.name, "auto": False})
                print(f"keeping pictures when told to, in {kept['folder']}" if kept["on"]
                      else f"not: {kept['stopped']}")
            elif args.what == "keep":
                kept = await robot.collect({"keep": True})
                print(f"{kept['frames']} moments, {kept['mb']:g} MB" if kept["on"] else "no run: `begin` first")
            elif args.what == "end":
                await ws.send_json({"type": "nav", "action": "cancel"})
                await ws.send_json({"type": "request", "request": "disable"})
                await asyncio.sleep(1.0)
                kept = await robot.collect({"on": False})
                print(f"stopped and disabled; {kept['frames']} moments, {kept['pictures']} pictures "
                      f"in {kept['folder']}")
            else:
                x, y, yaw = robot.pose()
                if args.what == "forward":
                    message = {"action": "goto", "x": x + args.amount * math.cos(yaw),
                               "y": y + args.amount * math.sin(yaw)}
                elif args.what == "turn":
                    if abs(args.amount) < 36:
                        print("a turn is 36 degrees at least")
                        return 2
                    message = {"action": "look", "turns": args.amount / 360.0}
                else:
                    message = {"action": "goto", "x": args.x, "y": args.y}
                ended = await robot.move(message, args.timeout)
                x1, y1, yaw1 = robot.pose()
                turned = math.degrees((yaw1 - yaw + math.pi) % (2 * math.pi) - math.pi)
                print(f"{ended}; moved {math.hypot(x1 - x, y1 - y):.2f} m, turned {turned:+.0f} degrees; "
                      f"now at x {x1:.2f} y {y1:.2f}, facing {math.degrees(yaw1) % 360:.0f} degrees")
                if args.keep:
                    kept = await robot.collect({"keep": True})
                    print(f"kept: {kept['frames']} moments" if kept["on"] else "not kept: no run (`begin` first)")
        finally:
            reader.cancel()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url")
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("look").add_argument("--out", default="pilot-look.jpg")
    for name in ("forward", "turn"):
        move = sub.add_parser(name)
        move.add_argument("amount", type=float)
    goto = sub.add_parser("goto")
    goto.add_argument("x", type=float)
    goto.add_argument("y", type=float)
    for name in ("forward", "turn", "goto"):
        sub.choices[name].add_argument("--keep", action="store_true", help="keep the pictures when it stands again")
        sub.choices[name].add_argument("--timeout", type=float, default=60.0)
    sub.add_parser("begin").add_argument("name", nargs="?", default="pilot")
    sub.add_parser("keep")
    sub.add_parser("newmap")
    sub.add_parser("end")
    try:
        return asyncio.run(run(parser.parse_args()))
    except (asyncio.TimeoutError, OSError) as e:
        print(f"no answer from the page server ({type(e).__name__}: {e})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
