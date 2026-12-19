"""Has the robot stand at one place after another on its map and take pictures all round.

    python ml/tour.py URL [--stations 12] [--spacing 1.0] [--radius 6] [--looks DIR]

At each place (a "station") it turns on the spot in five steps and keeps the cameras'
pictures after each, standing, so they are sharp (a run must be on: `ml/pilot.py URL begin`).
The next station is the nearest place it can drive to that has room to turn (--room metres
more than the base needs to pass) and is --spacing or more from every station so far. The
map grows as it looks, so new stations appear where the floor was not seen before.

A place that turns out, seen from close by, to have less room is left with one moment kept
and no turns. It ends when there is no such place left within --radius of where it began,
after --stations of them, or when two moves one after the other are refused (a drive that
does not arrive, a turn). It leaves the robot
enabled and standing; `ml/pilot.py URL end` disables it and ends the run. --looks keeps a
picture of everything at each station (`ml/pilot.py look`) in that folder.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot

STEPS = 5   # turns at a station, of a fifth of a circle


async def floor(robot):
    """The map as the planner has it: for each square how much free floor is around it (m),
    which piece of free floor it belongs to, and where its middle is (x, y)."""
    import cv2

    async with robot.session.get(robot.url + "/api/grid") as response:
        raw = await response.read()
    _, i0, j0, width, height, cell = struct.unpack_from("<IiiIIf", raw)
    if not width or not height:
        return None
    cells = np.frombuffer(raw, np.uint8, width * height, 24).reshape(height, width)
    free = np.pad((cells == 1).astype(np.uint8), 1)
    room = cv2.distanceTransform(free, cv2.DIST_L2, 3)[1:-1, 1:-1] * cell
    _, parts = cv2.connectedComponents(free[1:-1, 1:-1], connectivity=4)
    j, i = np.mgrid[0:height, 0:width]
    return room, parts, (i + i0 + 0.5) * cell, (j + j0 + 0.5) * cell


async def room_here(robot) -> float:
    """How much free floor is around where the base stands now (m)."""
    found = await floor(robot)
    if found is None:
        return 0.0
    room, _, mx, my = found
    x, y, _ = robot.pose()
    return float(room[np.unravel_index(np.hypot(mx - x, my - y).argmin(), room.shape)])


async def next_station(robot, visited: list[tuple[float, float]], args, start):
    """The nearest free place with room to turn that is far enough from every station."""
    found = await floor(robot)
    if found is None:
        return None
    room, parts, mx, my = found
    x, y, _ = robot.pose()
    from_here = np.hypot(mx - x, my - y)
    here = np.where(room > 0, from_here, np.inf)
    if not np.isfinite(here.min()):
        return None
    mine = parts[np.unravel_index(here.argmin(), here.shape)]   # (the free floor the base stands on, or next to)
    ok = (parts == mine) & (room >= args.room) & (np.hypot(mx - start[0], my - start[1]) <= args.radius)
    for sx, sy in visited:
        ok &= np.hypot(mx - sx, my - sy) >= args.spacing
    if not ok.any():
        return None
    at = np.unravel_index(np.where(ok, from_here, np.inf).argmin(), ok.shape)
    return float(mx[at]), float(my[at])


async def run(args) -> int:
    import aiohttp

    url = args.url.rstrip("/")
    async with aiohttp.ClientSession() as session, session.ws_connect(url + "/ws", heartbeat=10) as ws:
        robot = pilot.Robot(session, ws, url)
        reader = asyncio.create_task(robot.read())
        try:
            waited = time.monotonic()
            await robot.next()
            while not robot.world and time.monotonic() - waited < 8.0:
                await robot.next()
            if not robot.world:
                print("the page server says nothing about its map: is there a depth camera?")
                return 2
            if not (await robot.collect())["on"]:
                print("no run is on: `ml/pilot.py URL begin NAME` first")
                return 2
            start = robot.pose()[:2]
            visited = [(float(a), float(b)) for a, b in (p.split(",") for p in args.visited)]
            failed = 0
            for n in range(args.stations):
                await robot.next()
                x, y, _ = robot.pose()
                goal = (x, y) if n == 0 and args.here else await next_station(robot, visited, args, start)
                if goal is None:
                    print("no place left to stand that is new")
                    break
                visited.append(goal)
                if math.hypot(goal[0] - x, goal[1] - y) > 0.05:
                    ended = await robot.move({"action": "goto", "x": goal[0], "y": goal[1]}, args.timeout)
                    x, y, _ = robot.pose()
                    print(f"station {n + 1}: to x {goal[0]:.2f} y {goal[1]:.2f}: {ended}; at x {x:.2f} y {y:.2f}",
                          flush=True)
                    if not ended.startswith("arrived"):
                        failed += 1
                        if failed == 2:
                            print("two drives one after the other did not arrive: somebody should look")
                            return 1
                        continue
                # (the map is better now that it is here: is there still room to turn?)
                await robot.next()
                found = await room_here(robot)
                turned = 0
                if found >= args.room:
                    for turned in range(1, STEPS + 1):
                        ended = await robot.move({"action": "look", "turns": 1.0 / STEPS}, 40.0)
                        if not ended.startswith("arrived"):
                            print(f"  turn {turned} of {STEPS}: {ended}")
                            turned = -1
                            break
                        kept = await robot.collect({"keep": True})
                else:
                    kept = await robot.collect({"keep": True})
                    print(f"  only {found:.2f} m of room here, seen from close by: one moment kept, no turns")
                if turned < 0:
                    failed += 1
                    if failed == 2:
                        print("a drive and a turn one after the other were refused: somebody should look")
                        return 1
                    continue
                failed = 0
                if turned:
                    print(f"  looked all round; {kept['frames']} moments kept, {kept['mb']:g} MB", flush=True)
                if args.looks:
                    os.makedirs(args.looks, exist_ok=True)
                    await pilot.look(robot, os.path.join(args.looks, f"station{len(visited):02d}.jpg"))
            print("stations: " + " ".join(f"{a:.2f},{b:.2f}" for a, b in visited))
        finally:
            reader.cancel()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url")
    parser.add_argument("--stations", type=int, default=12)
    parser.add_argument("--spacing", type=float, default=1.0, help="m between stations (1.0)")
    parser.add_argument("--room", type=float, default=0.25, help="m of free floor around a station's middle (0.25)")
    parser.add_argument("--radius", type=float, default=6.0, help="m from where it began (6)")
    parser.add_argument("--timeout", type=float, default=90.0, help="s for a drive to a station (90)")
    parser.add_argument("--here", action="store_true", help="the first station is where it stands")
    parser.add_argument("--visited", nargs="*", default=[], metavar="X,Y", help="stations of an earlier tour")
    parser.add_argument("--looks", help="folder for a picture of everything at each station")
    try:
        return asyncio.run(run(parser.parse_args()))
    except (TimeoutError, OSError) as e:
        print(f"no answer from the page server ({type(e).__name__}: {e})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
