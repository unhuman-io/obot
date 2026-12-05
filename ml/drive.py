"""Has the robot map its surroundings by itself while its pictures are kept: the drive that
makes a run to train on.

    python ml/drive.py http://r1:8080 --radius 4 [--name garage] [--minutes 15] [--keep-map]

Asks the page server there to begin a run (obot collect), to forget its map and to map by
itself within --radius metres of where the robot stands (the page's "Map by itself"), says
how that goes, and when it is over, or after --minutes, or on Ctrl-C: stops the robot,
disables it and ends the run. The robot does not know about open doors or steps down:
that is for whoever starts this to have looked at. Needs aiohttp (the obot tools' [ui]).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sys
import time

ACTIVE = ("planning", "driving", "looking")


async def run(url: str, radius: float, name: str, minutes: float, keep_map: bool) -> int:
    import aiohttp

    url = url.rstrip("/")
    state: dict = {}
    fresh = asyncio.Event()

    async with aiohttp.ClientSession() as session:
        async def collect(body: dict | None = None) -> dict:
            if body is None:
                async with session.get(url + "/api/collect") as response:
                    return await response.json()
            async with session.post(url + "/api/collect", json=body) as response:
                response.raise_for_status()
                return await response.json()

        async with session.ws_connect(url + "/ws", heartbeat=10) as ws:
            async def read() -> None:
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(message.data)
                        if data.get("type") == "state" and "mode" in data and data.get("nav"):
                            state.update(data)
                            fresh.set()

            reader = asyncio.create_task(read())
            driven, last, began, started, said, told = 0.0, None, time.monotonic(), False, None, 0.0
            status = 1
            try:
                await asyncio.wait_for(fresh.wait(), 10)
                if state["mode"] not in ("idle", "active"):
                    print(f"the robot is in mode {state['mode']}: not started")
                    return 2
                kept = await collect({"on": True, "name": name})
                if not kept["on"]:
                    print(f"the page server does not keep pictures: {kept['stopped']}")
                    return 2
                print(f"keeping pictures in {kept['folder']}")
                if not keep_map:
                    await ws.send_json({"type": "world", "action": "clear"})
                    await asyncio.sleep(1.0)
                await ws.send_json({"type": "nav", "action": "explore", "radius": radius})
                while True:
                    fresh.clear()
                    await asyncio.wait_for(fresh.wait(), 10)
                    now, nav, odom = time.monotonic(), state["nav"], state["odom"]
                    if last is not None:
                        driven += math.hypot(odom[0] - last[0], odom[1] - last[1])
                    last = odom
                    started = started or nav["state"] in ACTIVE
                    what = f"{nav['state']}{' (' + nav['note'] + ')' if nav['note'] else ''}"
                    if what != said or now - told > 60:
                        kept = await collect()
                        print(f"{now - began:5.0f} s  {what}; mode {state['mode']}; driven {driven:.1f} m; "
                              f"{kept['frames']} moments, {kept['mb']:g} MB", flush=True)
                        said, told = what, now
                    if nav["state"] not in ACTIVE and not nav.get("exploring") and (started or now - began > 5):
                        status = 0
                        break
                    if now - began > minutes * 60:
                        print(f"{minutes:g} minutes are over")
                        status = 0
                        break
                    if not kept["on"]:
                        print(f"the run ended by itself: {kept['stopped']}")
                        break
            except (asyncio.TimeoutError, aiohttp.ClientError) as e:
                print(f"lost the page server ({type(e).__name__}): stopping")
            finally:
                with contextlib.suppress(Exception):
                    await ws.send_json({"type": "nav", "action": "cancel"})
                    await ws.send_json({"type": "request", "request": "disable"})
                    await asyncio.sleep(1.5)
                with contextlib.suppress(Exception):
                    kept = await collect({"on": False})
                    print(f"over: mode {state.get('mode')}; driven {driven:.1f} m; {kept['frames']} moments, "
                          f"{kept['pictures']} pictures, {kept['mb']:g} MB in {kept['folder']}")
                reader.cancel()
            return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("url", help="the robot's page server, http://robot:8080")
    parser.add_argument("--radius", type=float, required=True, help="m: how far from where it stands it may go")
    parser.add_argument("--name", default="garage", help="a word for the run's folder (garage)")
    parser.add_argument("--minutes", type=float, default=15.0,
                        help="stop it after this long (15: the robot's own limit)")
    parser.add_argument("--keep-map", action="store_true", help="go on with the map it has (default: start a new one)")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args.url, args.radius, args.name, args.minutes, args.keep_map))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
