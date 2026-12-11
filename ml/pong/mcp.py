"""The pong rig as tools for an AI assistant: what `ssh root@RIG pong/mcp.sh` runs (see obot.mcp).

The motor's daemon through obot.mcp's own tools, with what is the rig's: enable starts a game and disable ends
it, the picture is the one the player takes, and pong_status is what the page shows. The page server of a robot
is not here, so nothing drives; and the joint is the player's whenever it is enabled, so there is no moving
it from here.
"""

from __future__ import annotations

import contextlib
import json
import os
import time

from obot import mcp

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = "/dev/shm/pong"  # play.py: status.json, picture.jpg, and it looks for `watched`
LOST = os.path.join(HERE, "lost")  # clips.py's videos


def picture(call):
    """The player's newest picture. It writes them only while somebody looks (play.py: watched)."""
    began = time.time()
    while time.time() - began < 4:
        with contextlib.suppress(OSError), open(f"{SHARED}/watched", "w"):
            pass
        with contextlib.suppress(OSError):
            if os.stat(f"{SHARED}/picture.jpg").st_mtime > began - 0.5:
                with open(f"{SHARED}/picture.jpg", "rb") as f:
                    return [mcp.Picture(f.read()), "the camera's picture of the display, as the player sees it"]
        time.sleep(0.1)
    raise mcp.ToolError("the player gives no picture (is the pong service running? see logs)")


def pong_status(call):
    try:
        with open(f"{SHARED}/status.json") as f:
            said = json.load(f)
    except (OSError, ValueError):
        raise mcp.ToolError("the player is not running (see logs)") from None
    score = said.get("score") or {}
    lines = [
        f"player: {said.get('policy')}, runs on {said.get('runs_on')}; told {time.time() - said.get('time', 0):.1f} s ago",
        f"camera: {said.get('camera')}, {said.get('fps')} pictures/s, {said.get('ms')} ms a picture; "
        + ("the court is found" if said.get("court") else "the court is NOT found"),
        (f"score: ours {score.get('ours')}, machine {score.get('machine')}; points won {score.get('won')}, "
         f"lost {score.get('lost')}"),
    ]
    if said.get("waiting"):
        lines.append(f"waiting: {said['waiting']}")
    with contextlib.suppress(OSError):
        videos = sorted(f for f in os.listdir(LOST) if f.endswith(".webm") and ".part" not in f)
        lines.append(f"videos of lost points: {len(videos)}" + (f", the newest {videos[-1]}" if videos else "")
                     + " (page :8081/lost)")  # fmt: skip
    return "\n".join(lines)


def main():
    rig = mcp.Rig("obot_pong", page=None, units=("pong",), picture=picture, name="pong rig",
                  files={"daemon": f"{HERE}/rtd.log", "page": f"{HERE}/page.log"})  # fmt: skip
    server = rig.server(
        "This rig plays pong: a motor moves a paddle on a display, a camera watches it, and a network plays"
        " against the display's own player. `enable` starts a game and `disable` ends it; the joint is the"
        " player's whenever it is enabled. The motor is not mounted to anything."
    )
    server.tools.pop("move_joints", None)  # (the player commands the joint from the moment it is enabled)
    server.tools["enable"].description += " Here: starts a game (the player plays for as long as it is enabled)."
    server.add("pong_status", "The game: who plays, the score, the camera's rate, whether the court is found, "
               "how many videos of lost points there are.", pong_status, read_only=True)  # fmt: skip
    server.serve()


if __name__ == "__main__":
    main()
