"""What pick.py found, as words and colours for people: each piece's colour (named), its size in
studs, whether it is a brick or a plate, and why it was or was not taken. Written next to the
pictures (found.json) and sent to the robot's page (POST /api/objects), which draws each piece in
its 3D view of the arm, with the way the hand is planned to go (path). Sending is best effort: a robot page that is not there changes nothing.
"""

from __future__ import annotations

import json
import urllib.request

import cv2
import numpy as np

import find

STUD = 0.008  # m between studs
PLATE, BRICK = 0.0032, 0.0096  # m, heights without the studs
# Lego's own colours, roughly as r1's camera sees them after find.even() (RGB 0..255)
COLOURS = {
    "red": (180, 30, 35), "orange": (220, 110, 30), "yellow": (230, 190, 40), "lime": (150, 190, 40),
    "green": (40, 130, 60), "dark green": (30, 80, 50), "blue": (30, 80, 170), "light blue": (90, 160, 210),
    "dark blue": (25, 40, 80), "purple": (110, 60, 140), "pink": (220, 130, 170), "brown": (100, 60, 35),
    "tan": (200, 175, 125), "white": (225, 225, 220), "light grey": (160, 162, 160),
    "dark grey": (90, 92, 92), "black": (30, 30, 32),
}


def colour_of(view, mask, lens: find.Lens, p) -> np.ndarray:
    """The piece's colour (RGB 0..1): the middle of what is not floor within its box, the box's
    inner part if nothing there is."""
    turn = np.arctan2(p.closing[0][1], p.closing[0][0])
    inner = [*p.at, p.sides[0] * 0.7, p.sides[1] * 0.7, turn, p.top]
    box = np.zeros(view.shape[:2], np.uint8)
    cv2.fillConvexPoly(box, np.round(find.box_seen(lens, inner)).astype(np.int32), 1)
    inside = box.astype(bool)
    pixels = view[inside & mask] if (inside & mask).sum() >= 12 else view[inside]
    if not len(pixels):
        return np.array([0.6, 0.6, 0.6])
    return np.median(pixels, 0)[::-1] / 255.0


def colour_name(rgb) -> str:
    """The nearest of Lego's colours, compared in Lab (closer to how far apart people see them)."""
    lab = lambda c: cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)  # noqa: E731
    seen = lab(np.clip(np.asarray(rgb) * 255, 0, 255))
    return min(COLOURS, key=lambda name: np.linalg.norm(lab(COLOURS[name]) - seen))


def kind(p) -> str:
    """"2x4 brick", "1x2 plate", or millimetres when it is not a whole number of studs."""
    studs = sorted(round(s / STUD) for s in p.sides)
    whole = all(n >= 1 and abs(s - n * STUD) < 0.0035 for s, n in zip(sorted(p.sides), studs, strict=True))
    shape = f"{studs[0]}x{studs[1]}" if whole else f"{min(p.sides) * 1000:.0f}x{max(p.sides) * 1000:.0f} mm"
    height = "plate" if p.top < (PLATE + BRICK) / 2 else "brick"
    return f"{shape} {height}"


def describe(pieces, view, mask, lens: find.Lens, whys: dict, chosen=None) -> list[dict]:
    """One entry for each piece: where it is (robot frame, the middle of its top), its size,
    turn and colour, a label, and what pick.py made of it."""
    out = []
    for k, p in enumerate(pieces):
        rgb = colour_of(view, mask, lens, p)
        name = f"{colour_name(rgb)} {kind(p)}"
        why = "TAKE" if p is chosen else whys.get(k, "")
        out.append({
            "at": [round(float(p.at[0]), 4), round(float(p.at[1]), 4), round(float(p.top), 4)],
            "size": [round(float(p.sides[0]), 4), round(float(p.sides[1]), 4), round(float(p.top), 4)],
            "yaw": round(float(np.arctan2(p.closing[0][1], p.closing[0][0])), 3),
            "colour": [round(float(v), 3) for v in rgb],
            "label": f"{k} {name}",
            "chosen": p is chosen,
            "why": why,
            "score": round(float(p.score), 2),
        })
    return out


def path(arm, plan: dict) -> list[dict]:
    """Where the middle between the finger tips goes in each stage of a plan (brick_test.plan_at),
    in the robot frame: [{"name": "hover", "points": [[x, y, z], ...]}, ...], from the stage's
    start through its points. Stages that only open or shut the hand are left out."""
    out, grip = [], 0.3
    for stage in plan.get("stages", []):
        points = stage.get("points")
        if not points:
            continue
        qs = [[*stage["start"][:5], points[0][5] if len(points[0]) > 5 else grip]] + [q for q in points]
        at = []
        for q in qs:
            q = [*q[:5], q[5] if len(q) > 5 and q[5] is not None else grip]
            grip = q[5]
            at.append([round(float(v), 4) for v in arm.middle(q)])
        out.append({"name": stage["name"], "points": at})
    return out


def send(url: str, objects: list[dict], note: str = "", source: str = "lego", paths=None) -> bool:
    """To the robot's page; False (and nothing else) if it could not be reached."""
    if not url:
        return False
    body = json.dumps({"source": source, "objects": objects, "note": note, "paths": paths or []}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False
