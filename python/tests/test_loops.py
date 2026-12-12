"""Closing loops: a base that drives round a room twice on wheels that misjudge its turns
comes back to where the camera says it was."""

import math

import numpy as np
import pytest

from obot import world
from obot.loops import Loops
from obot.posegraph import compose, relative

# A room 7 x 5 m with things standing in it: (x0, y0, x1, y1) segments of upright surface.
ROOM = [(0, 0, 7, 0), (7, 0, 7, 5), (7, 5, 0, 5), (0, 5, 0, 0),
        (2.0, 1.8, 3.0, 1.8), (3.0, 1.8, 3.0, 3.0), (3.0, 3.0, 2.0, 3.0), (2.0, 3.0, 2.0, 1.8),
        (4.6, 1.0, 5.2, 1.6), (5.2, 1.6, 4.6, 2.2), (4.6, 2.2, 4.0, 1.6), (4.0, 1.6, 4.6, 1.0),
        (5.5, 3.6, 6.3, 3.6), (1.0, 4.0, 1.0, 4.6), (0.6, 0.8, 1.2, 0.8)]


FOV = math.radians(87)


def scan_at(pose, fov=FOV, reach=2.5, step=0.01):
    """What a depth camera at the base's middle sees: the nearest surface in each direction,
    as world.scan_surfaces gives it (base frame)."""
    x, y, t = pose
    hits = []
    for a in np.arange(-fov / 2, fov / 2, step):
        dx, dy = math.cos(t + a), math.sin(t + a)
        best = reach
        for x0, y0, x1, y1 in ROOM:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-9:
                continue
            r = ((x0 - x) * ey - (y0 - y) * ex) / den
            u = ((x0 - x) * dy - (y0 - y) * dx) / den
            if 0 < r < best and 0 <= u <= 1:
                best = r
        if best < reach:
            hits.append((best * math.cos(a), best * math.sin(a)))
    return world.scan_surfaces(np.array(hits) if hits else np.empty((0, 2)))


def loop_path():
    """Twice round the boxes in the middle, in steps of 5 cm and 5 degrees."""
    corners = [(1.2, 1.2), (6.0, 0.6), (6.3, 4.3), (1.6, 4.2)]
    poses = [(1.2, 1.2, 0.0)]
    for _ in range(2):
        for cx, cy in corners[1:] + corners[:1]:
            x, y, t = poses[-1]
            want = math.atan2(cy - y, cx - x)
            while abs(left := world.wrap_angle(want - poses[-1][2])) > math.radians(5):
                poses.append(compose(poses[-1], (0.0, 0.0, math.copysign(math.radians(5), left))))
            poses.append((poses[-1][0], poses[-1][1], want))
            while math.hypot(cx - poses[-1][0], cy - poses[-1][1]) > 0.05:
                poses.append(compose(poses[-1], (0.05, 0.0, 0.0)))
    return poses


def test_driving_round_twice_the_loops_take_out_the_drift():
    true = loop_path()
    # the wheels: each turn read 3 % short, each step 1 % long
    odo = [true[0]]
    for a, b in zip(true, true[1:], strict=False):
        dx, dy, dyaw = relative(a, b)
        odo.append(compose(odo[-1], (dx * 1.01, dy * 1.01, dyaw * 0.97)))
    loops = Loops()
    for k, (o, t) in enumerate(zip(odo, true, strict=True)):
        if loops.wants(o):
            loops.offer(o, odo[0], *scan_at(t))
        if k % 20 == 0:
            loops.work()
    loops.work()
    end_wheels = math.hypot(odo[-1][0] - true[-1][0], odo[-1][1] - true[-1][1])
    here = compose(loops.correction(), odo[-1])
    end_loops = math.hypot(here[0] - true[-1][0], here[1] - true[-1][1])
    turn_wheels = abs(world.wrap_angle(odo[-1][2] - true[-1][2]))
    turn_loops = abs(world.wrap_angle(here[2] - true[-1][2]))
    assert loops.loops > 0 and loops.version > 0, loops.describe()
    assert end_wheels > 0.3                                       # (the wheels alone are well off)
    assert end_loops < 0.3 * end_wheels and turn_loops < 0.3 * turn_wheels, (end_wheels, end_loops, turn_loops)


def test_keyframes_are_kept_only_as_the_base_moves_on():
    loops = Loops()
    scan = scan_at((1.2, 1.2, 0.0))
    assert loops.offer((0, 0, 0), (0, 0, 0), *scan)
    assert not loops.offer((0.05, 0, 0), (0, 0, 0), *scan)       # (too near the last)
    assert loops.offer((0.2, 0, 0), (0, 0, 0), *scan)
    assert loops.offer((0.2, 0, math.radians(12)), (0, 0, 0), *scan)
    assert len(loops) == 3 and loops.correction() == pytest.approx((0.0, 0.0, 0.0))
    assert not loops.work()                                       # (nothing to close a loop with)
