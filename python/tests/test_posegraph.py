"""The pose graph: poses made to agree with the wheels and with the camera's loop closures."""

import math

import numpy as np
import pytest

from obot.posegraph import Edge, compose, info, optimize, relative


def square_loop(sides=4, steps=10, step=0.25):
    """The true poses of a base driving round a square, back to where it began."""
    poses = [(0.0, 0.0, 0.0)]
    for _ in range(sides):
        for _ in range(steps):
            poses.append(compose(poses[-1], (step, 0.0, 0.0)))
        poses.append(compose(poses[-1], (0.0, 0.0, math.pi / 2)))
    return poses


def wheels(true, turn_error=0.01, seed=0):
    """What wheels whose turns read 1 % short, with a little noise, say of each step."""
    rng = np.random.default_rng(seed)
    out = []
    for a, b in zip(true, true[1:], strict=False):
        dx, dy, dyaw = relative(a, b)
        out.append((dx + rng.normal(0, 0.002), dy + rng.normal(0, 0.002), dyaw * (1 - turn_error)))
    return out


def chain(steps):
    poses = [(0.0, 0.0, 0.0)]
    for d in steps:
        poses.append(compose(poses[-1], d))
    return poses


def test_relative_and_compose_undo_each_other():
    a, b = (1.0, 2.0, 0.7), (-0.5, 3.0, -2.9)
    assert compose(a, relative(a, b)) == pytest.approx(b)


def test_a_loop_closure_takes_out_what_the_wheels_got_wrong():
    true = square_loop()
    odo = wheels(true)
    guess = chain(odo)
    end_off = math.hypot(guess[-1][0] - true[-1][0], guess[-1][1] - true[-1][1])
    assert end_off > 0.05                                        # (the wheels alone end up off)
    edges = [Edge(i, i + 1, d, info(0.01, 0.02)) for i, d in enumerate(odo)]
    # The camera sees that the last pose is where the first was (to a centimetre and half a degree).
    edges.append(Edge(0, len(true) - 1, relative(true[0], true[-1]), info(0.01, 0.01), robust=True))
    poses, report = optimize(guess, edges)
    assert report["cost"][1] < report["cost"][0]
    worst = max(math.hypot(p[0] - t[0], p[1] - t[1]) for p, t in zip(poses, true, strict=True))
    assert worst < 0.3 * end_off and report["loops"] == 1


def test_a_wrong_loop_closure_counts_for_little():
    true = square_loop()
    odo = wheels(true, turn_error=0.0)
    guess = chain(odo)
    edges = [Edge(i, i + 1, d, info(0.01, 0.02)) for i, d in enumerate(odo)]
    # a match that went wrong: says pose 20 is where pose 5 was, which it is not by far
    edges.append(Edge(5, 20, (0.0, 0.0, 0.0), info(0.01, 0.01), robust=True))
    poses, report = optimize(guess, edges)
    worst = max(math.hypot(p[0] - t[0], p[1] - t[1]) for p, t in zip(poses, true, strict=True))
    assert worst < 0.15 and report["loops"] == 0
