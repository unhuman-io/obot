"""Where the base has been, made to agree with everything known about it: a pose graph.

The poses are the base's (x, y, yaw) at moments a little apart (keyframes). Between two of
them, something says how the second lies from the first: the wheels, between one keyframe
and the next; the depth camera, wherever two keyframes' views can be laid over each other,
which is also how a loop is closed, when the base comes back to where it has been. Each of
these is a constraint with how much it is to be believed (its information, the inverse of
its covariance), and `optimize` finds the poses that disagree least with all of them,
weighted so: least squares, by Gauss-Newton.

A constraint from a wrong match would pull the whole graph out of shape, so those that may
be wrong (`robust`) count for less the more they disagree with the rest (a Cauchy weight):
one that does not fit at all ends up counting for almost nothing.

Small graphs (a few hundred poses: an hour of driving at a keyframe every 15 cm) are solved
densely with numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def relative(a, b) -> tuple[float, float, float]:
    """How pose b lies seen from pose a: (dx, dy) in a's frame, and the turn."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2]))


def compose(a, d) -> tuple[float, float, float]:
    """Pose a, then d in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], wrap(a[2] + d[2]))


@dataclass
class Edge:
    i: int
    j: int
    z: tuple[float, float, float]  # pose j seen from pose i
    info: np.ndarray  # 3 x 3
    robust: bool = False  # may be wrong: counts for less the more it disagrees
    weight: float = field(default=1.0, compare=False)  # the robust weight it had in the last round


def info(sigma_xy: float, sigma_yaw: float) -> np.ndarray:
    return np.diag([1 / sigma_xy ** 2, 1 / sigma_xy ** 2, 1 / sigma_yaw ** 2])


def _error(xi, xj, z):
    """The edge's error at poses xi, xj, and its derivatives by xi and by xj (3 x 3 each)."""
    ci, si = math.cos(xi[2]), math.sin(xi[2])
    cz, sz = math.cos(z[2]), math.sin(z[2])
    dx, dy = xj[0] - xi[0], xj[1] - xi[1]
    # the translation of j in i's frame, then in z's
    tx, ty = ci * dx + si * dy, -si * dx + ci * dy
    ex, ey = cz * (tx - z[0]) + sz * (ty - z[1]), -sz * (tx - z[0]) + cz * (ty - z[1])
    e = np.array([ex, ey, wrap(xj[2] - xi[2] - z[2])])
    # d(t)/d(xi): -R_i^T for the position, and the derivative of R_i^T by the yaw
    dt_dyaw = np.array([-si * dx + ci * dy, -ci * dx - si * dy])
    rz = np.array([[cz, sz], [-sz, cz]])
    ri = np.array([[ci, si], [-si, ci]])
    a = np.zeros((3, 3))
    b = np.zeros((3, 3))
    a[:2, :2] = -rz @ ri
    a[:2, 2] = rz @ dt_dyaw
    a[2, 2] = -1.0
    b[:2, :2] = rz @ ri
    b[2, 2] = 1.0
    return e, a, b


def optimize(poses: list, edges: list[Edge], fixed: int | list[int] = 0, rounds: int = 20, cauchy: float = 1.0,
             tolerance: float = 1e-6) -> tuple[list[tuple[float, float, float]], dict]:
    """The poses (x, y, yaw each) that disagree least with the edges, starting from `poses`;
    pose `fixed` (or the poses, if a list) stays where it is. `cauchy`: the size of a robust edge's error (in units of
    its own uncertainty) beyond which it counts for less and less.
    Returns (poses, {"rounds", "cost" before and after, "loops" robust edges kept})."""
    x = np.array(poses, np.float64).reshape(-1, 3).copy()
    n = len(x)

    def cost_of(x):
        total = 0.0
        for e in edges:
            r, _, _ = _error(x[e.i], x[e.j], e.z)
            chi = float(r @ e.info @ r)
            total += cauchy ** 2 * math.log1p(chi / cauchy ** 2) if e.robust else chi
        return total

    before = cost_of(x)
    done = 0
    while done < rounds:
        done += 1
        h = np.zeros((3 * n, 3 * n))
        g = np.zeros(3 * n)
        for e in edges:
            r, a, b = _error(x[e.i], x[e.j], e.z)
            w = e.info
            if e.robust:
                chi = float(r @ e.info @ r)
                e.weight = 1.0 / (1.0 + chi / cauchy ** 2)
                w = w * e.weight
            si, sj = slice(3 * e.i, 3 * e.i + 3), slice(3 * e.j, 3 * e.j + 3)
            h[si, si] += a.T @ w @ a
            h[si, sj] += a.T @ w @ b
            h[sj, si] += b.T @ w @ a
            h[sj, sj] += b.T @ w @ b
            g[si] += a.T @ w @ r
            g[sj] += b.T @ w @ r
        for f in [fixed] if isinstance(fixed, int) else fixed:
            k = slice(3 * f, 3 * f + 3)
            h[k, k] += np.eye(3) * 1e9
        h += np.eye(3 * n) * 1e-9
        step = -np.linalg.solve(h, g)
        x += step.reshape(-1, 3)
        x[:, 2] = np.arctan2(np.sin(x[:, 2]), np.cos(x[:, 2]))
        if np.abs(step).max() < tolerance:
            break
    after = cost_of(x)
    kept = sum(1 for e in edges if e.robust and e.weight > 0.5)
    return [tuple(map(float, p)) for p in x], {"rounds": done, "cost": (before, after), "loops": kept}
