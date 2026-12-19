"""Finds the Lego in r1's real wide picture, and which of it the gripper could take.

The detector (detect_net.py) learned on the simulator's pictures, taken with a plain lens. The
real picture is put into that form first: seen from the same place with the simulator's lens,
and the lens's colour shading (pink edges, a green middle) taken out of it. So far that is all
it took: nothing was trained on real pictures.

The detector says where pieces are, how high and which way to grip. What is not floor, by its
colour, then gives each piece's outline, and whether there is free floor where the two fingers
would come down. No motion here: brick_test.py plans, arm_run.py moves.

    python find.py "FRONT*.jpg" OUT.jpg [DETECT_NET.pt]      # several pictures of the same are averaged
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

import real  # (before camera: it says which shape r1's picture has)
from camera import F_FRONT
from camera import H as SIM_H

W, H = real.W, real.H
assert SIM_H == H, "camera.py was imported before real.py"
FLOOR = 125.0  # the floor's grey level once the shading is out
FINGER = (0.013, 0.010)  # m, what a finger takes of the floor: across, and along the closing direction
OPEN, OPEN_LEAST = 0.012, 0.026  # m, the fingers open this much wider than the piece, and at least so far
FITS = float(os.environ.get("LEGO_FITS", 0.78))  # a box that covers less of what is seen than this says little about where to grip
TRUST = float(os.environ.get("LEGO_TRUST", 2.0))  # detector score from which a piece without a clear outline is tried
MARGIN = 0.003  # m, how far in from its place a finger may come down


class Lens:
    """Pixels of the real picture and of the same view through the simulator's lens."""

    def __init__(self, cam: real.Camera):
        self.cam = cam
        x, y = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        self.map = self.to_real(np.stack([x, y], -1).reshape(-1, 2)).reshape(H, W, 2).astype(np.float32) - 0.5

    def to_real(self, px) -> np.ndarray:
        px = np.atleast_2d(np.asarray(px, float))
        u, v = (px[:, 0] - W / 2) / F_FRONT, (px[:, 1] - H / 2) / F_FRONT
        r = np.hypot(u, v)
        t = np.arctan(r)
        g = self.cam.f * (t + self.cam.k1 * t**3 + self.cam.k2 * t**5) / np.maximum(r, 1e-9)
        return np.column_stack([self.cam.cx + u * g, self.cam.cy + v * g])

    def project(self, p) -> np.ndarray:
        """World points to pixels of the simulator's view."""
        c = (np.atleast_2d(p) - self.cam.pos) @ self.cam.rot
        return np.column_stack([W / 2 + F_FRONT * c[:, 0] / c[:, 2], H / 2 + F_FRONT * c[:, 1] / c[:, 2]])

    def on_plane(self, px, z=0.0) -> np.ndarray:
        return self.cam.on_plane(self.to_real(px), z)

    def view(self, bgr) -> np.ndarray:
        return cv2.remap(bgr, self.map[..., 0], self.map[..., 1], cv2.INTER_LINEAR)


def _terms(x, y):
    r = x * x + y * y
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3, r * r], -1)


def even(bgr) -> np.ndarray:
    """The picture with the floor an even grey: its shading, a smooth function fitted to the
    commonest colour around each place, divided out."""
    small = cv2.GaussianBlur(bgr, (0, 0), 4)[::8, ::8].astype(float) + 1
    h, w = small.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    a, level = _terms(x / w - 0.5, y / h - 0.5).reshape(h * w, -1), np.log(small).reshape(-1, 3)
    ok = np.ones(len(a), bool)
    for _ in range(12):
        c = np.linalg.lstsq(a[ok], level[ok], rcond=None)[0]
        off = np.abs(level - a @ c).max(1)
        ok = off < max(0.12, np.quantile(off, 0.5))
    y, x = np.mgrid[0:bgr.shape[0], 0:bgr.shape[1]]
    return np.clip(bgr / np.maximum(np.exp(_terms(x / bgr.shape[1] - 0.5, y / bgr.shape[0] - 0.5) @ c), 8) * FLOOR, 0, 255).astype(np.uint8)


def not_floor(view) -> np.ndarray:
    """Mask of what is not the floor: coloured, dark or bright, and bigger than the floor's own flecks."""
    lab = cv2.cvtColor(cv2.GaussianBlur(view, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(float)
    mid = np.median(lab.reshape(-1, 3), 0)
    off = np.sqrt((((lab - mid) / [42, 9, 9]) ** 2).sum(-1))
    m = cv2.morphologyEx((off > 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats(m)
    m = np.r_[False, stats[1:, cv2.CC_STAT_AREA] > 150][label]
    # floor-coloured places inside something (a clear or grey piece) are not floor
    _, label, stats, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    return m | np.r_[False, stats[1:, cv2.CC_STAT_AREA] < 1500][label]


def moved(before, now, lens: Lens):
    """How floor points of the picture `before` are to be turned and shifted to be where they are in
    `now` (robot frame: the base has moved the other way): a 2 x 3 matrix, and how many of the
    floor's flecks say so. None if too few do."""
    sift = cv2.SIFT_create(6000, contrastThreshold=0.02)
    seen = []
    for bgr in (before, now):
        view = even(bgr)
        k, d = sift.detectAndCompute(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), None)
        px = np.array([q.pt for q in k]) + 0.5
        p = lens.cam.on_plane(px, 0.0)[:, :2]
        ok = (np.linalg.norm(p - lens.cam.pos[:2], axis=1) < 0.7) & (lens.cam.ray(px)[:, 2] < -0.1)
        seen.append((p[ok], d[ok]))
    (pa, da), (pb, db) = seen
    pairs = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
    if len(pairs) < 20:
        return None
    a, b = pa[[m.queryIdx for m in pairs]], pb[[m.trainIdx for m in pairs]]
    m, good = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=0.004, maxIters=5000)
    if m is None or good.sum() < 20 or abs(np.hypot(m[0, 0], m[1, 0]) - 1) > 0.02:
        return None
    good = good.ravel().astype(bool)
    ca, cb = a[good].mean(0), b[good].mean(0)  # the same without a change of size
    u, _, vt = np.linalg.svd((a[good] - ca).T @ (b[good] - cb))
    r = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return np.column_stack([r, cb - r @ ca]), int(good.sum())


@dataclass
class Piece:
    at: np.ndarray  # x, y, m
    top: float
    score: float
    sides: tuple  # m: along closing[0] and closing[1]
    closing: list  # two unit vectors (x, y)
    alone: bool  # its outline is its own; otherwise at and sides are the detector's
    free: list = field(default_factory=list)  # for each closing direction: part of the fingers' places that is floor
    px: tuple = (0, 0)
    fits: float = 0.0  # how well its box covers what is seen of it

    def ways(self) -> list[int]:
        """Which of its two sides the fingers could close across, the narrower first. About as wide
        as deep, the one that is sideways in the picture first: there the camera sees how the
        fingers stand to it; how far away they are it tells only roughly."""
        # (a grey piece on the grey floor has no outline: with LEGO_TRUST the detector's own box will do
        # when it is that sure of the piece, at the price of some tries that miss)
        known = self.alone or self.score >= TRUST
        ways = [i for i in (0, 1) if known and self.free[i] > 0.95 and 0.004 < self.sides[i] < 0.034]
        if abs(self.sides[0] - self.sides[1]) < 0.005:
            away = self.at - np.array(real.CAMERA["pos"][:2])
            ways.sort(key=lambda i: abs(self.closing[i] @ away))
        return ways


def _grown(mask, size) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)


def box_seen(lens: Lens, b) -> np.ndarray:
    """The outline in the picture of a box on the floor: b = x, y (m), two sides (m), turn (rad), height (m)."""
    c, s = np.cos(b[4]), np.sin(b[4])
    u, v = np.array([c, s]) * b[2] / 2, np.array([-s, c]) * b[3] / 2
    p = [[*(np.asarray(b[:2]) + i * u + j * v), z] for z in (0, b[5]) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return cv2.convexHull(lens.project(p).astype(np.float32))[:, 0]


def outline(lens: Lens, mask, px, top, longest):
    """Middle, sides, directions and height of the thing at px, on the floor, how well that fits (0 to 1) and its mask: the box whose
    outline covers what is seen of it best (its near side is seen as well as its top, so the
    picture alone makes it too long toward the camera). None if it is bigger than one piece."""
    _, label = cv2.connectedComponents(mask.astype(np.uint8))
    x, y = np.clip(np.round(px).astype(int), 0, [W - 1, H - 1])
    near = label[max(0, y - 6):y + 14, max(0, x - 8):x + 9]
    ids = near[near > 0]
    if not len(ids):
        return None
    k = np.bincount(ids).argmax()
    ys, xs = np.nonzero(label == k)
    if xs.min() < 2 or ys.min() < 2 or xs.max() > W - 3 or ys.max() > H - 3:
        return None
    edge = cv2.findContours((label == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    p = lens.on_plane(max(edge, key=len)[:, 0], top / 2)[:, :2]
    (cx, cy), (w, h), turn = cv2.minAreaRect((p * 1000).astype(np.float32))
    if max(w, h) > 1000 * max(0.070, 1.8 * longest):
        return None
    pad = 25
    x0, y0 = xs.min() - pad, ys.min() - pad
    seen = np.zeros((ys.max() - y0 + pad, xs.max() - x0 + pad), np.uint8)
    seen[ys - y0, xs - x0] = 1
    area = int(seen.sum())

    def miss(b):
        if min(b[2], b[3]) < 0.002 or not 0.001 < b[5] < 0.05:
            return 2.0
        own = np.zeros_like(seen)
        cv2.fillConvexPoly(own, np.round((box_seen(lens, b) - [x0, y0]) * 16).astype(np.int32), 1, shift=4)
        both = int((own & seen).sum())
        # (the detector knows about how high Lego is: that decides where the outline does not)
        return 1 - both / (area + int(own.sum()) - both) + 0.1 * abs(b[5] - top) / 0.010

    best = None
    for t0 in np.radians(turn) + np.array([0, np.pi / 6, np.pi / 3]):
        for shrink in (1.0, 0.6):
            b0 = np.array([cx / 1000, cy / 1000, max(w, 6) / 1000 * shrink, max(h, 6) / 1000 * shrink, t0, top])
            steps = np.vstack([b0, b0 + np.diag([0.005, 0.005, 0.006, 0.006, 0.3, 0.004])])
            o = minimize(miss, b0, method="Nelder-Mead", options=dict(initial_simplex=steps, maxiter=500, xatol=1e-4, fatol=1e-4))
            if best is None or o.fun < best.fun:
                best = o
    b = best.x.copy()
    c, s = np.cos(b[4]), np.sin(b[4])
    a, d = np.array([c, s]), np.array([-s, c])
    if b[2] > b[3]:
        a, d, b[2], b[3] = d, a, b[3], b[2]
    if max(b[2:4]) > max(0.060, 1.6 * longest):
        return None
    return b[:2], (float(b[2]), float(b[3])), [a, d], float(b[5]), 1 - miss(best.x), label == k


def fingers(at, closing, side):
    """Places on the floor the two fingers come down on, as points."""
    across = np.array([-closing[1], closing[0]])
    inner = max(side + OPEN, OPEN_LEAST) / 2  # (what is nearer than that is gripped along with it)
    u, v = np.meshgrid(np.linspace(inner - MARGIN, inner + FINGER[1], 7), np.linspace(-FINGER[0] / 2, FINGER[0] / 2, 5))
    out = []
    for s in (-1, 1):
        for a, b in zip(u.ravel(), v.ravel(), strict=True):
            out.append(at + s * closing * a + across * b)
    return np.array(out)


def find(bgr, detector, lens: Lens, least: float = 0.3):
    view = lens.view(even(bgr))
    mask = not_floor(view)
    got, _ = detector(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), thresh=least)
    out = []
    for x, y, score, angle, narrow, long_, top in got:
        top = float(np.clip(top, 0.003, 0.03))
        c = np.array([np.cos(angle), np.sin(angle)])
        p = Piece(lens.on_plane([(x, y)], top)[0][:2], top, score, (narrow, long_), [c, np.array([-c[1], c[0]])], False, px=(x, y))
        own = outline(lens, mask, (x, y), top, long_)
        in_front = behind = mask
        if own is not None:
            p.at, p.sides, p.closing, p.top, p.fits, itself = own
            p.alone = p.fits > FITS
            # Behind it all that is seen of it hides floor, which is not something in the way. In
            # front of it nothing is hidden: there only its box is let off, not what sticks out of it.
            box = np.zeros((H, W), np.uint8)
            turn = np.arctan2(p.closing[0][1], p.closing[0][0])
            cv2.fillConvexPoly(box, np.round(box_seen(lens, [*p.at, *p.sides, turn, p.top])).astype(np.int32), 1)
            in_front, behind = mask & ~_grown(box, 7), mask & ~_grown(itself, 5)
        in_front, behind = _grown(in_front, 9), _grown(behind, 9)  # keep a little off the rest
        if any(np.linalg.norm(p.at - q.at) < 0.010 for q in out):
            continue  # the same thing twice
        for c, side in zip(p.closing, p.sides, strict=True):
            free = []
            for f in np.split(fingers(p.at, c, side), 2):
                q = np.round(lens.project(np.column_stack([f, np.zeros(len(f))]))).astype(int)
                inside = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
                far = np.linalg.norm(f.mean(0) - lens.cam.pos[:2]) > np.linalg.norm(p.at - lens.cam.pos[:2])
                taken = behind if far else in_front
                free.append(np.mean([i and not taken[v, u] for (u, v), i in zip(q, inside, strict=True)]))
            p.free.append(float(min(free)))
        out.append(p)
    return out, view, mask


def draw(view, mask, lens: Lens, pieces, path) -> None:
    im = view.copy()
    im[mask] = (im[mask] * 0.7 + np.array([80, 0, 80]) * 0.3).astype(np.uint8)
    for k, p in enumerate(pieces):
        turn = np.arctan2(p.closing[0][1], p.closing[0][0])
        box = box_seen(lens, [*p.at, *p.sides, turn, p.top])
        good = p.ways()
        cv2.polylines(im, [np.round(box).astype(int)], True, (0, 255, 0) if good else (0, 140, 255), 2)
        for i in good[:1]:
            f = fingers(p.at, p.closing[i], p.sides[i])
            for q in np.round(lens.project(np.column_stack([f, np.zeros(len(f))]))).astype(int):
                cv2.circle(im, tuple(int(v) for v in q), 1, (0, 255, 255), -1)
        cv2.putText(im, str(k), tuple(int(v) for v in lens.project([[*p.at, p.top]])[0]), 0, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(path), im)


def load(pattern: str) -> np.ndarray:
    files = sorted(glob.glob(os.path.expanduser(pattern)))
    if not files:
        raise SystemExit(f"no picture {pattern}")
    return np.mean([cv2.imread(f).astype(float) for f in files], 0).astype(np.uint8)


if __name__ == "__main__":
    from detect_net import Detector

    net = sys.argv[3] if len(sys.argv) > 3 else Path.home() / "obot-data/lego/detect3/detect_net.pt"
    lens = Lens(real.camera())
    pieces, view, mask = find(load(sys.argv[1]), Detector(net, "cpu"), lens)
    for k, p in enumerate(pieces):
        far = np.linalg.norm(p.at - real.SHOULDER)
        print(f"{k:2d} x {p.at[0]:.3f} y {p.at[1]:+.3f}  {p.sides[0] * 1000:4.1f} x {p.sides[1] * 1000:4.1f} mm, top {p.top * 1000:4.1f}, "
              f"score {p.score:.2f}, {'alone' if p.alone else 'not clear'} (box fits {p.fits:.2f}), {far * 1000:.0f} mm from the shoulder, fingers free {p.free[0]:.2f} {p.free[1]:.2f}")
    draw(view, mask, lens, pieces, sys.argv[2])
