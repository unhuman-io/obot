"""Crops of the pieces in whole simulated scenes, as the wide camera sees them.

Renders the scene's "front" camera at 1280 x 720, finds each piece's visible pixels with
MuJoCo's segmentation rendering (a perfect detector, standing in for the real one), cuts a
square around each like crops.py's, and saves them in the same format.

With --random (training data) each scene gets its own floor, light and camera pose
(the mount and its calibration are not exact), loose or tight boxes and camera noise.
Without it the scene is as scene.py draws it: the test set.

    python see.py OUT.npz N_SCENES [SEED] [--random]
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import crops
import ldraw
import scene
from camera import H, W


def _floor(model, rng) -> None:
    """A random floor: plain, flecked (rubber mat) or streaky (wood, concrete)."""
    t = model.texture("grid").id
    n = model.tex_width[t] * model.tex_height[t]
    adr = model.tex_adr[t]
    kind = rng.integers(3)
    if kind == 0:
        base = np.array([rng.uniform(0.08, 0.35)] * 3)
    elif kind == 1:
        base = np.array([rng.uniform(0.45, 0.8)] * 3)
    else:
        base = np.array([rng.uniform(0.4, 0.75), rng.uniform(0.3, 0.55), rng.uniform(0.18, 0.35)])
    base = base * rng.uniform(0.92, 1.08, 3)
    px = np.tile(base, (n, 1))
    px *= 1 + rng.normal(0, rng.uniform(0.01, 0.08), (n, 1))  # grain
    flecks = rng.random(n) < rng.uniform(0, 0.04)
    px[flecks] *= rng.uniform(0.4, 1.8)
    model.tex_data[adr : adr + 3 * n] = (px.clip(0, 1) * 255).astype(np.uint8).ravel()
    model.mat_texrepeat[model.material("floor").id] = [rng.uniform(2, 12)] * 2


def _jitter_camera(model, rng) -> None:
    """The mount's angle and position are only roughly known: a few degrees, a few mm."""
    c = model.camera("front").id
    model.cam_pos[c] += rng.normal(0, 0.004, 3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    dq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, axis, np.radians(rng.uniform(0, 4)))
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, dq, model.cam_quat[c])
    model.cam_quat[c] = q


def scene_crops(seed: int, lib: ldraw.Library, rand: bool = False, min_px: int = 60):
    rng = np.random.default_rng(seed + 7_000_000)
    pile = int(rng.integers(0, 17)) if rand else 6
    opt = scene.Options(pieces=16, pile=pile, seed=seed, colours=crops.COLOURS)
    model, pieces = scene.build(opt, lib)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    if rand:
        _floor(model, rng)
        crops.light(model, rng)
        _jitter_camera(model, rng)
    data = mujoco.MjData(model)
    for n, q in scene.rest_pose(model).items():
        data.joint(n).qpos = q
        data.actuator(n).ctrl = q
    for _ in range(int(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    with mujoco.Renderer(model, H, W) as r:
        r.update_scene(data, camera="front")
        rgb = r.render()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera="front")
        seg = r.render()[..., 0]
    cam = model.camera("front").id
    f = (H / 2) / np.tan(np.radians(model.cam_fovy[cam]) / 2)
    cpos = data.cam_xpos[cam]
    img = Image.fromarray(rgb)
    out = []
    for p in pieces:
        if p.part not in crops.PARTS:
            continue
        g = model.body(p.body).geomadr[0]
        ys, xs = np.nonzero(seg == g)
        if len(xs) < min_px:
            continue
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        loose = rng.uniform(1.25, 2.1) if rand else 1.6
        side = max(xs.max() - xs.min(), ys.max() - ys.min()) * loose + 4
        if rand:  # a detector's box is not centred exactly
            cx, cy = cx + rng.normal(0, 0.06 * side), cy + rng.normal(0, 0.06 * side)
        dist = np.linalg.norm(data.geom_xpos[g] - cpos)
        crop_m = side * dist / f
        box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
        c = img.crop(box).resize((crops.SIZE, crops.SIZE), Image.BILINEAR)
        a = crops.augment(c, rng) if rand else np.asarray(c)
        out.append((a, crops.PARTS.index(p.part), crops.COLOURS.index(p.colour), crop_m, len(xs)))
    return out, rgb


def make(seeds, rand: bool):
    lib = ldraw.Library()
    rows, first = [], None
    for s in seeds:
        got, rgb = scene_crops(s, lib, rand)
        rows += got
        first = rgb if first is None else first
    return rows, first


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rand = "--random" in sys.argv
    dst, n = Path(args[0]), int(args[1])
    seed = int(args[2]) if len(args) > 2 else 1000
    # MuJoCo models and GL contexts built over and over grow a process's memory, and WSL has
    # 11 GB: a fresh worker for every 40 scenes, 8 at a time.
    chunks = [list(range(s, min(s + 40, seed + n))) for s in range(seed, seed + n, 40)]
    with ProcessPoolExecutor(8, max_tasks_per_child=1) as ex:
        parts = list(ex.map(make, chunks, [rand] * len(chunks)))
    rows = [r for p in parts for r in p[0]]
    Image.fromarray(parts[0][1]).save(dst.with_name(dst.stem + "_scene.png"))
    imgs = np.stack([r[0] for r in rows])
    np.savez_compressed(dst, images=imgs, part=np.array([r[1] for r in rows], np.int16), colour=np.array([r[2] for r in rows], np.int16),
                        crop_m=np.array([r[3] for r in rows], np.float32), pixels=np.array([r[4] for r in rows]),
                        parts=np.array(crops.PARTS), colours=np.array(crops.COLOURS))
    sheet = np.concatenate([np.concatenate(list(imgs[k * 12 : k * 12 + 12]), 1) for k in range(min(8, len(imgs) // 12))], 0)
    Image.fromarray(sheet).save(dst.with_suffix(".png"))
    print(f"{len(rows)} visible pieces from {n} scenes -> {dst}")
