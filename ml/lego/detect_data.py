"""Training pictures for the detector (detect_net.py): the wide camera's view of scenes with
the arm in and out of the picture, and where every piece and the jaw tips are in them.

Each scene (random floor, light, camera pose within the mount's tolerance, 4 to 20 pieces,
some heaped) is settled with the arm folded, then pictured four times: once with the arm at
rest and three times with the gripper pointing down somewhere over the floor, open or
closed, from just above the pieces to 10 cm up, as it is when picking.

Pictures are rendered at 1280 x 720, shrunk to 640 x 360 (as the robot would to run the
network) and saved as JPEG. Labels, in 640 x 360 pixels:

- per visible piece: the pixel of the middle of its top, its top's height, the direction
  the jaws should close across it (the narrow way) and its width that way and the other,
  how many pixels of it show, part and colour;
- per picture: the camera's true pose and the pixel of the point between the jaw tips
  (the gripper_frame site), which is in the picture in the three with the arm out.

    WORKERS=8 python detect_data.py OUT_DIR N_SCENES SEED
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import crops
import expert
import ldraw
import scene
import see
from camera import Camera, H, W

FRAMES = 4
MIN_PX = 12  # full-resolution pixels: fewer and a piece is not labelled at all


def piece_box(model, data, body: str):
    """(centre xy, top, closing angle, narrow width, long width) of a piece, as expert.plan_grasp sees it."""
    g = model.body(body).geomadr[0]
    r = data.geom_xmat[g].reshape(3, 3)
    c_local, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
    centre = data.geom_xpos[g] + r @ c_local
    k = int(np.argmax(np.abs(r[2, :])))
    a, b = sorted((i for i in range(3) if i != k), key=lambda i: half[i])
    widths = []
    for i in (a, b):
        c = r[:, i].copy()
        c[2] = 0
        c /= max(np.linalg.norm(c), 1e-9)
        widths.append((c, 2 * float(np.abs(c @ r) @ half)))
    (closing, narrow), (_, long_) = widths
    if narrow > long_:  # a tilted piece can be wider across its narrow side
        narrow, long_ = long_, narrow
        closing = widths[1][0]
    top = centre[2] + np.abs(r[2, :]) @ half
    return centre[:2], float(top), float(np.arctan2(closing[1], closing[0]) % np.pi), narrow, long_


def arm_pose(arm: expert.Arm, pieces, cam: Camera, rng):
    """A random pose with the gripper pointing down over the floor, the point between its tips
    in the picture, touching nothing."""
    m, d = arm.m, arm.d
    for _ in range(40):
        if rng.random() < 0.6:
            p = pieces[rng.integers(len(pieces))].body
            xy = d.body(p).xpos[:2] + rng.normal(0, 0.01, 2)
            z = d.body(p).xpos[2] + rng.uniform(0.005, 0.07)
        else:
            xy = cam.on_plane(rng.uniform([0, 0], [W, H]), 0.0)[:2]
            z = rng.uniform(0.008, 0.08)
        site = np.array([*xy, z])
        u, v = cam.project(site)
        if not (0 <= u < W and 0 <= v < H) or not 0.08 < np.linalg.norm(xy - scene.SHOULDER_XY) < 0.27:
            continue
        yaw = rng.uniform(-np.pi, np.pi)
        tilt = rng.normal(0, 0.08, 2)
        zax = np.array([tilt[0], tilt[1], -1.0])
        x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        q, e = expert.solve(arm, site, x - (x @ zax) / (zax @ zax) * zax, zax)
        if e > 0.003:
            continue
        q[5] = rng.uniform(expert.CLOSED, 0.7)
        d.qpos[arm.qadr] = q
        mujoco.mj_forward(m, d)
        if any(c.dist < 0 and (m.geom_bodyid[c.geom1] in arm.arm_bodies) != (m.geom_bodyid[c.geom2] in arm.arm_bodies)
               for c in d.contact[: d.ncon]):
            continue
        return True
    return False


def make_scene(seed: int, lib: ldraw.Library, out: Path, rand: bool = True):
    rng = np.random.default_rng(seed + 9_000_000)
    n = int(rng.integers(4, 21))
    opt = scene.Options(pieces=n, pile=int(rng.integers(0, n + 1)), seed=seed, colours=crops.COLOURS)
    model, pieces = scene.build(opt, lib)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    if rand:
        see._floor(model, rng)
        crops.light(model, rng)
        see._jitter_camera(model, rng)
    data = mujoco.MjData(model)
    for name, q in scene.rest_pose(model).items():
        data.joint(name).qpos = q
        data.actuator(name).ctrl = q
    arm = expert.Arm(model, data)
    arm.step(int(1.5 / model.opt.timestep))
    settled = data.qpos.copy()
    rows, jaws = [], []
    with mujoco.Renderer(model, H, W) as r:
        for k in range(FRAMES):
            data.qpos[:] = settled
            mujoco.mj_forward(model, data)
            if k > 0 and not arm_pose(arm, pieces, Camera.of(model, data), rng):
                continue
            r.disable_segmentation_rendering()
            r.update_scene(data, camera="front")
            rgb = r.render()
            r.enable_segmentation_rendering()
            r.update_scene(data, camera="front")
            seg = r.render()[..., 0]
            cam = Camera.of(model, data)
            frame = len(jaws)
            img = Image.fromarray(rgb).resize((W // 2, H // 2), Image.BOX)
            Image.fromarray(crops.augment(img, rng) if rand else np.asarray(img)).save(out / f"{seed}_{frame}.jpg", quality=92)
            jaws.append([seed, frame, *(cam.project(data.site_xpos[arm.site]) / 2), *data.site_xpos[arm.site], *cam.pos, *cam.rot.flatten()])
            for i, p in enumerate(pieces):
                g = model.body(p.body).geomadr[0]
                px = int((seg == g).sum())
                if px < MIN_PX:
                    continue
                xy, top, ang, narrow, long_ = piece_box(model, data, p.body)
                u, v = cam.project([*xy, top]) / 2
                part = crops.PARTS.index(p.part) if p.part in crops.PARTS else -1
                rows.append([seed, frame, u, v, top, ang, narrow, long_, px, part, crops.COLOURS.index(p.colour), i, *xy])
    return rows, jaws


def make(seeds, out: Path):
    lib = ldraw.Library()
    rows, jaws = [], []
    for s in seeds:
        a, b = make_scene(s, lib, out)
        rows += a
        jaws += b
    return rows, jaws


PIECE_COLS = ["seed", "frame", "u", "v", "top", "angle", "narrow", "long", "pixels", "part", "colour", "index", "x", "y"]
JAW_COLS = ["seed", "frame", "u", "v", "x", "y", "z", "cam_x", "cam_y", "cam_z", *[f"cam_r{i}{j}" for i in range(3) for j in range(3)]]

if __name__ == "__main__":
    dst, n, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    (dst / "img").mkdir(parents=True, exist_ok=True)
    # a fresh worker for every 20 scenes: MuJoCo models and GL contexts built over and over
    # grow a process's memory, and WSL has 11 GB
    chunks = [list(range(s, min(s + 20, seed + n))) for s in range(seed, seed + n, 20)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8")), max_tasks_per_child=1) as ex:
        parts = list(ex.map(make, chunks, [dst / "img"] * len(chunks)))
    pieces = np.array([r for p in parts for r in p[0]], np.float32)
    jaws = np.array([r for p in parts for r in p[1]], np.float64)
    np.savez(dst / "labels.npz", pieces=pieces, piece_cols=np.array(PIECE_COLS), jaws=jaws, jaw_cols=np.array(JAW_COLS),
             parts=np.array(crops.PARTS), colours=np.array(crops.COLOURS))
    print(f"{len(jaws)} pictures, {len(pieces)} labelled pieces from {n} scenes -> {dst}")
