"""Pictures of pieces held up to the D435 in the jaws, for the classifier.

When the classifier is unsure of a piece seen on the floor, the arm grips it and holds it
about 18 cm in front of the D435 (seeing.Eyes.inspect), once and turned half round. Those
close views look like nothing it was trained on: the piece between two big jaws, seen
level from the side, the room behind. This renders them without physics: the arm is put
in the pose inspect() uses (give or take), the piece is placed between the jaws as a grip
leaves it (its narrow side across the jaws, the tips up to 12 mm down its sides), and the
picture is cut where inspect() cuts it. Behind it, instead of the simulator's empty space,
random backgrounds: pictures from detect_data.py, flat colours, gradients and noise.

Same format as crops.py and see.py, for parts_net.py.

    python held.py OUT.npz N SEED [BACKGROUND_DIR]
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

DW, DH = 640, 480
PER_SCENE = 150


def _background(rng, files) -> np.ndarray:
    kind = rng.random()
    if kind < 0.6 and files:
        img = Image.open(files[rng.integers(len(files))]).convert("RGB")
        w, h = img.size
        s = rng.uniform(0.4, 1.0)
        cw, ch = int(w * s), int(w * s * DH / DW)
        ch = min(ch, h)
        x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
        bg = np.asarray(img.crop((x0, y0, x0 + cw, y0 + ch)).resize((DW, DH), Image.BILINEAR)).astype(np.float32)
        if rng.random() < 0.5:
            bg = bg[:, ::-1]
        return bg
    c1, c2 = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
    t = np.linspace(0, 1, DH)[:, None, None] if rng.random() < 0.5 else np.linspace(0, 1, DW)[None, :, None]
    bg = c1 + (c2 - c1) * t if kind < 0.85 else np.broadcast_to(c1, (DH, DW, 3))
    return np.broadcast_to(bg, (DH, DW, 3)) + rng.normal(0, rng.uniform(0, 20), (DH, DW, 3))


def _hold(arm: expert.Arm, model, data, body: str, rng):
    """Put the arm where inspect() holds a piece and the piece between its jaws. Returns
    the piece's long width as the floor would see it, or None."""
    cam = model.camera("d435").id
    dist = rng.uniform(0.15, 0.23)
    want = data.cam_xpos[cam] + [dist, rng.normal(0, 0.008), 0.008 + rng.normal(0, 0.004)]
    yaw = rng.normal(0, 0.2)
    x = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    q, e = expert.solve(arm, want, x, [0, 0, -1])
    if e > 0.002:
        return None
    if rng.random() < 0.5:  # the other face: wrist turned half round
        back = next((q[4] + t for t in (np.pi, -np.pi) if arm.lo[4] < q[4] + t < arm.hi[4]), None)
        if back is None:
            return None
        q[4] = back
    g = model.body(body).geomadr[0]
    half = model.geom_aabb[g][3:]
    c_local = model.geom_aabb[g][:3]
    # how it lay on the floor, as scene.py drops them: mostly studs up, some on a side or upside down
    roll = rng.choice([0.0, 0.0, 0.0, np.pi / 2, np.pi])
    rb0 = np.zeros(9)
    mujoco.mju_quat2Mat(rb0, scene.rpy_quat([roll, rng.normal(0, 0.05), 0.0]))
    rb0 = rb0.reshape(3, 3)
    # MuJoCo puts a mesh geom in its own frame (along its inertia axes): the box is in that
    rg = np.zeros(9)
    mujoco.mju_quat2Mat(rg, model.geom_quat[g])
    rg = rg.reshape(3, 3)
    r0 = rb0 @ rg
    k = int(np.argmax(np.abs(r0[2, :])))
    a, b = sorted((i for i in range(3) if i != k), key=lambda i: half[i])
    # the site's axes in the world, with the arm at q
    arm.site_pose(q)
    sp, sr = arm._scratch.site_xpos[arm.site].copy(), arm._scratch.site_xmat[arm.site].reshape(3, 3).copy()
    closing = sr[:, 0]
    narrow_dir = r0[:, a] * [1, 1, 0]
    turn = np.arctan2(closing[1], closing[0]) - np.arctan2(narrow_dir[1], narrow_dir[0]) + rng.normal(0, 0.06) + rng.choice([0, np.pi])
    rz = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    rot = rz @ r0
    rbody = rz @ rb0
    width = 2 * float(np.abs(closing @ rot) @ half)
    long_ = 2 * float(max(half[a], half[b]))
    height = 2 * float(np.abs(rot[2, :]) @ half)
    if width > 0.045:
        return None
    q[5] = expert.gripper_for_gap(width)
    data.qpos[arm.qadr] = q
    tip_bottom = sp[2] - expert.TIP_REACH
    top = tip_bottom + min(height + rng.uniform(0, 0.001), expert.GRASP_DEPTH)
    centre = sp + closing * (expert.FIXED_FACE - width / 2) + sr[:, 1] * expert.FINGER_Y
    centre[2] = top - height / 2
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rbody.flatten())
    j = model.body(body).jntadr[0]
    adr = model.jnt_qposadr[j]
    geom_pos = centre - rot @ c_local
    data.qpos[adr : adr + 3] = geom_pos - rbody @ model.geom_pos[g]
    data.qpos[adr + 3 : adr + 7] = quat
    return long_


def make(args):
    seed, n, bg_dir = args
    rng = np.random.default_rng(seed + 4_400_000)
    files = sorted(Path(bg_dir).glob("*.jpg"))[:4000] if bg_dir else []
    lib = ldraw.Library()
    rows = []
    while len(rows) < n:
        parts = {p: 1 for p in crops.PARTS}
        model, pieces = scene.build(scene.Options(pieces=len(parts) * 2, parts=parts, seed=int(rng.integers(1 << 30)), bins=False), lib)
        data = mujoco.MjData(model)
        for name, q in scene.rest_pose(model).items():
            data.joint(name).qpos = q
        mujoco.mj_forward(model, data)
        rest = data.qpos.copy()
        arm = expert.Arm(model, data)
        cam = model.camera("d435").id
        f = (DH / 2) / np.tan(np.radians(model.cam_fovy[cam]) / 2)
        arm_bodies = arm.arm_bodies
        with mujoco.Renderer(model, DH, DW) as r:
            for _ in range(PER_SCENE):
                if len(rows) >= n:
                    break
                data.qpos[:] = rest
                p = pieces[rng.integers(len(pieces))]
                if p.part not in crops.PARTS:
                    continue
                colour = int(rng.choice(crops.COLOURS))
                g = model.body(p.body).geomadr[0]
                model.geom_rgba[g] = [*lib.colours[colour].rgb, 1]
                crops.light(model, rng)
                long_ = _hold(arm, model, data, p.body, rng)
                if long_ is None:
                    continue
                mujoco.mj_forward(model, data)
                r.disable_segmentation_rendering()
                r.update_scene(data, camera="d435")
                rgb = r.render().astype(np.float32)
                r.enable_segmentation_rendering()
                r.update_scene(data, camera="d435")
                seg = r.render()
                ids, kinds = seg[..., 0], seg[..., 1]
                body_of = np.where((kinds == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0), model.geom_bodyid[np.clip(ids, 0, model.ngeom - 1)], -1)
                keep = np.isin(body_of, list(arm_bodies)) | (ids == g) & (kinds == mujoco.mjtObj.mjOBJ_GEOM)
                if not ((ids == g) & (kinds == mujoco.mjtObj.mjOBJ_GEOM)).sum() > 30:
                    continue
                img = np.where(keep[..., None], rgb, _background(rng, files))
                # cut where inspect() cuts: under the point between the tips, as the arm
                # thinks it is (a few mm off), scaled by the piece's size seen from the floor
                sp = data.site_xpos[arm.site] - [0, 0, 0.009] + rng.normal(0, 0.002, 3)
                pc = (sp - data.cam_xpos[cam]) @ data.cam_xmat[cam].reshape(3, 3)
                dist = -pc[2]
                u, v = DW / 2 + f * pc[0] / dist, DH / 2 - f * pc[1] / dist
                side = (max(long_ * rng.uniform(0.85, 1.15), 0.012) * f / dist * 1.6 + 4) * rng.uniform(0.9, 1.2)
                box = (int(u - side / 2), int(v - side / 2), int(u + side / 2), int(v + side / 2))
                crop = Image.fromarray(img.clip(0, 255).astype(np.uint8)).crop(box).resize((crops.SIZE, crops.SIZE), Image.BILINEAR)
                rows.append((crops.augment(crop, rng), crops.PARTS.index(p.part), crops.COLOURS.index(colour), side * dist / f))
    return rows


if __name__ == "__main__":
    dst, n, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    bg = sys.argv[4] if len(sys.argv) > 4 else ""
    per = 600
    jobs = [(seed + i, min(per, n - i * per), bg) for i in range((n + per - 1) // per)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6")), max_tasks_per_child=1) as ex:
        rows = [r for part in ex.map(make, jobs) for r in part]
    imgs = np.stack([r[0] for r in rows])
    np.savez_compressed(dst, images=imgs, part=np.array([r[1] for r in rows], np.int16), colour=np.array([r[2] for r in rows], np.int16),
                        crop_m=np.array([r[3] for r in rows], np.float32), pixels=np.zeros(len(rows), np.int32),
                        parts=np.array(crops.PARTS), colours=np.array(crops.COLOURS))
    sheet = np.concatenate([np.concatenate(list(imgs[k * 12 : k * 12 + 12]), 1) for k in range(min(8, len(imgs) // 12))], 0)
    Image.fromarray(sheet).save(dst.with_suffix(".png"))
    print(f"{len(rows)} held views -> {dst}")
