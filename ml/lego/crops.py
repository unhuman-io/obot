"""Training pictures for the part classifier: one Lego piece per picture, drawn by MuJoCo.

Each sample is a square crop centred on a piece as the wide camera would see it: from
25-80 deg above the floor, 15-45 cm away, so the piece covers as many pixels as it would
at 1280 x 720 with that lens (f = 808 px), then scaled to SIZE x SIZE. The crop also says
how wide it is in metres (the camera's height and angle give that on the robot), since a
1 x 1 and a 2 x 2 plate look alike once scaled.

Everything that should not matter is random: colour (common LDraw colours), pose (studs
up, upside down, on a side, tilted as in a pile), the floor (grey, dark rubber with flecks,
wood), the light, a few other pieces nearby, blur and noise.

    python crops.py OUT.npz N [SEED]
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageFilter

import ldraw
import scene

SIZE = 64
F_PX = 808.0  # the wide camera's focal length at 1280 x 720
PARTS = list(scene.STARTER_PARTS)
COLOURS = [0, 1, 2, 4, 14, 15, 19, 25, 27, 28, 70, 71, 72, 73, 85, 191, 226, 320, 321, 322]
COPIES = 2  # bodies per part: the piece and a neighbour may be the same part


def _model(lib: ldraw.Library):
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.visual.global_.offwidth = 256
    spec.visual.global_.offheight = 256
    spec.add_texture(name="flecks", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     mark=mujoco.mjtMark.mjMARK_RANDOM, random=0.03, rgb1=[1, 1, 1], rgb2=[1, 1, 1], markrgb=[0.6, 0.6, 0.6],
                     width=512, height=512)
    mat = spec.add_material(name="floor")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "flecks"
    mat.texrepeat = [6, 6]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], material="floor")
    spec.worldbody.add_light(name="key", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[0.3, 0.4, -1], castshadow=True)
    spec.worldbody.add_light(name="fill", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[-0.3, -0.2, -1], castshadow=False)
    sizes = {}
    for number in PARTS:
        part = lib.part(number)
        spec.add_mesh(name=f"part_{number}", uservert=part.vertices.flatten().tolist(), userface=part.faces.flatten().tolist())
        sizes[number] = part.vertices
        for c in range(COPIES):
            b = spec.worldbody.add_body(name=f"{number}_{c}", pos=[10 + len(sizes), c, 0])
            b.add_freejoint()
            b.add_geom(name=f"{number}_{c}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"part_{number}", rgba=[1, 0, 0, 1])
    spec.visual.quality.shadowsize = 2048
    model = spec.compile()
    # Spare pieces wait 10-30 m away, which makes MuJoCo's scene "extent" large and its near
    # clipping plane (a fraction of it) 20 cm deep: set both for a 1 m scene.
    model.stat.extent = 1.0
    model.vis.map.znear = 0.01
    model.vis.map.zfar = 50.0
    return model, sizes


def _rest_quat(rng) -> np.ndarray:
    """A pose a piece lies in: mostly studs up, some upside down or on a side, some tilted."""
    kind = rng.choice(["up", "up", "up", "down", "side", "tilt"])
    yaw = rng.uniform(-np.pi, np.pi)
    if kind == "up":
        rpy = [0, 0, yaw]
    elif kind == "down":
        rpy = [np.pi, 0, yaw]
    elif kind == "side":
        rpy = [rng.choice([np.pi / 2, -np.pi / 2]), 0, yaw] if rng.random() < 0.5 else [0, rng.choice([np.pi / 2, -np.pi / 2]), yaw]
    else:
        rpy = [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), yaw]
    return scene.rpy_quat(rpy)


def _place(model, data, body: str, verts: np.ndarray, xy, quat) -> None:
    """Free body at xy, rotated by quat, resting its lowest point on the floor."""
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, quat)
    # The geom's frame is the mesh's inertial frame; place by the original LDraw vertices.
    g = model.body(body).geomadr[0]
    gpos, gquat = model.geom_pos[g], model.geom_quat[g]
    gr = np.zeros(9)
    mujoco.mju_quat2Mat(gr, gquat)
    # body frame = mesh frame of ldraw.Part (MuJoCo moved the mesh to its centre of mass;
    # geom_pos/quat undo that, so the body frame is the part's own frame)
    world = verts @ r.reshape(3, 3).T
    z = -world[:, 2].min()
    adr = model.jnt_qposadr[model.body(body).jntadr[0]]
    data.qpos[adr : adr + 3] = [xy[0], xy[1], z + 0.0002]
    data.qpos[adr + 3 : adr + 7] = quat
    del gpos, gr


def light(m, rng) -> None:
    """Random light: lights 0 and 1 are the key (with shadows) and the fill; plus the headlight.
    From a dim room to bright daylight, as in the garage."""
    m.light_dir[0] = [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -1]
    m.light_dir[1] = [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -1]
    tint = rng.uniform(0.9, 1.1, 3)
    m.light_diffuse[0] = rng.uniform(0.3, 1.0) * tint
    m.light_diffuse[1] = rng.uniform(0.1, 0.5) * tint
    m.light_ambient[0] = [rng.uniform(0.0, 0.3)] * 3
    m.vis.headlight.diffuse = [rng.uniform(0.0, 0.5)] * 3
    m.vis.headlight.ambient = [rng.uniform(0.05, 0.3)] * 3


def augment(img: Image.Image, rng) -> np.ndarray:
    """Camera effects: focus blur, exposure, white balance, sensor noise."""
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(img).astype(np.float32)
    a = a * rng.uniform(0.7, 1.3) * rng.uniform(0.92, 1.08, 3) + rng.normal(0, rng.uniform(1, 6), a.shape)
    return a.clip(0, 255).astype(np.uint8)


class Renderer:
    def __init__(self, lib: ldraw.Library | None = None, seed: int = 0):
        self.lib = lib or ldraw.Library()
        self.model, self.verts = _model(self.lib)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.renderers = {s: mujoco.Renderer(self.model, s, s) for s in (24, 32, 48, 64, 96, 128, 192)}
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.home = self.data.qpos.copy()

    def sample(self, part: str | None = None, colour: int | None = None):
        m, d, rng = self.model, self.data, self.rng
        d.qpos[:] = self.home
        part = part or PARTS[rng.integers(len(PARTS))]
        colour = colour if colour is not None else int(rng.choice(COLOURS))
        c = self.lib.colours[colour]
        main = f"{part}_0"
        m.geom_rgba[m.geom(main).id] = [*c.rgb, 1]
        _place(m, d, main, self.verts[part], (0, 0), _rest_quat(rng))
        # neighbours
        size = np.ptp(self.verts[part], axis=0).max()
        for _ in range(rng.integers(0, 4)):
            other = PARTS[rng.integers(len(PARTS))]
            name = f"{other}_1"
            if other == part and rng.random() < 0.5:
                continue
            ang = rng.uniform(-np.pi, np.pi)
            dist = size / 2 + rng.uniform(0.004, 0.03)
            m.geom_rgba[m.geom(name).id] = [*self.lib.colours[int(rng.choice(COLOURS))].rgb, 1]
            _place(m, d, name, self.verts[other], (dist * np.cos(ang), dist * np.sin(ang)), _rest_quat(rng))
        # floor and light
        floor = m.geom("floor").id
        kind = rng.integers(3)
        base = [rng.uniform(0.12, 0.3)] * 3 if kind == 0 else ([rng.uniform(0.5, 0.75)] * 3 if kind == 1 else [rng.uniform(0.45, 0.7), rng.uniform(0.32, 0.5), rng.uniform(0.2, 0.3)])
        m.geom_rgba[floor] = [*(np.array(base) * rng.uniform(0.94, 1.06, 3)).clip(0, 1), 1]
        m.light_dir[0] = [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -1]
        light(m, rng)
        mujoco.mj_kinematics(m, d)
        # camera: as the wide camera sees a piece 15-45 cm away, 25-80 deg above the floor
        dist = rng.uniform(0.15, 0.45)
        self.cam.lookat[:] = d.geom_xpos[m.geom(main).id] + rng.normal(0, 0.0015, 3)
        self.cam.distance = dist
        self.cam.azimuth = rng.uniform(0, 360)
        self.cam.elevation = -rng.uniform(25, 80)
        crop_m = size * rng.uniform(1.3, 2.6)  # the crop's width on the floor, m (a detector's box is loose or tight)
        px = F_PX * crop_m / dist  # how many pixels the crop spans in the real picture
        m.vis.global_.fovy = float(np.degrees(2 * np.arctan(crop_m / 2 / dist)))
        res = min((s for s in self.renderers if s >= px), default=192)
        r = self.renderers[res]
        r.update_scene(d, camera=self.cam)
        img = Image.fromarray(r.render())
        if res > px:  # down to the real pixel count, then up to SIZE: the real blur
            img = img.resize((max(8, int(px)), max(8, int(px))), Image.BILINEAR)
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
        return augment(img, rng), PARTS.index(part), COLOURS.index(colour), crop_m


def make(n: int, seed: int = 0):
    rend = Renderer(seed=seed)
    imgs = np.zeros((n, SIZE, SIZE, 3), np.uint8)
    part, colour, crop = np.zeros(n, np.int16), np.zeros(n, np.int16), np.zeros(n, np.float32)
    for i in range(n):
        imgs[i], part[i], colour[i], crop[i] = rend.sample()
    return imgs, part, colour, crop


if __name__ == "__main__":
    out, n = Path(sys.argv[1]), int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    from concurrent.futures import ProcessPoolExecutor

    jobs = 12
    with ProcessPoolExecutor(jobs) as ex:
        parts = list(ex.map(make, [n // jobs] * jobs, [seed * 1000 + j for j in range(jobs)]))
    imgs, part, colour, crop = (np.concatenate([p[k] for p in parts]) for k in range(4))
    np.savez_compressed(out, images=imgs, part=part, colour=colour, crop_m=crop, parts=np.array(PARTS), colours=np.array(COLOURS))
    sheet = np.concatenate([np.concatenate(list(imgs[r * 12 : r * 12 + 12]), 1) for r in range(8)], 0)
    Image.fromarray(sheet).save(out.with_suffix(".png"))
    print(f"{len(imgs)} crops -> {out}")
