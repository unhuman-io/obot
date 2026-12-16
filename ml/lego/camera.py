"""Pinhole geometry of a MuJoCo camera: world points to pixels and pixels back to rays.

Pixels are those of the full picture (1280 x 720, or 1280 x 960 with LEGO_CAMERA_H=960),
x right and y down, (0, 0) the top-left corner of the top-left pixel. A MuJoCo camera looks along its -z with +y up in the image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

# The wide camera's picture: 1280 x 720 as r1 runs it now, or the sensor's 4:3 shape,
# taken as the same lens and width with more rows (r1's stills in each mode will say).
# LEGO_CAMERA_H=960 picks 4:3 for every script and the subprocesses they start.
W, H = 1280, int(os.environ.get("LEGO_CAMERA_H", "720"))
F_FRONT = 360 / np.tan(np.radians(26))  # px: the lens, 52 deg high over 720 rows


def front_fovy() -> float:
    """The simulated wide camera's vertical field of view (deg) for H rows."""
    return float(np.degrees(2 * np.arctan(H / 2 / F_FRONT)))


@dataclass
class Camera:
    pos: np.ndarray  # world
    rot: np.ndarray  # columns: the camera's x (right), y (up), z (backward) in world
    f: float  # px

    @classmethod
    def of(cls, model: mujoco.MjModel, data: mujoco.MjData, name: str = "front") -> Camera:
        c = model.camera(name).id
        f = (H / 2) / np.tan(np.radians(model.cam_fovy[c]) / 2)
        return cls(data.cam_xpos[c].copy(), data.cam_xmat[c].reshape(3, 3).copy(), float(f))

    def project(self, p) -> np.ndarray:
        """Pixel (x, y) of world point(s) p (..., 3)."""
        pc = (np.asarray(p, float) - self.pos) @ self.rot
        return np.stack([W / 2 + self.f * pc[..., 0] / -pc[..., 2], H / 2 - self.f * pc[..., 1] / -pc[..., 2]], -1)

    def ray(self, px) -> np.ndarray:
        """Unit world direction(s) through pixel(s) px (..., 2)."""
        px = np.asarray(px, float)
        d = np.stack([(px[..., 0] - W / 2) / self.f, -(px[..., 1] - H / 2) / self.f, -np.ones(px.shape[:-1])], -1) @ self.rot.T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def on_plane(self, px, z) -> np.ndarray:
        """Where the ray through pixel(s) px meets the horizontal plane at height z."""
        d = self.ray(px)
        t = (np.asarray(z, float) - self.pos[2]) / d[..., 2]
        return self.pos + t[..., None] * d
