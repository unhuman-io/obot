"""Pinhole geometry of a MuJoCo camera: world points to pixels and pixels back to rays.

Pixels are those of the full 1280 x 720 picture, x right and y down, (0, 0) the top-left
corner of the top-left pixel. A MuJoCo camera looks along its -z with +y up in the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

W, H = 1280, 720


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
