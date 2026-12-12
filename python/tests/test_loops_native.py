"""Closing loops in the page server's map (obot-navd): a base driven round a room twice on
wheels that misjudge its turns ends up where it is, and its map is built again from the
keyframes."""

import math

import numpy as np
import pytest

from obot import world
from obot.config import CameraConfig, ToolsConfig
from obot.posegraph import compose, relative

pytest.importorskip("cv2")
from obot.ui import native as native_map  # noqa: E402
from obot.ui import scene  # noqa: E402
from obot.ui.worldview import WorldView  # noqa: E402

pytestmark = pytest.mark.skipif(native_map.find() is None,
                                reason="obot-navd is not built (cmake --preset release in rt/)")


class StillCamera:
    def __init__(self):
        self.stamp, self.frame = 0.0, None

    def raw(self):
        return self.stamp, self.frame


@pytest.fixture
def room(monkeypatch):
    grey = (216, 212, 204)
    walls = (((-1.0, 0.0, 0.75), (0.1, 5.0, 1.5), grey), ((2.0, 2.5, 0.75), (6.0, 0.1, 1.5), grey),
             ((2.0, -2.5, 0.75), (6.0, 0.1, 1.5), grey),
             ((2.4, -0.2, 0.5), (0.5, 0.5, 1.0), (90, 90, 160)), ((0.3, 0.6, 0.5), (0.3, 0.3, 1.0), (160, 90, 90)),
             ((4.0, 1.9, 0.5), (0.4, 0.4, 1.0), (90, 160, 90)), ((-0.6, -1.9, 0.5), (0.4, 0.3, 1.0), (60, 60, 60)))
    monkeypatch.setattr(scene, "BOXES", scene.BOXES + walls)


def path():
    """Twice round the middle of the room, in steps of 5 cm and 5 degrees."""
    corners = [(0.0, -1.5), (3.6, -1.5), (3.6, 1.6), (0.0, 1.6)]
    poses = [(0.0, -1.5, 0.0)]
    for _ in range(2):
        for cx, cy in corners[1:] + corners[:1]:
            want = math.atan2(cy - poses[-1][1], cx - poses[-1][0])
            while abs(left := world.wrap_angle(want - poses[-1][2])) > math.radians(5):
                poses.append(compose(poses[-1], (0.0, 0.0, math.copysign(math.radians(5), left))))
            poses.append((poses[-1][0], poses[-1][1], want))
            while math.hypot(cx - poses[-1][0], cy - poses[-1][1]) > 0.05:
                poses.append(compose(poses[-1], (0.05, 0.0, 0.0)))
    return poses


@pytest.mark.slow
def test_a_loop_round_the_room_puts_the_wheels_right_and_the_map_is_built_again(room):
    config = ToolsConfig()
    mount = {"xyz": (0.116, 0.0175, 0.143), "rpy": (0.0, 0.0, 0.0), "width": 320, "height": 240, "latency": 0.0}
    config.cameras = [CameraConfig(name="colour", source="realsense:color", **mount),
                      CameraConfig(name="depth", source="realsense:depth", color="colour", **mount)]
    config.world.close_loops = True
    config.world.range = 3.0
    cameras = {"colour": StillCamera(), "depth": StillCamera()}
    view = WorldView(config, cameras, native=True)
    assert view.loops is not None
    clock = {"t": 0.0}
    view.clock = lambda: clock["t"]
    camera = config.cameras[1]
    to_base = world.transform(camera.xyz, camera.rpy) @ world.OPTICAL
    true = path()
    odo = [true[0]]
    for a, b in zip(true, true[1:], strict=False):
        dx, dy, dyaw = relative(a, b)
        odo.append(compose(odo[-1], (dx, dy, dyaw * 0.97)))     # (each turn read 3 % short)
    try:
        for k, (t, o) in enumerate(zip(true, odo, strict=True)):
            clock["t"] += 0.2
            view.update_pose(*o, 0.0)
            if not view.loops.wants(o) and k % 10:
                continue
            depth, picture = scene.render(world.base_pose(*t) @ to_base, camera.intrinsics())
            cameras["depth"].frame, cameras["depth"].stamp = depth, clock["t"]
            cameras["colour"].frame, cameras["colour"].stamp = picture, clock["t"]
            view.step()
            if k % 20 == 0:
                view.close_loops()
        view.close_loops()
        loops = view.loops.describe()
        assert loops["loops"] > 0 and loops["kept"] > 0, loops
        here = view.base_pose()
        off_wheels = math.hypot(odo[-1][0] - true[-1][0], odo[-1][1] - true[-1][1])
        off = math.hypot(here[0] - true[-1][0], here[1] - true[-1][1])
        assert off_wheels > 0.2 and off < 0.3 * off_wheels, (off_wheels, off)
        assert abs(world.wrap_angle(here[2] - true[-1][2])) < 0.3 * abs(world.wrap_angle(odo[-1][2] - true[-1][2]))
        used = view.rebuild()
        assert used == len(view.loops) and view.rebuilt == 1 and len(view.map) > 1000
        assert view.describe()["loops"]["rebuilt"] == 1
    finally:
        view.close()


def test_the_map_is_built_again_only_once_the_base_has_stood_and_no_drive_is_on():
    config = ToolsConfig()
    config.cameras = []
    config.world.close_loops = True
    view = WorldView(config, {}, native=True)
    clock = {"t": 0.0}
    view.clock = lambda: clock["t"]
    try:
        for _ in range(2000):           # 20 s at 100 states a second: longer than the history kept
            clock["t"] += 0.01
            view.update_pose(1.0, 2.0, 0.5, 0.0)
        assert view._stood_still(view.STILL_S)
        view.update_pose(1.02, 2.0, 0.5, 0.0)
        assert not view._stood_still(view.STILL_S)
    finally:
        view.close()


def test_the_keyframes_are_kept_with_the_map_and_taken_up_with_it(tmp_path):
    config = ToolsConfig()
    config.cameras = []
    config.world.close_loops = True
    k = world.Intrinsics(8, 6, 4.0, 4.0, 4.0, 3.0)
    to_base = world.transform((0.1, 0, 0.14), (0, 0, 0)) @ world.OPTICAL
    keep = {"depth": np.full((6, 8), 1500, np.uint16), "to_base": to_base, "k": k}
    scan = (np.array([[1.0, y] for y in np.linspace(-0.5, 0.5, 40)]), np.tile([[-1.0, 0.0]], (40, 1)))
    view = WorldView(config, {}, native=True)
    try:
        for x in np.arange(0.0, 2.0, 0.2):
            view.loops.offer((x, 0.0, 0.0), (x, 0.0, 0.0), *scan, dict(keep))
        view.save(str(tmp_path / "map.npz"), "run 1")
        assert (tmp_path / "map.loops" / "graph.npz").exists()
        assert view.rebuild() == len(view.loops) == 10 and view.rebuilt == 1
    finally:
        view.close()
    again = WorldView(config, {}, native=True)
    try:
        assert again.load(str(tmp_path / "map.npz"), "*")
        assert len(again.loops) == 10 and again.loops.keep(3)["depth"].shape == (6, 8)
        assert again.loops.correction() is None   # (none of this run's yet)
    finally:
        again.close()
