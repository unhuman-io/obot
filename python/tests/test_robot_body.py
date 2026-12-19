"""The robot itself is left out of the map: its arm reaching in front of the depth camera on
the base is not something in its way."""

import numpy as np
import pytest
from conftest import REPO

from obot import world
from obot.config import ArmConfig, CameraConfig, ToolsConfig
from obot.ui import model
from obot.ui import native as native_map
from obot.ui.worldview import WorldView

URDF = str(REPO / "description" / "obot3_so101" / "obot3_so101.urdf")
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Reaching down in front of the base, the hand 0.35 m ahead of the wheels' axis and 0.1 m above
# the floor, 0.25 m in front of the depth camera (nearer than 0.2 m it measures nothing). And
# folded on its rest.
REACH = {"shoulder_pan": 0.0, "shoulder_lift": 0.9, "elbow_flex": -0.3, "wrist_flex": 0.9,
         "wrist_roll": -0.521, "gripper": 0.3}
# r1's [arm] start, where the sorter holds it while it looks: the hand hangs 0.1 to 0.15 m in
# front of the depth camera, nearer than it can measure.
START = {"shoulder_pan": -0.51, "shoulder_lift": 0.32, "elbow_flex": 0.34, "wrist_flex": 0.89,
         "wrist_roll": -0.52, "gripper": 0.3}
FOLDED = {"shoulder_pan": 0.0, "shoulder_lift": -1.68, "elbow_flex": 1.47, "wrist_flex": 1.16,
          "wrist_roll": 0.0, "gripper": 0.0}
ARM_LINKS = ("so101_shoulder_link", "so101_upper_arm_link", "so101_lower_arm_link", "so101_wrist_link",
             "so101_gripper_link", "so101_moving_jaw_link")


def body(margin=0.0):
    return world.RobotBody(world.LinkPoses(model.load(URDF)), model.collisions(URDF), margin)


def test_the_model_gives_the_arm_shapes_and_the_body_follows_the_joints():
    shapes = model.collisions(URDF)
    assert all(shapes.get(link) for link in ARM_LINKS)
    assert shapes["left_wheel"][0]["shape"] == "cylinder" and shapes["so101_gripper_link"][0]["shape"] == "box"
    b = body()
    # The middle of the hand's box is in the body where the hand is, and not where it was
    # before the arm moved.
    hand = [(pose, size) for pose, kind, size in b.placed(REACH) if kind == b.BOX][-2]   # (the gripper's)
    centre = hand[0][:3, 3]
    assert b.contains(centre[None], REACH)[0]
    assert not b.contains(centre[None], FOLDED)[0]
    # Just beyond a box's face it is outside, unless the margin reaches that far.
    pose, size = hand
    beyond = pose[:3, 3] + pose[:3, 0] * (size[0] + 0.02)
    assert not b.contains(beyond[None], REACH)[0]
    assert body(margin=0.03).contains(beyond[None], REACH)[0]
    # The floor ahead and things around the robot are not the robot.
    around = np.array([[0.6, 0.0, 0.0], [0.4, -0.3, 0.2], [1.0, 1.0, 0.5], [-1.0, 0.0, 0.3]])
    assert not b.contains(around, REACH).any()
    # A cylinder (a wheel: its axis along y, 0.125 m round) and nothing just outside it.
    assert b.contains(np.array([[0.0, 0.19378, 0.125 + 0.10]]), {})[0]
    assert not b.contains(np.array([[0.0, 0.19378, 0.125 + 0.14]]), {})[0]


def render(to_base: np.ndarray, k: world.Intrinsics, q: dict) -> np.ndarray:
    """A depth picture (mm) of a bare floor with the robot's arm in front of the camera:
    each pixel's line of sight against the floor and the arm's boxes."""
    u, v = np.meshgrid(np.arange(k.width), np.arange(k.height))
    rays = np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones_like(u, float)], axis=-1).reshape(-1, 3)
    d = rays @ to_base[:3, :3].T                     # (along the view: z of the optical frame = 1)
    o = to_base[:3, 3]
    t = np.full(len(d), np.inf)
    down = d[:, 2] < -1e-9
    t[down] = -o[2] / d[down, 2]                      # the floor
    b = body()
    for pose, kind, size in b.placed(q):
        if kind != b.BOX:
            continue
        r, c = pose[:3, :3], pose[:3, 3]
        lo_, d_ = (o - c) @ r, d @ r                  # in the box's frame
        with np.errstate(divide="ignore", invalid="ignore"):
            a, z = (-size - lo_) / d_, (size - lo_) / d_
        near = np.nanmax(np.minimum(a, z), axis=1)
        far = np.nanmin(np.maximum(a, z), axis=1)
        hit = (near <= far) & (near > 0)
        t[hit] = np.minimum(t[hit], near[hit])
    depth = np.where(np.isfinite(t), np.rint(t * 1000), 0).clip(0, 65535).astype(np.uint16)
    return depth.reshape(k.height, k.width)


class StillCamera:
    def __init__(self):
        self.stamp, self.frame = 0.0, None

    def raw(self):
        return self.stamp, self.frame


def mapped(native: bool, ignore: bool, q: dict, pictures: int = 4, made_up=None):
    """The voxels a WorldView maps from a few pictures of the arm, posed as q, over a bare
    floor, from r1's depth camera. made_up(depth): what the camera gets wrong in them."""
    if native and native_map.find() is None:
        pytest.skip("obot-navd is not built (cmake --preset release in rt/)")
    config = ToolsConfig()
    config.urdf = URDF
    config.world.ignore_robot = ignore
    config.world.range = 2.5
    camera = CameraConfig(name="d435_depth", source="realsense:depth", width=320, height=240,
                          xyz=(0.116, 0.0175, 0.143), rpy=(0.0, 0.0, 0.0), latency=0.0)
    config.cameras = [camera]
    still = StillCamera()
    view = WorldView(config, {camera.name: still}, native=native)
    try:
        clock = {"t": 0.0}
        view.clock = lambda: clock["t"]
        view.joint_names = ARM
        depth = render(world.transform(camera.xyz, camera.rpy) @ world.OPTICAL, camera.intrinsics(), q)
        for _ in range(pictures):
            clock["t"] += 0.2
            view.update_pose(0.0, 0.0, 0.0, 0.0, [q[name] for name in ARM])
            still.frame, still.stamp = (depth if made_up is None else made_up(depth.copy())), clock["t"]
            assert view.step() == 1
        centres, _ = view.map.points()
        measured = ((depth >= 200) & (depth <= 2500))[2::4, 2::4]
        return centres, {"seen": view.robot_seen.get(camera.name), "points": int(measured.sum()),
                         "described": view.describe()["robot_seen"],
                         "obstacles": len(view.obstacles())}
    finally:
        view.close()


@pytest.mark.parametrize("native", [False, True], ids=["python", "obot-navd"])
def test_the_arm_in_front_of_the_camera_is_left_out_of_the_map(native):
    centres, _ = mapped(native, ignore=False, q=REACH)
    # (the arm is in the picture: without leaving it out, it stands in the map in front of the base)
    standing = centres[centres[:, 2] > 0.04]
    assert len(standing) >= 10
    centres, found = mapped(native, ignore=True, q=REACH)
    # Left out, all that is left is the floor (but for what the arm hides from the camera).
    assert len(centres) > 300
    assert (centres[:, 2] > 0.04).sum() == 0
    assert found["seen"] > 50 and found["described"]["d435_depth"] == found["seen"]
    # Nor is the arm something in the way of driving.
    assert found["obstacles"] == 0


@pytest.mark.parametrize("native", [False, True], ids=["python", "obot-navd"])
def test_a_swinging_arm_is_left_out_though_its_joints_are_read_late(native, monkeypatch):
    """The arm swings from side to side in front of the camera (up to 2 rad/s at the pan), and the
    joints say where it was 80 ms before the picture: what r1's servos and camera stamps are
    good for. It leaves nothing behind in the map."""
    if native and native_map.find() is None:
        pytest.skip("obot-navd is not built (cmake --preset release in rt/)")

    window = WorldView.ARM_TIMES_S

    def at(t):  # where the arm really is at time t
        return {**REACH, "shoulder_pan": 0.5 * np.sin(4.0 * t)}

    def swing(window):
        monkeypatch.setattr(WorldView, "ARM_TIMES_S", window)
        config = ToolsConfig()
        config.urdf = URDF
        config.world.range = 2.5
        camera = CameraConfig(name="d435_depth", source="realsense:depth", width=320, height=240,
                              xyz=(0.116, 0.0175, 0.143), rpy=(0.0, 0.0, 0.0), latency=0.0)
        config.cameras = [camera]
        still = StillCamera()
        view = WorldView(config, {camera.name: still}, native=native)
        try:
            clock = {"t": 0.0}
            view.clock = lambda: clock["t"]
            view.joint_names = ARM
            to_base = world.transform(camera.xyz, camera.rpy) @ world.OPTICAL
            t = 0.0
            for picture in range(1, 9):
                # (the same swing over and over, as a sorter does, and the pictures at the
                # same place in it, where it is fastest)
                taken = picture * np.pi / 2
                while t < taken + 0.15:  # the states read until the picture is used
                    t += 0.01
                    view.update_pose(0.0, 0.0, 0.0, 0.0, [at(t - 0.08)[name] for name in ARM], t)
                clock["t"] = t
                still.frame, still.stamp = render(to_base, camera.intrinsics(), at(taken)), taken
                assert view.step() == 1
            centres, _ = view.map.points()
            return centres
        finally:
            view.close()

    assert (swing(window)[:, 2] > 0.04).sum() == 0


@pytest.mark.parametrize("native", [False, True], ids=["python", "obot-navd"])
def test_what_a_hand_too_near_the_camera_makes_up_is_left_out(native):
    """The hand hangs nearer to the depth camera than it can measure. Where it is, and around
    it, the camera then puts readings anywhere from 0.25 to 0.8 m away, the same in each
    picture: none of them is mapped, and the floor beside the hand still is."""
    rng = np.random.default_rng(1)
    noise = rng.integers(250, 800, (240, 320)).astype(np.uint16)
    garbage = rng.random((240, 320)) < 0.3

    def made_up(depth):
        near = (depth > 0) & (depth < 200)
        # its own readings, and a band 6 pixels (2 degrees) wide all round them
        band = near.copy()
        for shift in range(1, 7):
            for axis in (0, 1):
                band |= np.roll(near, shift, axis) | np.roll(near, -shift, axis)
        depth[band & garbage] = noise[band & garbage]
        return depth

    centres, _ = mapped(native, ignore=False, q=START, made_up=made_up)
    assert (centres[:, 2] > 0.04).sum() >= 10                     # (what it makes up stands in the air)
    centres, found = mapped(native, ignore=True, q=START, made_up=made_up)
    assert (centres[:, 2] > 0.04).sum() == 0
    assert len(centres) > 150                                     # (the hand hides much of the floor)


def test_folded_on_its_rest_the_arm_hides_little_of_the_picture():
    """Folded, the hand lies over the camera at the edge of its picture: little is taken out."""
    centres, found = mapped(False, ignore=True, q=FOLDED, pictures=2)
    assert found["seen"] < 0.25 * found["points"]
    assert (centres[:, 2] > 0.04).sum() == 0


@pytest.mark.parametrize("native", [False, True], ids=["python", "obot-navd"])
def test_the_map_pauses_while_the_arm_works_and_the_base_stands(native):
    """Away from home with the base standing: no picture goes into the map, nor later. The map goes
    on when the arm has been home for a while, when the base moves, and when a drive begins."""
    if native and native_map.find() is None:
        pytest.skip("obot-navd is not built (cmake --preset release in rt/)")
    config = ToolsConfig()
    config.urdf = URDF
    home = {name: v for name, v in FOLDED.items() if name != "gripper"}
    config.arm = ArmConfig(["shoulder_lift", "elbow_flex", "wrist_flex"], [0.116, 0.135, 0.159], [0.0, 0.0, 0.0],
                           roll="wrist_roll", turn="shoulder_pan", gripper="gripper", home=[START, home])
    camera = CameraConfig(name="d435_depth", source="realsense:depth", width=320, height=240,
                          xyz=(0.116, 0.0175, 0.143), rpy=(0.0, 0.0, 0.0), latency=0.0)
    config.cameras = [camera]
    still = StillCamera()
    still.frame = np.full((240, 320), 1500, np.uint16)
    view = WorldView(config, {camera.name: still}, native=native)
    clock = {"t": 0.0}

    def run(seconds, q, x=0.0):
        """States at 50 Hz and a picture every 0.1 s. Returns the pictures used."""
        used = 0
        for k in range(round(seconds * 50)):
            clock["t"] += 0.02
            view.update_pose(x, 0.0, 0.0, 0.0, [q[name] for name in ARM], clock["t"])
            if k % 5 == 4:
                still.stamp = clock["t"]
                used += view.step()
        return used

    try:
        view.clock = lambda: clock["t"]
        view.joint_names = ARM
        assert run(3.0, FOLDED) == 30 and not view.paused
        # (limp on its stops, the wrist rolled and the gripper open: still put away)
        assert run(1.0, {**FOLDED, "shoulder_lift": -1.8, "elbow_flex": 1.7, "wrist_roll": 2.0, "gripper": 1.5}) == 10
        assert run(5.0, REACH) == 0 and view.paused and view.describe()["paused"]
        # Folded, but turned aside (the sorter looking): at work still. Rocking a little is not driving.
        assert run(5.0, {**FOLDED, "shoulder_pan": 0.9}, x=0.01) == 0
        assert run(1.8, FOLDED) == 0                       # home, but only just
        assert run(1.0, FOLDED) >= 7 and not view.paused
        # The base moves with the arm out: the map goes on, until it has stood for a second.
        assert run(3.0, REACH) == 0
        assert run(0.9, REACH, x=0.1) == 9 and not view.paused
        assert run(1.0, REACH, x=0.1) <= 2 and view.paused
        # A drive is on: at once, before the base has moved.
        view.driving = lambda: True
        assert run(1.0, REACH, x=0.1) == 10 and not view.paused
        view.driving = lambda: False
        assert run(1.0, REACH, x=0.1) == 0
    finally:
        view.close()
    # Turned off, or with no home to know it by, it never pauses.
    for off in ("pause_for_arm", "home"):
        if off == "home":
            config.world.pause_for_arm, config.arm.home = True, []
        else:
            config.world.pause_for_arm = False
        view = WorldView(config, {camera.name: still}, native=native)
        try:
            view.clock = lambda: clock["t"]
            view.joint_names = ARM
            assert run(3.0, REACH) == 30 and not view.paused
        finally:
            view.close()
