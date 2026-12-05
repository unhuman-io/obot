import json
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from obot.config import CameraConfig, ToolsConfig  # noqa: E402
from obot.ui.collect import Collector  # noqa: E402


class FakeCamera:
    """A camera as the collector sees one: the newest picture and when it was taken."""

    def __init__(self, config: CameraConfig, jpeg_only: bool = False):
        self.config = config
        self.jpeg_only = jpeg_only
        self.n = 0
        self.stamp = 0.0
        self.new()

    def new(self) -> None:
        self.n += 1
        self.stamp = time.monotonic()

    def raw(self):
        if self.jpeg_only:
            return 0.0, None
        c = self.config
        if c.is_depth:
            return self.stamp, np.full((c.height, c.width), 1000 + self.n, np.uint16)
        return self.stamp, np.full((c.height, c.width, 3), self.n, np.uint8)

    def latest(self):
        return self.n, b"\xff\xd8 as it came \xff\xd9"

    @property
    def age(self) -> float:
        return time.monotonic() - self.stamp


class FakeView:
    """A map that knows where the base is: wherever the test puts it."""

    def __init__(self):
        self.pose = (0.0, 0.0, 0.0)
        self.rate = 0.0

    def _pose_at(self, t):
        return (t or 0.0, *self.pose, self.rate, None)

    def base_pose(self, t=None):
        return self.pose

    def camera_pose(self, camera, t=None, corrected=True):
        pose = np.eye(4)
        pose[:2, 3] = self.pose[:2]
        return pose

    def latency(self, camera) -> float:
        return 0.02


def make(tmp_path):
    config = ToolsConfig()
    config.cameras = [
        CameraConfig(name="d435", source="test", width=64, height=48),
        CameraConfig(name="d435 depth", source="scene:depth", width=64, height=48, color="d435"),
        CameraConfig(name="front", source="gst:whatever", width=64, height=48),
    ]
    cameras = {c.name: FakeCamera(c, jpeg_only=c.name == "front") for c in config.cameras}
    view = FakeView()
    collector = Collector(config, cameras, view, about={"robot": "test"}, folder=str(tmp_path))
    collector.MIN_FREE_MB = 0
    return collector, cameras, view


def test_pictures_are_kept_when_the_base_has_moved_or_turned(tmp_path):
    collector, cameras, view = make(tmp_path)
    collector.PERIOD = 0.01
    said = collector.start("a test, with/odd characters")
    assert said["on"] and said["folder"].endswith("-a-test-with-odd-characters")

    def frames_after(seconds=0.3):
        for camera in cameras.values():
            camera.new()
        time.sleep(seconds)
        return collector.describe()["frames"]

    assert frames_after() == 1                    # the first, at once
    assert frames_after() == 1                    # standing: no more
    view.pose = (0.10, 0.0, 0.0)
    assert frames_after() == 1                    # not far enough
    view.pose = (0.16, 0.0, 0.0)
    assert frames_after() == 2                    # 0.15 m
    view.pose = (0.16, 0.0, 0.2)
    assert frames_after() == 3                    # 10 degrees
    view.pose, view.rate = (0.16, 0.0, 1.0), 1.5
    assert frames_after() == 3                    # turning too fast: blurred
    view.rate = 0.0
    assert frames_after() == 4
    collector.STILL_S = 0.1
    assert frames_after() >= 5                    # standing, now and then all the same

    said = collector.stop()
    assert not said["on"] and said["frames"] >= 5 and said["pictures"] == 3 * said["frames"]
    assert collector.bytes > 1000

    folder = tmp_path / said["folder"].rsplit("/", 1)[1]
    run = json.loads((folder / "run.json").read_text())
    assert run["robot"] == "test" and run["depth_unit"] == "mm"
    assert [c["name"] for c in run["cameras"]] == ["d435", "d435 depth", "front"]
    depth = run["cameras"][1]
    assert depth["depth"] and depth["color"] == "d435" and depth["width"] == 64 and depth["fx"] > 0

    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    assert [row["n"] for row in rows] == list(range(len(rows)))
    second = rows[1]
    assert second["base"] == [0.16, 0.0, 0.0] and second["odometry"] == [0.16, 0.0, 0.0]
    assert set(second["pictures"]) == {"d435", "d435 depth", "front"}
    colour, deep, front = (second["pictures"][name] for name in ("d435", "d435 depth", "front"))
    assert colour["file"] == "000001_d435.jpg" and deep["file"] == "000001_d435-depth.png"
    assert colour["pose"][0][3] == 0.16 and colour["taken"] == pytest.approx(colour["stamp"] - 0.02)
    # A colour picture as JPEG, a depth picture as it was (16 bit, millimetres), and a
    # camera that delivers JPEG as it came.
    assert cv2.imread(str(folder / colour["file"])).shape == (48, 64, 3)
    read = cv2.imread(str(folder / deep["file"]), cv2.IMREAD_UNCHANGED)
    assert read.dtype == np.uint16 and read.shape == (48, 64) and 1000 < read[0, 0] < 1100
    assert (folder / front["file"]).read_bytes() == b"\xff\xd8 as it came \xff\xd9"


def test_pictures_only_when_asked(tmp_path):
    collector, cameras, view = make(tmp_path)
    collector.PERIOD = 0.01
    assert collector.start("asked", auto=False)["on"]
    for camera in cameras.values():
        camera.new()
    view.pose = (1.0, 0.0, 0.0)
    time.sleep(0.2)
    assert collector.describe()["frames"] == 0                # it has moved: nothing, nobody asked
    assert collector.keep_now()["frames"] == 1
    assert collector.keep_now()["frames"] == 1                # the same pictures: not twice
    for camera in cameras.values():
        camera.new()
    assert collector.keep_now()["frames"] == 2                # standing where it stood: asked, so kept
    assert collector.stop()["pictures"] == 6
    assert collector.keep_now()["frames"] == 2                # no run: nothing


def test_a_picture_is_not_kept_twice_and_a_full_disk_ends_the_run(tmp_path):
    collector, cameras, view = make(tmp_path)
    collector.PERIOD = 0.01
    collector.start()
    time.sleep(0.2)
    view.pose = (1.0, 0.0, 0.0)                   # moved, but the cameras have no new pictures
    time.sleep(0.2)
    assert collector.describe()["frames"] == 1
    cameras["d435"].new()
    time.sleep(0.2)
    said = collector.describe()
    assert said["frames"] == 2 and said["pictures"] == 4      # the one camera that had a new one

    collector.MIN_FREE_MB = 10**9
    view.pose = (2.0, 0.0, 0.0)
    cameras["d435"].new()
    time.sleep(0.3)
    said = collector.describe()
    assert not said["on"] and "MB left" in said["stopped"] and said["frames"] == 2
    assert not collector.start()["on"]            # and none is begun
    collector.stop()


async def test_the_page_server_keeps_pictures_when_asked(robot, daemon, tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer
    from conftest import CONFIG

    from obot.config import load
    from obot.ui.server import UiServer

    monkeypatch.setenv("OBOT_DATASETS", str(tmp_path))
    monkeypatch.setattr(Collector, "MIN_FREE_MB", 0)
    tools = load(str(CONFIG))
    tools.shm_name = daemon
    mount = dict(width=160, height=120, fps=15, xyz=(0.116, 0.0175, 0.143))
    tools.cameras = [CameraConfig(name="room", source="scene:color", **mount),
                     CameraConfig(name="room depth", source="scene:depth", color="room", **mount)]
    import asyncio

    async with TestClient(TestServer(UiServer(tools).app())) as client:
        await asyncio.sleep(2.0)
        assert (await (await client.get("/api/collect")).json())["on"] is False
        assert (await client.post("/api/collect", data="nonsense")).status == 400
        said = await (await client.post("/api/collect", json={"on": True, "name": "garage"})).json()
        assert said["on"] and said["folder"].startswith(str(tmp_path)) and said["folder"].endswith("-garage")
        await asyncio.sleep(1.0)
        said = await (await client.post("/api/collect", json={"on": False})).json()
        assert not said["on"] and said["frames"] >= 1 and said["pictures"] == 2 * said["frames"]
        said = await (await client.post("/api/collect", json={"on": True, "auto": False})).json()
        assert said["on"] and not said["auto"]
        await asyncio.sleep(0.5)
        said = await (await client.post("/api/collect", json={"keep": True})).json()
        assert said["frames"] == 1 and said["pictures"] == 2
        await client.post("/api/collect", json={"on": False})

    folder = sorted(tmp_path.iterdir())[0]
    row = json.loads((folder / "frames.jsonl").read_text().splitlines()[0])
    assert len(row["base"]) == 3 and len(row["pictures"]["room depth"]["pose"]) == 4
    depth = cv2.imread(str(folder / row["pictures"]["room depth"]["file"]), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (120, 160) and depth.max() > 500
    assert json.loads((folder / "run.json").read_text())["robot"] == "obot3"
