"""The parts of the robot's TOML configuration that the operator tools use.

obot-rtd reads the same file for everything that concerns the actuators; the [[camera]]
and [teleop] sections are only read here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

DEFAULT_PATHS = ("/etc/obot/robot.toml",)


@dataclass
class CameraConfig:
    name: str
    source: str
    width: int = 640
    height: int = 480
    fps: int = 15
    quality: int = 70  # JPEG quality of the stream
    # Where the camera is, for the 3D world view: the pose of its body frame (x along the
    # view, y left, z up) in a link of the robot model. No link: the base, whose origin is
    # on the floor between the wheels.
    link: str | None = None
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Horizontal field of view in degrees. The defaults are a RealSense D435's 4:3 modes
    # (640x480): 79.6 for depth, 55 for colour. Its 16:9 modes: 87 and 69.
    hfov: float | None = None
    color: str | None = None  # depth cameras: the camera whose picture colours the 3D points
    # How old a picture is when it arrives, s: the robot's pose that long ago is used.
    latency: float | None = None

    @property
    def is_depth(self) -> bool:
        return self.source.startswith("v4l2depth:") or self.source.split(":")[-1] == "depth"

    @property
    def drawn_by_page(self) -> bool:
        return self.source.startswith("sim:")

    def intrinsics(self):
        from .world import Intrinsics

        return Intrinsics.from_hfov(self.width, self.height, self.hfov or (79.6 if self.is_depth else 55.0))


@dataclass
class WorldConfig:
    """The 3D map built from the depth cameras ([world] in the configuration)."""

    enabled: bool = True
    voxel: float = 0.03  # edge of a map cell, m
    range: float = 3.5  # readings farther than this are not used, m
    near: float = 0.2
    max_voxels: int = 250_000
    stride: int = 4  # every n-th pixel of a depth picture in each direction
    rate: float = 5.0  # map updates per second and camera
    max_turn_rate: float = 1.0  # rad/s; while the base turns faster, pictures are not used
    # Correct the wheel odometry with what the depth cameras on the base see. Experimental:
    # on the one robot it was tried on, it did worse than the wheels alone.
    correct_odometry: bool = False
    # Close loops (obot.loops): where the base comes back to where it has been, the depth camera
    # says how far the wheels have drifted, and the map is put right (built again from the
    # keyframes once the base stands still).
    close_loops: bool = False
    # Leave the robot itself out of the map: readings that fall within the shapes of its robot
    # model ([model] urdf, <collision>), placed by the joints' positions at the time of the
    # picture, each made this much larger all round. Its arm in front of a camera is not
    # something in its way.
    ignore_robot: bool = True
    robot_margin: float = 0.03  # m
    # While the arm works (it is away from [arm] home, and the base stands still) the map and
    # the segmentation network pause: the arm is most of what the depth camera then sees, and
    # what they cost goes to the programs that move it.
    pause_for_arm: bool = True


@dataclass
class SegmentationConfig:
    """A network on the GPU that says what is in the colour camera's picture
    ([segmentation] in the configuration; used if there is a model and obot-segd)."""

    model: str = ""  # the network, an .onnx file (with classes.txt and colors.txt beside it)
    engine: str = ""  # where it is kept made ready for this GPU (default: the model's name + ".engine")
    rate: float = 3.0  # pictures a second
    camera: str = ""  # the colour camera to look through (default: the one that colours the depth camera's points)


@dataclass
class TeleopConfig:
    base_speed: float = 0.6  # fraction of the base's v_max / omega_max at full stick, before the boost trigger
    base_turn_speed: float | None = None  # the same for omega_max alone, if turning is to differ (default: base_speed)
    arm_speed: float = 0.5  # fraction of each joint's qd_max at full stick
    deadband: float = 0.12
    max_lead: float = 0.25  # how far a jogged target may run ahead of the joint, rad
    # A controller whose state has not changed at all for this long while something is held
    # is treated as released (a wireless controller that dropped out keeps reporting its last
    # state until the OS notices). Costs a re-press on long steady moves; 0 disables.
    controller_timeout_s: float = 5.0
    cartesian_speed: float = 0.15  # tool speed at full stick in Cartesian mode, m/s
    pitch_speed: float = 0.8  # tool pitch rate in Cartesian mode, rad/s


@dataclass
class ArmConfig:
    joints: list[str]
    lengths: list[float]
    zero: list[float]
    roll: str | None = None
    sign: float = 1.0            # -1: the joints count positive from up towards forward
    turn: str | None = None      # the joint that turns the whole arm about the vertical, if it has one
    gripper: str | None = None
    turn_sign: float = 1.0       # 1: it counts positive to the left
    turn_ahead: float = 0.0      # m: how far ahead of its axis the first of `joints` is
    roll_sign: float = 1.0       # 1: positive is right-handed about the direction the tool points in
    home: list[dict[str, float]] = field(default_factory=list)  # where to leave the arm: poses to go through, home last
    start: dict[str, float] = field(default_factory=dict)       # where work begins, gone to after home


@dataclass
class OledConfig:
    """A small status display on the computer's header ([oled] in the configuration; `obot oled`)."""

    bus: int = 1          # /dev/i2c-N: a Jetson Nano's header pins 3 and 5 are bus 1
    address: int = 0x3C
    height: int = 32      # rows: 32 or 64
    flip: bool = False    # the display is mounted upside down
    contrast: int = 0x60  # 0 to 255: how bright


@dataclass
class BatteryConfig:
    """The battery ([battery] in the configuration), as the motor boards' bus voltage tells it."""

    low: float = 34.0    # V: below this, status says it is low
    empty: float = 33.0  # V: below this, the base does not set off on a drive (and mapping stops)
    cells: int = 10      # in series: for how full it is, roughly


@dataclass
class OverheadConfig:
    """Fixed cameras that look down on where the robot drives ([overhead]; `obot mcp`'s overhead).

    `cameras` maps a name to a stream URL (rtsp://, http://), in which ${NAME} is taken from the
    `credentials` file: lines NAME=value, that only the robot's user can read. The login stays out
    of the configuration, which is copied about."""

    credentials: str = ""
    cameras: dict[str, str] = field(default_factory=dict)


@dataclass
class VoiceConfig:
    """Spoken commands and announcements ([voice] in the configuration; `obot voice`)."""

    name: str = "robot"  # what a command begins with ("robot forward one meter")
    # Other names it answers to as well ("r2" and "robot"), so that one need not know which robot it is
    also_called: list[str] = field(default_factory=lambda: ["robot"])
    # Words the recogniser gives for the name when it mishears it ("around" for "r one"): they
    # count as the name at the start of a sentence that is a command
    heard_as: list[str] = field(default_factory=list)
    # Do not listen while speaking: for a microphone that hears the robot's own loudspeaker (a
    # speakerphone takes that out itself, and can then hear "stop" while the robot talks)
    mute_while_speaking: bool = False
    device: str = ""  # ALSA device of the microphone and loudspeaker (default: the first USB sound card)
    model: str = "/var/lib/obot/voice/vosk-model-small-en-us-0.15"  # the recogniser's model (deploy.sh --voice)
    # A second recogniser that hears each finished sentence again and gets it right more often (Whisper,
    # as CTranslate2 has it): used if the folder and CTranslate2 are there
    whisper: str = "/var/lib/obot/voice/whisper-tiny.en"
    whisper_threads: int = 3
    # Piper's voice (an .onnx file): what speaks, if it and Piper are installed (deploy.sh --voice)
    piper: str = "/var/lib/obot/voice/en_US-lessac-medium.onnx"
    voice: str = "en-us"  # espeak-ng's voice: what speaks otherwise
    rate: int = 160  # words a minute, of espeak-ng
    # s of silence before each sentence: a speakerphone that wakes when sound comes (a Jabra) cuts off
    # the beginning of what is played
    lead_in: float = 0.5
    battery_low: float = 0.0  # V: said when the motor boards measure less (0: never)
    explore_radius: float = 4.0  # m: how far "explore" maps from where the robot stands

    @property
    def names(self) -> list[str]:
        """Every name it answers to, its own first."""
        return list(dict.fromkeys([self.name, *self.also_called]))


@dataclass
class ToolsConfig:
    shm_name: str = "obot"
    base_v_max: float = 0.5
    base_omega_max: float = 1.5
    cameras: list[CameraConfig] = field(default_factory=list)
    teleop: TeleopConfig = field(default_factory=TeleopConfig)
    arm: ArmConfig | None = None
    urdf: str | None = None  # robot model for the operator page, [model] urdf = "..."
    world: WorldConfig = field(default_factory=WorldConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    oled: OledConfig = field(default_factory=OledConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    overhead: OverheadConfig = field(default_factory=OverheadConfig)


def find_config(path: str | None = None) -> str | None:
    """The configuration file to use: the argument, $OBOT_CONFIG, or the installed one."""
    for candidate in (path, os.environ.get("OBOT_CONFIG"), *DEFAULT_PATHS):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def load(path: str | None = None) -> ToolsConfig:
    found = find_config(path)
    if path and not found:
        raise FileNotFoundError(path)
    config = ToolsConfig()
    if not found:
        return config
    with open(found, "rb") as f:
        doc = tomllib.load(f)
    robot = doc.get("robot", {})
    config.shm_name = robot.get("shm_name", "obot")
    base = doc.get("base", {})
    config.base_v_max = float(base.get("v_max", config.base_v_max))
    config.base_omega_max = float(base.get("omega_max", config.base_omega_max))
    for entry in doc.get("camera", []):
        known = {k: entry[k] for k in ("name", "source", "width", "height", "fps", "quality", "link", "hfov",
                                       "color", "latency") if k in entry}
        for key in ("xyz", "rpy"):
            if key in entry:
                if len(entry[key]) != 3:
                    raise ValueError(f"{found}: camera {entry.get('name')}: {key} needs three numbers")
                known[key] = tuple(float(v) for v in entry[key])
        config.cameras.append(CameraConfig(**known))
    names = [c.name for c in config.cameras]
    for camera in config.cameras:
        if camera.color is not None and camera.color not in names:
            raise ValueError(f"{found}: camera {camera.name}: color = \"{camera.color}\" is not a camera")
    world = doc.get("world", {})
    for key, kind in (("enabled", bool), ("voxel", float), ("range", float), ("near", float), ("max_voxels", int),
                      ("stride", int), ("rate", float), ("max_turn_rate", float), ("correct_odometry", bool),
                      ("close_loops", bool), ("ignore_robot", bool), ("robot_margin", float),
                      ("pause_for_arm", bool)):
        if key in world:
            setattr(config.world, key, kind(world[key]))
    segmentation = doc.get("segmentation", {})
    for key, kind in (("model", str), ("engine", str), ("rate", float), ("camera", str)):
        if key in segmentation:
            setattr(config.segmentation, key, kind(segmentation[key]))
    oled = doc.get("oled", {})
    for key, kind in (("bus", int), ("address", int), ("height", int), ("flip", bool), ("contrast", int)):
        if key in oled:
            setattr(config.oled, key, kind(oled[key]))
    if config.oled.height not in (32, 64):
        raise ValueError(f"{found}: [oled] height is 32 or 64")
    overhead = doc.get("overhead", {})
    config.overhead.credentials = os.path.expanduser(str(overhead.get("credentials", "")))
    config.overhead.cameras = {str(k): str(v) for k, v in (overhead.get("cameras") or {}).items()}
    battery = doc.get("battery", {})
    for key, kind in (("low", float), ("empty", float), ("cells", int)):
        if key in battery:
            setattr(config.battery, key, kind(battery[key]))
    voice = doc.get("voice", {})
    for key, kind in (("name", str), ("also_called", list), ("heard_as", list), ("mute_while_speaking", bool),
                      ("device", str), ("model", str),
                      ("whisper", str), ("whisper_threads", int),
                      ("piper", str), ("voice", str), ("rate", int), ("lead_in", float),
                      ("battery_low", float), ("explore_radius", float)):
        if key in voice:
            setattr(config.voice, key, kind(voice[key]))
    config.voice.name = config.voice.name.lower()
    config.voice.also_called = [str(other).lower() for other in config.voice.also_called]
    arm = doc.get("arm")
    if arm and arm.get("type") == "planar3r":
        config.arm = ArmConfig(list(arm["joints"]), [float(v) for v in arm["lengths"]],
                               [float(v) for v in arm["zero"]], arm.get("roll"), float(arm.get("sign", 1)),
                               arm.get("turn"), arm.get("gripper"), float(arm.get("turn_sign", 1)),
                               float(arm.get("turn_ahead", 0)), float(arm.get("roll_sign", 1)),
                               [{str(k): float(v) for k, v in pose.items()} for pose in arm.get("home", [])],
                               {str(k): float(v) for k, v in arm.get("start", {}).items()})
        poses = config.arm.home + ([config.arm.start] if config.arm.start else [])
        if len({tuple(sorted(pose)) for pose in poses}) > 1 or (poses and not config.arm.home):
            raise ValueError(f"{found}: [arm] home and start: there is a home, and every pose names the same joints")
        for key in ("sign", "turn_sign", "roll_sign"):
            if getattr(config.arm, key) not in (1.0, -1.0):
                raise ValueError(f"{found}: [arm] {key} is 1 or -1")
    model = doc.get("model", {})
    if "urdf" in model:
        here = os.path.dirname(os.path.abspath(found))
        config.urdf = os.path.normpath(os.path.join(here, model["urdf"]))
        # In the repo the configs sit in config/ beside description/; a deploy puts
        # description/ beside robot.toml in /etc/obot.
        beside = os.path.normpath(os.path.join(here, model["urdf"].removeprefix("../")))
        if not os.path.isfile(config.urdf) and os.path.isfile(beside):
            config.urdf = beside
    teleop = doc.get("teleop", {})
    for key in ("base_speed", "base_turn_speed", "arm_speed", "deadband", "max_lead", "controller_timeout_s",
                "cartesian_speed", "pitch_speed"):
        if key in teleop:
            setattr(config.teleop, key, float(teleop[key]))
    return config
