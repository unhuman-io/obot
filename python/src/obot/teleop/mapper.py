"""Gamepad to robot command, shared by the local controller and the web UI.

The gamepad is described in the W3C "standard" layout, which is what a browser reports
for an Xbox controller and what obot.teleop.joystick converts Linux joystick events to.

    hold LB            deadman: nothing moves unless it is held
    left stick         drive: forward / back, turn
    RT                 boost: from the configured base speed up to the base's limit
    right stick        arm joints 1 and 2 of the selected group (up / down, left / right)
    D-pad              arm joints 3 and 4 of the selected group (up / down, left / right)
    RB                 next group of four arm joints
    X                  switch between joint mode (above) and Cartesian mode, where
                       right stick up / down moves the tool forward / back, D-pad up / down
                       raises / lowers it, D-pad left / right pitches it and right stick
                       left / right rolls the wrist. Moves that would leave the joint
                       limits or the arm's reach are not made. On an arm with a joint
                       that turns it ([arm] turn) the tool goes along the robot's own
                       axes: right stick up / down is X (forward / back), left / right is Y
                       (along the wheels' axis), and the wrist's roll keeps the fingers'
                       direction. D-pad left / right closes / opens the gripper ([arm]
                       gripper). RB changes left / right to roll and pitch, and back.
    A (held)           the arm goes home ([arm] home): up, in, folded; held on, after a moment
                       out to where work begins ([arm] start). From home it goes there at once,
                       from there home. Letting go stops it, pressed again it goes on. The
                       gripper stays as it is.
    Start              enable          B   disable
    Back               clear faults    Y   emergency stop

Arm joints are jogged: the stick sets how fast the position target moves. The target never
runs further ahead of the measured joint than `max_lead`, so letting go stops the joint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..client import JointMode, Request, RobotInfo, RobotMode
from ..config import ArmConfig, TeleopConfig
from ..kinematics import Planar3R
from ..layout import COMMAND, BaseMode

# Standard gamepad indices.
AXIS_LX, AXIS_LY, AXIS_RX, AXIS_RY = 0, 1, 2, 3
BTN_A, BTN_B, BTN_X, BTN_Y, BTN_LB, BTN_RB, BTN_LT, BTN_RT = range(8)
BTN_BACK, BTN_START, BTN_LS, BTN_RS, BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT = range(8, 16)
NUM_AXES, NUM_BUTTONS = 4, 17


@dataclass
class GamepadState:
    axes: list[float] = field(default_factory=lambda: [0.0] * NUM_AXES)
    buttons: list[float] = field(default_factory=lambda: [0.0] * NUM_BUTTONS)  # 0..1, triggers are analog
    unheard: bool = False  # neutral because nothing was heard, not because all was let go of

    @classmethod
    def from_lists(cls, axes, buttons) -> GamepadState:
        """Build from untrusted input (a web client): pads, truncates and clamps."""

        def clean(values, n, lo):
            out = []
            for v in list(values)[:n]:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    x = 0.0
                out.append(min(1.0, max(lo, x)) if x == x else 0.0)
            return out + [0.0] * (n - len(out))

        return cls(clean(axes, NUM_AXES, -1.0), clean(buttons, NUM_BUTTONS, 0.0))

    def pressed(self, button: int) -> bool:
        return self.buttons[button] > 0.5


    def neutral(self) -> bool:
        return not any(b > 0.5 for b in self.buttons) and not any(abs(a) > 0.25 for a in self.axes)


def button_request(previous: GamepadState, pad: GamepadState) -> Request:
    """The request a newly pressed button stands for; stopping takes precedence."""
    for button, request in ((BTN_Y, Request.ESTOP), (BTN_B, Request.DISABLE), (BTN_BACK, Request.CLEAR_FAULTS),
                            (BTN_START, Request.ENABLE)):
        if pad.pressed(button) and not previous.pressed(button):
            return request
    return Request.NONE


class InputWatch:
    """Treats input that has not changed for too long as released.

    Neither the Linux joystick API nor the browser's gamepad API says whether a controller
    is still there: one that dropped out simply stops changing. So does a stick held hard
    against its stop, which is why the timeout is seconds, not milliseconds.
    """

    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s
        self._last: GamepadState | None = None
        self._changed_at = 0.0

    def filter(self, pad: GamepadState, now: float) -> GamepadState:
        if self._last is None or pad.axes != self._last.axes or pad.buttons != self._last.buttons:
            self._last = GamepadState(list(pad.axes), list(pad.buttons))
            self._changed_at = now
        # (LB and A alone move the arm a way that ends by itself, which takes longer.)
        held = [i for i, b in enumerate(pad.buttons) if b > 0.5]
        ends = held == [BTN_A, BTN_LB] and not any(abs(a) > 0.25 for a in pad.axes)
        if 0 < self.timeout_s * (3 if ends else 1) < now - self._changed_at and not pad.neutral():
            return GamepadState(unheard=True)
        return pad


@dataclass
class TeleopOutput:
    command: np.ndarray  # a COMMAND record
    request: Request
    moving: bool  # the deadman is held and the robot is active
    group: int  # selected arm joint group
    cartesian: bool = False  # Cartesian mode is selected
    sideways: str = ""       # in it: what right stick and D-pad left / right do, if that can be changed
    homing: str = ""         # going home or out from there: what the arm is doing, in words


class TeleopMapper:
    def __init__(self, info: RobotInfo, config: TeleopConfig | None = None,
                 base_v_max: float = 0.5, base_omega_max: float = 1.5, arm: ArmConfig | None = None):
        self.cartesian = False
        self.kinematics = None
        self._pose = None  # Cartesian target (x, z, pitch)
        self._home: list[np.ndarray] = []   # poses to go through on the way home, the last is home
        self._out: list[np.ndarray] = []    # and from home to where work begins
        self._homing = False                # A is held
        self._outward = False               # on the way out, not home
        self._next = -1                     # on the way to which pose; -1: up first
        self._left: np.ndarray | None = None  # where the last such step left the joints
        self._waited = 0.0                  # at home, with A still held (s)
        if arm is not None and all(name in info.joint_names for name in arm.joints):
            self._plane = [info.index(name) for name in arm.joints]
            self._roll = info.index(arm.roll) if arm.roll in info.joint_names else None
            self.kinematics = Planar3R(
                tuple(arm.lengths), tuple(arm.zero),
                tuple(float(info.q_min[i]) for i in self._plane), tuple(float(info.q_max[i]) for i in self._plane),
                arm.sign,
            )
            self._turn, self._gripper = (info.index(name) if name in info.joint_names else None
                                         for name in (arm.turn, arm.gripper))
            self._shape = arm
            if arm.home and all(name in info.joint_names for name in arm.home[0]):
                self._home_joints = [info.index(name) for name in arm.home[0]]
                self._home = [np.array([pose[name] for name in arm.home[0]]) for pose in arm.home]
                if arm.start:
                    self._out = self._home[-2::-1] + [np.array([arm.start[name] for name in arm.home[0]])]
        self.info = info
        self.config = config or TeleopConfig()
        self.base_v_max = base_v_max
        self.base_omega_max = base_omega_max
        self.arm = list(info.arm_joints)
        self.group = 0
        self._targets = np.zeros(info.num_joints, dtype=np.float32)
        self._have_targets = False
        self._previous = GamepadState()

    def resync(self) -> None:
        """Forget the jog targets: the next step starts from where the joints are.

        Call when this mapper takes over after something else (a policy, another
        operator) may have moved the arm.
        """
        self._have_targets = False

    @property
    def num_groups(self) -> int:
        return max(1, (len(self.arm) + 3) // 4)

    def _stick(self, value: float) -> float:
        d = self.config.deadband
        if abs(value) <= d:
            return 0.0
        scaled = (abs(value) - d) / (1.0 - d)
        return float(np.sign(value)) * scaled * scaled  # finer control near the centre

    def _edge(self, pad: GamepadState, button: int) -> bool:
        return pad.pressed(button) and not self._previous.pressed(button)

    def step(self, pad: GamepadState, state, dt: float) -> TeleopOutput:
        """One tick. `state` is the newest RobotState record (or None)."""
        info = self.info
        command = np.zeros((), COMMAND)
        request = button_request(self._previous, pad)
        if self._edge(pad, BTN_X) and self.kinematics is not None:
            self.cartesian = not self.cartesian
            self._pose = None
        if self._edge(pad, BTN_RB):
            self.group = (self.group + 1) % self.num_groups
        self._previous = GamepadState(list(pad.axes), list(pad.buttons))

        active = state is not None and int(state["mode"]) == RobotMode.ACTIVE
        if not active:
            # Start from where the joints are the next time the robot is enabled.
            self._have_targets = False
            return TeleopOutput(command, request, False, self.group)
        n = info.num_joints
        if not self._have_targets:
            # Take over what the daemon is already holding where a joint is under position
            # control (so the arm does not sag by its tracking error), else where the joint is.
            modes = state["joint_mode"][:n]
            held = (modes == JointMode.POSITION) | (modes == JointMode.IMPEDANCE)
            self._targets[:] = np.where(held, state["q_cmd"][:n], state["q"][:n])
            self._have_targets = True
            self._pose = None

        deadman = pad.pressed(BTN_LB)
        if info.has_base:
            command["base_mode"] = BaseMode.TWIST
            if deadman:
                c = self.config
                # The trigger goes from the configured part of each limit up to the limit.
                turn_speed = c.base_speed if c.base_turn_speed is None else c.base_turn_speed
                scale = c.base_speed + (1.0 - c.base_speed) * pad.buttons[BTN_RT]
                turn = turn_speed + (1.0 - turn_speed) * pad.buttons[BTN_RT]
                command["base_v"] = -self._stick(pad.axes[AXIS_LY]) * scale * self.base_v_max
                command["base_omega"] = -self._stick(pad.axes[AXIS_LX]) * turn * self.base_omega_max

        # Rates for the four joints of the selected group, each in -1..1.
        rates = (
            -self._stick(pad.axes[AXIS_RY]),
            self._stick(pad.axes[AXIS_RX]),
            pad.buttons[BTN_UP] - pad.buttons[BTN_DOWN],
            pad.buttons[BTN_RIGHT] - pad.buttons[BTN_LEFT],
        )
        selected = self.arm[self.group * 4 : self.group * 4 + 4]
        sideways = ""
        homing = deadman and pad.pressed(BTN_A) and bool(self._home)
        if homing:
            selected = []
            self._step_home(dt)
        elif not pad.unheard:
            self._homing = False   # let go of: the next press decides anew which way (a gap in the input does not)
        if self.cartesian and not homing:
            forward, right, up, pitch = rates
            left, jogged = 0.0, {self._roll: right}
            if self._turn is not None or self._gripper is not None:
                sideways = "Y and gripper" if self.group % 2 == 0 else "roll and pitch"
                if self.group % 2 == 0:
                    left, jogged, pitch = -right, {self._gripper: pitch}, 0.0
            jogged.pop(None, None)
            selected, rates = [], ()
            if deadman:
                self._step_cartesian((forward, left, up, pitch), dt)
                selected, rates = list(jogged), tuple(jogged.values())
        for joint in self.arm:
            q = float(state["q"][joint])
            target = float(self._targets[joint])
            if deadman and joint in selected:
                rate = rates[selected.index(joint)]
                target += rate * self.config.arm_speed * float(info.qd_max[joint]) * dt
            # Bounded lead: releasing the stick (or the deadman) stops the joint within max_lead.
            target = min(q + self.config.max_lead, max(q - self.config.max_lead, target))
            if not info.continuous[joint]:
                target = min(float(info.q_max[joint]), max(float(info.q_min[joint]), target))
            if self.cartesian and target != float(self._targets[joint]) and joint in (*self._plane, self._turn):
                self._pose = None  # a joint was held back: continue from where the targets really are
            self._targets[joint] = target
            command["joint_mode"][joint] = JointMode.POSITION
            command["q"][joint] = target
        if homing:
            self._left = np.array([float(self._targets[i]) for i in self._home_joints])
        return TeleopOutput(command, request, deadman, self.group, self.cartesian, sideways,
                            self._homing_words() if homing else "")

    HOME_PAUSE = 1.0   # s at home with A held before the arm goes out again: time to let go

    def _step_home(self, dt: float) -> None:
        """A step of the way home, or out from there: all joints of a pose arrive together. The way
        home begins straight up, until the tool is as high as it is at home: it is not to sweep
        along the floor."""
        now = np.array([float(self._targets[i]) for i in self._home_joints])
        if not self._homing or self._left is None or np.abs(now - self._left).max() > 0.02:
            self._homing, self._pose, self._waited = True, None, 0.0
            self._begin_home(now)
        if not self._outward and self._next == -1:
            before = self._targets.copy()
            high = self.kinematics.fk([self._home[-1][self._home_joints.index(i)] for i in self._plane])[1]
            if self.kinematics.fk([float(self._targets[i]) for i in self._plane])[1] < high - 0.005:
                self._step_cartesian((0.0, 0.0, 1.0, 0.0), dt)
                if not np.array_equal(before, self._targets):
                    return
            self._next = 0      # high enough, or no higher like this
        self._pose = None
        way = self._out if self._outward else self._home
        speeds = np.array([self.config.arm_speed * float(self.info.qd_max[i]) for i in self._home_joints])
        left = 1.0                # of this step's time
        while self._next < len(way):
            to_go = way[self._next] - now
            needs = float(np.max(np.abs(to_go) / speeds)) / dt    # steps, for the joint that takes longest
            if needs > left:
                now = now + to_go * left / needs
                break
            now, left = way[self._next], left - needs
            self._next += 1
        if self._next == len(way) and not self._outward and self._out:
            self._waited += dt
            if self._waited >= self.HOME_PAUSE:
                self._outward, self._next = True, 0
        for i, value in zip(self._home_joints, now, strict=True):
            self._targets[i] = value

    def _begin_home(self, now: np.ndarray) -> None:
        """A was pressed: which way, and from where on it?"""
        untouched = self._left is not None and np.abs(now - self._left).max() < 0.02
        finished = self._next == len(self._out if self._outward else self._home)
        if untouched and not finished:
            return                                # stopped half way: on from there
        # At home, or limp on the stops near it: out. (Not from a start that is finished: home.)
        if self._out and np.abs(now - self._home[-1]).max() < 0.35:
            self._outward, self._next = True, 0
            return
        self._outward, self._next = False, -1
        for k in range(len(self._home) - 1, 0, -1):          # on the last of the way home already?
            a, b = self._home[k - 1], self._home[k]
            along = min(1.0, max(0.0, float((now - a) @ (b - a) / ((b - a) @ (b - a)))))
            if np.abs(now - a - along * (b - a)).max() < 0.1:
                self._next = k
                return

    def _homing_words(self) -> str:
        if self._outward:
            return f"arm {'at' if self._next == len(self._out) else 'going to'} its starting position"
        if self._next < len(self._home):
            return "arm going home"
        return "arm home" + (", hold on for the starting position" if self._out else "")

    def _step_cartesian(self, rates, dt: float) -> None:
        """Move the Cartesian target and, if the arm can go there, the joint targets. `rates`:
        forward, left, up, pitch, each in -1..1."""
        q_now = [float(self._targets[i]) for i in self._plane]
        if self._pose is None:
            self._pose = self.kinematics.fk(q_now)
        c = self.config
        speeds = (c.cartesian_speed, c.cartesian_speed, c.cartesian_speed, c.pitch_speed)
        steps = tuple(rate * speed * dt for rate, speed in zip(rates, speeds, strict=True))
        # Whole move first; if that is not possible, each direction on its own, so the tool
        # slides along a limit instead of sticking to it. A move that asks more of a joint than
        # its speed (the elbow, near full stretch) is made slower, not left out: the tool stays
        # on its line, and the arm comes back from there.
        for step in [steps] + [tuple(s if i == k else 0.0 for i, s in enumerate(steps)) for k in range(4)]:
            part = 1.0
            while any(step) and part > 1e-3:
                done = self._try(tuple(part * s for s in step), q_now, dt)
                if done:
                    return
                if done is None:
                    break
                part /= 2

    def _try(self, step, q_now, dt: float) -> bool | None:
        """Make the joint targets take this step of the tool. False: a joint is too slow for it,
        None: the arm cannot go there."""
        dx, dy, dz, dp = step
        along, turned = self._around(dx, dy)
        if along is None:
            return None
        pose = (self._pose[0] + along, self._pose[1] + dz, self._pose[2] + dp)
        q = self.kinematics.ik(*pose, near=q_now)
        if q is None:
            return None
        moves = [abs(a - b) for a, b in zip(q, q_now, strict=True)] + [abs(turned)]
        joints = [*self._plane, self._turn]
        if any(move > 1e-9 and move > float(self.info.qd_max[i]) * dt
               for move, i in zip(moves, joints, strict=True) if i is not None):
            return False
        self._pose = pose
        for index, value in zip(self._plane, q, strict=True):
            self._targets[index] = value
        if turned:
            self._targets[self._turn] += self._shape.turn_sign * turned
            if self._roll is not None:
                # The part of that turn which is about the tool itself, taken back by the wrist:
                # a hand that points down keeps its fingers' direction.
                roll = float(self._targets[self._roll]) - self._shape.roll_sign * turned * math.sin(pose[2])
                self._targets[self._roll] = min(float(self.info.q_max[self._roll]),
                                                max(float(self.info.q_min[self._roll]), roll))
        return True

    def _around(self, dx: float, dy: float) -> tuple[float | None, float]:
        """A step of the tool along the robot's X and Y, for an arm that turns: how much farther
        out along the arm, and how far the arm turns to the left (rad). (None, 0): it cannot."""
        if self._turn is None:
            return dx, 0.0
        shape, joint = self._shape, self._turn
        yaw = shape.turn_sign * float(self._targets[joint])
        out = shape.turn_ahead + self._pose[0]   # from the turning axis to the tool
        if out < 0.05:                           # (over the axis no turn gets it sideways: out or in only)
            return (dx, 0.0) if dx else (None, 0.0)
        x, y = out * math.cos(yaw) + dx, out * math.sin(yaw) + dy
        farther = math.hypot(x, y)
        turned = math.remainder(math.atan2(y, x) - yaw, 2 * math.pi)
        target = float(self._targets[joint]) + shape.turn_sign * turned
        if farther < 0.05 or not float(self.info.q_min[joint]) <= target <= float(
                self.info.q_max[joint]):
            return None, 0.0
        return farther - out, turned
