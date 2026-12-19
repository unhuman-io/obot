"""A controller plugged into (or paired with) the robot, through the Linux joystick API.

Reads /dev/input/jsN with nothing but the standard library and converts to the standard
gamepad layout used by obot.teleop.mapper.

The joystick API numbers a controller's axes and buttons in the order of the kernel's
names for them, leaving out those it does not have, so the same number is a different
thing on different controllers. An Xbox controller on USB or the wireless dongle (xpad)
has LB as button 4; the same controller paired over Bluetooth, on a kernel that takes it
as a plain HID gamepad (hid-generic, as on the Jetson Nano), has LB as button 6 and Y as
button 4. The kernel's names are therefore asked for when the controller is opened and
the layout is made of those (`layout`). Controllers that name their controls some other
way still come out wrong, which `obot teleop --show` makes visible: try that before
driving with a controller for the first time.

That kernel also takes the controller's View button for the Back key of a keyboard, and
keys are not part of the joystick API: it is read from the controller's event device
beside it (/dev/input/eventN, which needs the `input` group).

And the names are not always true. That Xbox controller over Bluetooth names fifteen
buttons, and from one connection to the next sends either what it names (Y is button 4, LB
6, Menu 11, View as the Back key), or its ten buttons one after another whatever they are
named (A B X Y LB RB View Menu and the two sticks: LB is button 4, View 6, Menu 7): seen on
one controller, the first way when it had just been paired, the second when it connected
by itself after the robot started. Read the first way, the second has LB as the emergency
stop and no button that clears it. Nothing says which it is but the buttons themselves:
some numbers are a button only one way (`Joystick.order`). Which way a controller sent
them is remembered (`REMEMBERED`): for the same connection it is then known (the page
server started again, the controller still on), and for a new one it is what is assumed
until a button tells, since a controller mostly connects the way it did. A controller
never seen is believed its names, which is the safe way round: the emergency stop of
either order is one.

Where a stick is when the device is opened is not always true either. The API says what it
last heard, and before it has heard anything that is the low end of the range: hard left, or
forward. A controller's first report can come before the API listens, and a stick that then
stays centred is never reported again (seen on r1 after the controller had reconnected: the
event device had the stick centred, the API hard left, and holding LB drove the wheels). So a
stick said to be at that end when the device is opened counts as centred until it moves.
"""

from __future__ import annotations

import glob
import json
import os
import struct
import sys

from . import mapper
from .mapper import GamepadState

_EVENT = struct.Struct("<IhBB")  # time ms, value, type, number
_INPUT_EVENT = struct.Struct("llHHi")  # struct input_event: time (two longs), type, code, value
_EV_KEY, _KEY_BACK = 1, 158
_TYPE_BUTTON, _TYPE_AXIS, _TYPE_INIT = 0x01, 0x02, 0x80

# The kernel's names (linux/input-event-codes.h) for the axes and buttons used here.
ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_GAS, ABS_BRAKE, ABS_HAT0X, ABS_HAT0Y = 0, 1, 2, 3, 4, 5, 9, 10, 16, 17
_BUTTON_CODES = {
    0x130: mapper.BTN_A, 0x131: mapper.BTN_B, 0x133: mapper.BTN_X, 0x134: mapper.BTN_Y,
    0x136: mapper.BTN_LB, 0x137: mapper.BTN_RB, 0x13A: mapper.BTN_BACK, 0x13B: mapper.BTN_START,
    0x13D: mapper.BTN_LS, 0x13E: mapper.BTN_RS,
}  # fmt: skip
# Two ways of naming the sticks and triggers. Xbox controllers through xpad or xpadneo
# have the right stick as RX / RY and the triggers as Z / RZ. A plain HID gamepad has the
# right stick as Z / RZ and the triggers as GAS / BRAKE.
_AXES_XPAD = {ABS_X: "lx", ABS_Y: "ly", ABS_Z: "lt", ABS_RX: "rx", ABS_RY: "ry", ABS_RZ: "rt"}
_AXES_HID = {ABS_X: "lx", ABS_Y: "ly", ABS_Z: "rx", ABS_RZ: "ry", ABS_GAS: "rt", ABS_BRAKE: "lt"}
_AXES_DPAD = {ABS_HAT0X: "dpad_x", ABS_HAT0Y: "dpad_y"}

# An Xbox controller over Bluetooth as a plain HID gamepad (see above): the fifteen buttons
# it names, the ten it may send one after another instead, and the numbers that are a
# button only one way. (10 and 12 are left out: where its Xbox button comes is not known.)
XBOX_BLUETOOTH_BUTTONS = list(range(0x130, 0x13F))
_IN_ORDER = [mapper.BTN_A, mapper.BTN_B, mapper.BTN_X, mapper.BTN_Y, mapper.BTN_LB, mapper.BTN_RB,
             mapper.BTN_BACK, mapper.BTN_START, mapper.BTN_LS, mapper.BTN_RS]
_ONLY_IN_ORDER, _ONLY_BY_NAME, _MENU_IN_ORDER = (2, 5, 8, 9), (11, 13, 14), 7

# Which way each controller sent its buttons, by its address: {"order": ..., "where": ...}.
REMEMBERED = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "obot",
                          "controllers.json")


def connection(joystick: str) -> tuple[str, str]:
    """Of the controller behind a joystick device: its address (what it is, whenever it
    connects) and where it is connected (which differs every time it connects), or "", ""."""
    device = f"/sys/class/input/{os.path.basename(joystick)}/device"
    try:
        with open(f"{device}/uniq") as f:
            uniq = f.read().strip()
        with open("/proc/sys/kernel/random/boot_id") as f:
            return uniq, f.read().strip() + " " + os.path.realpath(device)
    except OSError:
        return "", ""


# What an Xbox controller through xpad has, in the joystick API's order: the layout taken
# when the kernel cannot be asked.
XPAD_AXES = [ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_HAT0X, ABS_HAT0Y]
XPAD_BUTTONS = [0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x13A, 0x13B, 0x13C, 0x13D, 0x13E]

_JSIOCGAXES, _JSIOCGBUTTONS = 0x80016A11, 0x80016A12   # how many axes, buttons
_JSIOCGAXMAP, _JSIOCGBTNMAP = 0x80406A32, 0x84006A34   # the kernel's name of each: u8[64], u16[512]


def layout(axis_codes: list[int], button_codes: list[int]) -> tuple[dict[str, int], dict[int, int]]:
    """From the kernel's names of a controller's axes and buttons, in the joystick API's
    order: which axis number is which control ("lx", "lt", "dpad_x", ...), and which
    button number is which standard button."""
    names = _AXES_XPAD if ABS_RX in axis_codes and ABS_RY in axis_codes else _AXES_HID
    names = {**names, **_AXES_DPAD}
    axes = {names[code]: number for number, code in enumerate(axis_codes) if code in names}
    buttons = {number: _BUTTON_CODES[code] for number, code in enumerate(button_codes) if code in _BUTTON_CODES}
    return axes, buttons


def _codes(fd: int) -> tuple[list[int], list[int]]:
    """The kernel's names of the axes and buttons of an open joystick device."""
    try:
        import fcntl

        count, axis_map, button_map = bytearray(1), bytearray(64), bytearray(1024)
        fcntl.ioctl(fd, _JSIOCGAXES, count)
        axes = count[0]
        fcntl.ioctl(fd, _JSIOCGBUTTONS, count)
        buttons = count[0]
        fcntl.ioctl(fd, _JSIOCGAXMAP, axis_map)
        fcntl.ioctl(fd, _JSIOCGBTNMAP, button_map)
    except (ImportError, OSError):   # not a joystick device (a test's pipe)
        return XPAD_AXES, XPAD_BUTTONS
    return list(axis_map[:axes]), list(struct.unpack_from(f"<{buttons}H", button_map))


def find_joystick() -> str | None:
    devices = sorted(glob.glob("/dev/input/js*"))
    return devices[0] if devices else None


def find_keys(joystick: str) -> str | None:
    """The event device of the controller that this joystick device belongs to."""
    events = glob.glob(f"/sys/class/input/{os.path.basename(joystick)}/device/event*")
    return f"/dev/input/{os.path.basename(events[0])}" if events else None


class Joystick:
    def __init__(self, path: str | None = None, keys: str | None = None, remembered: str = REMEMBERED):
        """`keys` is the event device to read the View button from where it comes as a
        key; default: the one of the same controller. `remembered`: the file that keeps
        which way controllers sent their buttons."""
        self.path = path or find_joystick()
        if not self.path:
            raise FileNotFoundError("no joystick found under /dev/input/js*")
        self._fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        self._remembered = remembered
        self.uniq, self.where = connection(self.path)
        # Whether the robot is enabled, for whoever knows (the page server, obot teleop):
        # only while it is not does a press of button 7 say the buttons come in order.
        self.robot_active = False
        self.use_codes(*_codes(self._fd))
        self._raw_axes: dict[int, float] = {}
        self._raw_buttons: dict[int, bool] = {}
        self._back_key = False
        self._keys_fd = -1
        keys = keys or find_keys(self.path)
        if keys:
            try:
                self._keys_fd = os.open(keys, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:   # not allowed to read it: the controller works without
                pass
        self.connected = True

    def use_codes(self, axis_codes: list[int], button_codes: list[int]) -> None:
        """Take the layout from the kernel's names of the axes and buttons."""
        self.axis_codes, self.button_codes = axis_codes, button_codes
        self._axes, self._by_name = layout(axis_codes, button_codes)
        self._sticks = {self._axes[name] for name in ("lx", "ly", "rx", "ry") if name in self._axes}
        self._buttons = self._by_name
        # "names", "numbers" or None: which way an Xbox controller over Bluetooth sends
        # its buttons, once a button has told; "names" for every other controller.
        self.two_orders = button_codes == XBOX_BLUETOOTH_BUTTONS and ABS_RX not in axis_codes
        self.order = None if self.two_orders else "names"
        if self.two_orders and self.uniq:
            try:
                with open(self._remembered) as f:
                    last = json.load(f).get(self.uniq) or {}
            except (OSError, ValueError):
                last = {}
            if last.get("order") in ("names", "numbers"):
                if last.get("where") == self.where:   # the same connection: it is known
                    self._tells(last["order"])
                elif last["order"] == "numbers":      # another: assumed, until a button tells
                    self._buttons = dict(enumerate(_IN_ORDER))
                    print(f"obot: the controller {self.path} is taken to send its buttons one after another, "
                          "as it last did", file=sys.stderr, flush=True)

    def _tells(self, order: str) -> None:
        if self.two_orders and order != self.order:
            self.order = order
            self._buttons = self._by_name if order == "names" else dict(enumerate(_IN_ORDER))
            print(f"obot: the controller {self.path} sends its buttons "
                  + ("as it names them" if order == "names" else "one after another, not as it names them"),
                  file=sys.stderr, flush=True)
            if self.uniq:
                try:
                    try:
                        with open(self._remembered) as f:
                            known = json.load(f)
                    except (OSError, ValueError):
                        known = {}
                    known[self.uniq] = {"order": order, "where": self.where}
                    os.makedirs(os.path.dirname(self._remembered), exist_ok=True)
                    with open(self._remembered + ".part", "w") as f:
                        json.dump(known, f, indent=1)
                    os.replace(self._remembered + ".part", self._remembered)
                except OSError:   # (not remembered, then: the buttons tell again next time)
                    pass

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        self._close_keys()

    def _close_keys(self) -> None:
        if self._keys_fd >= 0:
            os.close(self._keys_fd)
            self._keys_fd = -1
        self._back_key = False

    def _poll_keys(self) -> None:
        while self._keys_fd >= 0:
            try:
                data = os.read(self._keys_fd, _INPUT_EVENT.size * 64)
            except BlockingIOError:
                return
            except OSError:
                data = b""
            if not data:
                self._close_keys()
                return
            for offset in range(0, len(data) - _INPUT_EVENT.size + 1, _INPUT_EVENT.size):
                _, _, kind, code, value = _INPUT_EVENT.unpack_from(data, offset)
                if kind == _EV_KEY and code == _KEY_BACK:
                    self._back_key = value != 0
                    if value:
                        self._tells("names")

    def poll(self) -> GamepadState:
        """Apply every pending event and return the current state.

        A controller that disappears (unplugged, out of range) reads as neutral and
        `connected` turns false; the caller's deadman logic then stops the robot.
        """
        while self.connected:
            try:
                data = os.read(self._fd, _EVENT.size * 64)
            except BlockingIOError:
                break
            except OSError:
                self.connected = False
                break
            if not data:
                self.connected = False
                break
            for offset in range(0, len(data) - _EVENT.size + 1, _EVENT.size):
                _, value, kind, number = _EVENT.unpack_from(data, offset)
                opening = bool(kind & _TYPE_INIT)
                kind &= ~_TYPE_INIT
                if kind == _TYPE_AXIS:
                    if opening and value <= -32767 and number in self._sticks:
                        value = 0   # nothing heard of it yet (see above)
                    self._raw_axes[number] = value / 32767.0
                elif kind == _TYPE_BUTTON:
                    self._raw_buttons[number] = bool(value)
                    if value and self.two_orders:
                        # (Menu in order is RB by name, and RB does nothing to a robot
                        # that is not enabled: whoever presses it then means Menu.)
                        if number in _ONLY_IN_ORDER or (
                                number == _MENU_IN_ORDER and self.order is None and not self.robot_active):
                            self._tells("numbers")
                        elif number in _ONLY_BY_NAME:
                            self._tells("names")
        self._poll_keys()
        return self.state()

    def state(self) -> GamepadState:
        pad = GamepadState()
        if not self.connected:
            return pad
        named = {name: self._raw_axes.get(self._axes.get(name), 0.0)
                 for name in ("lx", "ly", "rx", "ry", "dpad_x", "dpad_y")}
        pad.axes = [named["lx"], named["ly"], named["rx"], named["ry"]]
        for number, index in self._buttons.items():
            pad.buttons[index] = 1.0 if self._raw_buttons.get(number) else 0.0
        if self._back_key:
            pad.buttons[mapper.BTN_BACK] = 1.0
        # Triggers rest at -1 and reach +1 when pulled; a trigger that has not moved since
        # the controller was opened reports 0.
        for name, index in (("lt", mapper.BTN_LT), ("rt", mapper.BTN_RT)):
            raw = self._raw_axes.get(self._axes.get(name))
            pad.buttons[index] = 0.0 if raw is None else (raw + 1.0) / 2.0
        pad.buttons[mapper.BTN_LEFT] = 1.0 if named["dpad_x"] < -0.5 else 0.0
        pad.buttons[mapper.BTN_RIGHT] = 1.0 if named["dpad_x"] > 0.5 else 0.0
        pad.buttons[mapper.BTN_UP] = 1.0 if named["dpad_y"] < -0.5 else 0.0
        pad.buttons[mapper.BTN_DOWN] = 1.0 if named["dpad_y"] > 0.5 else 0.0
        return pad
