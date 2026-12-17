"""`obot oled`: the robot's state on a small OLED on the computer's header.

    obot oled                    until stopped: draws what the robot is doing, whenever it changes
    obot oled --png now.png      the picture it would show, as a file, and nothing on the display

It is drawn like the status screen of the power board and its remote (obot-controller,
obot3/power/common/screen.cppm and font.cppm: the same 5 x 7 letters, the state large and white
on black when it is not good, the battery's voltage beside it), on what such a display has
room for: 128 x 32 or 128 x 64 points against the controller's 128 x 128.

    +--------------------------------+
    | RUN        40.1V               |   obot-rtd's mode and the battery, large
    | MOTORS 2   38C                 |   or what is wrong: LEFT WHEEL: COMM TIMEOUT
    | R2 192.168.0.90                |   the computer's name and address
    +--------------------------------+

What it shows is what this computer knows by itself: obot-rtd's mode (START while it starts,
IDLE, RUN, FAULT, STOP for the emergency stop), the lowest supply voltage the motor boards
measure, and the first fault. With obot-rtd not running it says so, as a fault. A point in
the corner blinks while this program is alive, so that a picture that has stopped can be told
from one that has nothing new to show. The display is cleared when the program ends.

The display is an SSD1306 on I2C ([oled] bus and address in the configuration; a Jetson Nano's
header pins 3 and 5 are bus 1), written to through /dev/i2c-N with nothing but the standard
library. The login needs to be in the group `i2c` (the service has it).
"""

from __future__ import annotations

import fcntl
import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field

from .client import NotRunning, Robot, describe

WIDTH = 128

# The controller's letters (obot3/power/common/font.cppm in obot-controller): capitals, digits and a
# few signs, 5 x 7, drawn here as they look. Small letters are written as capitals.
_PICTURES = {
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.", "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####", "3": "##### ...#. ..#.. ...#. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.", "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.", "9": ".###. #...# #...# .#### ....# ...#. .##..",
    "A": ".###. #...# #...# ##### #...# #...# #...#", "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.", "D": "###.. #..#. #...# #...# #...# #..#. ###..",
    "E": "##### #.... #.... ####. #.... #.... #####", "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####", "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#", "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#", "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.", "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#", "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.", "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.", "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# #...# .#.#. ..#.. ..#.. ..#..", "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    ".": "..... ..... ..... ..... ..... .##.. .##..", ":": "..... .##.. .##.. ..... .##.. .##.. .....",
    "-": "..... ..... ..... ##### ..... ..... .....", "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
    "/": "....# ....# ...#. ..#.. .#... #.... #....", "%": "##..# ##..# ...#. ..#.. .#... #..## #..##",
    "!": "..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..", "?": ".###. #...# ....# ...#. ..#.. ..... ..#..",
    ">": "#.... .#... ..#.. ...#. ..#.. .#... #....", "<": "....# ...#. ..#.. .#... ..#.. ...#. ....#",
    "=": "..... ..... ##### ..... ##### ..... .....",
}  # fmt: skip
FONT = {c: [[p == "#" for p in row] for row in picture.split()] for c, picture in _PICTURES.items()}


def text_width(text: str, scale: int = 1) -> int:
    """How wide a text is at a scale, in points (no space after the last letter)."""
    return len(text) * 6 * scale - scale if text else 0


class Frame:
    """A picture: lit points on dark, as the display shows it."""

    def __init__(self, height: int = 32, width: int = WIDTH):
        self.width, self.height = width, height
        self.lit = bytearray(width * height)

    def clear(self) -> None:
        self.lit[:] = bytes(len(self.lit))

    def set(self, x: int, y: int, lit: bool = True) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.lit[y * self.width + x] = lit

    def get(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height and bool(self.lit[y * self.width + x])

    def fill(self, x0: int, y0: int, width: int, height: int, lit: bool = True) -> None:
        for y in range(y0, y0 + height):
            for x in range(x0, x0 + width):
                self.set(x, y, lit)

    def invert(self, x0: int, y0: int, width: int, height: int) -> None:
        for y in range(y0, y0 + height):
            for x in range(x0, x0 + width):
                self.set(x, y, not self.get(x, y))

    def text(self, x: int, y: int, text: str, scale: int = 1) -> int:
        """Text with its top left corner at (x, y). Returns the x after it, for more."""
        for character in text.upper():
            for row, points in enumerate(FONT.get(character, ())):
                for column, point in enumerate(points):
                    if point:
                        self.fill(x + column * scale, y + row * scale, scale, scale)
            x += 6 * scale
        return x

    def text_centred(self, x: int, y: int, text: str, scale: int = 1) -> None:
        self.text(x - text_width(text, scale) // 2, y, text, scale)

    def pages(self) -> list[bytes]:
        """The picture as the display takes it: 8 rows a page, a byte a column, the top row
        its lowest bit."""
        out = []
        for top in range(0, self.height, 8):
            out.append(bytes(sum(self.lit[(top + k) * self.width + x] << k for k in range(8))
                             for x in range(self.width)))
        return out

    def rows(self) -> list[str]:
        """The picture as text, for looking at and for tests."""
        return ["".join("#" if self.lit[y * self.width + x] else "." for x in range(self.width))
                for y in range(self.height)]


# --- what to show --------------------------------------------------------------------------


@dataclass
class Status:
    banner: str = "FAULT"       # the state, large
    bad: bool = True            # white on black
    volts: float | None = None  # the battery, as the motor boards measure it
    detail: str = ""            # the line under them
    place: str = ""             # the last line: who and where this computer is
    alive: bool = False         # the blinking point

    def same_picture(self, other: Status | None) -> bool:
        return other is not None and self == other


_BANNERS = {"init": ("START", False), "idle": ("IDLE", False), "active": ("RUN", False), "fault": ("FAULT", True),
            "estop": ("STOP", True)}
MOST = WIDTH // 6   # letters in a line


def _words(name: str) -> str:
    return name.replace("_joint", "").replace("_", " ").upper()


def status_of(state: dict | None, why: str = "") -> Status:
    """What to show for a state as obot.client.describe gives it; None: obot-rtd is not running
    (`why`: what it last said, if that is known)."""
    if state is None:
        return Status("FAULT", True, None, (why or "CONTROL PROGRAM ?")[:MOST])
    banner, bad = _BANNERS.get(state["mode"], (state["mode"].upper()[:5], True))
    known = [v for v in state.get("battery_voltages", state.get("bus_voltage")) or [] if v and v > 1.0]
    joints = state.get("joints") or []
    wrong = next((j for j in joints if j["faults"]), None)
    if wrong is not None:
        detail = f"{_words(wrong['name'])}: {_words(wrong['faults'][0])}"
        if len(detail) > MOST:   # the fault is what matters; of the name, what there is room for
            detail = f"{_words(wrong['name'])[:max(0, MOST - 2 - len(_words(wrong['faults'][0])))]}: " \
                     f"{_words(wrong['faults'][0])}"
    elif state.get("faults"):
        detail = " ".join(_words(f) for f in state["faults"])
    else:
        warm = [t for t in state.get("temperature") or [] if t and t > 1.0]
        detail = f"MOTORS {len(joints)}" + (f"   {max(warm):.0f}C" if warm else "")
    return Status(banner, bad, min(known) if known else None, detail[:MOST])


def place() -> str:
    """This computer's name and the address it is reached at ("R2 192.168.0.90")."""
    name = socket.gethostname().split(".")[0]
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))   # (sends nothing: asks which address would be used to get out)
        address = probe.getsockname()[0]
    except OSError:
        address = "NO NETWORK"
    finally:
        probe.close()
    return f"{name} {address}"[:MOST]


def draw(frame: Frame, status: Status) -> None:
    frame.clear()
    volts = "--.-V" if status.volts is None else f"{status.volts:.1f}V"
    if frame.height >= 64:
        frame.text_centred(frame.width // 2, 3, status.banner, 3)
        if status.bad:
            frame.invert(0, 0, frame.width, 27)
        frame.text(4, 35, "BATTERY")
        frame.text(frame.width - 4 - text_width(volts, 2), 31, volts, 2)
        frame.text(1, 47, status.detail)
        frame.text(1, 56, status.place)
    else:
        frame.text_centred(32, 1, status.banner, 2)
        if status.bad:
            frame.invert(0, 0, 64, 16)
        frame.text_centred(96, 1, volts, 2)
        frame.text(1, 17, status.detail)
        frame.text(1, 25, status.place)
    if status.alive:
        frame.set(frame.width - 1, frame.height - 1)


# --- the display ---------------------------------------------------------------------------

I2C_SLAVE = 0x0703


class Ssd1306:
    """An SSD1306 display of 128 x 32 or 128 x 64 on I2C. Only the pages that changed are sent."""

    def __init__(self, bus: int = 1, address: int = 0x3C, height: int = 32, flip: bool = False, contrast: int = 0x60,
                 device: str | None = None):
        self.height = height
        self._shown: list[bytes | None] = [None] * (height // 8)
        self._fd = os.open(device or f"/dev/i2c-{bus}", os.O_RDWR)
        if device is None:
            fcntl.ioctl(self._fd, I2C_SLAVE, address)
        self.command(
            0xAE,                            # off while it is set up
            0xD5, 0x80,                      # clock
            0xA8, height - 1,                # rows
            0xD3, 0x00, 0x40,                # no offset, start at row 0
            0x8D, 0x14,                      # its own charge pump for the panel's voltage
            0x20, 0x00,                      # bytes fill a page from left to right, then the next page
            0xA0 if flip else 0xA1,          # which side is left
            0xC0 if flip else 0xC8,          # which side is up
            0xDA, 0x12 if height == 64 else 0x02,   # how the rows are wired
            0x81, contrast,
            0xD9, 0xF1, 0xDB, 0x40,
            0xA4, 0xA6,                      # show the memory, lit = 1
        )
        self.show(Frame(height))
        self.command(0xAF)

    def command(self, *values: int) -> None:
        os.write(self._fd, bytes([0x00, *values]))

    def show(self, frame: Frame) -> None:
        for number, page in enumerate(frame.pages()):
            if page != self._shown[number]:
                self.command(0x21, 0, WIDTH - 1, 0x22, number, number)
                os.write(self._fd, b"\x40" + page)
                self._shown[number] = page

    def close(self) -> None:
        """Dark, so that an old picture is not taken for the state."""
        try:
            self.show(Frame(self.height))
            self.command(0xAE)
        finally:
            os.close(self._fd)


# --- the program ---------------------------------------------------------------------------


@dataclass
class Watch:
    """obot-rtd's state as the display wants it, connecting again when the daemon is new."""

    shm_name: str = "obot"
    robot: Robot | None = None
    why: str = ""
    _tried: float = field(default=-1e9)

    def status(self) -> Status:
        now = time.monotonic()
        if self.robot is not None and not self.robot.alive():
            self.robot.close()
            self.robot = None
        if self.robot is None and now - self._tried >= 1.0:
            self._tried = now
            try:
                self.robot = Robot(self.shm_name)
            except NotRunning:
                pass
            if self.robot is None:
                self.why = last_words()
        state = self.robot.state() if self.robot is not None else None
        return status_of(None if state is None else describe(state, self.robot.info), self.why)


def last_words(unit: str = "obot-rtd") -> str:
    """Why the daemon is not running, if its log says: the last thing it wrote, short enough for a
    line ("NO BOARD NAMED WL" of "obot-rtd: usb: no board named wl; boards present: none")."""
    try:
        log = subprocess.run(["journalctl", "-u", unit, "-n", "20", "--no-pager", "-o", "cat"], capture_output=True,
                             text=True, errors="replace", timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    said = [line.split(": ", 1)[1] for line in log.splitlines() if line.startswith(unit + ": ")]
    if not said:
        return ""
    text = said[-1].split(";")[0].strip()
    while len(text) > MOST and ": " in text:   # (which part of the program said it matters least)
        text = text.split(": ", 1)[1]
    return text.upper()


def png(frame: Frame, scale: int = 4) -> bytes:
    """The picture as a PNG file, each point `scale` pixels across: lit is white."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b""
    for y in range(frame.height):
        row = b"\x00" + b"".join((b"\xff" if frame.get(x, y) else b"\x10") * scale for x in range(frame.width))
        rows += row * scale
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", frame.width * scale, frame.height * scale, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def run(shm_name: str = "obot", bus: int = 1, address: int = 0x3C, height: int = 32, flip: bool = False,
        contrast: int = 0x60, picture: str | None = None, device: str | None = None,
        seconds: float | None = None) -> int:
    """Show the state until stopped (or for `seconds`). `picture`: write one picture to that
    file instead. `device`: a file in place of the I2C bus, for tests."""
    watch = Watch(shm_name)
    frame = Frame(height)
    if picture:
        status = watch.status()
        status.place, status.alive = place(), True
        draw(frame, status)
        with open(picture, "wb") as f:
            f.write(png(frame))
        return 0
    display = Ssd1306(bus, address, height, flip, contrast, device)
    stop = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.append(True))
    shown, where, asked, began = None, "", -1e9, time.monotonic()
    try:
        while not stop and (seconds is None or time.monotonic() - began < seconds):
            now = time.monotonic()
            if now - asked >= 5.0:   # (the address changes seldom)
                where, asked = place(), now
            status = watch.status()
            status.place, status.alive = where, int(now) % 2 == 0
            if not status.same_picture(shown):
                draw(frame, status)
                display.show(frame)
                shown = status
            time.sleep(0.25)
    finally:
        display.close()
    return 0
