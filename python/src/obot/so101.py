#!/usr/bin/env python3
"""Set up the Feetech STS3215 servos of an SO-101 arm with nothing but pyserial.

Runs on its own (``python3 so101.py ...``); it needs only pyserial, not LeRobot.

Indexing: new servos all answer as ID 1. Connect ONE servo to the adapter at a time
and give it its joint's ID:

    so101.py setid gripper        # then wrist_roll, wrist_flex, elbow_flex, ...

Calibrating, with the whole arm connected (torque stays off, move the arm by hand):

    so101.py middle               # every joint in the middle of its travel first
    so101.py range 60             # then move each joint through its whole travel

``middle`` sets each servo's homing offset so that the pose it is in now reads 2047.
``range`` records the lowest and highest position of every joint, writes them into
the servos as their position limits and saves them, with the offsets, in a JSON file
in LeRobot's calibration layout. The wrist roll turns all the way round; it keeps
0..4095.

Other commands: ``scan`` (find servos at every baud rate), ``show`` (what the servos
hold), ``watch`` (positions, live), ``reset`` (offsets 0 and limits 0..4095).

Nothing here turns a motor's torque on.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time

import serial

JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
FULL_TURN = {"wrist_roll"}
BAUDS = {0: 1_000_000, 1: 500_000, 2: 250_000, 3: 128_000, 4: 115_200, 5: 76_800, 6: 57_600, 7: 38_400}
BROADCAST = 0xFE

PING, READ, WRITE = 0x01, 0x02, 0x03

# STS3215 control table (address, size). EEPROM up to 39, RAM from 40.
FIRMWARE = (0, 2)
MODEL = (3, 2)
ID = (5, 1)
BAUD = (6, 1)
MIN_LIMIT = (9, 2)
MAX_LIMIT = (11, 2)
OFFSET = (31, 2)  # sign in bit 11
MODE = (33, 1)
TORQUE = (40, 1)
LOCK = (55, 1)  # 0 lets EEPROM be written
POSITION = (56, 2)
VOLTAGE = (62, 1)
TEMPERATURE = (63, 1)

HALF = 2047
MAX_OFFSET = 2047


class Bus:
    def __init__(self, port: str, baud: int = 1_000_000, timeout: float = 0.02):
        self.ser = serial.Serial(port, baud, timeout=timeout)

    def baud(self, baud: int) -> None:
        self.ser.baudrate = baud
        time.sleep(0.01)

    def send(self, sid: int, instr: int, params: bytes = b"") -> None:
        body = bytes([sid, len(params) + 2, instr]) + params
        self.ser.reset_input_buffer()
        self.ser.write(b"\xff\xff" + body + bytes([~sum(body) & 0xFF]))
        self.ser.flush()

    def reply(self) -> tuple[int, int, bytes] | None:
        """(id, error, params) of the next packet, or None."""
        prev = b""
        while True:
            c = self.ser.read(1)
            if not c:
                return None
            if prev == b"\xff" and c == b"\xff":
                break
            prev = c
        head = self.ser.read(2)
        if len(head) < 2:
            return None
        sid, n = head
        if sid == 0xFF:  # a third 0xFF before the id
            more = self.ser.read(1)
            if not more:
                return None
            sid, n = n, more[0]
        rest = self.ser.read(n)
        if len(rest) < n or n < 2:
            return None
        if (~(sid + n + sum(rest[:-1]))) & 0xFF != rest[-1]:
            return None
        return sid, rest[0], rest[1:-1]

    def ping(self, sid: int) -> bool:
        self.send(sid, PING)
        r = self.reply()
        return r is not None and r[0] == sid

    def broadcast_ping(self, wait: float = 0.05) -> list[int]:
        self.send(BROADCAST, PING)
        found, end = [], time.monotonic() + wait
        while time.monotonic() < end:
            r = self.reply()
            if r is not None:
                found.append(r[0])  # twice if two servos share an id
        return found

    def read(self, sid: int, reg: tuple[int, int]) -> int:
        addr, size = reg
        for _ in range(3):
            self.send(sid, READ, bytes([addr, size]))
            r = self.reply()
            if r is not None and r[0] == sid and len(r[2]) == size:
                return int.from_bytes(r[2], "little")
        raise OSError(f"servo {sid}: no answer reading address {addr}")

    def write(self, sid: int, reg: tuple[int, int], value: int) -> None:
        addr, size = reg
        data = bytes([addr]) + (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
        for _ in range(3):
            self.send(sid, WRITE, data)
            r = self.reply()
            if r is not None and r[0] == sid:
                if r[1]:
                    raise OSError(f"servo {sid}: error {r[1]:#04x} writing address {addr}")
                return
        raise OSError(f"servo {sid}: no answer writing address {addr}")

    def write_eeprom(self, sid: int, values: list[tuple[tuple[int, int], int]]) -> None:
        """Torque off, unlock, write, lock again."""
        self.write(sid, TORQUE, 0)
        self.write(sid, LOCK, 0)
        try:
            for reg, value in values:
                self.write(sid, reg, value)
        finally:
            self.write(sid, LOCK, 1)


def to_offset(v: int) -> int:
    """Homing offset as the servo stores it: magnitude in bits 0-10, sign in bit 11."""
    return (abs(v) & 0x7FF) | (0x800 if v < 0 else 0)


def from_offset(raw: int) -> int:
    return -(raw & 0x7FF) if raw & 0x800 else raw & 0x7FF


def find_port(port: str | None) -> str:
    if port:
        return port
    ports = sorted(glob.glob("/dev/serial/by-id/*")) or sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if len(ports) != 1:
        sys.exit(f"give --port; found {ports or 'no serial port'}")
    return ports[0]


def joint_id(name: str) -> int:
    if name.isdigit():
        return int(name)
    if name not in JOINTS:
        sys.exit(f"unknown joint {name!r}; one of {', '.join(JOINTS)} or a number")
    return JOINTS[name]


def name_of(sid: int) -> str:
    return next((n for n, i in JOINTS.items() if i == sid), f"id {sid}")


def present(bus: Bus) -> dict[str, int]:
    missing = [n for n, i in JOINTS.items() if not bus.ping(i)]
    if missing:
        sys.exit(f"no answer from {', '.join(missing)}; check cables and power, or run scan")
    return {n: i for n, i in JOINTS.items()}


def cmd_scan(bus: Bus, args) -> None:
    any_found = False
    for baud in BAUDS.values():
        bus.baud(baud)
        found = set(bus.broadcast_ping())
        for sid in range(0, 13):
            if sid not in found and bus.ping(sid):
                found.add(sid)
        if found:
            any_found = True
            print(f"{baud:>9} baud: " + ", ".join(f"{s} ({name_of(s)})" for s in sorted(found)))
    if not any_found:
        print("no servo answered (power on? adapter's jumpers on B for the servo bus?)")


def cmd_setid(bus: Bus, args) -> None:
    new = joint_id(args.joint)
    seen = []
    for code, baud in BAUDS.items():
        bus.baud(baud)
        for sid in bus.broadcast_ping():
            seen.append((sid, code, baud))
    if len(seen) != 1:
        where = ", ".join(f"id {s} at {b}" for s, _, b in seen) or "none"
        sys.exit(f"connect exactly one servo; answering: {where}")
    sid, code, baud = seen[0]
    bus.baud(baud)
    model = bus.read(sid, MODEL)
    bus.write(sid, TORQUE, 0)
    bus.write(sid, LOCK, 0)
    if sid != new:
        bus.send(sid, WRITE, bytes([ID[0], new]))  # the answer may carry either id
        bus.reply()
    if code != 0:
        bus.send(new, WRITE, bytes([BAUD[0], 0]))  # may answer at either rate
        time.sleep(0.05)
    bus.baud(BAUDS[0])
    time.sleep(0.05)
    if bus.ping(new):
        bus.write(new, LOCK, 1)
    else:
        sys.exit(f"servo was id {sid} at {baud} baud; it does not answer as {new} at 1000000")
    print(f"servo (model {model}) was id {sid} at {baud} baud, now id {new} ({name_of(new)}) at 1000000 baud")


def cmd_show(bus: Bus, args) -> None:
    print(
        f"{'joint':<14}{'id':>3}{'pos':>6}{'offset':>8}{'min':>6}{'max':>6}{'mode':>5}{'torque':>7}{'volt':>6}{'temp':>5}"
    )
    for name, sid in JOINTS.items():
        if not bus.ping(sid):
            print(f"{name:<14}{sid:>3}  no answer")
            continue
        r = {
            k: bus.read(sid, reg)
            for k, reg in [
                ("pos", POSITION),
                ("off", OFFSET),
                ("min", MIN_LIMIT),
                ("max", MAX_LIMIT),
                ("mode", MODE),
                ("tq", TORQUE),
                ("v", VOLTAGE),
                ("t", TEMPERATURE),
            ]
        }
        print(
            f"{name:<14}{sid:>3}{r['pos']:>6}{from_offset(r['off']):>8}{r['min']:>6}{r['max']:>6}"
            f"{r['mode']:>5}{r['tq']:>7}{r['v'] / 10:>6.1f}{r['t']:>5}"
        )


def cmd_watch(bus: Bus, args) -> None:
    ids = present(bus)
    print("  ".join(f"{n:>13}" for n in ids))
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        print("  ".join(f"{bus.read(i, POSITION):>13}" for i in ids.values()), flush=True)
        time.sleep(0.2)


def cmd_reset(bus: Bus, args) -> None:
    for name, sid in present(bus).items():
        bus.write_eeprom(sid, [(OFFSET, 0), (MIN_LIMIT, 0), (MAX_LIMIT, 4095)])
        print(f"{name}: offset 0, limits 0..4095")


def cmd_middle(bus: Bus, args) -> None:
    for sid in present(bus).values():
        bus.write(sid, TORQUE, 0)
    for name, sid in JOINTS.items():
        pos = bus.read(sid, POSITION)
        old = from_offset(bus.read(sid, OFFSET))
        raw = (pos + old) % 4096
        off = max(-MAX_OFFSET, min(MAX_OFFSET, raw - HALF))
        bus.write_eeprom(sid, [(OFFSET, to_offset(off)), (MIN_LIMIT, 0), (MAX_LIMIT, 4095)])
        now = bus.read(sid, POSITION)
        print(f"{name:<14} raw {raw:>5}  offset {off:>6}  reads {now:>5}")


def cmd_range(bus: Bus, args) -> None:
    ids = present(bus)
    for sid in ids.values():
        bus.write(sid, TORQUE, 0)
    lo = {n: bus.read(i, POSITION) for n, i in ids.items()}
    hi = dict(lo)
    print("move every joint through its whole travel, gently, to both ends")
    print("  ".join(f"{n:>17}" for n in ids))
    end, shown = time.monotonic() + args.seconds, 0.0
    while time.monotonic() < end:
        for n, i in ids.items():
            p = bus.read(i, POSITION)
            lo[n], hi[n] = min(lo[n], p), max(hi[n], p)
        if time.monotonic() - shown > 0.5:
            shown = time.monotonic()
            row = "  ".join(f"{lo[n]:>8}..{hi[n]:<7}" for n in ids)
            print(f"{row}  {int(end - shown):>3} s left", flush=True)
    for n in FULL_TURN:
        lo[n], hi[n] = 0, 4095
    small = [n for n in ids if hi[n] - lo[n] < 200]
    if small:
        sys.exit(f"not saved: {', '.join(small)} hardly moved; run range again")
    calib = {}
    for n, i in ids.items():
        bus.write_eeprom(i, [(MIN_LIMIT, lo[n]), (MAX_LIMIT, hi[n])])
        calib[n] = {
            "id": i,
            "drive_mode": 0,
            "homing_offset": from_offset(bus.read(i, OFFSET)),
            "range_min": lo[n],
            "range_max": hi[n],
        }
        print(f"{n:<14} {lo[n]:>5} .. {hi[n]:<5} offset {calib[n]['homing_offset']}")
    with open(args.out, "w") as f:
        json.dump(calib, f, indent=4)
    print(f"saved {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="serial port (default: the only one there is)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="find servos at every baud rate")
    s = sub.add_parser("setid", help="give the one connected servo a joint's id")
    s.add_argument("joint", help=f"{', '.join(JOINTS)} or a number")
    sub.add_parser("show", help="what the six servos hold")
    s = sub.add_parser("watch", help="print positions")
    s.add_argument("seconds", type=float, nargs="?", default=10)
    sub.add_parser("reset", help="offsets 0, limits 0..4095")
    sub.add_parser("middle", help="the pose now reads 2047 on every joint")
    s = sub.add_parser("range", help="record each joint's travel, write limits, save JSON")
    s.add_argument("seconds", type=float, nargs="?", default=60)
    s.add_argument("--out", default="so101_calibration.json")
    args = p.parse_args()
    bus = Bus(find_port(args.port))
    globals()[f"cmd_{args.cmd}"](bus, args)


if __name__ == "__main__":
    main()
