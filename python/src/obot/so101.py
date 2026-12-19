#!/usr/bin/env python3
"""Set up the Feetech STS3215 servos of an SO-101 arm with nothing but pyserial.

Runs on its own (``python3 so101.py ...``); it needs only pyserial, not LeRobot.

Indexing: new servos all answer as ID 1. Add them to the bus one at a time, starting
at the gripper, and give each new one its joint's ID; servos already given theirs
can stay connected:

    so101.py setid gripper        # then wrist_roll, wrist_flex, elbow_flex, ...

Calibrating, with the arm connected (torque stays off, move the arm by hand):

    so101.py range 60             # move each joint through its whole travel

``range`` follows every joint (also across the encoder's wrap from 4095 to 0), sets
its homing offset so the middle of the travel reads 2047, writes the two ends into
the servo as its position limits and saves offsets and limits in a JSON file in
LeRobot's calibration layout. Joints that were not moved keep what they had, so it
can be run again for a few joints. The wrist roll turns all the way round; it keeps
the limits 0..4095.

Other commands: ``scan`` (find servos at every baud rate), ``show`` (what the servos
hold), ``watch`` (positions, live), ``reset`` (offsets 0 and limits 0..4095).

Only ``dance`` and ``throw`` turn torque on: they rise from the pose the arm is in,
move at reduced torque, go back to that pose and turn torque off again.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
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
ACCELERATION = (41, 1)
GOAL = (42, 2)
GOAL_SPEED = (46, 2)
TORQUE_LIMIT = (48, 2)  # RAM, 1000 = full
LOAD = (60, 2)  # sign in bit 10
SYNC_WRITE = 0x83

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

    def alone(self, sid: int) -> bool:
        """False if two servos seem to answer as sid: replies collide or come twice."""
        for _ in range(5):
            self.send(sid, READ, bytes(POSITION))
            r = self.reply()
            time.sleep(0.005)
            if r is None or r[0] != sid or self.ser.in_waiting:
                return False
        return True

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

    def sync_write(self, reg: tuple[int, int], values: dict[int, int]) -> None:
        """One packet, no answer: the same register on several servos."""
        addr, size = reg
        params = bytes([addr, size])
        for sid, v in values.items():
            params += bytes([sid]) + (v & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
        self.send(BROADCAST, SYNC_WRITE, params)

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
    there = {n: i for n, i in JOINTS.items() if bus.ping(i)}
    if not there:
        sys.exit("no joint answers; check cables and power, or run scan")
    missing = [n for n in JOINTS if n not in there]
    if missing:
        print(f"not answering: {', '.join(missing)}")
    return there


def find_all(bus: Bus) -> list[tuple[int, int, int]]:
    """(id, baud code, baud) of every servo with an id up to 20, at every baud rate."""
    seen = []
    for code, baud in BAUDS.items():
        bus.baud(baud)
        ids = {s for s in bus.broadcast_ping() if s > 20}
        ids |= {s for s in range(21) if bus.ping(s)}
        seen += [(s, code, baud) for s in sorted(ids)]
    bus.baud(BAUDS[0])
    return seen


def cmd_scan(bus: Bus, args) -> None:
    seen = find_all(bus)
    for baud in BAUDS.values():
        here = [s for s, _, b in seen if b == baud]
        if here:
            print(f"{baud:>9} baud: " + ", ".join(f"{s} ({name_of(s)})" for s in here))
    if not seen:
        print("no servo answered (power on? adapter's jumpers on B for the servo bus?)")


def cmd_setid(bus: Bus, args) -> None:
    new = joint_id(args.joint)
    seen = find_all(bus)
    others = set(JOINTS.values()) - {new, 1}  # 1 is also every new servo's id
    fresh = [(s, c, b) for s, c, b in seen if not (s in others and c == 0)]
    if not fresh:
        sys.exit(
            "no new servo answers; "
            + (f"{name_of(new)} already answers as {new}" if (new, 0, BAUDS[0]) in seen else "check its cable")
        )
    if len(fresh) > 1:
        sys.exit("more than one servo could be the new one: " + ", ".join(f"id {s} at {b}" for s, _, b in fresh))
    sid, code, baud = fresh[0]
    if sid == new and code == 0:
        print(f"servo {new} ({name_of(new)}) already has that id at 1000000 baud")
        return
    if sid != new and any(s == new for s, c, _ in seen if c == 0):
        sys.exit(f"id {new} is already taken on the bus")
    bus.baud(baud)
    if not bus.alone(sid):
        sys.exit(f"two or more servos seem to answer as id {sid}; connect only one new servo")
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
    print("on the bus now: " + ", ".join(f"{s} ({name_of(s)})" for s in JOINTS.values() if bus.ping(s)))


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


def ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


STEPS_PER_DEG = 4096 / 360


class Show:
    """Torque on at the pose the arm is in, moves kept 60 steps inside the limits, and
    on the way out back to that pose and torque off."""

    def __init__(self, bus: Bus, torque: int):
        self.bus, self.torque = bus, torque
        self.ids = present(bus)
        if len(self.ids) < len(JOINTS):
            sys.exit("needs all six joints")
        self.lim = {n: (bus.read(i, MIN_LIMIT) + 60, bus.read(i, MAX_LIMIT) - 60) for n, i in self.ids.items()}
        self.rest = {n: float(bus.read(i, POSITION)) for n, i in self.ids.items()}
        self.mid = {n: (lo + hi) / 2 for n, (lo, hi) in self.lim.items()}
        self.span = {n: (hi - lo) / 2 for n, (lo, hi) in self.lim.items()}
        self.here = dict(self.rest)

    def clamp(self, pose: dict[str, float]) -> dict[int, int]:
        return {self.ids[n]: int(max(self.lim[n][0], min(self.lim[n][1], v))) for n, v in pose.items()}

    def go(self, pose: dict[str, float]) -> None:
        self.here = dict(pose)
        self.bus.sync_write(GOAL, self.clamp(pose))

    def move(self, b: dict[str, float], seconds: float) -> None:
        a, t0 = dict(self.here), time.monotonic()
        b = {**a, **b}
        while (t := (time.monotonic() - t0) / seconds) < 1:
            k = ease(t)
            self.go({n: a[n] + (b[n] - a[n]) * k for n in a})
            time.sleep(0.02)
        self.go(b)

    def too_warm(self) -> bool:
        hot = {n: self.bus.read(i, TEMPERATURE) for n, i in self.ids.items()}
        if max(hot.values()) > 55:
            print(f"too warm, stopping: {hot}")
            return True
        return False

    def __enter__(self) -> Show:
        print("start pose: " + ", ".join(f"{n} {p:.0f}" for n, p in self.rest.items()))
        for n, i in self.ids.items():
            self.bus.write(i, GOAL, int(self.rest[n]))
            self.bus.write(i, GOAL_SPEED, 0)
            self.bus.write(i, ACCELERATION, 0)
            self.bus.write(i, TORQUE_LIMIT, self.torque)
        for i in self.ids.values():
            self.bus.write(i, TORQUE, 1)
        return self

    def __exit__(self, *exc) -> None:
        print("back to the start pose")
        self.move(self.rest, 4.0)
        time.sleep(0.8)
        for i in self.ids.values():
            self.bus.write(i, TORQUE, 0)
        print("torque off: " + ", ".join(f"{n} {self.bus.read(i, POSITION)}" for n, i in self.ids.items()))


def cmd_dance(bus: Bus, args) -> None:
    with Show(bus, args.torque) as show:
        mid, span, rest = show.mid, show.span, show.rest

        def groove(t: float) -> dict[str, float]:
            beat = 2 * math.pi * t / 1.6  # one sway every 1.6 s
            return {
                "shoulder_pan": rest["shoulder_pan"] + args.pan * math.sin(beat / 2),
                "shoulder_lift": mid["shoulder_lift"] + 0.10 * span["shoulder_lift"] * math.sin(beat),
                "elbow_flex": mid["elbow_flex"] - 0.12 * span["elbow_flex"] * math.sin(beat),
                "wrist_flex": mid["wrist_flex"] + 0.30 * span["wrist_flex"] * math.sin(beat + 1.0),
                "wrist_roll": mid["wrist_roll"] + 500 * math.sin(beat / 2 + 1.5),
                "gripper": mid["gripper"] + 0.48 * span["gripper"] * (1 if math.sin(2 * beat) > 0 else -1),
            }

        print("rising")
        show.move(groove(0.0), 4.0)
        print(f"dancing {args.seconds:.0f} s")
        t0, checked = time.monotonic(), 0.0
        while (t := time.monotonic() - t0) < args.seconds:
            show.go(groove(t))
            if t - checked > 1.0:
                checked = t
                if show.too_warm():
                    break
            time.sleep(0.02)


def cmd_throw(bus: Bus, args) -> None:
    """Pretend to pick up ping pong balls in front and throw them.

    Directions as the SO-101 is calibrated here: the shoulder lift rests at its low end
    (folded back), so up its range is forward; the elbow rests at its high end
    (folded), so up its range bends the forearm down; the middle of every range is
    the arm standing up with the forearm pointing forward. The gripper rests closed,
    at its low end.
    """
    with Show(bus, args.torque) as show:
        mid, rest, lim = show.mid, show.rest, show.lim
        d = STEPS_PER_DEG
        pan = rest["shoulder_pan"]
        shut, wide = lim["gripper"][0] + 60, lim["gripper"][0] + 0.8 * (lim["gripper"][1] - lim["gripper"][0])
        holding = lim["gripper"][0] + 0.25 * (lim["gripper"][1] - lim["gripper"][0])  # a ball in it
        ready = {**mid, "shoulder_pan": pan, "wrist_roll": mid["wrist_roll"], "gripper": shut}
        print("standing up")
        show.move(ready, 4.0)
        for ball in range(args.balls):
            side = 1 if ball % 2 else -1
            print(f"ball {ball + 1}")
            # look down at a ball in front, a little to one side, and open the hand
            show.move({"shoulder_pan": pan + side * args.pan, "wrist_flex": mid["wrist_flex"], "gripper": wide}, 0.8)
            show.move(
                {
                    "shoulder_lift": mid["shoulder_lift"] + args.reach * d,
                    "elbow_flex": mid["elbow_flex"] + 1.5 * args.reach * d,
                },
                1.2,
            )
            time.sleep(0.3)
            show.move({"gripper": holding}, 0.4)  # grab it
            time.sleep(0.2)
            # lift it and wind up: upper arm back a little, forearm up over the shoulder
            show.move(
                {
                    "shoulder_pan": pan - side * args.pan,
                    "shoulder_lift": mid["shoulder_lift"] - 10 * d,
                    "elbow_flex": mid["elbow_flex"] - 70 * d,
                    "wrist_flex": mid["wrist_flex"] - 35 * d,
                    "wrist_roll": mid["wrist_roll"] + side * 30 * d,
                },
                1.2,
            )
            time.sleep(0.25)
            # throw: everything forward fast, let go half way
            fling = {
                "shoulder_lift": mid["shoulder_lift"] + 15 * d,
                "elbow_flex": mid["elbow_flex"] + 10 * d,
                "wrist_flex": mid["wrist_flex"] + 40 * d,
            }
            a, t0 = dict(show.here), time.monotonic()
            while (t := (time.monotonic() - t0) / args.flick) < 1:
                k = ease(t)
                pose = {n: a[n] + (fling[n] - a[n]) * k for n in fling}
                pose["gripper"] = wide if t > 0.45 else holding
                show.go({**show.here, **pose})
                time.sleep(0.01)
            show.go({**show.here, **fling, "gripper": wide})
            time.sleep(0.5)  # watch it fly
            show.move({**ready, "gripper": shut}, 1.0)
            if show.too_warm():
                break


def cmd_reset(bus: Bus, args) -> None:
    for name, sid in present(bus).items():
        bus.write_eeprom(sid, [(OFFSET, 0), (MIN_LIMIT, 0), (MAX_LIMIT, 4095)])
        print(f"{name}: offset 0, limits 0..4095")


def cmd_range(bus: Bus, args) -> None:
    ids = present(bus)
    for sid in ids.values():
        bus.write(sid, TORQUE, 0)
    # follow the angle the encoder sees, offset taken out, unwrapped across 4095 -> 0
    off = {n: from_offset(bus.read(i, OFFSET)) for n, i in ids.items()}
    last = {n: (bus.read(i, POSITION) + off[n]) % 4096 for n, i in ids.items()}
    now = dict(last)
    lo, hi = dict(now), dict(now)
    print("move every joint through its whole travel, gently, to both ends")
    print("  ".join(f"{n:>13}" for n in ids))
    end, shown = time.monotonic() + args.seconds, 0.0
    while time.monotonic() < end:
        for n, i in ids.items():
            raw = (bus.read(i, POSITION) + off[n]) % 4096
            step = (raw - last[n] + 2048) % 4096 - 2048
            last[n] = raw
            now[n] += step
            lo[n], hi[n] = min(lo[n], now[n]), max(hi[n], now[n])
        if time.monotonic() - shown > 0.5:
            shown = time.monotonic()
            row = "  ".join(f"{hi[n] - lo[n]:>13}" for n in ids)
            print(f"{row}   travel so far, {int(end - shown):>3} s left", flush=True)
    calib = {}
    try:
        with open(args.out) as f:
            calib = json.load(f)
    except FileNotFoundError:
        pass
    for n, i in ids.items():
        travel = hi[n] - lo[n]
        if travel < 200:
            print(f"{n:<14} hardly moved ({travel}); kept as it was")
            continue
        if travel > 4000 and n not in FULL_TURN:
            print(f"{n:<14} went more than a full turn ({travel}); kept as it was")
            continue
        middle = (lo[n] + hi[n]) // 2
        base = middle - HALF  # the middle shall read 2047
        offset = max(-MAX_OFFSET, min(MAX_OFFSET, (base + 2048) % 4096 - 2048))
        low = max(0, min(4095, lo[n] - base))
        high = max(0, min(4095, hi[n] - base))
        if n in FULL_TURN:
            low, high = 0, 4095
        bus.write_eeprom(i, [(OFFSET, to_offset(offset)), (MIN_LIMIT, low), (MAX_LIMIT, high)])
        calib[n] = {"id": i, "drive_mode": 0, "homing_offset": offset, "range_min": low, "range_max": high}
        print(f"{n:<14} {low:>5} .. {high:<5} offset {offset:>6}  reads {bus.read(i, POSITION)} now")
    with open(args.out, "w") as f:
        json.dump(calib, f, indent=4)
    print(f"saved {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="serial port (default: the only one there is)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="find servos at every baud rate")
    s = sub.add_parser("setid", help="give the one new servo a joint's id")
    s.add_argument("joint", help=f"{', '.join(JOINTS)} or a number")
    sub.add_parser("show", help="what the six servos hold")
    s = sub.add_parser("watch", help="print positions")
    s.add_argument("seconds", type=float, nargs="?", default=10)
    sub.add_parser("reset", help="offsets 0, limits 0..4095")
    s = sub.add_parser("dance", help="torque on: rise, sway, sit back down, torque off")
    s.add_argument("seconds", type=float, nargs="?", default=20)
    s.add_argument("--torque", type=int, default=500, help="torque limit, 1000 = full (default 500)")
    s.add_argument("--pan", type=int, default=100, help="pan sway around where it is, steps (default 100, ~9 deg)")
    s = sub.add_parser("throw", help="torque on: pretend to pick up balls and throw them")
    s.add_argument("balls", type=int, nargs="?", default=3)
    s.add_argument("--torque", type=int, default=600, help="torque limit, 1000 = full (default 600)")
    s.add_argument("--pan", type=int, default=80, help="pan to either side of where it is, steps (default 80, ~7 deg)")
    s.add_argument("--reach", type=float, default=20, help="lean forward to pick up, degrees (default 20)")
    s.add_argument("--flick", type=float, default=0.35, help="seconds the throw takes (default 0.35)")
    s = sub.add_parser("range", help="record each joint's travel, set offset and limits, save JSON")
    s.add_argument("seconds", type=float, nargs="?", default=60)
    s.add_argument("--out", default="so101_calibration.json")
    args = p.parse_args()
    bus = Bus(find_port(args.port))
    globals()[f"cmd_{args.cmd}"](bus, args)


if __name__ == "__main__":
    main()
