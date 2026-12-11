"""The battery, as far as the motor boards' bus voltage tells it.

There is no current sensor: whether the battery is on its charger is read from how the
voltage goes while the wheels stand still. On the charger it climbs steadily (r1 on
2026-12-11, 10 cells at about 37 V: 2 V an hour, with readings within 0.015 V of each
other); standing off it, it sinks slowly or stays. Driving pulls it down, and after a drive
it comes back up for a while by itself, which is not charging: so the trend counts only from
SETTLE_S after the wheels last moved. Putting the charger on or taking it off also shows as a
jump (up or down) within a few seconds.

Battery.update() takes the voltage and whether the wheels are still, once a second or so;
describe() is for status, and refuse() says why the base should not set off, or None."""

from __future__ import annotations

import collections
import math

# A 10-cell lithium-ion pack at rest, volts per cell to how full (roughly): for status only.
CELL_FULL = ((3.30, 0), (3.50, 8), (3.60, 18), (3.70, 40), (3.80, 58), (3.90, 72), (4.00, 84), (4.10, 94),
             (4.20, 100))


class Battery:
    WINDOW_S = 120.0  # s: the trend is the straight line through the still readings of this long
    SETTLE_S = 120.0  # s: after the wheels stood still this long, the voltage no longer comes back by itself
    RISE = 0.5 / 3600  # V/s: climbing faster than this, still and settled, is charging (seen: 2 V/h)
    JUMP = 0.15  # V: a jump this big within JUMP_S, standing still, is the charger put on or taken off
    JUMP_S = 6.0

    def __init__(self, low: float = 34.0, empty: float = 33.0, cells: int = 10):
        self.low, self.empty, self.cells = low, empty, cells
        self._still: collections.deque[tuple[float, float]] = collections.deque()
        self._moved = -math.inf  # when the wheels last turned
        self._jumped = 0.0  # +1: last jump was up (charger on), -1: down (charger off)
        self.volts: float | None = None
        self.rate: float | None = None  # V/s, the trend standing still (None: not settled long enough)
        self.charging = False

    def update(self, t: float, volts: float | None, still: bool) -> None:
        if volts is None or not math.isfinite(volts) or volts < 1.0:
            return
        if not still:
            self._moved = t
            self._still.clear()
            self.rate = None
            self.charging = False   # (a base on its charger does not drive off: or it is no longer on it)
            self._jumped = 0.0
            self.volts = volts
            return
        self._still.append((t, volts))
        while self._still and t - self._still[0][0] > self.WINDOW_S:
            self._still.popleft()
        recent = sorted(v for s, v in self._still if t - s <= 2.0)
        self.volts = recent[len(recent) // 2]
        before = sorted(v for s, v in self._still if self.JUMP_S <= t - s <= self.JUMP_S + 2.0)
        if before:
            jump = self.volts - before[len(before) // 2]
            if abs(jump) >= self.JUMP and math.copysign(1.0, jump) != self._jumped:
                self._jumped = math.copysign(1.0, jump)
                self._still = collections.deque((s, v) for s, v in self._still if t - s < 2.0)  # (a new trend)
                self.charging = jump > 0
                self.rate = None
                return
        span = self._still[-1][0] - self._still[0][0] if self._still else 0.0
        if t - self._moved < self.SETTLE_S or span < 0.75 * self.WINDOW_S:
            self.rate = None
            return
        ts = [s for s, _ in self._still]
        vs = [v for _, v in self._still]
        tm, vm = sum(ts) / len(ts), sum(vs) / len(vs)
        den = sum((s - tm) ** 2 for s in ts)
        self.rate = sum((s - tm) * (v - vm) for s, v in zip(ts, vs, strict=True)) / den if den else 0.0
        if self.rate > self.RISE:
            self.charging = True
        elif self._jumped <= 0 and self.rate < self.RISE / 4:
            self.charging = False   # (put on with no jump seen, and now no longer climbing: off, or full)

    @property
    def percent(self) -> float | None:
        """How full, roughly, from the voltage at rest (None while charging or driving: it reads wrong)."""
        if self.volts is None or self.charging or self.rate is None:
            return None
        cell = self.volts / self.cells
        for (v0, p0), (v1, p1) in zip(CELL_FULL, CELL_FULL[1:], strict=False):
            if cell <= v1:
                return float(p0 if cell <= v0 else p0 + (p1 - p0) * (cell - v0) / (v1 - v0))
        return 100.0

    def describe(self) -> dict:
        return {"volts": None if self.volts is None else round(self.volts, 2), "charging": self.charging,
                "rate": None if self.rate is None else round(self.rate * 3600, 2),   # V/h
                "percent": None if self.percent is None else round(self.percent),
                "low": self.volts is not None and self.volts < self.low,
                "empty": self.volts is not None and self.volts < self.empty}

    def refuse(self) -> str | None:
        """Why the base should not set off now, or None."""
        if self.charging:
            return "it looks to be on its charger (the battery's voltage is climbing): unplug it first"
        if self.volts is not None and self.volts < self.empty:
            return f"the battery is too low ({self.volts:.1f} V, {self.empty:g} V at least): charge it first"
        return None


def text(b: dict | None) -> str:
    """Battery status in words, from Battery.describe()."""
    if not b or b.get("volts") is None:
        return "battery: not known"
    said = f"battery: {b['volts']:.1f} V"
    if b.get("charging"):
        said += ", charging" + (f" ({b['rate']:+.1f} V/h)" if b.get("rate") is not None else "")
    elif b.get("percent") is not None:
        said += f", about {b['percent']}% full" + (f" ({b['rate']:+.2f} V/h standing)" if b.get("rate") else "")
    if b.get("empty"):
        said += ", TOO LOW TO DRIVE"
    elif b.get("low"):
        said += ", LOW"
    return said
