"""The battery: on its charger or not, how full, and how long it has left.

There is no current sensor yet: all of this is read from the motor boards' bus voltage,
and is an estimate.

- On its charger the voltage climbs steadily while the wheels stand still (r1 on 2026-12-11,
  10 cells at about 37 V: 2.2 V an hour, readings within 0.015 V of each other); off it, it
  sinks slowly or stays. Driving pulls it down, and after a drive it comes back up for a while
  by itself, which is not charging: so the trend counts only from SETTLE_S after the wheels
  last moved. Putting the charger on or taking it off shows as a jump (up or down) within a
  few seconds.
- How full: from the voltage at rest, by CELL_FULL. On the charger the voltage reads higher
  than at rest by about the jump seen when it was put on (or taken off): that is taken off
  first (CHARGE_OFFSET until a jump has been seen). While driving the voltage sags: the last
  estimate at rest stands until the wheels have stood still again.
- How long: to full, by how fast it climbs; to empty, by how fast the estimate fell over the
  last USE_WINDOW_S (driving or not), from the readings kept (history()), leaving out the first
  RELAX_S after the charger came off, while the voltage sinks back by itself.

With a current sensor (the power board: a 2 mOhm shunt) update() takes `amps` (positive:
out of the battery, as when driving): then whether it charges is that current's sign, and the
voltage at rest is the voltage plus the current through the battery's resistance, at any
time. Counting the charge in and out would then do better still than the voltage curve."""

from __future__ import annotations

import collections
import math

# A 10-cell lithium-ion pack at rest, volts per cell to how full (roughly; for a better curve,
# measure one: a slow full discharge, with the current known).
CELL_FULL = ((3.30, 0), (3.50, 8), (3.60, 18), (3.70, 40), (3.80, 58), (3.90, 72), (4.00, 84), (4.10, 94),
             (4.20, 100))


def percent_at(volts: float, cells: int) -> float:
    """How full a pack at rest at `volts` is, roughly (0 to 100)."""
    cell = volts / cells
    if cell <= CELL_FULL[0][0]:
        return 0.0
    for (v0, p0), (v1, p1) in zip(CELL_FULL, CELL_FULL[1:], strict=False):
        if cell <= v1:
            return float(p0 + (p1 - p0) * (cell - v0) / (v1 - v0))
    return 100.0


class Battery:
    WINDOW_S = 120.0  # s: the trend is the straight line through the still readings of this long
    SETTLE_S = 120.0  # s: after the wheels stood still this long, the voltage no longer comes back by itself
    RISE = 0.5 / 3600  # V/s: climbing faster than this, still and settled, is charging (seen: 2 V/h)
    JUMP = 0.15  # V: a jump this big within JUMP_S, standing still, is the charger put on or taken off
    JUMP_S = 6.0
    QUIET_S = 20.0  # s: a jump this soon after the wheels moved or the motors were switched is their load
    CHARGE_OFFSET = 0.3  # V: how much higher than at rest the charger holds it, until a jump has said
    FULL_CELL = 4.15  # V a cell: on the charger at this, it is (nearly) done
    RESISTANCE = 0.15  # ohm: the pack's, for the voltage at rest from one under a known current
    HISTORY_S = 24 * 3600.0  # s: readings kept for how long it lasts, and for the page's chart
    EVERY_S = 30.0  # s: one reading kept this often
    CONFIRM_S = 180.0  # s: climbing this long, still and settled, before it is called charging
    HOLD_S = 600.0  # s: climbing this long is the charger, not the voltage coming back after a drive
    USE_WINDOW_S = 3600.0  # s: how fast it empties, over this long
    RELAX_S = 1800.0  # s: after the charger comes off the voltage sinks by itself for a while (r1:
    #                 2.2 V/h at first, 1.2 V/h half an hour on), which is not use: not counted

    def __init__(self, low: float = 34.0, empty: float = 33.0, cells: int = 10):
        self.low, self.empty, self.cells = low, empty, cells
        self._still: collections.deque[tuple[float, float]] = collections.deque()
        self._moved: float | None = None  # when the wheels last turned (at first: as if just now,
        #   for it may have driven just before this began, and the voltage come back by itself since)
        self._jumped = 0.0  # +1: last jump was up (charger on), -1: down (charger off)
        self.offset: float | None = None  # V the charger holds it above rest: the last jump's size
        self.volts: float | None = None
        self.amps: float | None = None  # from a current sensor, if there is one
        self.rate: float | None = None  # V/s, the trend standing still (None: not settled long enough)
        self.charging = False
        self._climbing_since = 0.0  # when the trend last said charging
        self._rising_since: float | None = None  # since when the trend has climbed
        self._enabled: bool | None = None
        self._switched = -math.inf  # when the motors were last switched on or off
        self.estimate: float | None = None  # % full, the last estimate
        self.estimated_at: float | None = None  # when it was made (it stands while driving)
        self._history: collections.deque[dict] = collections.deque()
        self._now = 0.0

    # --- readings ---------------------------------------------------------------------------

    def update(self, t: float, volts: float | None, still: bool, amps: float | None = None,
               wall: float | None = None, enabled: bool | None = None) -> None:
        """A reading: `t` a monotonic clock (s), `volts`, whether the wheels are `still`, and
        `amps` if a sensor gives it. `wall`: the time of day (time.time()), for history().
        `enabled`: whether the motors have power; switching it moves the voltage at once."""
        if volts is None or not math.isfinite(volts) or volts < 1.0:
            return
        self._now = t
        if enabled is not None and enabled != self._enabled:
            if self._enabled is not None:
                self._switched = t
            self._enabled = enabled
        if self._moved is None:
            self._moved = t
        if amps is not None and math.isfinite(amps):
            self._measured(t, volts, amps)
        elif not still:
            self._moved = t
            self._still.clear()
            self.rate = None
            self.charging = False   # (a base on its charger does not drive off: or it is no longer on it)
            self._jumped = 0.0
            self.volts = volts
        else:
            self._standing(t, volts)
        self._estimate(t)
        if wall is not None:
            self._keep(wall, still)

    def _measured(self, t: float, volts: float, amps: float) -> None:
        self.amps, self.volts = amps, volts
        self.charging = amps < -0.1
        self.rate = 0.0   # (any time is "at rest": the current says how far from it)

    def _standing(self, t: float, volts: float) -> None:
        self._still.append((t, volts))
        while self._still and t - self._still[0][0] > self.WINDOW_S:
            self._still.popleft()
        recent = sorted(v for s, v in self._still if t - s <= 2.0)
        self.volts = recent[len(recent) // 2]
        before = sorted(v for s, v in self._still if self.JUMP_S <= t - s <= self.JUMP_S + 2.0)
        if before:
            jump = self.volts - before[len(before) // 2]
            # (the motors' load coming off as the wheels stop, or as they are switched off, is a
            # jump up too: r1 on 2026-12-11 after a drive. Not the charger.)
            load = t - self._moved < self.QUIET_S or t - self._switched < self.QUIET_S
            if abs(jump) >= self.JUMP and math.copysign(1.0, jump) != self._jumped and not load:
                self._jumped = math.copysign(1.0, jump)
                self._still = collections.deque((s, v) for s, v in self._still if t - s < 2.0)  # (a new trend)
                self.charging = jump > 0
                self.offset = abs(jump)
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
            if self._rising_since is None:
                self._rising_since = t
            if not self.charging and t - self._rising_since >= self.CONFIRM_S:
                # (a charger climbs steadily; the voltage coming back after a drive soon stops)
                self._climbing_since = t
                self.charging = True
            return
        self._rising_since = None
        if not self.charging:
            return
        if self.rate < -self.RISE / 2:
            self.charging = False   # (sinking: on no charger, however it came to be thought on one)
        elif self._jumped <= 0 and t - self._climbing_since < self.HOLD_S and self.rate < self.RISE / 4:
            # Put on with no jump seen, and the climb stopped soon: it was the voltage coming back
            # after a drive. Once it has climbed for HOLD_S it is the charger, and near full its
            # climb slows to nothing (r1 on 2026-12-11 at 40.7 V): then only sinking ends it.
            self.charging = False

    # --- estimates --------------------------------------------------------------------------

    @property
    def resting(self) -> float | None:
        """The voltage the pack would have at rest, now; None if it cannot be told (driving)."""
        if self.volts is None:
            return None
        if self.amps is not None:
            return self.volts + self.amps * self.RESISTANCE
        if self.charging:
            return self.volts - (self.CHARGE_OFFSET if self.offset is None else self.offset)
        if self.rate is None:   # (driving, just after, or too soon to tell whether a charger holds it up)
            return None
        return self.volts

    def _estimate(self, t: float) -> None:
        resting = self.resting
        if resting is not None:
            self.estimate, self.estimated_at = percent_at(resting, self.cells), t

    @property
    def percent(self) -> float | None:
        """How full now, roughly; None until it has been still long enough to tell once."""
        return self.estimate

    @property
    def full(self) -> bool:
        return self.charging and self.volts is not None and self.volts >= self.FULL_CELL * self.cells

    def to_full_h(self) -> float | None:
        """Hours on the charger to full, roughly: the climb to FULL_CELL at the rate it climbs now,
        and as long again for the last of it, which goes slower and slower."""
        if not self.charging or self.full or not self.rate or self.rate <= 0 or self.volts is None:
            return None
        climb = (self.FULL_CELL * self.cells - self.volts) / (self.rate * 3600)
        return max(0.0, climb) + 0.5

    def use_per_h(self) -> float | None:
        """How fast it empties (% an hour), over the last USE_WINDOW_S off the charger; None if
        not known (on the charger, or not enough kept)."""
        charged = max((h["t"] for h in self._history if h["charging"]), default=-math.inf)
        since = max(self._wall_now - self.USE_WINDOW_S, charged + self.RELAX_S)
        points = [(h["t"], h["percent"]) for h in self._history
                  if h["percent"] is not None and not h["charging"] and h["t"] >= since]
        if self.charging or len(points) < 4 or points[-1][0] - points[0][0] < self.USE_WINDOW_S / 4:
            return None
        tm = sum(p[0] for p in points) / len(points)
        pm = sum(p[1] for p in points) / len(points)
        den = sum((p[0] - tm) ** 2 for p in points)
        slope = sum((p[0] - tm) * (p[1] - pm) for p in points) / den if den else 0.0
        return -slope * 3600

    def to_empty_h(self) -> float | None:
        """Hours until `empty`, at the rate it has been emptying; None if not known."""
        use = self.use_per_h()
        if use is None or use <= 0.05 or self.estimate is None:
            return None
        return max(0.0, (self.estimate - percent_at(self.empty, self.cells)) / use)

    # --- history ----------------------------------------------------------------------------

    _wall_now = 0.0

    def _keep(self, wall: float, still: bool) -> None:
        self._wall_now = wall
        if self._history and wall - self._history[-1]["t"] < self.EVERY_S:
            return
        self._history.append(self.reading(wall, still))
        while self._history and wall - self._history[0]["t"] > self.HISTORY_S:
            self._history.popleft()

    def reading(self, wall: float, still: bool = True) -> dict:
        return {"t": round(wall, 1), "volts": None if self.volts is None else round(self.volts, 3),
                "percent": None if self.estimate is None else round(self.estimate, 1),
                "charging": self.charging, "still": bool(still)}

    def history(self, since: float = 0.0) -> list[dict]:
        return [h for h in self._history if h["t"] >= since]

    def take_up(self, readings) -> None:
        """Readings kept from before (history() of an earlier run, oldest first)."""
        for h in readings:
            if not self._history or h["t"] > self._history[-1]["t"]:
                self._history.append(dict(h))
        if self._history:
            self._wall_now = max(self._wall_now, self._history[-1]["t"])
            if self.estimate is None and self._history[-1].get("percent") is not None:
                self.estimate = self._history[-1]["percent"]   # (until there is one of its own)

    # --- for others -------------------------------------------------------------------------

    def describe(self) -> dict:
        state = ("full" if self.full else "charging" if self.charging else
                 "in use" if self.resting is None else "resting")
        to_full, to_empty, use = self.to_full_h(), self.to_empty_h(), self.use_per_h()
        return {"volts": None if self.volts is None else round(self.volts, 2), "charging": self.charging,
                "state": state,
                "rate": None if self.rate is None else round(self.rate * 3600, 2),   # V/h
                "percent": None if self.estimate is None else round(self.estimate),
                "held": self.resting is None and self.estimate is not None,   # (as it was at rest: driving now)
                "to_full_h": None if to_full is None else round(to_full, 1),
                "to_empty_h": None if to_empty is None else round(to_empty, 1),
                "use_per_h": None if use is None else round(use, 1),
                "amps": self.amps, "measured": self.amps is not None,
                "low": self.volts is not None and self.volts < self.low,
                "empty": self.volts is not None and self.volts < self.empty,
                "limits": {"low": self.low, "empty": self.empty, "cells": self.cells}}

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
    if b.get("percent") is not None:
        said += f", about {b['percent']}% full" + (" (as at rest before driving)" if b.get("held") else "")
    if b.get("state") == "full":
        said += ", charged (on its charger)"
    elif b.get("charging"):
        said += ", charging" + (f" ({b['rate']:+.1f} V/h)" if b.get("rate") is not None else "")
        if b.get("to_full_h") is not None:
            said += f", full in about {b['to_full_h']:.1f} h"
    elif b.get("to_empty_h") is not None:
        said += f", about {b['to_empty_h']:.1f} h to empty at the rate it has been used"
    if b.get("empty"):
        said += ", TOO LOW TO DRIVE"
    elif b.get("low"):
        said += ", LOW"
    if not b.get("measured"):
        said += " (estimated from the voltage)"
    return said
