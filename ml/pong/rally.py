"""A long rally now and then: every EVERY-th point the ball is first given back, RETURNS times, to the middle of the
machine's end, where it is easy to return; then the player plays to win again.

The player itself (play.py's Net) only knows how to win. This is a rule instead: from the ball's last positions to
where it arrives, and from there, with what is known of the game (docs/pong.md, "The network"), how far off its
middle the paddle has to take it.
"""

from __future__ import annotations

import numpy as np

EVERY, RETURNS = 5, 20
TOP, BOTTOM = 6.0, 354.0  # the ball's middle at the walls; all in court pixels, 640 x 360, and seconds
OURS, MACHINE = 17.0, 626.0  # its middle when a paddle has it
FASTER, FASTEST = 18.6, 605.0  # sideways: so much more with every hit, up to that
KEPT, TURNED, STEEPEST = 1.07, 7.4, 300.0  # up or down after a hit: of before, for each pixel off the middle; at most
OFF = np.arange(-22.0, 23.0)  # where on the paddle the ball is taken; it reaches 30 to either side
MIDDLE = 180.0
SERVED = 322.0, 180.0  # where the ball waits about a second before each point
FLAT = 0.4  # it is sent only so near to the middle: this share of how far off it comes to us. That keeps it flat


def fold(y):
    """The height after the walls have thrown it back, and whether it then goes the other way."""
    span = BOTTOM - TOP
    z = (y - TOP) % (2 * span)
    return np.where(z > span, 2 * span - z, z) + TOP, np.where(z > span, -1.0, 1.0)


def arrival(t, x, y):
    """The height at which a ball that comes to us arrives, its speed up or down then, and sideways; from where it
    was. It flies straight but for walls, at most one of them so far. None if that is not what these positions are.
    The height goes by x and not by the time: a webcam's times can be some 20 ms off."""
    n = len(t)
    speed = np.polyfit(t - t[-1], x, 1)[0]
    a = np.stack([x - OURS, np.ones(n)], 1)
    fit = np.linalg.pinv(a)
    # Up to each of the pictures it may have flown on the other side of a wall: as seen in a mirror there.
    before = np.tri(n, n, -1)
    ways = np.concatenate([before * (2 * wall - y) + (1 - before) * y for wall in (TOP, BOTTOM)])
    c = ways @ fit.T
    worst = np.abs(ways - c @ a.T).max(1)
    last = np.r_[y[:1], y[:-1]]  # no wall, unless it fits clearly better, and the ball was near it
    near = np.r_[np.minimum(y, last) < TOP + 25, np.maximum(y, last) > BOTTOM - 25]
    worst += np.where(np.tile(np.arange(n) > 0, 2), np.where(near, 1.5, np.inf), 0)
    k = int(worst.argmin())
    if worst[k] > 9 or speed > -150:
        return None
    there, way = fold(c[k, 1])
    return float(there), float(c[k, 0] * speed * way), float(speed)


def incoming(t, x, y):
    """arrival() from the ball's last positions, oldest first; None if it does not come to us, or it is too early."""
    turned = np.flatnonzero(np.diff(x) >= 0)
    first = turned[-1] + 1 if len(turned) else 0
    if len(t) - first < 4 or x[-1] < OURS + 12:
        return None
    ball = arrival(t[first:], x[first:], y[first:])
    if ball is None and len(t) - first > 6:  # it came out from behind something: only the last ones count
        ball = arrival(t[-6:], x[-6:], y[-6:])
    return ball


def aim(y, vy, speed, low, high):
    """The paddle's middle, between low and high, for a ball that arrives like that to come near the middle of the
    other end. Straight: one that goes there off a wall is steep, and the machine's paddle too slow for it."""
    out = np.clip(KEPT * vy + TURNED * OFF, -STEEPEST, STEEPEST)
    there = y + out * (MACHINE - OURS) / min(FASTER - speed, FASTEST)
    cost = np.abs(there - MIDDLE - FLAT * (y - MIDDLE)) + 0.2 * np.abs(OFF) + 1e3 * ((y - OFF < low) | (y - OFF > high))
    return float(np.clip(y - OFF[cost.argmin()], low, high))


class Rally:
    """Points are counted by the ball, which waits in the middle of the court before each of them, and not by the
    score: the machine's digit can be out of view for many minutes (a cat)."""

    def __init__(self, every=EVERY, returns=RETURNS):
        self.every, self.returns = every, returns
        self.point, self.waiting = 0, True  # the point under way when the play begins does not count
        self.forget()

    def forget(self):
        self.done, self.coming, self.unclear, self.goal = 0, False, 0, None

    @property
    def on(self):
        return self.point > 0 and self.point % self.every == 0 and self.done < self.returns

    def tell(self):
        """For the page: returns given and wanted, and how many points until the next rally."""
        return {"on": self.on, "done": self.done, "returns": self.returns, "in": -self.point % self.every or self.every}

    def count(self, x, y):
        off = np.hypot(x - SERVED[0], y - SERVED[1])
        if not self.waiting and off[-6:].max() < 8:
            self.waiting = True
            self.point += 1
            self.forget()
        elif off[-4:].min() > 60:
            self.waiting = False

    def __call__(self, seen, low, high):
        """Where to go, or None to leave that to the player. seen: rows of time, the ball's x and y, oldest first."""
        if len(seen) < 6:
            return None
        t, x, y = np.asarray(seen, np.float64).T
        self.count(x, y)
        if not self.on:
            return None
        step = np.diff(x)
        if step[-3:].min() > 2 or np.abs(step[-3:]).max() < 2:  # away from us, or waiting to be served
            if self.coming and 2 < step[-1] and x[-1] < 320:
                self.done += 1
            self.coming = False
            if x[-1] > OURS + 90 or self.goal is None:  # until then it stays: the picture is late
                self.goal = MIDDLE
            return self.goal
        ball = incoming(t, x, y)
        self.unclear = 0 if ball else self.unclear + 1
        if ball:
            self.coming, self.goal = True, aim(*ball, low, high)
        elif x[-1] > OURS + 12 and (not self.coming or self.unclear > 3):
            return None
        return self.goal
