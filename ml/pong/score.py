"""Reads the score off the display: two digits in the middle of each half of the court."""

from __future__ import annotations

import os

import cv2
import numpy as np

# Where the digits are in the 320 x 180 picture of the court; some room round them.
OURS, MACHINE, TOP, SIZE = 67, 228, 75, (30, 25)
ROOM = 3
HIDDEN, POINT = 4.0, 2.0  # seconds: longer without a score is a digit out of view; a point takes at least this long
MATCH = 9  # the first to have this many has won, and the display starts again at 0 : 0


class Score:
    """read() wants a court picture a few times a second. `ours`, `machine`: what the display shows (None until
    read); `won`, `lost`: matches; `points`: (ours, the machine's) since the start."""

    def __init__(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digits.png")
        self.digits = np.split(cv2.imread(path, cv2.IMREAD_GRAYSCALE), 10, axis=1)
        self.ours = self.machine = None
        self.won = self.lost = 0
        self.points = [0, 0]
        self._last, self._times, self._at = None, 0, 0.0

    def _digit(self, grey, left):
        h, w = SIZE
        part = grey[TOP - ROOM : TOP + h + ROOM, left - ROOM : left + w + ROOM]
        like = [float(cv2.matchTemplate(part, d, cv2.TM_CCOEFF_NORMED).max()) for d in self.digits]
        best = int(np.argmax(like))
        like.sort()
        return best if like[-1] > 0.7 and like[-1] - like[-2] > 0.03 else None  # (the ball or a hand in front)

    def read(self, court, t):
        """`t`: when, in seconds. With a digit out of view for a while, the score may have changed by any number of
        points, or be another match's: then it is taken as it is, and nobody gets points for it."""
        grey = court[..., 1]
        seen = (self._digit(grey, OURS), self._digit(grey, MACHINE))
        if None in seen:
            return
        self._times = self._times + 1 if seen == self._last else 1
        self._last = seen
        if self._times < 3:
            return
        away, self._at = t - self._at, t
        if seen == (self.ours, self.machine):
            return
        before = (self.ours, self.machine)
        self.ours, self.machine = seen
        more = sum(seen) - sum(before) if None not in before else 0
        if before[0] is None or (away > HIDDEN and not 0 < more <= 1 + away / POINT):
            return
        if seen[0] >= before[0] and seen[1] >= before[1]:
            self.points[0] += seen[0] - before[0]
            self.points[1] += seen[1] - before[1]
        else:  # a new match. The last point of the old one is shown only briefly.
            if max(before) >= MATCH - 1 and before[0] != before[1]:
                winner = 0 if before[0] > before[1] else 1
                self.points[winner] += MATCH - before[winner]
                if winner:
                    self.lost += 1
                else:
                    self.won += 1
            self.points[0] += seen[0]
            self.points[1] += seen[1]
