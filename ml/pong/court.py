"""Finds the court in the camera's picture, so that the camera may be moved.

The court's frame, its title and the two names never change. A reference picture of the
court from the front (court.png, the corners CORNERS in the picture it was made from) is
compared with the present one: first as seen with the last known position, which follows
small movements to a fraction of a pixel, and when that fails from where a small network
(corners.onnx, training/corners.py) says the corners are. Only what then looks like the
reference is taken for the court.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

W, H, EDGE = 640, 360, 40  # the court, and what is kept round it, court pixels
SIZE = (W + 2 * EDGE, H + 2 * EDGE)
# Clockwise from the top left, in a 1280x720 picture: where the camera was when the reference was made.
CORNERS = np.float32([[162, 30], [1043, 52], [1122, 542], [63, 535]])
COLOUR = True  # update() wants the picture in colour
LIKE = 0.9  # least likeness to the reference to be taken for the court near where it was
COURT = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
HOLD = 0.02  # how firmly a corner that nothing else holds stays where the court's last shape has it


def view(grey, corners):
    """The court from the front with its surroundings; `corners` in pixels of `grey`."""
    m = cv2.getPerspectiveTransform(np.float32(corners), COURT + EDGE)
    return cv2.warpPerspective(grey, m, SIZE), m


def even(grey):
    """Without the brightness of picture and place: what is left is lines and letters."""
    g = grey.astype(np.float32)
    d = g - cv2.blur(g, (25, 25))
    s = np.sqrt(np.maximum(cv2.blur(d * d, (81, 81)), 0)) + 2.0
    return np.clip(128 + 40 * d / s, 0, 255).astype(np.uint8)


class Court:
    def __init__(self, corners=CORNERS, reference=None):
        path = reference or os.path.join(os.path.dirname(os.path.abspath(__file__)), "court.png")
        self.ref = even(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
        keep = np.zeros(self.ref.shape, np.uint8)  # what does not change during a game
        e = EDGE
        keep[e - 8 : e + 22, e - 8 : e + W + 8] = 255  # the top line and the title
        keep[e + H - 22 : e + H + 8, e - 8 : e + W + 8] = 255  # the names and the bottom line
        self.keep = keep > 0
        self.points = cv2.goodFeaturesToTrack(self.ref, 160, 0.02, 5, mask=keep)
        self.net = cv2.dnn.readNetFromONNX(os.path.join(os.path.dirname(os.path.abspath(__file__)), "corners.onnx"))
        self.corners = np.float32(corners)  # 1280x720 pixels
        self.found, self.like, self.least = False, 0.0, LIKE
        self.known = False  # the corners are where this camera had the court, not those of the reference
        self.shape = None  # the corners when all of the court was last seen
        self.like_by_piece = np.zeros((2, 8))  # when it was last found

    def _refine(self, grey, scale, corners):
        seen, m = view(grey, corners / scale)
        lk = dict(winSize=(25, 25), maxLevel=3)
        seen = even(seen)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(self.ref, seen, self.points, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(seen, self.ref, there, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - self.points, axis=2).ravel() < 1)
        if good.sum() < 12:
            return None
        a = self.points[good]
        b = cv2.perspectiveTransform(there[good], np.linalg.inv(m))[:, 0] * scale
        new = self._bend(a, b, np.float32(corners if self.shape is None else self.shape))
        return new if new is not None and self._sane(new) else None

    @staticmethod
    def _bend(a, b, shape):
        """The corners that bring the reference's points `a` to `b` in the picture. Something may hide a side of the
        court, and then nothing there holds its corners: so the shape it had is moved as a whole first, and then bent
        only as far as the points ask for."""

        def put(corners):
            h = cv2.getPerspectiveTransform(COURT + EDGE, np.float32(corners))
            return cv2.perspectiveTransform(a, h)[:, 0].astype(np.float64)

        whole, _ = cv2.estimateAffinePartial2D(put(shape), b, method=cv2.RANSAC, ransacReprojThreshold=8)
        if whole is None:
            return None
        start = (shape @ whole[:, :2].T + whole[:, 2]).astype(np.float64)
        c = start.copy()
        for k in range(12):
            p = put(c)
            off = b - p
            size = 4.0 if k < 6 else 1.5  # picture pixels; points further off than this hardly count
            w = np.repeat(1 / (1 + (np.linalg.norm(off, axis=1) / size) ** 2) ** 2, 2)
            j = np.empty((2 * len(a), 8))
            for i in range(8):
                d = c.copy()
                d.flat[i] += 0.5
                j[:, i] = ((put(d) - p) / 0.5).ravel()
            left = j.T @ (w * off.ravel()) + HOLD * (start - c).ravel()
            c += np.linalg.solve(j.T @ (j * w[:, None]) + HOLD * np.eye(8), left).reshape(4, 2)
        fits = np.linalg.norm(b - put(c), axis=1) < 2.5
        return np.float32(c) if fits.sum() >= 10 and fits.mean() > 0.5 else None

    def pieces(self, grey, scale, corners):
        """The likeness of each sixteenth of the lines and letters: eight along the top, eight along the bottom."""
        seen = even(view(grey, corners / scale)[0]).astype(np.float32)
        like = np.zeros((2, 8))
        for row, y in enumerate((EDGE - 8, EDGE + H - 22)):
            for k in range(8):
                at = np.s_[y : y + 30, EDGE + k * W // 8 : EDGE + (k + 1) * W // 8]
                if seen[at].std() > 1:
                    like[row, k] = np.corrcoef(seen[at].ravel(), self.ref[at].astype(np.float32).ravel())[0, 1]
        return like

    def _partly(self, grey, scale, corners):
        """Something hides part of the court, but the title and enough of both lines and the names are there."""
        like = self.pieces(grey, scale, np.float32(corners))
        return like[0, 3:5].min() > 0.6 and (like > 0.7).sum(1).min() >= 2 and (like > 0.7).sum() >= 6

    def likeness(self, grey, scale, corners):
        """How much the lines and letters at these corners look like the court's: 1 is the same, 0 anything else."""
        seen = even(view(grey, corners / scale)[0])
        seen = seen[self.keep].astype(np.float32)
        return float(np.corrcoef(seen, self.ref[self.keep])[0, 1]) if seen.std() > 0.5 else 0.0

    @staticmethod
    def _sane(c):
        c = np.float32(c)
        return bool(np.isfinite(c).all() and cv2.isContourConvex(c) and 4e4 < cv2.contourArea(c) < 9e5)

    def _anywhere(self, picture):
        """A network's idea of where the corners are, whichever way the camera is turned: good to some 10 pixels."""
        small = cv2.resize(picture, (320, 180), interpolation=cv2.INTER_AREA)
        self.net.setInput(small.transpose(2, 0, 1)[None].astype(np.float32) / 255)
        return (np.float32(self.net.forward()).reshape(4, 2) + 1) * np.float32([640, 360])

    def update(self, picture):
        """Look for the court in a camera picture (BGR, 640 x 360). True if it was found."""
        grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        scale = 1280 / picture.shape[1]
        self.found, self.like = False, 0.0
        # Near where it was last. It has to look as much like the court as it did then: there
        # is nothing else to say that it is.
        c = self._approach(grey, scale, self.corners)
        if c is not None and self._accept(grey, scale, c, self.least):
            return True
        if c is not None and self._part(grey, scale, c):
            return True
        c = self._bumped(grey, scale) if self.known else None
        if c is not None and (self._accept(grey, scale, c, self.least) or self._part(grey, scale, c)):
            return True
        # Too soft to follow, or hardly anything left to see: where it was, if what is there looks like it.
        if self.known and self._part(grey, scale, self.corners):
            return True
        return self._anywhere_else(picture, grey, scale)

    def _bumped(self, grey, scale):
        """Somebody pushed the camera a little: the title is looked for round where it was, and the rest from there."""
        far = 90  # court pixels
        m = cv2.getPerspectiveTransform(np.float32(self.corners / scale), COURT + EDGE + far)
        seen = even(cv2.warpPerspective(grey, m, (SIZE[0] + 2 * far, SIZE[1] + 2 * far)))
        x, y = EDGE + W // 2 - 70, EDGE - 4
        like = cv2.matchTemplate(seen, self.ref[y : y + 26, x : x + 140], cv2.TM_CCOEFF_NORMED)
        _, best, _, at = cv2.minMaxLoc(like)
        if best < 0.5:
            return None
        there = COURT + EDGE + far + np.float32([at[0] - far - x, at[1] - far - y])
        return self._approach(grey, scale, cv2.perspectiveTransform(there[None], np.linalg.inv(m))[0] * scale)

    def _part(self, grey, scale, c):
        if not self._partly(grey, scale, c):
            return False
        self.found, self.corners, self.known = True, np.float32(c), True
        self.like = self.likeness(grey, scale, self.corners)
        self.like_by_piece = self.pieces(grey, scale, self.corners)
        return True

    def _anywhere_else(self, picture, grey, scale):
        # Anywhere. The network and the lines and letters, which know nothing of each other,
        # have to agree; then a blurred or slanted view will do.
        guess = self._anywhere(picture)
        if not self._sane(guess):
            return False
        shape, self.shape = self.shape, None  # the camera may look from elsewhere now
        c = self._approach(grey, scale, guess)
        if c is not None and np.abs(c - guess).max() < 35 and self._accept(grey, scale, c, 0.6):
            self.least = max(0.6, min(0.9, self.like - 0.08))
            return True
        if self._accept(grey, scale, guess, 0.3) or (c is not None and self._part(grey, scale, c)):
            return True
        self.shape = shape
        return False

    def _approach(self, grey, scale, c):
        best = None
        for _ in range(3):  # each time from nearer by
            new = self._refine(grey, scale, np.float32(c))
            if new is None:
                break
            moved, c, best = np.abs(new - c).max(), new, new
            if moved < 2:
                break
        return best

    def _accept(self, grey, scale, c, least):
        self.like = self.likeness(grey, scale, np.float32(c))
        self.found = self.like > least
        if self.found:
            self.corners, self.known = np.float32(c), True
            self.like_by_piece = self.pieces(grey, scale, self.corners)
            if (self.like_by_piece > 0.6).mean() > 0.8:
                self.shape = self.corners
        return self.found
