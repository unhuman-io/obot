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

    def _refine(self, grey, scale, corners):
        seen, m = view(grey, corners / scale)
        lk = dict(winSize=(25, 25), maxLevel=3)
        seen = even(seen)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(self.ref, seen, self.points, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(seen, self.ref, there, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - self.points, axis=2).ravel() < 1)
        if good.sum() < 25:
            return None
        a, b = self.points[good], there[good]
        h, inlier = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
        if h is None or inlier.sum() < 20 or inlier.mean() < 0.5:
            return None
        at = a[inlier.ravel() == 1][:, 0]  # both ends and both sides have to be held
        if np.ptp(at[:, 0]) < 0.6 * W or np.ptp(at[:, 1]) < 0.8 * H:
            return None
        new = cv2.perspectiveTransform((COURT + EDGE)[None], np.linalg.inv(m) @ h)[0] * scale
        return new if self._sane(new) else None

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
        # Anywhere. The network and the lines and letters, which know nothing of each other,
        # have to agree; then a blurred or slanted view will do.
        guess = self._anywhere(picture)
        if not self._sane(guess):
            return False
        c = self._approach(grey, scale, guess)
        if c is not None and np.abs(c - guess).max() < 35 and self._accept(grey, scale, c, 0.6):
            self.least = max(0.6, min(0.9, self.like - 0.08))
            return True
        return self._accept(grey, scale, guess, 0.3)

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
            self.corners = np.float32(c)
        return self.found
