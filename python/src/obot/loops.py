"""Closing loops: where the base comes back to where it has been, what the depth camera sees
there says how far the wheels have drifted since, and everything is made to agree again.

The wheels are good from one moment to the next and drift over minutes (r1 on 2026-12-11:
0.46 m and 7 degrees in 25 minutes of exploring a garage). The camera cannot tell where the
base is by itself, but it can tell that it is back where it was, and by how much off.

- A keyframe is kept every KEY_MOVE or KEY_TURN of the base: where the wheels had it, and what
  the depth camera saw from above (a 2D scan of upright surfaces, world.scan_2d).
- Keyframes hang off nodes (one every NODE_MOVE or NODE_TURN), which are what is solved for
  (fewer unknowns: a node for every keyframe did a little better, at four times the work):
  the pose graph (posegraph.py) is a node's pose for every few keyframes, the wheels between
  one node and the next, and a loop constraint wherever a keyframe's scan fits the scans of
  keyframes taken long before, near where it now seems to be.
- A loop found is a constraint that may be wrong; posegraph weighs it down if it does not fit
  the rest.

What comes out: where every keyframe is (pose()), and the odometry's correction (correction()),
the pose of the wheels' frame in the map's, as of the newest keyframe. Matching on the
recording above (offline, against the run's first minutes) left 0.06 m and 1.3 degrees.

Nothing here knows about cameras or threads: `offer` takes a scan the caller has made, and
`work` does the searching and solving (slow: call it off the camera's thread).
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import world
from .posegraph import Edge, compose, info, optimize, relative


@dataclass
class Keyframe:
    odo: tuple[float, float, float]  # where the wheels had the base
    node: int  # the node it hangs off
    offset: tuple[float, float, float]  # its pose seen from its node's (by the wheels)
    scan: np.ndarray  # upright surfaces seen, base frame (n x 2), and the direction across each
    normals: np.ndarray
    keep: dict = field(default_factory=dict)  # the caller's: pictures to build the map from again
    looked: bool = False  # searched for loops yet


@dataclass
class Node:
    odo: tuple[float, float, float]
    pose: tuple[float, float, float]  # in the map


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class Loops:
    KEY_MOVE, KEY_TURN = 0.15, math.radians(10)
    NODE_MOVE, NODE_TURN = 0.3, math.radians(15)
    GAP = 25  # keyframes: a match with one taken less long ago is not a loop
    NEAR, NEAR_TURN = 1.2, math.radians(50)  # where to look for loops, around where it seems to be
    TRIES = 2  # the nearest so many keyframes are tried
    MAX_KEYFRAMES = 3000
    MIN_MATCHED, MIN_SHARE = 30, 0.55  # a match: scan points on the plan, and as a share of the scan
    AGAIN = 150  # after a solve, the newest so many keyframes are searched again

    def __init__(self):
        self.keyframes: list[Keyframe] = []
        self.nodes: list[Node] = []
        self.edges: list[Edge] = []
        self.loops = 0  # loop constraints found
        self.kept = 0  # ... that the last solve kept
        self.version = 0  # goes up with every solve that moved the keyframes
        self.moved = 0.0  # how far (m) the last solve moved the newest keyframe
        self.tries = 0  # keyframes laid over others
        self.last_try: dict | None = None  # how the last of them went
        self._tried: set[tuple[int, int]] = set()  # (keyframe, keyframe) pairs laid over each other
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.keyframes)

    # --- keyframes ----------------------------------------------------------------------------

    def wants(self, odo) -> bool:
        """Is the base far enough from the last keyframe for another?"""
        if not self.keyframes:
            return True
        last = self.keyframes[-1].odo
        d = relative(last, odo)
        return math.hypot(d[0], d[1]) >= self.KEY_MOVE or abs(d[2]) >= self.KEY_TURN

    def offer(self, odo, here, scan: np.ndarray, normals: np.ndarray, keep: dict | None = None) -> bool:
        """A keyframe, if the base has moved enough since the last: `odo` where the wheels
        have it, `here` where the map has it now (only used for the very first), and the
        scan (world.scan_surfaces of a world.scan_2d, base frame). Returns whether kept."""
        if not self.wants(odo) or len(self.keyframes) >= self.MAX_KEYFRAMES:
            return False
        odo = tuple(float(v) for v in odo)
        with self._lock:
            if not self.nodes:
                self.nodes.append(Node(odo, tuple(float(v) for v in here)))
            else:
                node = self.nodes[-1]
                d = relative(node.odo, odo)
                if math.hypot(d[0], d[1]) >= self.NODE_MOVE or abs(d[2]) >= self.NODE_TURN:
                    self.nodes.append(Node(odo, compose(node.pose, d)))
                    self.edges.append(self._wheels(len(self.nodes) - 2, len(self.nodes) - 1))
            n = len(self.nodes) - 1
            self.keyframes.append(Keyframe(odo, n, relative(self.nodes[n].odo, odo), scan, normals, keep or {}))
        return True

    def _wheels(self, i: int, j: int) -> Edge:
        d = relative(self.nodes[i].odo, self.nodes[j].odo)
        dist, turn = math.hypot(d[0], d[1]), abs(d[2])
        # (the wheels: about 1 % of the way and 2 % of the turn, a little either way)
        return Edge(i, j, d, info(0.005 + 0.03 * dist + 0.01 * turn, 0.003 + 0.02 * turn + 0.02 * dist))

    def pose(self, k: int) -> tuple[float, float, float]:
        """Where keyframe k is in the map, now."""
        f = self.keyframes[k]
        return compose(self.nodes[f.node].pose, f.offset)

    def correction(self) -> tuple[float, float, float] | None:
        """The pose of the wheels' frame in the map's, by the newest keyframe; None if none."""
        with self._lock:
            if not self.keyframes:
                return None
            f = self.keyframes[-1]
            return compose(self.pose(len(self.keyframes) - 1), _inverse(f.odo))

    # --- loops --------------------------------------------------------------------------------

    def _plan(self, ids, poses) -> world.FloorPlan:
        plan = world.FloorPlan()
        for k in ids:
            f = self.keyframes[k]
            x, y, t = poses[k]
            c, s = math.cos(t), math.sin(t)
            r = np.array([[c, -s], [s, c]])
            ok = np.any(f.normals != 0, axis=1)
            plan.add(f.scan[ok] @ r.T + (x, y), f.normals[ok] @ r.T)
        return plan

    @staticmethod
    def _good(m, guess) -> bool:
        if m is None or m.directions < 3 or m.share < Loops.MIN_SHARE or m.matched < Loops.MIN_MATCHED:
            return False
        return (math.hypot(m.pose[0] - guess[0], m.pose[1] - guess[1]) < 0.6
                and abs(world.wrap_angle(m.pose[2] - guess[2])) < 0.35)

    def _search(self, k: int, poses) -> list[Edge]:
        here = poses[k]
        at = np.array([p[:2] for p in poses[:max(0, k - self.GAP)]])
        if not len(at):
            return []
        yaw = np.array([p[2] for p in poses[:len(at)]])
        far = np.hypot(at[:, 0] - here[0], at[:, 1] - here[1])
        turned = np.abs(np.arctan2(np.sin(yaw - here[2]), np.cos(yaw - here[2])))
        candidates = np.nonzero((far < self.NEAR) & (turned < self.NEAR_TURN))[0]
        found = []
        f = self.keyframes[k]
        fresh = [int(j) for j in candidates[np.argsort(far[candidates])] if (k, int(j)) not in self._tried]
        for j in fresh[:self.TRIES]:
            self._tried.add((k, j))
            near = range(max(0, j - 2), min(len(poses) - self.GAP, j + 3))
            m, _ = self._plan(near, poses).match(f.scan, f.normals, here)
            self.tries += 1
            if m is not None:
                self.last_try = {"k": k, "j": j, "matched": m.matched, "share": round(m.share, 2),
                                 "directions": m.directions,
                                 "off": round(math.hypot(m.pose[0] - here[0], m.pose[1] - here[1]), 2)}
            if not self._good(m, here):
                continue
            # keyframe k seen from keyframe j, made a constraint between their nodes
            z = relative(poses[j], m.pose)
            a, b = self.keyframes[j], f
            zn = compose(compose(a.offset, z), _inverse(b.offset))
            if a.node != b.node:
                found.append(Edge(a.node, b.node, zn, info(0.03, 0.015), robust=True))
        return found

    def work(self) -> bool:
        """Look for loops at the keyframes not looked at yet, and solve again if any were
        found. Returns whether the keyframes moved."""
        with self._lock:
            todo = [k for k, f in enumerate(self.keyframes) if not f.looked]
            poses = [self.pose(k) for k in range(len(self.keyframes))]
            nodes = [n.pose for n in self.nodes]
            edges = list(self.edges)
        if not todo:
            return False
        new = []
        for k in todo:
            new += self._search(k, poses)
            self.keyframes[k].looked = True
        if not new:
            return False
        solved, report = optimize(nodes, edges + new, rounds=10)
        with self._lock:
            # Where the keyframes now are, others may have come near them that were not: those
            # are looked at again (pairs already tried are not tried again).
            for f in self.keyframes[-self.AGAIN:]:
                f.looked = False
            before = self.pose(len(self.keyframes) - 1)
            for n, p in enumerate(solved):
                self.nodes[n].pose = p
            # nodes made since the solve began: carried along with the last one solved
            for n in range(len(solved), len(self.nodes)):
                self.nodes[n].pose = compose(self.nodes[n - 1].pose, relative(self.nodes[n - 1].odo, self.nodes[n].odo))
            self.edges += new
            self.loops += len(new)
            self.kept = report["loops"]
            after = self.pose(len(self.keyframes) - 1)
            self.moved = math.hypot(after[0] - before[0], after[1] - before[1])
            self.version += 1
        return True

    def describe(self) -> dict:
        return {"keyframes": len(self.keyframes), "nodes": len(self.nodes), "loops": self.loops,
                "kept": self.kept, "version": self.version, "moved": round(self.moved, 3), "tries": self.tries,
                "last_try": self.last_try}

    def save(self, path: str) -> None:
        """The keyframes' odometry and scans, and the loops found (to look into offline)."""
        with self._lock:
            frames = list(self.keyframes)
            edges = [e for e in self.edges if e.robust]
        sizes = np.array([len(f.scan) for f in frames], np.int32)
        np.savez_compressed(path + ".part.npz", odo=np.array([f.odo for f in frames]), sizes=sizes,
                            scan=np.concatenate([f.scan for f in frames]) if frames else np.empty((0, 2)),
                            normals=np.concatenate([f.normals for f in frames]) if frames else np.empty((0, 2)),
                            loops=np.array([(e.i, e.j, *e.z) for e in edges]).reshape(-1, 5))
        os.replace(path + ".part.npz", path)

    def clear(self) -> None:
        with self._lock:
            self.keyframes.clear()
            self.nodes.clear()
            self.edges.clear()
            self.loops = self.kept = 0
            self._tried.clear()
            self.version += 1
