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

Kept between runs (save, load): the keyframes come back where they were solved to be, and
stay there: fixed, they are the map's frame, and only this run's nodes are solved for (so
a solve is as big as a run, however many runs there were). This run's first node is tied to
the last one saved by where the map has the base now. Where keyframes pile up in one place,
only the newest is kept (FORGET_MOVE, FORGET_TURN). The pictures to build the map again from
(`keep`) are written once each, and read back only to build it.
"""

from __future__ import annotations

import contextlib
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
    keep: dict | str = field(default_factory=dict)  # the caller's: pictures to build the map from
    #   again (or the file they were written to)
    looked: bool = False  # searched for loops yet
    id: int = 0  # for its file


KEEP_ARRAYS = ("depth", "to_base")  # what a keep dict holds besides intrinsics ("k") and "colour"


@dataclass
class Node:
    odo: tuple[float, float, float]
    pose: tuple[float, float, float]  # in the map
    fixed: bool = False  # from an earlier run: stays where it is


def _intrinsics(k) -> np.ndarray:
    return np.array([k.width, k.height, k.fx, k.fy, k.cx, k.cy], np.float64)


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
    FORGET_MOVE, FORGET_TURN = 0.1, math.radians(8)  # older keyframes this close to a newer are dropped
    LINK = (0.05, 0.03)  # m, rad: how sure the map is where the base is when a run starts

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
        self._first_node = 0  # this run's: nodes and keyframes before are from earlier runs
        self._first_key = 0
        self._next_id = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.keyframes)

    # --- keyframes ----------------------------------------------------------------------------

    def wants(self, odo) -> bool:
        """Is the base far enough from the last keyframe for another?"""
        if len(self.keyframes) == self._first_key:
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
            if len(self.nodes) == self._first_node:
                self.nodes.append(Node(odo, tuple(float(v) for v in here)))
                if self._first_node:   # (tied to where the last run left off)
                    i, j = self._first_node - 1, self._first_node
                    self.edges.append(Edge(i, j, relative(self.nodes[i].pose, self.nodes[j].pose), info(*self.LINK)))
            else:
                node = self.nodes[-1]
                d = relative(node.odo, odo)
                if math.hypot(d[0], d[1]) >= self.NODE_MOVE or abs(d[2]) >= self.NODE_TURN:
                    self.nodes.append(Node(odo, compose(node.pose, d)))
                    self.edges.append(self._wheels(len(self.nodes) - 2, len(self.nodes) - 1))
            n = len(self.nodes) - 1
            self.keyframes.append(Keyframe(odo, n, relative(self.nodes[n].odo, odo), scan, normals, keep or {},
                                           id=self._next_id))
            self._next_id += 1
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
            if len(self.keyframes) == self._first_key:   # (none of this run's yet)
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
        new = [e for e in new if not (self.nodes[e.i].fixed and self.nodes[e.j].fixed)]
        if not new:
            return False
        # This run's nodes are solved for, with the fixed ones they are tied to held where they are.
        edges = [e for e in edges + new if not (self.nodes[e.i].fixed and self.nodes[e.j].fixed)]
        used = sorted({e.i for e in edges} | {e.j for e in edges} | set(range(self._first_node, len(nodes))))
        index = {n: i for i, n in enumerate(used)}
        held = [index[n] for n in used if self.nodes[n].fixed] or [index[self._first_node]]
        local = [Edge(index[e.i], index[e.j], e.z, e.info, e.robust) for e in edges]
        result, report = optimize([nodes[n] for n in used], local, fixed=held, rounds=10)
        for e, done in zip(edges, local, strict=True):
            e.weight = done.weight
        solved = list(nodes)
        for n, p in zip(used, result, strict=True):
            if not self.nodes[n].fixed:
                solved[n] = p
        with self._lock:
            # Where the keyframes now are, others may have come near them that were not: those
            # are looked at again (pairs already tried are not tried again).
            for f in self.keyframes[-self.AGAIN:]:
                f.looked = False
            before = self.pose(len(self.keyframes) - 1)
            for n, p in enumerate(solved):
                self.nodes[n].pose = p
            # nodes made since the solve began: carried along with the last one solved
            for n in range(max(len(solved), self._first_node + 1), len(self.nodes)):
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

    # --- between runs -------------------------------------------------------------------------

    def keep(self, k: int) -> dict:
        """Keyframe k's pictures (read from its file, if they were written to one); {} if none."""
        keep = self.keyframes[k].keep
        if not isinstance(keep, str):
            return keep
        try:
            with np.load(keep) as f:
                out = {name: f[name] for name in KEEP_ARRAYS}
                out["k"] = world.Intrinsics(*(int(v) if i < 2 else float(v) for i, v in enumerate(f["k"])))
                if "colour" in f:
                    ck = f["colour_k"]
                    out["colour"] = (f["colour"], world.Intrinsics(int(ck[0]), int(ck[1]), *map(float, ck[2:])),
                                     f["colour_pose"])
            return out
        except (OSError, ValueError, KeyError):
            return {}

    def save(self, folder: str) -> None:
        """Keep the keyframes where they now are, in `folder`: the pictures of each in a file
        of its own (once), and the rest in graph.npz."""
        os.makedirs(folder, exist_ok=True)
        with self._lock:
            frames = list(self.keyframes)
            poses = [self.pose(k) for k in range(len(frames))]
        for f in frames:
            if isinstance(f.keep, dict) and f.keep:
                path = os.path.join(folder, f"k{f.id:07d}.npz")
                keep = f.keep
                arrays = {name: keep[name] for name in KEEP_ARRAYS}
                arrays["k"] = _intrinsics(keep["k"])
                if "colour" in keep:
                    picture, ck, pose = keep["colour"]
                    arrays.update(colour=picture, colour_k=_intrinsics(ck), colour_pose=pose)
                np.savez(path + ".part.npz", **arrays)
                os.replace(path + ".part.npz", path)
                f.keep = path   # (from now on read back when wanted)
        sizes = np.array([len(f.scan) for f in frames], np.int32)
        np.savez(os.path.join(folder, "graph.part.npz"), poses=np.array(poses, np.float64).reshape(-1, 3), sizes=sizes,
                 ids=np.array([f.id for f in frames], np.int64),
                 scan=np.concatenate([f.scan for f in frames]).astype(np.float32) if frames else np.empty((0, 2)),
                 normals=np.concatenate([f.normals for f in frames]).astype(np.float32) if frames else np.empty((0, 2)),
                 kept=np.array([isinstance(f.keep, str) for f in frames]))
        os.replace(os.path.join(folder, "graph.part.npz"), os.path.join(folder, "graph.npz"))
        wanted = {f"k{f.id:07d}.npz" for f in frames}
        for name in os.listdir(folder):   # (pictures of keyframes dropped or cleared)
            if name.startswith("k") and name.endswith(".npz") and name not in wanted:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(folder, name))

    def load(self, folder: str) -> int:
        """Take up the keyframes kept in `folder` (see save), fixed where they were; where
        several are in one place, only the newest. Returns how many."""
        try:
            with np.load(os.path.join(folder, "graph.npz")) as g:
                poses, sizes, ids, scan, normals, kept = (g[k] for k in ("poses", "sizes", "ids", "scan", "normals",
                                                                       "kept"))
        except (OSError, ValueError, KeyError):
            return 0
        starts = np.concatenate([[0], np.cumsum(sizes)])
        keep = []   # newest first: an older one this close to one kept is dropped
        grid: dict[tuple[int, int], list[int]] = {}
        cell = self.FORGET_MOVE
        for k in range(len(poses) - 1, -1, -1):
            x, y, t = poses[k]
            ci, cj = int(x // cell), int(y // cell)
            near = [j for di in (-1, 0, 1) for dj in (-1, 0, 1) for j in grid.get((ci + di, cj + dj), ())]
            if any(math.hypot(poses[j][0] - x, poses[j][1] - y) < self.FORGET_MOVE
                   and abs(world.wrap_angle(poses[j][2] - t)) < self.FORGET_TURN for j in near):
                continue
            keep.append(k)
            grid.setdefault((ci, cj), []).append(k)
        keep.reverse()
        with self._lock:
            self.keyframes.clear()
            self.nodes.clear()
            self.edges.clear()
            self._tried.clear()
            for k in keep:
                pose = tuple(float(v) for v in poses[k])
                self.nodes.append(Node(pose, pose, fixed=True))
                path = os.path.join(folder, f"k{int(ids[k]):07d}.npz")
                self.keyframes.append(Keyframe(pose, len(self.nodes) - 1, (0.0, 0.0, 0.0),
                                               scan[starts[k]:starts[k + 1]].astype(np.float64),
                                               normals[starts[k]:starts[k + 1]].astype(np.float64),
                                               path if kept[k] else {}, looked=True, id=int(ids[k])))
            self._first_node, self._first_key = len(self.nodes), len(self.keyframes)
            self._next_id = int(ids.max()) + 1 if len(ids) else 0
            self.version += 1
        return len(keep)

    def clear(self) -> None:
        with self._lock:
            self.keyframes.clear()
            self.nodes.clear()
            self.edges.clear()
            self.loops = self.kept = 0
            self._tried.clear()
            self._first_node = self._first_key = 0
            self.version += 1
