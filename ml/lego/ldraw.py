"""LDraw parts as triangle meshes, with no library but NumPy.

LDraw (https://www.ldraw.org) is the open library of Lego part shapes, one file per part
number (3001.dat is the 2 x 4 brick), licensed CC BY 4.0. Unpack complete.zip somewhere and
point LDRAW (or the `root` argument) at its `ldraw` folder.

A part file is text. Line type 1 places another file with a colour, a position and a 3 x 3
matrix; types 3 and 4 are triangles and quads; types 2 and 5 are edge lines (skipped here).
Units are LDU (0.4 mm), -y is up. Colour 16 means "the colour of whatever placed me", 24 the
edge colour. Winding follows the BFC rules: a file says CCW or CW, a mirroring matrix flips
it, and `0 BFC INVERTNEXT` flips the next placed file.

Here a part comes out in metres in robot axes (x forward, y left, z up), so the brick sits
on z = 0 with its studs up, centred in x and y. Its triangles face outward (CCW seen from
outside) wherever the library certifies winding; where it does not, both faces are kept.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

LDU = 0.0004  # metres
# LDraw (x, y, z), -y up  ->  robot (x, z, -y): a rotation (det +1), so left stays left.
TO_ROBOT = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])

DEFAULT_ROOT = Path(os.environ.get("LDRAW", Path.home() / "obot-data/ldraw/ldraw"))


@dataclass
class Colour:
    code: int
    name: str
    rgb: tuple[float, float, float]
    alpha: float = 1.0


@dataclass
class Part:
    number: str  # "3001"
    title: str  # "Brick  2 x  4"
    category: str  # "Brick"
    vertices: np.ndarray  # (n, 3) metres
    faces: np.ndarray  # (m, 3) int, outward
    colours: np.ndarray  # (m,) LDraw colour code per face; 16 = the part's own colour

    @property
    def size(self) -> np.ndarray:
        return self.vertices.max(0) - self.vertices.min(0)


class Library:
    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root)
        if not (self.root / "parts").is_dir():
            raise FileNotFoundError(f"no LDraw library at {self.root} (want parts/ and p/)")
        self.index: dict[str, Path] = {}
        # Later folders do not override earlier ones: parts/ first, then primitives.
        for sub in ("parts", "p"):
            base = self.root / sub
            for dirpath, _, files in os.walk(base):
                for f in files:
                    rel = os.path.relpath(os.path.join(dirpath, f), base).replace(os.sep, "/").lower()
                    self.index.setdefault(rel, Path(dirpath) / f)
        self.colours = self._colours()

    def _colours(self) -> dict[int, Colour]:
        out = {}
        pat = re.compile(r"!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(.*)")
        for line in (self.root / "LDConfig.ldr").read_text(errors="replace").splitlines():
            m = pat.search(line)
            if not m:
                continue
            h = m.group(3)
            rgb = tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
            a = re.search(r"ALPHA\s+(\d+)", m.group(4))
            out[int(m.group(2))] = Colour(int(m.group(2)), m.group(1), rgb, int(a.group(1)) / 255 if a else 1.0)
        return out

    def path(self, name: str) -> Path:
        key = name.strip().replace("\\", "/").lower()
        if key not in self.index:
            raise FileNotFoundError(f"LDraw file {name!r} not in the library")
        return self.index[key]

    def header(self, number: str) -> tuple[str, str]:
        """(title, category) from a part's first lines."""
        title, category = "", ""
        for line in self.path(f"{number}.dat").read_text(errors="replace").splitlines()[:40]:
            s = line.strip()
            if not title and s.startswith("0 ") and not s.startswith("0 !") and "Name:" not in s:
                title = s[2:].strip()
            if s.startswith("0 !CATEGORY"):
                category = s.split(None, 2)[2].strip()
        if title.startswith("~Moved to "):  # an old number kept as a pointer to the new file
            return self.header(title.split()[-1])
        if not category and title:
            category = title.lstrip("~_=|").split()[0]
        return title, category

    @cache  # noqa: B019  (one Library per process, kept for its life)
    def _file(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Triangles of one file in its own coordinates: (t, 3, 3) LDU, colour codes (t,),
        and whether each triangle's winding is known (else it is kept two-sided).

        Known-winding triangles come out CCW. Colour 16/24 stay symbolic, resolved by the
        caller who places this file."""
        tris: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        known: list[np.ndarray] = []
        certified = False
        ccw = True
        invert_next = False
        for raw in self.path(name).read_text(errors="replace").splitlines():
            tok = raw.split()
            if not tok:
                continue
            kind = tok[0]
            if kind == "0":
                if len(tok) >= 3 and tok[1] == "BFC":
                    words = tok[2:]
                    if "CERTIFY" in words:
                        certified = True
                    if "NOCERTIFY" in words:
                        certified = False
                    if "CW" in words:
                        ccw = False
                    if "CCW" in words:
                        ccw = True
                    if "INVERTNEXT" in words:
                        invert_next = True
                continue
            if kind == "1" and len(tok) >= 15:
                colour = int(tok[1])
                v = np.array(tok[2:14], dtype=float)
                t, m = v[:3], v[3:].reshape(3, 3)
                sub = " ".join(tok[14:])
                try:
                    st, sc, sk = self._file(sub)
                except FileNotFoundError:
                    invert_next = False
                    continue
                if len(st):
                    p = st @ m.T + t
                    flip = (np.linalg.det(m) < 0) != invert_next
                    if flip:
                        p = p[:, ::-1]
                    tris.append(p)
                    cols.append(np.where(sc == 16, colour, np.where(sc == 24, 24, sc)) if colour != 16 else sc)
                    known.append(sk & certified)
                invert_next = False
                continue
            if kind in ("3", "4"):
                n = int(kind)
                if len(tok) < 2 + 3 * n:
                    continue
                colour = int(tok[1])
                q = np.array(tok[2 : 2 + 3 * n], dtype=float).reshape(n, 3)
                if not ccw:
                    q = q[::-1]
                faces = [q[[0, 1, 2]]] if n == 3 else [q[[0, 1, 2]], q[[0, 2, 3]]]
                for f in faces:
                    tris.append(f[None])
                    cols.append(np.array([colour]))
                    known.append(np.array([certified]))
        if not tris:
            return np.zeros((0, 3, 3)), np.zeros(0, int), np.zeros(0, bool)
        return np.concatenate(tris), np.concatenate(cols).astype(int), np.concatenate(known)

    def part(self, number: str) -> Part:
        tris, cols, known = self._file(f"{number}.dat")
        if not len(tris):
            raise ValueError(f"part {number} has no faces")
        # Unknown winding: keep both faces so it renders and its hull is the same.
        unk = ~known
        if unk.any():
            tris = np.concatenate([tris, tris[unk][:, ::-1]])
            cols = np.concatenate([cols, cols[unk]])
        pts = tris.reshape(-1, 3) @ TO_ROBOT.T * LDU
        verts, inv = np.unique(np.round(pts, 7), axis=0, return_inverse=True)
        faces = inv.reshape(-1, 3)
        good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        faces, cols = faces[good], cols[good]
        lo, hi = verts.min(0), verts.max(0)
        verts = verts - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        title, category = self.header(number)
        return Part(number, title, category, verts, faces, cols)


def write_obj(part: Part, path: Path) -> None:
    with open(path, "w") as f:
        f.writelines(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n" for v in part.vertices)
        f.writelines(f"f {a} {b} {c}\n" for a, b, c in part.faces + 1)


if __name__ == "__main__":
    import sys

    lib = Library()
    for number in sys.argv[1:] or ["3001", "3003", "3005", "3020", "3024", "3039"]:
        p = lib.part(number)
        print(f"{p.number:>8} {p.title:<32} {p.category:<10} {len(p.faces):6d} faces  size mm {np.round(p.size * 1000, 1)}")
