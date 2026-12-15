"""A printed mount that re-aims r1's wide CSI camera at the arm's pick area.

The camera (an IMX219-class board, 25 x 24 mm, M2 holes 21 x 12.5 mm apart, the lens in line
with the lower row) stands on the deck left of the D435 on a printed block and today looks
level. Board and bracket as modelled in the 2021 freebot assembly robot2c (obot3_claude
docs/r1_wide_camera, from the obot3 cad session); not yet checked against r1 itself. This holds it looking PITCH deg down and YAW
deg to the right (toward the arm), with its lens about 1 cm past the deck's front edge:
turned right, it would otherwise look at the D435 and the deck. Nothing of the mount is
in front of the board or in the camera's view.

The foot sits on the deck top behind the camera and screws into the old bracket's two
M3-tapped deck holes (12 mm apart, 25.5 mm behind the front edge); screw channels go
straight down through the body for a long driver. VHB tape under the foot as well, or
instead if the holes aren't there. The board screws to four bosses with M2
self-tapping screws (1.8 mm pilot holes); a pocket behind it clears the parts on its back,
and a channel takes the ribbon cable out at the bottom of the picture (toward the robot).

scene.py places its simulated camera from LENS, PITCH and YAW here, so they stay the same.

    python camera_mount.py OUT_DIR      # camera_mount.stl (mm, to print) and the same in the robot frame
    python camera_mount.py --urdf       # the mesh in description/obot3_so101 (m, base_link frame)

The robot model (obot3_claude tools/urdf_export.py, FRONT_CAM_* there) puts front_camera_link
at LENS, PITCH, YAW and draws urdf/obot3_so101_description/meshes/base_link_camera_mount.stl:
after changing the mount, write the mesh with --urdf, copy it there, export again and copy the
URDF back here.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import manifold3d as m3
import numpy as np

# Robot frame (x forward, y left, z up from the floor), metres.
PITCH = 50.0  # deg below horizontal
YAW = 45.0  # deg to the right
LENS = np.array([0.130, 0.075, 0.145])  # where the lens is (its front, roughly)
# 9 mm deck, front edge at x 0.1195, top 0.12095 m off the floor (obot3 CAD; robot2c agrees).
DECK_TOP = 0.12095  # deck top surface
DECK_FRONT = 0.1195  # deck front edge (straight there; the corners are rounded further out)
# The D435 sits centred 9 mm right of the middle with a T265 under it: keep the mount left of
# y 0.047 (the T265's left end, about; the D435's is at 0.036).
D435_LEFT = 0.047
# The old bracket's M3-tapped deck holes (robot2c al_base X 69 / 81, Z 224.5), robot frame mm.
DECK_HOLES = [(DECK_FRONT * 1000 - 25.5, 69.0), (DECK_FRONT * 1000 - 25.5, 81.0)]

# Board, in the camera frame centred on the lens (x right in the picture, y down, mm).
BOARD = (25.0, 24.0)
BOARD_TOP = -14.55  # board edge above the lens (picture up); the bottom is at +9.45
HOLES = [(-10.5, -12.5), (10.5, -12.5), (-10.5, 0.0), (10.5, 0.0)]  # the lower row is level with the lens
LENS_TO_BACK = 7.0  # lens front to the back of the board (lens about 6 mm, board 1 mm)
POCKET_DEPTH = 3.5  # clearance behind the board for its parts and connector
WALL = 3.0


def camera_axes():
    p, y = np.radians(PITCH), np.radians(YAW)
    d = np.array([np.cos(p) * np.cos(y), -np.cos(p) * np.sin(y), -np.sin(p)])  # looking direction
    right = np.cross(d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(d, right)
    return right, down, d


def _cam_to_robot_mm() -> np.ndarray:
    """3 x 4 transform from the board frame (mm, origin on the back of the board under the
    lens, x right, y down, z toward the lens) to the robot frame in mm."""
    right, down, d = camera_axes()
    origin = (LENS - d * LENS_TO_BACK / 1000) * 1000
    return np.column_stack([right, down, d, origin])


def _box(lo, hi) -> m3.Manifold:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def _cyl(x, y, z0, z1, r) -> m3.Manifold:
    return m3.Manifold.cylinder(z1 - z0, r, r, 32).translate((x, y, z0))


def build() -> m3.Manifold:
    t = _cam_to_robot_mm()
    bw, bh = BOARD
    top, bottom = BOARD_TOP, BOARD_TOP + bh
    # The face: a plate the board's outline plus a margin, WALL thick behind the board.
    face = _box((-bw / 2 - 2, top - 2, -POCKET_DEPTH - WALL), (bw / 2 + 2, bottom + 2, -POCKET_DEPTH))
    face_r = face.transform(t)
    # The foot, on the deck behind and left of the camera.
    (hx, _), = {h[0]: h for h in DECK_HOLES}.values()
    foot_lo = np.array([hx - 8.0, 60.0, DECK_TOP * 1000])
    foot_hi = np.array([DECK_FRONT * 1000, 100.0, DECK_TOP * 1000 + 4])
    foot = _box(foot_lo, foot_hi)
    body = m3.Manifold.batch_hull([face_r, foot])
    # Bosses the board sits on, and the pocket between them.
    bosses = m3.Manifold.batch_boolean([_cyl(x, y, -POCKET_DEPTH - 0.1, 0.0, 2.6) for x, y in HOLES], m3.OpType.Add)
    pocket = _box((-bw / 2 + 0.3, top + 0.3, -POCKET_DEPTH), (bw / 2 - 0.3, bottom + 0.3, 30))
    cable = _box((-9.0, 0.0, -POCKET_DEPTH), (9.0, 80.0, 30))  # out at the bottom of the picture
    cut = m3.Manifold.batch_boolean([pocket, cable], m3.OpType.Add) - bosses
    body = body - cut.transform(t) + bosses.transform(t)
    holes = m3.Manifold.batch_boolean([_cyl(x, y, -12, 1, 0.9) for x, y in HOLES], m3.OpType.Add)
    body = body - holes.transform(t)
    # Nothing in the camera's view (its 79 x 52 deg plus 6 deg all round) or in front of the board.
    sx, sy, far = np.tan(np.radians(79 / 2 + 6)), np.tan(np.radians(52 / 2 + 6)), 300.0
    lens_z = LENS_TO_BACK
    near = [(x, y, lens_z) for x in (-4, 4) for y in (-4, 4)]
    wide = [(x * sx * far, y * sy * far, lens_z + far) for x in (-1, 1) for y in (-1, 1)]
    view = m3.Manifold.hull_points(near + wide)
    front = _box((-bw / 2 - 2.5, top - 2.5, 0.0), (bw / 2 + 2.5, bottom + 2.5, 80.0))
    body = body - m3.Manifold.batch_boolean([view, front], m3.OpType.Add).transform(t)
    # Off the deck (below its top, behind its edge) and clear of the D435.
    body = body - _box((-50, -50, 0), (DECK_FRONT * 1000 + 0.2, 300, DECK_TOP * 1000))
    body = body - _box((-50, -300, 0), (DECK_FRONT * 1000 + 20, D435_LEFT * 1000 + 1.0, 300))
    # Two M3 holes in the foot with screw-driver channels above them.
    for x, y in DECK_HOLES:
        body = body - _cyl(x, y, DECK_TOP * 1000 - 1, DECK_TOP * 1000 + 6, 1.7)
        body = body - _cyl(x, y, DECK_TOP * 1000 + 4, 300, 3.5)
    return body


URDF_MESH = Path(__file__).resolve().parents[2] / "description/obot3_so101/meshes/base_link_camera_mount.stl"
WHEEL_AXIS = 0.125  # base_link's height above the floor


def write_stl(man: m3.Manifold, path: Path, header: str = "obot r1 wide camera mount, mm, robot frame") -> None:
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    f = np.asarray(mesh.tri_verts)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as fh:
        fh.write(header.encode().ljust(80, b" ")[:80])
        fh.write(struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        rec["n"], rec["v"] = n, tri
        fh.write(rec.tobytes())


if __name__ == "__main__":
    if sys.argv[1:] == ["--urdf"]:
        mount = build().scale((0.001, 0.001, 0.001)).translate((0, 0, -WHEEL_AXIS))
        write_stl(mount, URDF_MESH, "obot r1 wide camera mount, m, base_link frame (ml/lego/camera_mount.py)")
        print(f"-> {URDF_MESH}")
        sys.exit()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    part = build()
    bb = np.asarray(part.bounding_box())
    print(f"volume {part.volume() / 1000:.1f} cm3, {part.num_tri()} triangles, genus {part.genus()}, "
          f"pieces {len(part.decompose())}; box x {bb[0]:.1f}..{bb[3]:.1f} y {bb[1]:.1f}..{bb[4]:.1f} z {bb[2]:.1f}..{bb[5]:.1f} mm")
    write_stl(part, out / "camera_mount_robot_frame.stl")
    # For printing: the foot down on the bed, at the origin.
    printable = part.translate((-bb[0], -bb[1], -DECK_TOP * 1000))
    write_stl(printable, out / "camera_mount.stl")
