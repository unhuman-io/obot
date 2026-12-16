"""r1 with the SO-101 and Lego pieces on the floor, as a MuJoCo model.

Built from description/obot3_so101/obot3_so101.urdf by hand (not MuJoCo's URDF import), so
that visual meshes, collision shapes, servos and cameras are ours to choose:

- The base stands still (no wheel joints yet). Its collision boxes are the URDF's.
- Arm links collide with the URDF's boxes, except the gripper and the moving jaw: their box
  covers the jaw tips with air, so they get convex hulls of 6 mm slices of the printed parts.
- Each arm joint is an STS3215 in position mode: a position actuator whose force is capped
  at torque_limit of the 2.94 N m stall torque, with armature and friction for the gearbox.
  Numbers are first guesses, to be matched against step responses read off the real arm.
- Pieces are LDraw parts (ldraw.py), free bodies whose collision is their convex hull.

Run it to write pictures from each camera:  python scene.py OUT_DIR
"""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import camera
import camera_mount
import ldraw

REPO = Path(__file__).resolve().parents[2]
URDF = REPO / "description/obot3_so101/obot3_so101.urdf"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHOULDER_XY = np.array([0.094, -0.101])
# Four open bins on the floor right of the robot, in the arm's reach: (x, y) centres, m.
BINS = [(0.05, -0.29), (0.14, -0.29), (0.05, -0.37), (0.14, -0.37)]
BIN_SIZE = (0.08, 0.075, 0.05)  # outside x, y, height  # the pan axis on the floor (m, robot frame)
STALL_TORQUE = 2.94  # N m, STS3215 at 12 V
ABS_DENSITY = 1050.0  # kg/m3
# Contacts of a 1 g piece: MuJoCo lets a soft contact give way in proportion to the force
# over the mass, so a piece squeezed by the gripper (about 9 N) sank 3 mm into the jaws with
# the usual impedance (0.9-0.95). Near-1 impedance makes the contact almost rigid whatever
# the masses (sinks ~0.02 mm). A plain spring (negative solref) stiff enough was not stable
# at a 2 ms step. At 2 ms (the time constant twice the step) a piece squeezed at an angle
# was thrown up to metres and grips that hold came apart; at 1 ms none of 45 replayed
# squeeze-outs went faster than 1 m/s and twice as many held (0.5 ms: no better at sorting).
PLASTIC = {"solref": [0.004, 1.0], "solimp": [0.999, 0.9999, 0.001, 0.5, 2]}
FILL = 0.4  # a brick's mass over its hull's: a 2 x 4 brick is 2.3 g, its hull would be 6 g

# Common parts in a loose pile, for a start.  part number -> how often it turns up.
STARTER_PARTS = {
    "3001": 3, "3003": 3, "3004": 3, "3010": 2, "3005": 3, "3622": 2, "3009": 1,  # bricks
    "3020": 2, "3022": 3, "3023": 4, "3024": 3, "3710": 2, "3666": 2, "3021": 2,  # plates
    "3069b": 2, "3068b": 1, "3070b": 2,  # tiles
    "3039": 2, "3040b": 2, "3062b": 2, "3700": 2,  # slopes, round 1 x 1, technic brick
}
STARTER_COLOURS = [4, 1, 14, 15, 0, 2, 71, 72, 25, 19]  # red blue yellow white black green greys orange tan


def rpy_quat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    m = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, m.flatten())
    return q


def look_quat(forward, up=(0, 0, 1)) -> np.ndarray:
    """Quaternion of a MuJoCo camera (looks along its -z, image up = +y) facing `forward`."""
    f = np.asarray(forward, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, -f]).flatten())
    return q


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Triangles (t, 3, 3) of a binary or text STL."""
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="replace").splitlines() if ln.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84 : 84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


def slice_hulls(tris: np.ndarray, axis: int, step: float, keep=lambda lo, hi: True) -> list[np.ndarray]:
    """Points of each slice of a triangle soup along `axis`, clipped exactly at the slice
    planes, so their convex hulls cover the shape slice by slice."""
    lo_all, hi_all = tris[..., axis].min(), tris[..., axis].max()
    out = []
    edges = [(0, 1), (1, 2), (2, 0)]
    for lo in np.arange(lo_all, hi_all, step):
        hi = min(lo + step, hi_all)
        if not keep(lo, hi):
            continue
        pts = [tris.reshape(-1, 3)[(tris.reshape(-1, 3)[:, axis] >= lo) & (tris.reshape(-1, 3)[:, axis] <= hi)]]
        for a, b in edges:
            pa, pb = tris[:, a], tris[:, b]
            for plane in (lo, hi):
                da, db = pa[:, axis] - plane, pb[:, axis] - plane
                cross = (da * db) < 0
                if cross.any():
                    t = (da[cross] / (da[cross] - db[cross]))[:, None]
                    pts.append(pa[cross] + t * (pb[cross] - pa[cross]))
        p = np.concatenate(pts)
        if len(p) >= 4 and np.linalg.matrix_rank(p - p.mean(0), tol=1e-5) == 3:
            out.append(p)
    return out


@dataclass
class Piece:
    part: str
    colour: int
    body: str


@dataclass
class Options:
    torque_limit: float = 0.5  # of stall, as in config/obot1_so101.toml
    gripper_torque: float = 0.25  # of stall, for the gripper: squeezes fewer pieces out than 0.5
    piece_friction: float = 0.5  # pieces on the floor (a rubber gym mat) and on each other
    jaw_friction: float = 0.35  # printed PLA on ABS
    pad: float = 0.0  # m, rubber on the inner face of each jaw (0 = the bare printed jaws)
    pad_friction: float = 1.0  # soft rubber on ABS
    front_pitch: float = camera_mount.PITCH  # deg down, the wide camera re-aimed at the pick area
    front_yaw: float = camera_mount.YAW  # deg to the right (toward the arm)
    bins: bool = True
    show_mount: bool = False  # draw camera_mount.py's part on the deck
    rubber_d: float = 0.995  # impedance of the rubber: 9 N on a 1 g piece sinks about 1 mm
    pad_soft: bool = True  # rubber gives: a softer, wider contact than the printed plastic
    kp: float = 100.0  # N m / rad: full torque at under 1 deg, the real servo barely gives under load
    kv: float = 3.0  # N m s / rad, about critical with the armature and the arm's inertia
    armature: float = 0.02  # kg m2, the gearbox as the joint sees it
    frictionloss: float = 0.03  # N m
    timestep: float = 0.001  # 2 ms threw squeezed pieces about (see PLASTIC)
    pieces: int = 12
    pile: int = 0  # how many of the pieces start in one heap
    reach: tuple = (0.10, 0.24)  # m from the shoulder axis: where scattered pieces land
    parts: dict = field(default_factory=lambda: dict(STARTER_PARTS))
    colours: list = field(default_factory=lambda: list(STARTER_COLOURS))
    seed: int = 0


def _add_robot(spec: mujoco.MjSpec, urdf: Path, opt: Options) -> None:
    root = ET.parse(urdf).getroot()
    meshdir = urdf.parent
    colours = {m.get("name"): [float(x) for x in m.find("color").get("rgba").split()] for m in root.findall("material") if m.find("color") is not None}
    colours.setdefault("so101_print", [0.95, 0.95, 0.93, 1])
    colours.setdefault("so101_servo", [0.1, 0.1, 0.1, 1])
    links = {l.get("name"): l for l in root.findall("link")}
    children: dict[str, list] = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)

    def origin(el):
        o = el.find("origin") if el is not None else None
        if o is None:
            return np.zeros(3), np.array([1.0, 0, 0, 0])
        return np.array([float(x) for x in o.get("xyz", "0 0 0").split()]), rpy_quat([float(x) for x in o.get("rpy", "0 0 0").split()])

    mesh_names: dict[str, str] = {}

    def mesh(fname: str) -> str:
        if fname not in mesh_names:
            name = Path(fname).stem
            spec.add_mesh(name=name, file=str(meshdir / fname))
            mesh_names[fname] = name
        return mesh_names[fname]

    def fill(body, lname: str):
        link = links[lname]
        inert = link.find("inertial")
        if inert is not None:
            pos, quat = origin(inert)
            body.mass = float(inert.find("mass").get("value"))
            body.ipos, body.iquat = pos, quat
            i = inert.find("inertia").attrib
            body.fullinertia = [float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
            body.explicitinertial = True
        for vis in link.findall("visual"):
            pos, quat = origin(vis)
            m = vis.find("geometry/mesh")
            if m is None:
                continue
            mat = vis.find("material")
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh(m.get("filename")), pos=pos, quat=quat,
                          contype=0, conaffinity=0, group=2, density=0, rgba=colours.get(mat.get("name") if mat is not None else "", [0.7, 0.7, 0.7, 1]))
        if lname in ("so101_gripper_link", "so101_moving_jaw_link"):
            _add_jaw_hulls(spec, body, link, meshdir, opt.jaw_friction)
            return
        for col in link.findall("collision"):
            pos, quat = origin(col)
            g = col.find("geometry")
            if g.find("box") is not None:
                size = [float(x) / 2 for x in g.find("box").get("size").split()]
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, quat=quat, group=3, density=0, rgba=[1, 0, 0, 0.3])
            elif g.find("cylinder") is not None:
                c = g.find("cylinder")
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[float(c.get("radius")), float(c.get("length")) / 2, 0],
                              pos=pos, quat=quat, group=3, density=0, rgba=[1, 0, 0, 0.3])

    def grow(parent_body, lname: str):
        fill(parent_body, lname)
        for j in children.get(lname, []):
            child = j.find("child").get("link")
            pos, quat = origin(j)
            if j.get("type") == "fixed" and not links[child].findall("visual") and not links[child].findall("collision"):
                # an empty frame: a site, so it can be looked up
                parent_body.add_site(name=child.replace("_link", ""), pos=pos, quat=quat, size=[0.004, 0, 0], rgba=[1, 0.5, 0, 1], group=4)
                continue
            body = parent_body.add_body(name=child, pos=pos, quat=quat)
            name = j.get("name")
            if name in ARM_JOINTS:
                lim = j.find("limit")
                body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[float(x) for x in j.find("axis").get("xyz").split()],
                               range=[float(lim.get("lower")), float(lim.get("upper"))], armature=opt.armature,
                               frictionloss=opt.frictionloss, damping=0.0)
            grow(body, child)

    base = spec.worldbody.add_body(name="base_footprint")
    grow(base, "base_footprint")

    # The base does not move, so MuJoCo counts every link on it as part of the world and does
    # not skip parent-child contacts there. Skip neighbours and next-but-one along the arm:
    # their crude boxes overlap in folded poses the real arm reaches without touching.
    chain = ["base_link", "so101_base_link", "so101_shoulder_link", "so101_upper_arm_link", "so101_lower_arm_link",
             "so101_wrist_link", "so101_gripper_link", "so101_moving_jaw_link"]
    for i in range(len(chain)):
        for j in (i + 1, i + 2):
            if j < len(chain):
                spec.add_exclude(bodyname1=chain[i], bodyname2=chain[j])

    for name in ARM_JOINTS:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=opt.kp, kv=opt.kv)
        a.forcelimited = True
        f = (opt.gripper_torque if name == "gripper" else opt.torque_limit) * STALL_TORQUE
        a.forcerange = [-f, f]
        j = spec.joint(name)
        a.ctrlrange = j.range
        a.ctrllimited = True


def _add_jaw_hulls(spec, body, link, meshdir: Path, jaw_friction: float) -> None:
    """Convex hulls of 6 mm slices of the printed jaw parts (and a box round the servo)."""
    vis = [v for v in link.findall("visual") if "print" in v.find("geometry/mesh").get("filename")]
    for v in vis:
        fname = v.find("geometry/mesh").get("filename")
        tris = read_stl(meshdir / fname)
        if tris.max() > 1.0:  # mm
            tris = tris / 1000.0
        size = tris.reshape(-1, 3).max(0) - tris.reshape(-1, 3).min(0)
        axis = int(np.argmax(size))  # slice along the longest direction: along the fingers
        for k, pts in enumerate(slice_hulls(tris, axis, 0.006)):
            name = f"{Path(fname).stem}_hull{k}"
            spec.add_mesh(name=name, uservert=pts.flatten().tolist())
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, group=3, density=0, rgba=[1, 0.4, 0, 0.4],
                          friction=[jaw_friction, 0.01, 0.001], priority=2, **PLASTIC)
    servo = [v for v in link.findall("visual") if "servo" in v.find("geometry/mesh").get("filename")]
    for v in servo:
        tris = read_stl(meshdir / v.find("geometry/mesh").get("filename"))
        if tris.max() > 1.0:
            tris = tris / 1000.0
        p = tris.reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=((hi - lo) / 2).tolist(), pos=((hi + lo) / 2).tolist(), group=3, density=0, rgba=[1, 0, 0, 0.3])


def _add_pieces(spec: mujoco.MjSpec, lib: ldraw.Library, opt: Options) -> list[Piece]:
    rng = np.random.default_rng(opt.seed)
    numbers = list(opt.parts)
    weights = np.array([opt.parts[n] for n in numbers], float)
    pieces = []
    made: set[str] = set()
    heap = SHOULDER_XY + np.array([0.17, rng.uniform(-0.05, 0.05)])
    for i in range(opt.pieces):
        number = numbers[rng.choice(len(numbers), p=weights / weights.sum())]
        colour = int(rng.choice(opt.colours))
        if number not in made:
            part = lib.part(number)
            m = spec.add_mesh(name=f"part_{number}", uservert=part.vertices.flatten().tolist(), userface=part.faces.flatten().tolist())
            m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
            made.add(number)
        rgb = lib.colours[colour].rgb
        in_heap = i < opt.pile
        if in_heap:
            xy = heap + rng.normal(0, 0.015, 2)
            z = 0.02 + 0.014 * i
        else:
            # in the band the gripper reaches pointing straight down: 10..24 cm from the
            # shoulder axis, ahead of the deck edge
            while True:
                rad, ang = rng.uniform(*opt.reach), rng.uniform(-np.pi, np.pi)
                xy = SHOULDER_XY + rad * np.array([np.cos(ang), np.sin(ang)])
                near_bins = xy[1] < -0.24 and xy[0] < 0.21
                if xy[0] > 0.14 and not near_bins:
                    break
            z = 0.02
        yaw = rng.uniform(-np.pi, np.pi)
        # a few land on their side or upside down
        roll = rng.choice([0.0, 0.0, 0.0, np.pi / 2, np.pi]) if not in_heap else rng.uniform(-np.pi, np.pi)
        q = rpy_quat([roll, rng.uniform(-0.3, 0.3) if in_heap else 0.0, yaw])
        name = f"piece{i}"
        b = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], z], quat=q)
        b.add_freejoint(name=name)
        b.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"part_{number}", rgba=[*rgb, 1],
                   density=ABS_DENSITY * FILL, friction=[opt.piece_friction, 0.005, 0.0001], priority=1, **PLASTIC)
        pieces.append(Piece(number, colour, name))
    return pieces


def _add_bins(spec: mujoco.MjSpec) -> None:
    sx, sy, h = BIN_SIZE
    wall = 0.002
    for k, (x, y) in enumerate(BINS):
        b = spec.worldbody.add_body(name=f"bin{k}", pos=[x, y, 0])
        grey = [0.25 + 0.1 * k, 0.3, 0.35, 1]
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, wall / 2], pos=[0, 0, wall / 2], rgba=grey)
        for sgn in (-1, 1):
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[wall / 2, sy / 2, h / 2], pos=[sgn * (sx - wall) / 2, 0, h / 2], rgba=grey)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, wall / 2, h / 2], pos=[0, sgn * (sy - wall) / 2, h / 2], rgba=grey)


def _add_cameras(spec: mujoco.MjSpec, opt: Options) -> None:
    base = spec.body("base_link")  # z = 0 is the wheel axis, 0.125 m above the floor
    # RealSense D435 colour sensor (config/obot1_base.toml), 42.5 deg vertical at 4:3.
    base.add_camera(name="d435", pos=[0.116, 0.0325, 0.143 - 0.125], quat=look_quat([1, 0, 0]), fovy=42.5)
    # The wide CSI camera on the Jetson (an IMX sensor, 1280 x 720), left of the D435 on the
    # same block. Its lens, from matching 3434 features against the D435 in December's
    # pictures: about 79 deg across and 52 high, with barrel distortion (not modelled here).
    # As mounted it looks level (5 deg up), so it sees no floor nearer than about 40 cm.
    # Here it is re-aimed for picking, on the mount in camera_mount.py: front_pitch down and
    # front_yaw to the right, the lens 1 cm past the deck edge.
    pitch, yaw = np.radians(opt.front_pitch), np.radians(-opt.front_yaw)
    fwd = [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    lens = camera_mount.LENS
    base.add_camera(name="front", pos=[lens[0], lens[1], lens[2] - 0.125], quat=look_quat(fwd), fovy=camera.front_fovy())
    if opt.show_mount:
        mesh = camera_mount.build().to_mesh()
        v = np.asarray(mesh.vert_properties)[:, :3] / 1000.0 - [0, 0, 0.125]
        spec.add_mesh(name="camera_mount", uservert=v.flatten().tolist(), userface=np.asarray(mesh.tri_verts).flatten().tolist())
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="camera_mount", contype=0, conaffinity=0, group=2, rgba=[0.9, 0.5, 0.1, 1])
        # the camera board, 25 x 24 x 1 mm, and its lens, so the picture shows them
        right, down, d = camera_mount.camera_axes()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.column_stack([right, down, d]).flatten())
        c = lens - d * (camera_mount.LENS_TO_BACK - 0.5) / 1000 + down * (camera_mount.BOARD_TOP + 12) / 1000
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0125, 0.012, 0.0005], pos=(c - [0, 0, 0.125]).tolist(), quat=q,
                      contype=0, conaffinity=0, group=2, rgba=[0.1, 0.4, 0.2, 1])
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.004, 0.003, 0], pos=(lens - d * 0.0035 - [0, 0, 0.125]).tolist(), quat=q,
                      contype=0, conaffinity=0, group=2, rgba=[0.05, 0.05, 0.05, 1])
    # For pictures of the scene: from the robot's right front, above.
    spec.worldbody.add_camera(name="overview", pos=[0.55, -0.55, 0.45], quat=look_quat([-0.45, 0.5, -0.45]), fovy=50)
    spec.worldbody.add_camera(name="top", pos=[0.25, -0.12, 0.9], quat=look_quat([0, 0, -1], up=(1, 0, 0)), fovy=40)


def build(opt: Options | None = None, lib: ldraw.Library | None = None) -> tuple[mujoco.MjModel, list[Piece]]:
    opt = opt or Options()
    lib = lib or ldraw.Library()
    spec = mujoco.MjSpec()
    spec.modelname = "r1_so101_lego"
    spec.compiler.degree = False  # angles in radians, as in the URDF (camera fovy stays degrees)
    spec.option.timestep = opt.timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # stiff servos at 2 ms
    spec.option.impratio = 10
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.quality.shadowsize = 4096
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.55, 0.55, 0.53], rgb2=[0.5, 0.5, 0.48], width=512, height=512)
    mat = spec.add_material(name="floor")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [8, 8]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor", friction=[0.6, 0.005, 0.0001])
    spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[0.3, 0.4, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    spec.worldbody.add_light(name="fill", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[-0.3, -0.2, -1], diffuse=[0.3, 0.3, 0.3], castshadow=False)
    _add_robot(spec, URDF, opt)
    pieces = _add_pieces(spec, lib, opt)
    if opt.bins:
        _add_bins(spec)
    _add_cameras(spec, opt)
    model = spec.compile()
    if opt.pad > 0:
        _add_pads(spec, model, opt)
        model = spec.compile()
    return model, pieces


def _add_pads(spec: mujoco.MjSpec, model: mujoco.MjModel, opt: Options) -> None:
    """Rubber over the last 3 cm of each jaw: those jaw hulls get a contact margin of the
    rubber's thickness (MuJoCo keeps surfaces that far apart, so the jaw is that much fatter
    all round the tip), rubber's friction and a softer contact."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    site = model.site("so101_gripper_frame").id
    sp, sr = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
    for i in range(model.ngeom):
        name = model.geom(i).name or ""
        if "_print_hull" not in name:
            continue
        if (sr.T @ (d.geom_xpos[i] - sp))[2] < -0.03:
            continue
        g = spec.geom(name)
        g.margin = opt.pad
        g.friction = [opt.pad_friction, 0.02, 0.001]
        g.priority = 3
        g.rgba = [0.15, 0.15, 0.15, 1]
        if opt.pad_soft:
            g.solimp = [opt.rubber_d, opt.rubber_d, 0.001, 0.5, 2]
    # The rubber is on the jaws' faces, not under the tips: against the floor the jaws touch
    # with no margin and the printed plastic's friction (1.0 here held the moving jaw on the
    # mat half shut). Their floor contacts become explicit pairs, the automatic ones excluded.
    for body_name in ("so101_gripper_link", "so101_moving_jaw_link"):
        spec.add_exclude(bodyname1="world", bodyname2=body_name)
        b = model.body(body_name).id
        for i in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
            if model.geom_contype[i] == 0:
                continue
            spec.add_pair(geomname1=model.geom(i).name or _name_geom(spec, model, i), geomname2="floor", margin=0.0, condim=3,
                          friction=[opt.jaw_friction, opt.jaw_friction, 0.005, 0.0001, 0.0001], **PLASTIC)
    spec.add_numeric(name="pad", data=[opt.pad])


def _name_geom(spec: mujoco.MjSpec, model: mujoco.MjModel, i: int) -> str:
    """Give an unnamed geom a name so a pair can refer to it."""
    name = f"geom{i}"
    for g in spec.geoms:
        if g.name == "" and np.allclose(g.size[:3], model.geom_size[i]) and spec.body(model.body(model.geom_bodyid[i]).name) == g.parent:
            g.name = name
            return name
    raise KeyError(f"geom {i} not found in the spec")


def rest_pose(model: mujoco.MjModel) -> dict[str, float]:
    """Folded down, as it sits with torque off (calibration in so101-arm notes)."""
    return {"shoulder_pan": 0.0, "shoulder_lift": -1.70, "elbow_flex": 1.55, "wrist_flex": 0.6, "wrist_roll": 0.0, "gripper": 0.0}


if __name__ == "__main__":
    import sys
    import time

    from PIL import Image

    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    model, pieces = build(Options(pieces=16, pile=6, seed=1))
    print(f"built in {time.time() - t:.2f} s: {model.nbody} bodies, {model.ngeom} geoms, {model.nmesh} meshes")
    data = mujoco.MjData(model)
    for name, q in rest_pose(model).items():
        data.joint(name).qpos = q
        data.actuator(name).ctrl = q
    t = time.time()
    while data.time < 1.5:
        mujoco.mj_step(model, data)
    print(f"1.5 s simulated in {time.time() - t:.2f} s; contacts {data.ncon}")
    with mujoco.Renderer(model, 480, 640) as r:
        for cam in ("overview", "top", "d435", "front"):
            r.update_scene(data, camera=cam)
            Image.fromarray(r.render()).save(out / f"{cam}.png")
    for p in pieces:
        print(p.body, p.part, p.colour, np.round(data.body(p.body).xpos, 3))
