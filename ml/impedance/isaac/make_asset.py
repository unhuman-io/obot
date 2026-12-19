"""r1's arm alone as a small URDF for Isaac Lab, from the MuJoCo model sim.py uses, so that both
simulators have the same joints, masses and jaw shapes.

    python isaac/make_asset.py OUT_DIR        # needs MuJoCo: the obot-learn container

The root link's frame is arm.py's task frame (x forward, y left, z up, where the pan axis meets
the shoulder lift's height), fixed in space: the floor is at z = -floor_z below it. Each jaw
collides as two convex hulls, its last 25 mm and the rest; the forearm and wrist as their boxes.
asset.json has what the environment needs to know: the floor's height, the jaws' tips in their
links' frames and the gripper's range.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import manifold3d
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim  # noqa: E402

TIP = 0.025  # m


def rpy(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    R = R.reshape(3, 3)
    return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def text(v) -> str:
    return " ".join(f"{x:.9g}" for x in np.atleast_1d(v))


def write_hull(path: Path, points: np.ndarray):
    mesh = manifold3d.Manifold.hull_points(points.astype(np.float32)).to_mesh()
    tri = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    path.write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes())


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    env = sim.SweepEnv("joint", 0, sim.DomainRandom.exact())
    env.draw()
    m, d = env.model, env.data
    d.qpos[:] = 0
    mujoco.mj_forward(m, d)
    links = [m.joint(n).bodyid[0] for n in sim.JOINTS]
    robot = ET.Element("robot", name="so101")
    # With a mass, or the importer drops it and the pan link becomes the fixed root.
    mount = ET.SubElement(ET.SubElement(robot, "link", name="mount"), "inertial")
    ET.SubElement(mount, "mass", value="1")
    ET.SubElement(mount, "inertia", ixx="0.001", iyy="0.001", izz="0.001", ixy="0", ixz="0", iyz="0")
    for i, (name, b) in enumerate(zip(sim.JOINTS, links, strict=True)):
        j = m.joint(name)
        assert np.allclose(j.pos, 0), "joint axes through the links' origins"
        if i == 0:  # its parents do not move: where it is in the task frame
            pos, quat, parent = d.xpos[b] - env.origin, d.xquat[b], "mount"
        else:
            parent = sim.JOINTS[sim.JOINTS.index("wrist_roll") if name == "gripper" else i - 1] + "_link"
            assert m.body_parentid[b] == links[sim.JOINTS.index(parent[:-5])]
            pos, quat = m.body_pos[b], m.body_quat[b]
        link = ET.SubElement(robot, "link", name=f"{name}_link")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=text(m.body_ipos[b]), rpy=text(rpy(m.body_iquat[b])))
        ET.SubElement(inertial, "mass", value=text(m.body_mass[b]))
        ixx, iyy, izz = m.body_inertia[b]
        ET.SubElement(inertial, "inertia", ixx=text(ixx), iyy=text(iyy), izz=text(izz), ixy="0", ixz="0", iyz="0")

        def collide(origin_xyz, origin_rpy, link=link):
            c = ET.SubElement(link, "collision")
            ET.SubElement(c, "origin", xyz=text(origin_xyz), rpy=text(origin_rpy))
            return ET.SubElement(c, "geometry")

        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
        if b in env.jaws:
            v = []
            for g in geoms:
                k, R = m.geom_dataid[g], np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                v.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g])
            v = np.concatenate(v)
            along = v @ (d.xmat[b].reshape(3, 3).T @ d.site_xmat[env.site].reshape(3, 3)[:, 2])
            if name == "gripper":  # the moving jaw points along its own radius from the pivot to the tip
                axis = env.tips_local[1] / np.linalg.norm(env.tips_local[1])
                along = v @ axis
            for part, keep in (("tip", along > along.max() - TIP), ("rest", along <= along.max() - TIP + 0.004)):
                write_hull(out / f"{name}_{part}.stl", v[keep])
                ET.SubElement(collide([0, 0, 0], [0, 0, 0]), "mesh", filename=f"{name}_{part}.stl")
        elif name in ("elbow_flex", "wrist_flex"):
            for g in geoms:
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    ET.SubElement(collide(m.geom_pos[g], rpy(m.geom_quat[g])), "box", size=text(2 * m.geom_size[g]))
        joint = ET.SubElement(robot, "joint", name=name, type="revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=f"{name}_link")
        ET.SubElement(joint, "origin", xyz=text(pos), rpy=text(rpy(quat)))
        ET.SubElement(joint, "axis", xyz=text(j.axis))
        ET.SubElement(joint, "limit", lower=text(j.range[0]), upper=text(j.range[1]), effort=text(sim.STALL), velocity="20")
    ET.indent(robot)
    ET.ElementTree(robot).write(out / "arm.urdf")
    (out / "asset.json").write_text(json.dumps({
        "floor_z": float(env.floor_z), "tips_local": [t.tolist() for t in env.tips_local],
        "gripper_range": [float(env.gripper.q_min), float(env.gripper.q_max)]}, indent=1) + "\n")
    # The URDF read back by MuJoCo puts the jaws' tips where the model has them.
    spec = mujoco.MjSpec.from_file(str(out / "arm.urdf"))
    back = spec.compile()
    bd = mujoco.MjData(back)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform([-1, 0, -1, -1, -1, 0], [1, 1, 1, 1, 1, 1.5])
        d.qpos[env.qadr] = q
        mujoco.mj_forward(m, d)
        for n, x in zip(sim.JOINTS, q, strict=True):
            bd.joint(n).qpos = x
        mujoco.mj_forward(back, bd)
        for n, b, t in zip(("wrist_roll_link", "gripper_link"), env.jaws, env.tips_local, strict=True):
            k = back.body(n).id
            there = bd.xpos[k] + bd.xmat[k].reshape(3, 3) @ t
            assert np.allclose(there, d.xpos[b] + d.xmat[b].reshape(3, 3) @ t - env.origin, atol=1e-5), (n, there)
    print("wrote", out / "arm.urdf", "mass", round(float(back.body_mass.sum()), 3), "kg")


if __name__ == "__main__":
    main()
