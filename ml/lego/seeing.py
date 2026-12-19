"""Sorting from the wide camera's picture alone: what the robot will have to do.

The picker in expert.py reads where each piece is from the simulator. Here it only gets
the picture: the detector (detect_net.py) finds the pieces (where, how high, which way to
grip, how wide) and the jaws; the classifier (parts_net.py) names each piece from a crop,
which picks its bin. Pieces hidden under others are found once the ones on top are gone.
The simulator's truth is used only to score.

The camera sits off where the mount should put it, by a few mm and degrees (see.py's
jitter). The robot either knows where to 1 mm and 0.3 deg (mode "camera"), or finds out
with the arm first, along with the arm's joint offsets (mode "armcal", calibrate.py).

    python seeing.py DETECT_NET.pt PARTS_NET.pt N_SCENES [SIGMA_DEG[,...]] [--modes=camera,truth,armcal] > OUT.jsonl
    python seeing.py one DETECT_NET.pt PARTS_NET.pt SEED SIGMA_DEG camera|truth|armcal
    python seeing.py summary OUT.jsonl
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

import crops
import expert
import ldraw
import parts_net
import scene
import see
from camera import Camera, H, W
from detect_net import Detector


@dataclass
class Seen:
    xy: np.ndarray
    top: float
    angle: float  # the jaws close along this (world, rad)
    narrow: float
    long: float
    score: float
    px: np.ndarray  # full-resolution pixel
    part: str = ""
    colour: int = -1
    sure: float = 0.0
    probs: np.ndarray | None = None  # over the classifier's parts


class Eyes:
    def __init__(self, model, data, detector: Detector, classifier=None, cam_est: Camera | None = None, noise_rng=None):
        self.m, self.d = model, data
        self.det, self.cls = detector, classifier
        self.r = mujoco.Renderer(model, H, W)
        self.cam = cam_est or Camera.of(model, data)
        self.rng = noise_rng
        self.pictures = 0
        # how far (px) from where the arm thinks its jaws are to look for them: the arm's own
        # error, 1-2 cm uncalibrated, a few mm calibrated (calibrate.py sets it smaller)
        self.jaw_radius = 60.0
        self.r_d435 = None
        self.inspect_below = 0.0  # hold pieces the classifier is less sure of than this up to the D435
        self.keep_views: list | None = None  # D435 crops, for looking at

    def look(self) -> np.ndarray:
        self.r.update_scene(self.d, camera="front")
        rgb = self.r.render()
        self.pictures += 1
        if self.rng is not None:  # sensor noise
            rgb = (rgb + self.rng.normal(0, 3, rgb.shape)).clip(0, 255).astype(np.uint8)
        return rgb

    def jaw_px(self, expect=None, radius: float = 150.0):
        """The jaws' pixel (full resolution) in a new picture, or None. expect: a pixel to
        look near (within radius)."""
        _, jaw = self.det(self.look(), jaw_near=None if expect is None else (*expect, radius))
        return None if jaw is None else np.array(jaw[:2])

    def jaws(self, z: float, expect=None):
        """The jaws' point on the camera ray at height z, and the ray; None if not seen.
        expect: where the arm thinks they are (world): only look near there in the picture."""
        near = None if expect is None else (*self.cam.project(expect), self.jaw_radius)
        _, jaw = self.det(self.look(), jaw_near=near)
        if jaw is None:
            return None
        return self.cam.on_plane(np.array(jaw[:2]), z), self.cam.ray(np.array(jaw[:2]))

    def pieces(self) -> list[Seen]:
        rgb = self.look()
        got, _ = self.det(rgb)
        out = []
        for x, y, score, ang, narrow, long_, top in got:
            px = np.array([x, y])
            p = self.cam.on_plane(px, top)
            out.append(Seen(p[:2], top, ang, narrow, long_, score, px))
        if self.cls is not None and out:
            self._name(rgb, out)
        return out

    def _name(self, rgb, seen: list[Seen]) -> None:
        _, parts, colours = self.cls
        img = Image.fromarray(rgb)
        batch, sizes = [], []
        for s in seen:
            dist = float(np.linalg.norm([*s.xy, s.top] - self.cam.pos))
            side = max(s.long * self.cam.f / dist * 1.9, 12) + 4  # see.py: the box round it, 1.6 x loose
            box = (int(s.px[0] - side / 2), int(s.px[1] - side / 2), int(s.px[0] + side / 2), int(s.px[1] + side / 2))
            batch.append(np.asarray(img.crop(box).resize((crops.SIZE, crops.SIZE), Image.BILINEAR)))
            sizes.append(side * dist / self.cam.f)
        pa, cols = self.classify(batch, sizes)
        for s, pr, c in zip(seen, pa, cols):
            s.part, s.sure, s.colour, s.probs = parts[int(pr.argmax())], float(pr.max()), int(colours[c]), pr

    def classify(self, batch, sizes):
        """Part probabilities and colour indices for 64 x 64 crops and their widths (m)."""
        net = self.cls[0]
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
        with torch.no_grad():
            a, b = net(parts_net.prep(x, False), torch.tensor(sizes, dtype=torch.float32))
        return torch.softmax(a, 1).numpy(), b.argmax(1).tolist()

    def inspect(self, arm: expert.Arm, s: Seen, log=print) -> np.ndarray | None:
        """Hold the gripped piece up to the D435, from two sides (wrist turned half round),
        and return the part probabilities from those views (None if it can't be shown)."""
        m, d = self.m, self.d
        cam = m.camera("d435").id
        if self.r_d435 is None:
            self.r_d435 = mujoco.Renderer(m, 480, 640)
        f = 240 / np.tan(np.radians(m.cam_fovy[cam]) / 2)
        q = None
        for dist in (0.18, 0.16, 0.2, 0.22):
            want = d.cam_xpos[cam] + [dist, 0, 0.008]  # the piece hangs below the point between the tips
            q, e = expert.solve(arm, want, [0, 1, 0], [0, 0, -1])
            if e < 0.0015 and not expert.hits_robot(arm, q):
                break
            q = None
        if q is None:
            return None
        q[5] = expert.CLOSED
        out = []
        # the jaws close across the view, so the piece shows between them; turned a quarter a
        # jaw would hide it, half round its other face shows
        back = next((q[4] + t for t in (np.pi, -np.pi) if arm.lo[4] < q[4] + t < arm.hi[4]), None)
        for roll in [q[4]] + ([back] if back is not None else []):
            qr = q.copy()
            qr[4] = roll
            arm.move(qr, speed=1.5, settle=0.3)
            self.r_d435.update_scene(d, camera="d435")
            rgb = self.r_d435.render()
            # where the piece should be, from the arm's own idea of where its jaws are
            p = arm.site_pose(arm.measured())[0] - [0, 0, 0.009]
            pc = (p - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
            dist = -pc[2]
            u, v = 320 + f * pc[0] / dist, 240 - f * pc[1] / dist
            side = max(s.long, 0.012) * f / dist * 1.6 + 4
            box = (int(u - side / 2), int(v - side / 2), int(u + side / 2), int(v + side / 2))
            crop = np.asarray(Image.fromarray(rgb).crop(box).resize((crops.SIZE, crops.SIZE), Image.BILINEAR))
            if self.keep_views is not None:
                self.keep_views.append(crop)
            pr, _ = self.classify([crop], [side * dist / f])
            out.append(pr[0])
        return np.array(out)


def load_classifier(path):
    ck = torch.load(path, map_location="cpu")
    net = parts_net.PartsNet(len(ck["parts"]), len(ck["colours"]))
    net.load_state_dict(ck["state"])
    return net.eval(), list(ck["parts"]), list(ck["colours"])


def in_a_bin(xy) -> bool:
    sx, sy, _ = scene.BIN_SIZE
    return any(abs(xy[0] - bx) < sx / 2 + 0.01 and abs(xy[1] - by) < sy / 2 + 0.01 for bx, by in scene.BINS)


def jaw_points(arm: expert.Arm, q) -> np.ndarray:
    """The jaw hulls' corners (world) with the arm at q."""
    m = arm.m
    arm.site_pose(q)
    s = arm._scratch
    pts = []
    for b in ("so101_gripper_link", "so101_moving_jaw_link"):
        bid = m.body(b).id
        for g in range(m.body_geomadr[bid], m.body_geomadr[bid] + m.body_geomnum[bid]):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and "_print_hull" in (m.geom(g).name or ""):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(s.geom_xpos[g] + v @ s.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(pts)


def clearance_seen(arm: expert.Arm, q, others: list[Seen]) -> float:
    """Smallest gap (m, capped at 2 cm) between the jaws at q and the other pieces seen, each
    taken as a box from the floor to its top: what the robot can know of them."""
    pts = jaw_points(arm, q)
    gap = 0.02
    for o in others:
        low = pts[pts[:, 2] < o.top + 0.001]
        if not len(low):
            continue
        c, s = np.cos(o.angle), np.sin(o.angle)
        rel = low[:, :2] - o.xy
        local = np.abs(np.stack([rel @ [c, s], rel @ [-s, c]], 1)) - [o.narrow / 2, o.long / 2]
        gap = min(gap, float(np.linalg.norm(np.maximum(local, 0), axis=1).min()))
    return gap


def choose_seen(arm: expert.Arm, s: Seen, others: list[Seen]):
    """expert.choose, from a piece seen instead of the simulator's piece."""
    pad = expert.pad_of(arm.m)
    best = None
    for across_long in (False, True):
        ang = s.angle + (np.pi / 2 if across_long else 0.0)
        width = s.long if across_long else s.narrow
        if width > 0.045:
            continue
        g = expert.Grasp(np.array([*s.xy, s.top / 2]), np.array([np.cos(ang), np.sin(ang), 0.0]), width, s.top)
        g_open = expert.gripper_for_gap(g.width + 0.010, pad)
        for depth in (expert.GRASP_DEPTH, 0.008, 0.005):
            for site, x, z in expert.grasp_frames(g, pad, depth):
                q, e = expert.solve(arm, site, x, z)
                if e > 0.0015:
                    continue
                qh, eh = expert.solve(arm, site + [0, 0, 0.06], x, z)
                if eh > 0.0015 or expert.hits_robot(arm, q) or expert.hits_robot(arm, qh):
                    continue
                q[5] = g_open
                room = clearance_seen(arm, q, others)
                if room < 0.0005:
                    continue
                depth_got = g.top - (site[2] - expert.TIP_REACH)
                score = min(room, 0.006) + 0.5 * depth_got - 0.01 * across_long
                if best is None or score > best[0]:
                    best = (score, g, site, x, z, qh, g_open, room)
    return best


def which_body(model, data, pieces, xy, top) -> str | None:
    """For scoring only: the simulator's piece nearest a piece seen, if one is within 15 mm."""
    best = (0.015, None)
    for p in pieces:
        g = model.body(p.body).geomadr[0]
        r = data.geom_xmat[g].reshape(3, 3)
        c = data.geom_xpos[g] + r @ model.geom_aabb[g][:3]
        dd = np.linalg.norm(c[:2] - xy)
        if dd < best[0]:
            best = (dd, p.body)
    return best[1]


def sort_seen(arm: expert.Arm, eyes: Eyes, pieces, lib: ldraw.Library, log=print, tries: int = 2, max_picks: int = 40):
    """Clear the floor from what the camera sees: look, pick the highest piece that can be
    gripped, bin it by what the classifier says it is, look again."""
    m, d = arm.m, arm.d
    piece_geoms = {p.body: m.body(p.body).geomadr[0] for p in pieces}
    failed: list[np.ndarray] = []  # where picks failed, to give up on a spot after `tries`
    inventory = []
    picks = 0
    while picks < max_picks:
        seen = [s for s in eyes.pieces() if not in_a_bin(s.xy)]
        order = sorted(seen, key=lambda s: s.top, reverse=True)
        chosen = None
        for s in order:
            if sum(np.linalg.norm(f - s.xy) < 0.01 for f in failed) >= tries:
                continue
            c = choose_seen(arm, s, [o for o in seen if o is not s])
            if c is not None:
                chosen = (s, c)
                break
        if chosen is None:
            break
        s, c = chosen
        picks += 1
        body = which_body(m, d, pieces, s.xy, s.top)
        decided = {"k": expert.bin_for(lib.header(s.part)[1] if s.part else "?"), "part": s.part, "looked": False}

        def bin_once_lifted(holding: bool, s=s, decided=decided):
            # a doubtful piece, once in the jaws, is held up to the D435 before choosing its bin
            if holding and s.probs is not None and s.sure < eyes.inspect_below:
                views = eyes.inspect(arm, s, log)
                if views is not None:
                    # the views and the floor's guess as independent evidence
                    logp = np.log(np.clip(views, 1e-4, 1)).sum(0) + np.log(np.clip(s.probs, 1e-4, 1))
                    part = eyes.cls[1][int(logp.argmax())]
                    log(f"  D435: floor said {s.part} ({s.sure:.2f}), views {[eyes.cls[1][int(v.argmax())] for v in views]} -> {part}")
                    decided.update(part=part, k=expert.bin_for(lib.header(part)[1]), looked=True)
            return scene.BINS[decided["k"]] + (0.0,)

        if body is not None:  # how far off what was seen is, for diagnosis
            g_true = expert.plan_grasp(m, d, body)
            if g_true is not None:
                da = abs(np.arctan2(g_true.closing[1], g_true.closing[0]) - s.angle) % np.pi
                log(f"seen {body}: off {np.linalg.norm(g_true.site_pos[:2] - s.xy) * 1000:.1f} mm, top {(s.top - g_true.top) * 1000:+.1f} mm, "
                    f"angle {np.degrees(min(da, np.pi - da)):.0f} deg, width {(s.narrow - g_true.width) * 1000:+.1f} mm")
        expert.pick(arm, body, bin_once_lifted, piece_geoms, log=log, feel=True, chosen=c, rng=np.random.default_rng(picks))
        k = decided["k"]
        if arm.last_grasp is not None:
            plan, real = arm.last_grasp
            log(f"  jaws closed {np.linalg.norm(real[:2] - plan[:2]) * 1000:.1f} mm from the plan across, {(real[2] - plan[2]) * 1000:+.1f} mm up")
        arm.step(int(0.5 / m.opt.timestep))
        if body is not None and expert.in_bin(d, body, k):
            inventory.append({"body": body, "seen_part": decided["part"], "floor_part": s.part, "sure": s.sure, "looked": decided["looked"],
                              "seen_colour": s.colour, "bin": k})
        else:
            failed.append(s.xy)
    return inventory


def score(model, data, pieces, lib, inventory) -> dict:
    """Pieces in the bin their true part belongs in, in another bin, and left out; and how
    many binned pieces the classifier named right."""
    right = wrong = 0
    named = 0
    for p in pieces:
        k_true = expert.bin_for(lib.header(p.part)[1])
        where = next((k for k in range(len(scene.BINS)) if expert.in_bin(data, p.body, k)), None)
        if where is None:
            continue
        right += where == k_true
        wrong += where != k_true
    by_body = {p.body: p for p in pieces}
    for i in inventory:
        named += i["seen_part"] == by_body[i["body"]].part
    return {"pieces": len(pieces), "right_bin": right, "wrong_bin": wrong, "named": named, "inventory": len(inventory)}


def run(job):
    """One scene: (seed, sigma_deg, mode, detect_path, parts_path). mode: "truth" (the picker
    reads the simulator), "camera" (camera pose known to 1 mm and 0.3 deg, joint offsets not
    known) or "armcal" (both from calibrate.py's run with the arm first)."""
    seed, sigma, mode, det_path, parts_path = job
    truth = mode == "truth"
    torch.set_num_threads(1)
    lib = ldraw.Library()
    rng = np.random.default_rng(seed + 31)
    opt = scene.Options(pieces=12, pile=int(rng.integers(0, 7)), seed=seed, colours=crops.COLOURS)
    model, pieces = scene.build(opt, lib)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    nominal = Camera.of(model, data)
    see._jitter_camera(model, rng)  # the mount is not where it should be
    for n, q in scene.rest_pose(model).items():
        data.joint(n).qpos = q
        data.actuator(n).ctrl = q
    offset = np.radians(np.random.default_rng(seed + 555).normal(0, sigma, 5)) if sigma else None
    arm = expert.Arm(model, data, offset)
    arm.step(int(1.0 / model.opt.timestep))
    lines = []
    if truth:
        expert.sort_all(arm, pieces, lib, log=lines.append, feel=True)
        inv = []
        res = score(model, data, pieces, lib, inv)
        res["named"] = res["inventory"] = None
    else:
        true_cam = Camera.of(model, data)
        if mode.startswith("armcal"):
            import calibrate

            eyes = Eyes(model, data, Detector(det_path, "cpu"), load_classifier(parts_path), nominal, np.random.default_rng(seed))
            t0 = data.time
            cam, th, _, _ = calibrate.fit(arm, nominal, calibrate.collect(arm, eyes, nominal, np.random.default_rng(seed + 77)))
            eyes.cam = cam
            eyes.jaw_radius = 25.0  # px, about 1 cm: the calibrated arm knows its jaws to a few mm
            arm.calib[:] = th
            res_cal = {"calib_s": float(data.time - t0)}
            arm.move(np.array([scene.rest_pose(model)[n] for n in scene.ARM_JOINTS]), speed=1.5)
        else:  # calibrated somehow: the true camera, off by 1 mm and 0.3 deg
            est = Camera(true_cam.pos + rng.normal(0, 0.001, 3), _turn(true_cam.rot, rng, 0.3), true_cam.f)
            eyes = Eyes(model, data, Detector(det_path, "cpu"), load_classifier(parts_path), est, np.random.default_rng(seed))
            res_cal = {}
        if "+d435" in mode:
            eyes.inspect_below = 0.9
        arm.eyes = None if "+truejaw" in mode else eyes  # jaws found by the camera, or the simulator's (+1 mm)
        inv = sort_seen(arm, eyes, pieces, lib, log=lines.append)
        res = score(model, data, pieces, lib, inv)
        res["pictures"] = eyes.pictures
        res["nominal_cam_off_mm"] = float(np.linalg.norm(true_cam.pos - nominal.pos) * 1000)
        res.update(res_cal)
        # the pieces left out: in the picture or not, and why
        tried = {ln.split(":")[0] for ln in lines if ln.startswith("piece")}
        left = []
        for pc in pieces:
            if any(expert.in_bin(data, pc.body, k) for k in range(len(scene.BINS))):
                continue
            xy = data.body(pc.body).xpos
            u, v = true_cam.project(xy)
            left.append({"body": pc.body, "in_view": bool(0 <= u < W and 0 <= v < H), "tried": pc.body in tried,
                         "reach": round(float(np.linalg.norm(xy[:2] - scene.SHOULDER_XY)), 3), "z": round(float(xy[2]), 3)})
        res["left"] = left
    res.update(seed=seed, sigma=sigma, truth=truth, mode=mode, sim_s=float(data.time) - res_cal.get("calib_s", 0.0) if not truth else float(data.time))
    return res, lines


def _turn(rot, rng, deg):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    a = np.radians(deg) * rng.normal()
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return (np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k) @ rot


def summary(results) -> None:
    tot: dict = {}
    for res in results:
        k = (res["sigma"], res.get("mode", "truth" if res["truth"] else "camera"))
        t = tot.setdefault(k, {"pieces": 0, "right_bin": 0, "wrong_bin": 0, "sim_s": 0.0, "scenes": 0})
        t["scenes"] += 1
        for f in ("pieces", "right_bin", "wrong_bin", "sim_s"):
            t[f] += res[f]
    for (sg, md), t in sorted(tot.items()):
        print(f"sigma {sg} deg, {md} ({t['scenes']} scenes): {t['right_bin']} of {t['pieces']} "
              f"in the right bin ({t['right_bin'] / t['pieces']:.0%}), {t['wrong_bin']} in a wrong one, "
              f"{t['sim_s'] / max(t['right_bin'], 1):.1f} s per piece binned")


if __name__ == "__main__":
    import json
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    if sys.argv[1] == "one":  # one scene, its result as a line of JSON
        _, _, det_path, parts_path, seed, sigma, mode = sys.argv
        res, lines = run((int(seed), float(sigma), mode, det_path, parts_path))
        print(json.dumps({**res, "log": lines}))
        sys.exit()
    if sys.argv[1] == "summary":  # of a JSON-lines file of results
        summary([json.loads(ln) for ln in Path(sys.argv[2]).read_text().splitlines() if ln.startswith("{")])
        sys.exit()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    det_path, parts_path, n = args[0], args[1], int(args[2])
    sigmas = args[3].split(",") if len(args) > 3 else ["0"]
    modes = next((a[len("--modes="):].split(",") for a in sys.argv if a.startswith("--modes=")), ["camera"])
    jobs = [(str(3000 + i), sg, md) for sg in sigmas for md in modes for i in range(n)]

    def one(job):
        # a process per scene: a pool of long-lived workers once stalled with none left
        r = subprocess.run([sys.executable, __file__, "one", det_path, parts_path, *job], check=False, capture_output=True, text=True,
                           timeout=3600)
        got = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        return got[-1] if got else json.dumps({"error": r.stderr[-500:], "job": job})

    results = []
    # torch and a 1280 x 720 renderer per scene: 6 at a time fit in WSL's 11 GB
    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)
            res = json.loads(line)
            if "error" not in res:
                results.append(res)
    summary(results)
