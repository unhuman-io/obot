"""Calibrating the wide camera, and the arm's joint offsets, with the arm itself: no marker.

The arm puts its jaws at two dozen spots over the floor in view, pointing down, and the
detector finds them in the picture each time. At a few of those spots it also lowers the
jaws until the servo loads say they touch the floor. Then one least-squares fit finds the
camera's pose and the offsets of shoulder lift, elbow and wrist flex that best explain both:
where the jaws were seen, and that the jaws were at the floor when they touched it.

What it can't tell apart, it doesn't try to: an offset in the shoulder pan turns the arm the
same way as turning the camera round the pan axis does, so the pan offset is left at 0 and
the camera takes it up (seen pieces and jaws stay where they are relative to each other;
only the bins are off by it). Wrist roll doesn't move the point between the jaws at all.

    python calibrate.py DETECT_NET.pt N_SCENES [SIGMA_DEG]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import mujoco
import numpy as np

import expert
import scene
import see
from camera import Camera, H, W
from detect_net import Detector
from seeing import Eyes

FIT = [1, 2, 3]  # shoulder lift, elbow, wrist flex: the offsets fitted
PX_SIGMA = 2.0  # px, the detector's typical jaw error
TOUCH_SIGMA = 0.0007  # m, a touch is found within a 0.5 mm step
# What is known before calibrating: the mount's tolerance and how far a servo's zero can be
# off. They keep the fit sensible when it has few sightings to go on.
PRIOR = np.array([0.005] * 3 + [np.radians(4)] * 3 + [np.radians(3)] * 3)


@dataclass
class Readings:
    seen: list = field(default_factory=list)  # (servo angles, jaw pixel)
    touched: list = field(default_factory=list)  # (servo angles at contact, jaw pixel or None)
    tried: int = 0


def targets(arm: expert.Arm, cam: Camera, avoid, rng, n: int = 30) -> list[tuple[np.ndarray, np.ndarray]]:
    """Spots for the jaws (point between the tips, jaw closing direction), spread over the
    picture as the camera is thought to be, at 1.2 and 3 cm up, clear of pieces seen."""
    out = []
    for v in np.linspace(140, H - 80, 7):
        for u in np.linspace(100, W - 100, 9):
            h = 0.012 if (len(out) % 2) else 0.03
            p = cam.on_plane(np.array([u, v]), h)
            if any(np.linalg.norm(p[:2] - a) < 0.035 for a in avoid) or seeing_in_bin(p):
                continue
            yaw = rng.uniform(-np.pi, np.pi)
            x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            q, e = expert.solve(arm, p, x, [0, 0, -1])
            if e > 0.0015 or expert.hits_robot(arm, q):
                continue
            out.append((p, x))
    rng.shuffle(out)
    return out[:n]


def seeing_in_bin(p) -> bool:
    sx, sy, _ = scene.BIN_SIZE
    return any(abs(p[0] - bx) < sx / 2 + 0.03 and abs(p[1] - by) < sy / 2 + 0.03 for bx, by in scene.BINS)


def collect(arm: expert.Arm, eyes: Eyes, cam0: Camera, rng, touches: int = 6) -> Readings:
    """Move the jaws to each spot (from 4 cm above), take a picture; touch the floor at some."""
    avoid = [s.xy for s in eyes.pieces()]
    r = Readings()
    down = np.array([0.0, 0, -1])
    spots = targets(arm, cam0, avoid, rng)
    r.tried = len(spots)
    for k, (p, x) in enumerate(spots):
        q, _ = expert.solve(arm, p + [0, 0, 0.04], x, down)
        q[5] = 0.3
        arm.move(q, speed=1.5)
        arm.move_line(p, x, down, speed=0.06, gripper=0.3)
        arm.step(int(0.3 / arm.m.opt.timestep))
        # where the jaws should be in the picture if the mount and the servos were exact; the
        # mount's tolerance (4 mm, 4 deg) puts them up to about 100 px from there
        px = eyes.jaw_px(cam0.project(arm.site_pose(arm.measured())[0]))
        if px is not None:
            r.seen.append((arm.measured().copy(), px))
        if k < touches:
            got = expert.touch_down(arm, p, x, down, 0.3, depth=p[2] + 0.02)
            if got is not None:
                arm.step(int(0.2 / arm.m.opt.timestep))
                r.touched.append((arm.measured().copy(), eyes.jaw_px(cam0.project(arm.site_pose(arm.measured())[0]))))
        arm.move_line(p + [0, 0, 0.04], x, down, speed=0.08, gripper=0.3)
    return r


def _rot(rvec) -> np.ndarray:
    a = np.linalg.norm(rvec)
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(rvec) / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def _unpack(arm, cam0: Camera, x):
    cam = Camera(cam0.pos + x[:3], _rot(x[3:6]) @ cam0.rot, cam0.f)
    th = np.zeros(6)
    th[FIT] = x[6:]
    return cam, th


def residuals(arm: expert.Arm, cam0: Camera, r: Readings, x, keep=None) -> np.ndarray:
    cam, th = _unpack(arm, cam0, x)
    res = []
    for q, px in r.seen:
        res.extend((cam.project(arm.site_pose(q + th)[0]) - px) / PX_SIGMA)
    for q, px in r.touched:
        res.append(expert.lowest_jaw_z(arm, q + th) / TOUCH_SIGMA)
        if px is not None:
            res.extend((cam.project(arm.site_pose(q + th)[0]) - px) / PX_SIGMA)
    res = np.array(res)
    if keep is not None:
        res = res * keep
    return np.concatenate([res, np.asarray(x) / PRIOR])


def fit(arm: expert.Arm, cam0: Camera, r: Readings, iters: int = 30):
    """Levenberg-Marquardt from the nominal camera and no offsets; then again without the
    pictures where the detector was far off (it sometimes takes something else for the jaws)."""
    x = np.zeros(6 + len(FIT))
    keep = None
    for rnd in range(2):
        lam = 1e-3
        e = residuals(arm, cam0, r, x, keep)
        for _ in range(iters):
            jac = np.empty((len(e), len(x)))
            for i in range(len(x)):
                dx = np.zeros_like(x)
                dx[i] = 1e-6
                jac[:, i] = (residuals(arm, cam0, r, x + dx, keep) - e) / 1e-6
            g, hm = jac.T @ e, jac.T @ jac
            step = -np.linalg.solve(hm + lam * np.diag(np.diag(hm) + 1e-9), g)
            e2 = residuals(arm, cam0, r, x + step, keep)
            if e2 @ e2 < e @ e:
                x, e, lam = x + step, e2, lam / 3
                if np.abs(step).max() < 1e-7:
                    break
            else:
                lam *= 10
        if rnd == 0:
            full = residuals(arm, cam0, r, x)
            full = full[: -len(x)]
            keep = (np.abs(full) < max(6.0, 4 * np.median(np.abs(full)))).astype(float)
    cam, th = _unpack(arm, cam0, x)
    e = e[: -len(x)]
    return cam, th, float(np.sqrt(np.mean(e[e != 0] ** 2))), int((keep == 0).sum()) if keep is not None else 0


def hand_eye_error(arm: expert.Arm, true_cam: Camera, cam: Camera, th, h: float = 0.012) -> np.ndarray:
    """For points over the floor in view: seen with the camera estimate, reached with the
    offset estimate; how far the jaws really end up from the point (m)."""
    errs = []
    for v in np.linspace(150, H - 60, 4):
        for u in np.linspace(150, W - 150, 5):
            p = true_cam.on_plane(np.array([u, v]), h)
            px = true_cam.project(p)
            want = cam.on_plane(px, h)
            q, e = expert.solve(arm, want, [1, 0, 0], [0, 0, -1])
            if e > 0.0015:
                continue
            real = arm.site_pose(q - th + arm.offset)[0]
            errs.append(np.linalg.norm(real - p))
    return np.array(errs)


def run(seed: int, sigma: float, det_path: str):
    rng = np.random.default_rng(seed + 77)
    model, _ = scene.build(scene.Options(pieces=6, seed=seed))
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam0 = Camera.of(model, data)  # where the mount should put it
    see._jitter_camera(model, rng)  # where it is
    for n, q in scene.rest_pose(model).items():
        data.joint(n).qpos = q
        data.actuator(n).ctrl = q
    offset = np.radians(np.random.default_rng(seed + 555).normal(0, sigma, 5)) if sigma else None
    arm = expert.Arm(model, data, offset)
    arm.step(int(1.0 / model.opt.timestep))
    true_cam = Camera.of(model, data)
    eyes = Eyes(model, data, Detector(det_path, "cpu"), None, cam0, np.random.default_rng(seed))
    t0 = data.time
    r = collect(arm, eyes, cam0, rng)
    cam, th, rms, dropped = fit(arm, cam0, r)
    ang = lambda a, b: np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))
    before = hand_eye_error(arm, true_cam, cam0, np.zeros(6))
    after = hand_eye_error(arm, true_cam, cam, th)
    return {
        "seed": seed, "sigma": sigma, "tried": r.tried, "seen": len(r.seen), "touched": len(r.touched), "dropped": dropped, "rms": round(rms, 2),
        "sim_s": round(data.time - t0, 1),
        "mount_off_mm": round(float(np.linalg.norm(true_cam.pos - cam0.pos)) * 1000, 1), "mount_off_deg": round(ang(true_cam.rot, cam0.rot), 2),
        "cam_err_mm": round(float(np.linalg.norm(cam.pos - true_cam.pos)) * 1000, 1), "cam_err_deg": round(ang(cam.rot, true_cam.rot), 2),
        "offset_deg": np.degrees(arm.offset[:5]).round(2).tolist(), "fit_deg": np.degrees(th[:5]).round(2).tolist(),
        "hand_eye_before_mm": round(float(np.median(before)) * 1000, 1), "hand_eye_after_mm": round(float(np.median(after)) * 1000, 1),
        "hand_eye_after_max_mm": round(float(after.max()) * 1000, 1),
    }


if __name__ == "__main__":
    import json
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    if sys.argv[1] == "one":
        print(json.dumps(run(int(sys.argv[3]), float(sys.argv[4]), sys.argv[2])))
        sys.exit()
    det_path, n = sys.argv[1], int(sys.argv[2])
    sigmas = sys.argv[3].split(",") if len(sys.argv) > 3 else ["0"]

    def one(job):
        r = subprocess.run([sys.executable, __file__, "one", det_path, *job], check=False, capture_output=True, text=True, timeout=3600)
        got = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        return json.loads(got[-1]) if got else {"error": r.stderr[-800:], "job": job}

    rows = []
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(one, [(str(5000 + i), sg) for sg in sigmas for i in range(n)]):
            print(json.dumps(res), flush=True)
            if "error" not in res:
                rows.append(res)
    for sg in sorted({r["sigma"] for r in rows}):
        rs = [r for r in rows if r["sigma"] == sg]
        med = lambda k, rs=rs: np.median([r[k] for r in rs])
        print(f"sigma {sg} deg ({len(rs)} scenes): mount off {med('mount_off_mm'):.1f} mm / {med('mount_off_deg'):.2f} deg; "
              f"jaws to a seen point before {med('hand_eye_before_mm'):.1f} mm, after {med('hand_eye_after_mm'):.1f} mm "
              f"(worst {max(r['hand_eye_after_max_mm'] for r in rs):.1f}); {med('sim_s'):.0f} s of arm time")
