"""Sorting with hidden calibration errors: each arm joint is off by a random fixed angle the
planner doesn't know, with and without `feel` (camera centring and floor touch-off).

    MUJOCO_GL=egl python kinematic_errors.py [--both]   # --both: also the blind teacher
"""

import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import expert
import ldraw
import scene


def run(args):
    sigma_deg, seed, feel = args
    t0 = time.time()
    delta = np.radians(np.random.default_rng(seed + 555).normal(0, sigma_deg, 5))
    lib = ldraw.Library()
    m, pieces = scene.build(scene.Options(pieces=12, pile=0, seed=seed), lib)
    d = mujoco.MjData(m)
    for n_, q in scene.rest_pose(m).items(): d.joint(n_).qpos = q; d.actuator(n_).ctrl = q
    arm = expert.Arm(m, d, offset=delta)
    arm.step(500)
    inv = expert.sort_all(arm, pieces, lib, log=lambda *a: None, feel=feel)
    print(f"  sigma {sigma_deg} feel {feel} seed {seed}: {len(inv)}/{len(pieces)} in {time.time() - t0:.0f} s, sim {d.time:.0f} s", flush=True)
    return sigma_deg, feel, len(inv), len(pieces), d.time

if __name__ == "__main__":
    res = defaultdict(lambda: [0, 0, 0.0])
    feel = [False, True] if "--both" in sys.argv else [True]
    jobs = [(s, seed, f) for f in feel for s in (0, 1.0, 2.0, 3.0) for seed in range(300, 310)]
    with ProcessPoolExecutor(10, max_tasks_per_child=4) as ex:
        for s, f, got, n, t in ex.map(run, jobs):
            r = res[(s, f)]; r[0] += got; r[1] += n; r[2] += t
    for (s, f), (got, n, t) in sorted(res.items()):
        print(f"offsets {s:3.1f} deg, feel {f}: binned {got}/{n} = {got / n:.0%}, {t / max(got, 1):.1f} s a piece")
