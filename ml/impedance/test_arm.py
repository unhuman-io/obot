"""arm.py against the MuJoCo model of r1 (python -m pytest ml/impedance)."""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import arm  # noqa: E402
import sim  # noqa: E402


def test_fk_matches_mujoco():
    a = arm.Arm.from_config()
    model = sim.arm_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    site = model.site("so101_gripper_frame").id
    # The origin: tip position at q = 0 minus fk(0) in the model's frame.
    errs = []
    origin = None
    for i in range(50):
        q = rng.uniform(a.q_min * 0.8, a.q_max * 0.8)
        for n, v in zip(arm.ARM, q, strict=True):
            data.joint(n).qpos = v
        mujoco.mj_kinematics(model, data)
        p = data.site_xpos[site].copy()
        x = a.fk(q)
        if origin is None:
            origin = p - x[:3]
        errs.append(np.linalg.norm(p - origin - x[:3]))
    assert max(errs) < 0.01, f"fk off by up to {max(errs) * 1000:.1f} mm"


def test_jacobian_is_the_derivative():
    a = arm.Arm.from_config()
    q = np.array([0.3, 0.2, 0.4, 0.8])
    J = a.jacobian(q)
    eps = 1e-6
    for k in range(4):
        d = np.zeros(4)
        d[k] = eps
        num = (a.fk(q + d) - a.fk(q - d)) / (2 * eps)
        assert np.allclose(J[:, k], num, atol=1e-5)


def test_ik_round_trip():
    a = arm.Arm.from_config()
    q = np.array([-0.4, 0.3, 0.3, 0.9])
    x = a.fk(q)
    q2 = a.ik(x, q + 0.05, iters=30)
    assert np.allclose(a.fk(q2), x, atol=1e-4)


def test_task_space_stiffness_is_jt_k_j():
    a = arm.Arm.from_config()
    s = arm.TaskSpace(a)
    q = np.array([0.1, 0.3, 0.3, 0.9])
    s.reset(q)
    s.act(np.array([1, 0, -1, 0, 0, 0, 0, 0.0]), q)
    c = s.command(q)
    J = a.jacobian(q)
    tau_full = J.T @ (s.kx * (s.x_target - a.fk(q))) + 0.05 * (s.q_target - q)
    assert np.allclose(c.kp * (c.q - q) + c.tau, tau_full)
    assert np.allclose(c.kp, np.diag(J.T @ np.diag(s.kx) @ J) + 0.05)
