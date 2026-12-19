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
    tau_full = J.T @ (s.kx * (s.x_target - a.fk(q))) + 0.05 * (s.q_target - q) + a.gravity(q)
    assert np.allclose(c.kp * (c.q - q) + c.tau, tau_full)
    assert np.allclose(c.kp, np.diag(J.T @ np.diag(s.kx) @ J) + 0.05)


def test_jaw_tips_are_where_the_jaws_touch():
    """With the gripper at any opening there is a lean of the hand that puts both jaws' lowest
    points on one level, and they are where jaw_tips says."""
    a = arm.Arm.from_config()
    e = sim.SweepEnv("joint", 0)
    m, d = e.model, e.data

    def lowest(body):
        v = []
        for i in range(m.ngeom):
            if m.geom_bodyid[i] == body and m.geom_contype[i]:
                k = m.geom_dataid[i]
                mv = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                v.append(mv @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
        v = np.concatenate(v) - e.origin
        return v[v[:, 2].argmin()]

    for qg, pitch in ((0.0, -1.54), (0.3, -1.60), (0.6, -1.72), (0.9, -1.86)):
        q = a.ik_exact(np.array([0.17, 0.0, -0.2, pitch]), np.array([0, 0.8, 0.4, 0.4]))
        d.qpos[:] = 0
        d.qpos[e.qadr] = np.r_[q, 0.0, qg]
        mujoco.mj_forward(m, d)
        tips = arm.jaw_tips(a, q, qg)
        for t, b in zip(tips, e.jaws, strict=True):
            low = lowest(b)
            assert abs(t[2] - low[2]) < 0.0015, (qg, t, low)
            assert abs(t[0] - low[0]) < 0.003, (qg, t, low)


def test_wrist_roll():
    """jaw_tips follows the model's jaws as the wrist rolls, sweep_pose puts their middle on the point
    and levels them where it can, and they open along the pan's bearing + roll."""
    a = arm.Arm.from_config()
    e = sim.SweepEnv("joint", 0)
    for roll in (-1.5, -0.9, -0.4, 0.0, 0.5, 1.0, 1.57):
        for qg in (-0.1, 0.3, 0.6):
            xy = np.array([0.18, 0.06])
            x = arm.sweep_pose(a, xy, -0.2, qg, roll)
            q = a.ik_exact(x, np.array([0, 0.8, 0.4, 0.4]))
            e.data.qpos[:] = 0
            e.data.qpos[e.qadr] = np.r_[q, roll, qg]
            mujoco.mj_forward(e.model, e.data)
            tips = arm.jaw_tips(a, q, qg, roll)
            assert np.abs(tips - e.true_tips()).max() < 0.0025, (roll, qg, tips - e.true_tips())
            assert np.allclose(tips.mean(0), [*xy, -0.2], atol=1e-6)
            if abs(roll) < 1.1 or qg < 0.5:
                assert abs(tips[1, 2] - tips[0, 2]) < 0.003, (roll, qg, tips)
            if qg > 0:
                opens = tips[1] - tips[0]
                want = np.arctan2(x[1], x[0]) + roll
                assert abs((np.arctan2(opens[1], opens[0]) - want + np.pi) % (2 * np.pi) - np.pi) < 0.03


def test_the_plate_lies_where_the_jaws_shut():
    e = sim.PickEnv("joint", 1, sim.DomainRandom.exact())
    e.TURN = e.OFF = 0.0
    a = e.arm
    for _ in range(20):
        e.reset()
        g = e.goal
        q = a.ik_exact(arm.sweep_pose(a, g.xy, g.floor_z + 0.002, 0.3, g.roll), np.array([0, 0.8, 0.4, 0.4]))
        if q is None:
            continue
        e.data.qpos[e.qadr] = np.r_[q, g.roll, 0.3]
        mujoco.mj_forward(e.model, e.data)
        tip = []
        for b in e.jaws:  # the real jaws' lowest millimetre
            v = []
            for i in range(e.model.ngeom):
                if e.model.geom_bodyid[i] == b and e.model.geom_contype[i]:
                    k = e.model.geom_dataid[i]
                    at = e.model.mesh_vertadr[k]
                    v.append(e.model.mesh_vert[at:at + e.model.mesh_vertnum[k]] @ e.data.geom_xmat[i].reshape(3, 3).T + e.data.geom_xpos[i])
            v = np.concatenate(v)
            tip.append(v[v[:, 2] < v[:, 2].min() + 0.0015].mean(0))
        assert np.linalg.norm((tip[0] + tip[1])[:2] / 2 - e.data.xpos[e.plate_body][:2]) < 0.004, g.roll
        side = e.data.xmat[e.plate_body].reshape(3, 3)[:2, 0]
        way = (tip[1] - tip[0])[:2]
        assert abs(side @ way) / np.linalg.norm(way) > 0.99, g.roll


def test_drawn_robots_differ_from_the_configured_one_and_exact_ones_do_not():
    for dr, lo, hi in ((sim.DomainRandom.exact(), 0.0, 0.002), (None, 0.004, 0.05)):
        e = sim.SweepEnv("joint", 3, dr)
        err = []
        for _ in range(20):
            e.reset()
            q = e.believed_q()
            err.append(np.linalg.norm((e.true_tips() - arm.jaw_tips(e.arm, q[:4], q[5], e.goal.roll))[:, [0, 2]], axis=1).max())
            p = e.data.geom_xpos[e.floor] + e.data.geom_xmat[e.floor].reshape(3, 3) @ np.array([0.2, 0.1, 0]) - e.origin
            assert abs(p[2] - e.floor_at(p)) < 1e-4
        assert lo <= np.median(err) <= hi, np.median(err)


def test_hand_space_is_along_the_gripper():
    a = arm.Arm.from_config()
    q = np.array([-0.7, 0.4, 0.3, 0.9])
    R = arm.hand_frame(a, q)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0
    # The fixed jaw's tip is ahead of the finger tip frame along the hand, the moving one's out to the side.
    tips = arm.jaw_tips(a, q, 0.8) - a.fk(q)[:3]
    assert np.allclose(R.T @ tips[0], [arm.FIXED_TIP[0], arm.FIXED_TIP[1], 0], atol=1e-9)
    assert (R.T @ tips[1])[1] > 0.03 and abs((R.T @ tips[1])[2]) < 1e-9
    # Soft along the hand, stiff across: a push along the hand meets the soft spring only.
    s = arm.make_space("hand", a)
    s.reset(q)
    s.act(np.array([0, 0, 0, 0, -1, 1, 1, 0.0]), q)
    c = s.command(q)
    J = a.jacobian(q)
    for axis, k in zip(R.T, s.kx[:3], strict=True):
        dq = np.linalg.solve(J, np.r_[axis * 1e-4, 0])  # the hand 0.1 mm along this axis
        c2 = s.command(q + dq)  # as the runner sends it 5 ms later
        tau = c2.kp * (c2.q - q - dq) + c2.tau - (c.kp * (c.q - q) + c.tau)
        tau -= a.gravity(q + dq) - a.gravity(q)
        f = np.linalg.solve(J.T, tau)[:3]
        assert np.allclose(f @ axis, -k * 1e-4, rtol=0.2, atol=2e-4), (f @ axis, k)
    full = s.turned(q, J, np.zeros(4))[0]
    assert np.allclose(c.kp, np.einsum("ik,i,ik->k", full, s.kx, full) + 0.05)
    # A step "out" moves the target the way the moving jaw opens.
    s.reset(q)
    before = s.x_target.copy()
    s.act(np.array([0, 1, 0, 0, 0, 0, 0, 0.0]), q)
    moved = R.T @ (s.x_target - before)[:3]
    assert moved[1] > 0.5 * np.linalg.norm(moved) > 0


def test_gravity_holds_the_model_up():
    a = arm.Arm.from_config()
    e = sim.SweepEnv("hand", 0, sim.DomainRandom.exact())
    e.draw()
    rng = np.random.default_rng(0)
    for _ in range(30):
        q = rng.uniform(a.q_min, a.q_max)
        e.data.qpos[e.qadr] = np.r_[q, 0.0, rng.uniform(-0.2, 1)]
        mujoco.mj_forward(e.model, e.data)
        assert np.allclose(a.gravity(q), e.data.qfrc_bias[e.dadr[:4]], atol=0.005)


def test_an_older_policy_goes_on_as_it_was():
    torch = __import__("pytest").importorskip("torch")
    import train

    new, old = train.Agent(52, 10, 5), train.Agent(50, 10, 5)
    old.see(torch.randn(100, 55) * 3)
    new.load_state_dict(train.grow({k: v.clone() for k, v in old.state_dict().items()}, new, 42))
    x = torch.randn(20, 57)
    without = [i for i in range(57) if i not in (42, 43)]
    for a, b in zip((new.dist(x)[0].mean, new.dist(x)[1]), (old.dist(x[:, without])[0].mean, old.dist(x[:, without])[1]), strict=True):
        assert torch.allclose(a, b, atol=1e-5)
