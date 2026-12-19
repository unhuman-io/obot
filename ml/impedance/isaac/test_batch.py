"""batch.py (torch, many arms) against arm.py and sim.py (numpy, what the robot runs)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import batch  # noqa: E402  (puts ml/impedance on the path)
import arm  # noqa: E402
import sim  # noqa: E402

N = 64
T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731


def some_q(rng):
    a = arm.Arm.from_config()
    return a, np.stack([rng.uniform([-1, 0.3, -0.5, -0.1], [0.5, 1.2, 0.8, 1.2]) for _ in range(N)])


def test_kinematics():
    a, q = some_q(np.random.default_rng(0))
    b = batch.Arm(a, "cpu")
    assert np.allclose(b.fk(T(q)), a.fk(q), atol=1e-5)
    assert np.allclose(b.jacobian(T(q)), [a.jacobian(x) for x in q], atol=1e-5)
    g = np.linspace(0, 1, N)
    assert np.allclose(batch.jaw_tips(b, T(q), T(g)), [arm.jaw_tips(a, x, y) for x, y in zip(q, g, strict=True)], atol=1e-5)
    r = np.linspace(-1.5, 1.5, N)
    assert np.allclose(batch.jaw_tips(b, T(q), T(g), T(r)), [arm.jaw_tips(a, *x) for x in zip(q, g, r, strict=True)], atol=1e-5)
    at = np.random.default_rng(3).uniform(0.1, 0.2, (N, 2))
    assert np.allclose(batch.sweep_pose(T(at), T(g) * 0 - 0.2, T(g), T(r)),
                       [arm.sweep_pose(a, i, -0.2, j, k) for i, j, k in zip(at, g, r, strict=True)], atol=1e-5)
    x = a.fk(q) + np.random.default_rng(1).normal(0, 0.03, q.shape)  # some out of reach
    got, want = b.ik(T(x), T(q)).numpy(), np.array([a.ik(i, j) for i, j in zip(x, q, strict=True)])
    reach = np.array([a.ik_exact(i, j) is not None for i, j in zip(x, q, strict=True)])
    assert 0.3 < reach.mean() < 1
    assert np.allclose(got[reach], want[reach], atol=3e-3)
    # Out of reach the arm is stretched and the angles ill-defined: as near the pose, though.
    miss = lambda y: np.linalg.norm((a.fk(y) - x)[~reach] * [1, 1, 1, 0.2], axis=1)  # noqa: E731
    assert np.all(miss(got) < miss(want) + 0.01), (miss(got) - miss(want)).max()


def test_spaces_and_what_is_seen():
    rng = np.random.default_rng(2)
    a, q = some_q(rng)
    b = batch.Arm(a, "cpu")
    for name in ("joint", "task", "hand"):
        sp = [arm.make_space(name, a) for _ in range(N)]
        gr = [arm.Gripper(-0.15, 1.7) for _ in range(N)]
        many = batch.Space(name, b, N, "cpu", (-0.15, 1.7))
        g0 = rng.uniform(0, 1, N)
        for s, g, x, y in zip(sp, gr, q, g0, strict=True):
            s.reset(x)
            g.reset(y)
        many.reset(torch.arange(N), T(q), T(g0))
        hist, many_hist = [arm.History() for _ in range(N)], batch.History(N, 5, 10, "cpu")
        goals = [arm.SweepGoal(rng.uniform(-0.2, 0.2, 2), -0.2376, 0.7, 0.8, 0.0, 1.0, 1.5, roll) for roll in np.linspace(-1.5, 1.5, N)]
        mg = batch.SweepGoal(N, -0.2376, "cpu")
        for k in ("xy", "force", "q_open", "q_closed", "t_down", "t_close", "roll"):
            setattr(mg, k, T([getattr(g, k) for g in goals]))
        for i in range(45):
            act = rng.uniform(-1.2, 1.2, (N, 10))
            qm = q + rng.normal(0, 0.02, q.shape)
            for s, g, x, y in zip(sp, gr, act, qm, strict=True):
                s.act(x[:8], y)
                g.act(x[8:])
            many.act(T(act), T(qm))
            c = [s.command(x) for s, x in zip(sp, qm, strict=True)]
            (mq, mkp, mkd, mtau), (gq, gkp, gkd) = many.command(T(qm))
            for got, k, tol in ((mq, "q", 5e-3), (mkp, "kp", 0.2), (mkd, "kd", 5e-3)):
                assert np.allclose(got, [getattr(x, k) for x in c], atol=tol, rtol=1e-2), (name, i, k)
            full = [x.kp * (x.q - y) + x.tau for x, y in zip(c, qm, strict=True)]
            assert np.allclose(mkp * (mq - T(qm)) + mtau, full, atol=0.1, rtol=2e-2), (name, i)
            assert np.allclose(gq, [g.target for g in gr], atol=1e-4) and np.allclose(gkd, [g.kd for g in gr], atol=1e-4)
            q5, qd, cur = np.c_[qm, g0], rng.normal(size=(N, 5)), rng.normal(size=(N, 5))
            seen = batch.observe_sweep(b, many, T(q5), T(qd), T(cur), mg, torch.full((N,), i / 25), T(act))
            one = [arm.observe_sweep(a, s, g, *z, w, i / 25, x) for s, g, *z, w, x in zip(sp, gr, q5, qd, cur, goals, act, strict=True)]
            assert np.allclose(seen, one, atol=5e-2), (name, i, np.abs(seen.numpy() - one).max(0).argmax())
            assert np.allclose(many_hist.add(T(q5), T(qd), T(cur), T(act)),
                               [h.add(*z) for h, *z in zip(hist, q5, qd, cur, act, strict=True)], atol=1e-5)


def test_servos():
    """The same joint under both, driven by the same commands, with nothing drawn at random."""
    dr = sim.DomainRandom.exact()
    dr.deadband, dr.backlash, dr.latency = (0.003, 0.003), (0.006, 0.006), (0.0065, 0.0065)
    dr.delay = (0.0213, 0.0213)
    dr.bus_period = (0.005137, 0.005137)  # not a multiple of the step, where rounding would decide
    one = sim.Servos(np.random.default_rng(0), dr)
    many = batch.Servos(3, dr, sim, "cpu")
    q = np.array([0.1, 0.8, 0.3, 0.4, 0.0, 0.6])
    qd = np.zeros(6)
    one.reset(q, 0.0)
    many.reset(torch.arange(3), T(q).expand(3, -1))
    imp = np.array([True] * 4 + [False, True])
    rng = np.random.default_rng(4)
    differ = 0
    for i in range(600):
        if i % 10 == 0:
            c = (q + rng.normal(0, 0.1, 6), np.zeros(6), rng.uniform(1, 20, 6), np.full(6, 0.2), rng.normal(0, 0.3, 6))
            one.command(*c, imp)
            many.command(*(T(x).expand(3, -1) for x in c), torch.tensor(imp))
        tau = one.step(i * sim.TIMESTEP, q, qd)
        got = many.step(T(q).expand(3, -1), T(qd).expand(3, -1))
        # Now and then a position rounds to the other encoder step in single precision.
        assert np.allclose(many.meas_q, one.meas_q[None], atol=1.01 * sim.STEP), i
        differ += not np.allclose(got, tau[None], atol=0.02)
        qd = qd + sim.TIMESTEP * (tau - one.d * qd) / 0.02
        q = q + sim.TIMESTEP * qd
    assert differ < 12
