"""Where things are in r1's picture, on pictures made up from what the lens does."""

import cv2
import numpy as np

import find
import real

LENS = find.Lens(real.camera())


def test_the_two_lenses_agree():
    p = np.array([[0.25, -0.05, 0.0], [0.35, 0.02, 0.01], [0.22, -0.12, 0.0]])
    assert np.allclose(LENS.to_real(LENS.project(p)), real.camera().project(p), atol=0.2)
    assert np.allclose(LENS.on_plane(LENS.project(p[:1]), 0.0)[0], p[0], atol=2e-4)


def scene(*boxes):
    im = np.full((find.H, find.W, 3), 125, np.uint8)
    for b, colour in boxes:
        cv2.fillConvexPoly(im, np.round(LENS.to_real(find.box_seen(LENS, b))).astype(np.int32), colour)
    return im


def seen_at(b):
    return lambda rgb, thresh: ([(*LENS.project([[b[0], b[1], b[5]]])[0], 0.9, b[4], b[2], b[3], b[5])], None)


def test_a_brick_is_measured_though_its_side_is_seen_too():
    b = [0.27, -0.04, 0.016, 0.032, 0.4, 0.0096]
    (p,), _, _ = find.find(scene((b, (40, 40, 200))), seen_at(b), LENS)
    assert p.alone and np.linalg.norm(p.at - b[:2]) < 0.003
    assert abs(p.sides[0] - 0.016) < 0.004 and abs(p.sides[1] - 0.032) < 0.004
    assert p.ways()[0] == 0


def test_no_finger_comes_down_on_another_piece():
    b = [0.27, -0.04, 0.010, 0.040, 0.0, 0.0096]
    beside = [0.252, -0.04, 0.010, 0.010, 0.0, 0.0096]  # 4 mm off its long side, toward the camera
    (p,), _, _ = find.find(scene((b, (40, 40, 200)), (beside, (200, 60, 40))), seen_at(b), LENS)
    assert 0 not in p.ways()


def test_the_floor_tells_how_the_base_moved():
    rng = np.random.default_rng(0)
    flecks = np.column_stack([rng.uniform(0.15, 0.7, 500), rng.uniform(-0.35, 0.45, 500)])
    size, turn = rng.uniform(0.001, 0.004, (500, 2)), rng.uniform(0, 180, 500)
    a = np.radians(12)
    m = np.array([[np.cos(a), -np.sin(a), 0.03], [np.sin(a), np.cos(a), -0.05]])

    def picture(p, more):
        im = np.full((find.H, find.W, 3), 125, np.uint8)
        for (x, y), (u, v), t in zip(p, size, turn + more, strict=True):
            c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
            q = [[x + i * u * c - j * v * s, y + i * u * s + j * v * c, 0] for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 0.3))]
            cv2.fillConvexPoly(im, np.round(real.camera().project(q) * 16).astype(np.int32), (200, 200, 200), cv2.LINE_AA, 4)
        return im

    got, n = find.moved(picture(flecks, 0), picture(flecks @ m[:, :2].T + m[:, 2], 12), LENS)
    assert n > 50 and np.allclose(got, m, atol=2e-3)
