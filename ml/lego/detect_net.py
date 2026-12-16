"""The detector: one small network that finds every piece and the jaw tips in the wide
camera's picture (640 x 360, shrunk from 1280 x 720).

Its output is a grid at half the picture's resolution (CenterNet-style). Per cell:

- piece: how likely a piece's top-middle is in this cell, where in the cell, the direction
  the jaws should close across it (as cos 2a, sin 2a: a piece is the same turned half
  round), its narrow and long widths and the height of its top;
- jaws: how likely the point between the jaw tips is in this cell, and where in the cell.

A piece's pixel and its top's height give where it is on the floor (camera.Camera.on_plane).
The jaw pixel alone gives a ray; the arm's own idea of its height (corrected by touching the
floor) puts the jaws on it. About 3 M parameters. PyTorch only.

    python detect_net.py train DATA_DIR[,MORE] VAL_DIR OUT_DIR [EPOCHS]
    python detect_net.py eval MODEL.pt VAL_DIR
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from camera import H, W

IN_W, IN_H = W // 2, H // 2  # the picture shrunk by 2 (640 x 360, or 640 x 480 in 4:3)
# padded at the bottom to a multiple of 32, at least 24 rows: the network learned at 360 + 24,
# and with the picture's own rows against the edge it saw pieces all along the bottom
PAD_H = -(-(IN_H + 24) // 32) * 32
STRIDE = 2
GW, GH = IN_W // STRIDE, IN_H // STRIDE
MIN_PX = 40  # full-resolution pixels a piece must show to count; 12-40 are neither (ignored)
P_HEAT, P_OFF, P_ANG, P_WID, P_TOP, J_HEAT, J_OFF = 0, slice(1, 3), slice(3, 5), slice(5, 7), 7, 8, slice(9, 11)
# the grip direction modulo 90 deg as (cos 4a, sin 4a): a square piece's two sides are
# alike, so modulo 180 its direction averages to nothing (median 14 deg off)
P_ANG4 = slice(11, 13)
OUT = 13
SQUARE = 0.003  # m: pieces whose long and narrow sides differ by less are gripped by P_ANG4


def conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DetectNet(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [24, 48, 96, 160, 256]  # at strides 2, 4, 8, 16, 32
        self.down = nn.ModuleList()
        cin = 3
        for c in ch:
            self.down.append(nn.Sequential(conv(cin, c, 2), conv(c, c), conv(c, c) if c >= 96 else nn.Identity()))
            cin = c
        self.up = nn.ModuleList(nn.Sequential(conv(ch[i + 1] + ch[i], ch[i]), conv(ch[i], ch[i])) for i in reversed(range(len(ch) - 1)))
        self.head = nn.Sequential(conv(ch[0], 48), nn.Conv2d(48, OUT, 1))
        self.head[-1].bias.data[[P_HEAT, J_HEAT]] = -4.0  # start sure there is nothing (focal loss)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
        for u, s in zip(self.up, reversed(skips[:-1])):
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1))
        return self.head(x)[..., : GH, :]


def prep(img: torch.Tensor) -> torch.Tensor:
    """uint8 (n, IN_H, IN_W, 3) -> normalised (n, 3, PAD_H, IN_W)."""
    x = img.permute(0, 3, 1, 2).float() / 255.0
    return F.pad((x - 0.45) / 0.25, (0, 0, 0, PAD_H - IN_H))


# -- data --

class Frames(torch.utils.data.Dataset):
    """Pictures and their targets from one or more detect_data.py folders."""

    def __init__(self, dirs: str):
        self.items = []
        for d in dirs.split(","):
            z = np.load(Path(d) / "labels.npz")
            pieces, jaws = z["pieces"], z["jaws"]
            by_frame: dict[tuple, list] = {}
            for r in pieces:
                by_frame.setdefault((int(r[0]), int(r[1])), []).append(r)
            for j in jaws:
                key = (int(j[0]), int(j[1]))
                self.items.append((Path(d) / "img" / f"{key[0]}_{key[1]}.jpg", np.array(by_frame.get(key, np.zeros((0, 14)))), j))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, pieces, jaw = self.items[i]
        img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy())
        return img, *targets(pieces, jaw)


def _splat(heat, cx, cy, sigma):
    """A Gaussian round the cell holding (cx, cy), 1 in that cell (what the focal loss counts)."""
    r = int(3 * sigma) + 1
    x0, y0 = int(cx), int(cy)
    ys, xs = np.mgrid[max(0, y0 - r) : min(GH, y0 + r + 1), max(0, x0 - r) : min(GW, x0 + r + 1)]
    g = np.exp(-((xs - x0) ** 2 + (ys - y0) ** 2) / (2 * sigma**2))
    heat[ys, xs] = np.maximum(heat[ys, xs], g)


def targets(pieces: np.ndarray, jaw: np.ndarray):
    """Heat maps (2, GH, GW), a mask of cells whose heat is not judged, and the regression
    targets with their weights at the centre cells."""
    heat = np.zeros((2, GH, GW), np.float32)
    ignore = np.zeros((GH, GW), bool)
    reg = np.zeros((OUT, GH, GW), np.float32)
    w = np.zeros((OUT, GH, GW), np.float32)
    for r in pieces:
        u, v, top, ang, narrow, long_, px = r[2], r[3], r[4], r[5], r[6], r[7], r[8]
        cx, cy = u / STRIDE, v / STRIDE
        if not (0 <= cx < GW and 0 <= cy < GH):
            continue
        ix, iy = int(cx), int(cy)
        if px < MIN_PX:
            ignore[max(0, iy - 2) : iy + 3, max(0, ix - 2) : ix + 3] = True
            continue
        _splat(heat[0], cx, cy, max(0.8, 0.12 * np.sqrt(px) / 2))
        reg[P_OFF, iy, ix] = [cx - ix, cy - iy]
        reg[P_ANG, iy, ix] = [np.cos(2 * ang), np.sin(2 * ang)]
        reg[P_WID, iy, ix] = [narrow * 100, long_ * 100]  # cm
        reg[P_TOP, iy, ix] = top * 100
        reg[P_ANG4, iy, ix] = [np.cos(4 * ang), np.sin(4 * ang)]
        w[P_ANG4, iy, ix] = 1
        w[P_OFF, iy, ix] = 1
        w[P_ANG, iy, ix] = np.clip((long_ - narrow) / max(long_, 1e-3) * 4, 0, 1)  # a square piece has no narrow way
        w[P_WID, iy, ix] = 1
        w[P_TOP, iy, ix] = 1
    cx, cy = jaw[2] / STRIDE, jaw[3] / STRIDE
    if 0 <= cx < GW and 0 <= cy < GH:
        ix, iy = int(cx), int(cy)
        _splat(heat[1], cx, cy, 1.2)
        reg[J_OFF, iy, ix] = [cx - ix, cy - iy]
        w[J_OFF, iy, ix] = 1
    return torch.from_numpy(heat), torch.from_numpy(ignore), torch.from_numpy(reg), torch.from_numpy(w)


def focal(logit, target, ignore):
    """CenterNet's focal loss on a Gaussian-splatted heat map, over the number of objects."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = (1 - pos) * (~ignore).float()
    lp = -torch.log(p) * (1 - p) ** 2 * pos
    ln = -torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def loss_fn(out, heat, ignore, reg, w):
    lh = focal(out[:, P_HEAT], heat[:, 0], ignore) + focal(out[:, J_HEAT], heat[:, 1], torch.zeros_like(ignore))
    l1 = (F.smooth_l1_loss(out, reg, reduction="none", beta=0.1) * w).sum((0, 2, 3)) / w.sum((0, 2, 3)).clamp(min=1)
    return lh + l1.sum(), l1


# -- reading the output --

def decode(out: torch.Tensor, thresh: float = 0.3, max_pieces: int = 40, jaw_near=None):
    """Pieces [(x, y full-res px, score, angle, narrow m, long m, top m)] and the jaw
    (x, y full-res px, score) or None, from one picture's output (OUT, GH, GW).
    jaw_near: (x, y, r) full-res px: only look for the jaws within r of there."""
    heat = torch.sigmoid(out[[P_HEAT, J_HEAT]])
    peak = heat == F.max_pool2d(heat[None], 3, 1, 1)[0]
    s = (heat[0] * peak[0]).flatten()
    score, idx = s.topk(max_pieces)
    pieces = []
    for sc, i in zip(score.tolist(), idx.tolist()):
        if sc < thresh:
            break
        iy, ix = divmod(i, GW)
        o = out[:, iy, ix].tolist()
        x, y = (ix + o[1]) * STRIDE * 2, (iy + o[2]) * STRIDE * 2
        ang = (np.arctan2(o[4], o[3]) / 2) % np.pi
        if len(o) > 11 and o[6] - o[5] < SQUARE * 100 and np.hypot(o[11], o[12]) > 0.2:  # zero from older networks
            ang = (np.arctan2(o[12], o[11]) / 4) % (np.pi / 2)
        pieces.append((x, y, sc, ang, o[5] / 100, o[6] / 100, o[7] / 100))
    jh = heat[1]
    if jaw_near is not None:
        ys, xs = torch.meshgrid(torch.arange(GH), torch.arange(GW), indexing="ij")
        cx, cy, r = (v / (STRIDE * 2) for v in jaw_near)
        jh = jh * ((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2 <= r**2)
    j = int(jh.flatten().argmax())
    iy, ix = divmod(j, GW)
    jaw = None
    if jh[iy, ix] > thresh:
        jaw = ((ix + float(out[9, iy, ix])) * STRIDE * 2, (iy + float(out[10, iy, ix])) * STRIDE * 2, float(heat[1, iy, ix]))
    return pieces, jaw


class Detector:
    """The trained network, for use: pictures in, pieces and jaws out."""

    def __init__(self, path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = DetectNet().to(self.device).eval()
        load_into(self.net, torch.load(path, map_location=self.device)["model"])

    @torch.no_grad()
    def __call__(self, rgb_full: np.ndarray, thresh: float = 0.3, jaw_near=None):
        """rgb_full: (H, W, 3) uint8. Pixel positions come back in full resolution."""
        img = np.asarray(Image.fromarray(rgb_full).resize((IN_W, IN_H), Image.BOX))
        out = self.net(prep(torch.from_numpy(img.copy())[None].to(self.device)))[0].float().cpu()
        return decode(out, thresh, jaw_near=jaw_near)


# -- training --

def evaluate(net, loader, device):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for img, heat, ignore, reg, w in loader:
            out = net(prep(img.to(device)))
            l, _ = loss_fn(out, heat.to(device), ignore.to(device), reg.to(device), w.to(device))
            tot += float(l) * len(img)
            n += len(img)
    net.train()
    return tot / n


def load_into(net, state):
    """Load weights, also from a network with fewer output channels (before P_ANG4): those
    channels then stay at their start values and decode ignores them."""
    k = "head.1.weight"
    if k in state and state[k].shape[0] < OUT:
        n = state[k].shape[0]
        own = net.state_dict()
        for name in ("head.1.weight", "head.1.bias"):
            t = own[name].clone()
            t[:n] = state[name]
            if n <= P_ANG4.start:
                t[P_ANG4] = 0.0
            state = {**state, name: t}
    net.load_state_dict(state)


def train(train_dirs: str, val_dir: str, out_dir: Path, epochs: int = 30, init: str | None = None, lr: float = 2e-3):
    device = "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = Frames(train_dirs), Frames(val_dir)
    print(f"{len(tr)} training pictures, {len(va)} validation")
    lt = torch.utils.data.DataLoader(tr, 16, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    lv = torch.utils.data.DataLoader(va, 16, num_workers=4)
    net = DetectNet().to(device)
    if init:  # go on from a trained network
        load_into(net, torch.load(init, map_location=device)["model"])
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(lt), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best = 1e9
    for ep in range(epochs):
        t = time.time()
        tot = 0.0
        for img, heat, ignore, reg, w in lt:
            x = prep(img.to(device, non_blocking=True))
            # exposure and colour cast on top of the renderer's
            x = x * (1 + 0.1 * torch.randn(len(x), 1, 1, 1, device=device)) + 0.1 * torch.randn(len(x), 3, 1, 1, device=device)
            with torch.autocast("cuda", torch.bfloat16):
                out = net(x)
            l, _ = loss_fn(out.float(), heat.to(device), ignore.to(device), reg.to(device), w.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(l.detach())
        v = evaluate(net, lv, device)
        print(f"epoch {ep + 1}: train {tot / len(lt):.3f} val {v:.3f} ({time.time() - t:.0f} s)", flush=True)
        if v < best:
            best = v
            torch.save({"model": net.state_dict()}, out_dir / "detect_net.pt")


# -- judging it --

def report(model_path: str, val_dir: str, thresh: float = 0.3):
    """Recall, false finds and errors on a validation folder: in pixels, and on the floor
    with the picture's true camera (a calibrated one) and with the nominal (uncalibrated)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from camera import Camera

    det = Detector(model_path)
    z = np.load(Path(val_dir) / "labels.npz")
    pieces, jaws = z["pieces"], z["jaws"]
    nominal = _nominal_camera()
    found = missed = false = 0
    errs = {k: [] for k in ("px", "xy_true_cam", "xy_nominal_cam", "top", "angle", "angle_square", "narrow", "long")}
    jaw_px, jaw_miss, jaw_false = [], 0, 0
    by_px: list[tuple[float, bool]] = []  # (pixels showing, found) per piece
    for j in jaws:
        key = (int(j[0]), int(j[1]))
        img = np.asarray(Image.open(Path(val_dir) / "img" / f"{key[0]}_{key[1]}.jpg").convert("RGB"))
        with torch.no_grad():
            out = det.net(prep(torch.from_numpy(img.copy())[None].to(det.device)))[0].float().cpu()
        got, jaw = decode(out, thresh)
        cam = Camera(j[7:10], j[10:19].reshape(3, 3), nominal.f)
        truth = [r for r in pieces if int(r[0]) == key[0] and int(r[1]) == key[1]]
        used = set()
        for r in truth:
            if r[8] < MIN_PX:
                continue
            best = None
            for k, g in enumerate(got):
                dpx = np.hypot(g[0] - 2 * r[2], g[1] - 2 * r[3])
                if k not in used and dpx < 12 and (best is None or dpx < best[0]):
                    best = (dpx, k)
            by_px.append((r[8], best is not None))
            if best is None:
                missed += 1
                continue
            found += 1
            used.add(best[1])
            g = got[best[1]]
            errs["px"].append(best[0])
            errs["xy_true_cam"].append(np.linalg.norm(cam.on_plane(np.array(g[:2]), g[6])[:2] - r[12:14]))
            errs["xy_nominal_cam"].append(np.linalg.norm(nominal.on_plane(np.array(g[:2]), g[6])[:2] - r[12:14]))
            errs["top"].append(abs(g[6] - r[4]))
            if r[7] - r[6] > 0.004:
                da = abs(g[3] - r[5]) % np.pi
                errs["angle"].append(np.degrees(min(da, np.pi - da)))
            elif r[7] - r[6] < SQUARE:  # a square piece: either side will do
                da = abs(g[3] - r[5]) % (np.pi / 2)
                errs["angle_square"].append(np.degrees(min(da, np.pi / 2 - da)))
            errs["narrow"].append(abs(g[4] - r[6]))
            errs["long"].append(abs(g[5] - r[7]))
        # finds next to a piece too small to count are not false
        small = [r for r in truth if r[8] < MIN_PX]
        for k, g in enumerate(got):
            if k not in used and not any(np.hypot(g[0] - 2 * r[2], g[1] - 2 * r[3]) < 12 for r in small):
                false += 1
        inside = 0 <= j[2] < IN_W and 0 <= j[3] < IN_H
        if inside and jaw is None:
            jaw_miss += 1
        elif inside:
            jaw_px.append(np.hypot(jaw[0] - 2 * j[2], jaw[1] - 2 * j[3]))
        elif jaw is not None:
            jaw_false += 1
    n_true = found + missed
    print(f"pieces: found {found} of {n_true} ({found / n_true:.1%}), {false} false finds in {len(jaws)} pictures")
    bp = np.array(by_px)
    for lo, hi in ((40, 100), (100, 300), (300, 1000), (1000, 1e9)):
        sel = (bp[:, 0] >= lo) & (bp[:, 0] < hi)
        if sel.any():
            print(f"  showing {lo:.0f}-{hi:.0f} px: found {bp[sel, 1].mean():.1%} of {sel.sum()}")
    for k, v in errs.items():
        if not v:
            continue
        v = np.array(v) * (1000 if k in ("xy_true_cam", "xy_nominal_cam", "top", "narrow", "long") else 1)
        unit = "px" if k == "px" else "deg" if k.startswith("angle") else "mm"
        print(f"  {k:15s} median {np.median(v):6.2f} {unit}, 90% {np.percentile(v, 90):6.2f}, 99% {np.percentile(v, 99):6.2f}")
    jp = np.array(jaw_px) if jaw_px else np.zeros(1)
    print(f"jaws: in {len(jp) + jaw_miss} pictures, missed {jaw_miss}, seen when out {jaw_false}; "
          f"error median {np.median(jp):.2f} px, 90% {np.percentile(jp, 90):.2f}, 99% {np.percentile(jp, 99):.2f}, max {jp.max():.1f}")


def _nominal_camera():
    """The front camera where the mount puts it (no tolerance)."""
    import mujoco

    import scene
    from camera import Camera

    m, _ = scene.build(scene.Options(pieces=1, bins=False))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return Camera.of(m, d)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 30,
              sys.argv[6] if len(sys.argv) > 6 else None, float(sys.argv[7]) if len(sys.argv) > 7 else 2e-3)
    else:
        report(sys.argv[2], sys.argv[3])
