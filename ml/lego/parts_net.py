"""The part classifier: a small network that says part number and colour from a crop.

Input: a 64 x 64 crop centred on one piece (crops.py) and how wide the crop is on the
floor in metres. Output: one of the parts and one of the colours. About 1.2 M
parameters, small enough for the Jetson. PyTorch only.

    python parts_net.py train TRAIN.npz[,MORE.npz] VAL.npz OUT_DIR [EPOCHS]
    python parts_net.py eval MODEL.pt VAL.npz
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class PartsNet(nn.Module):
    def __init__(self, n_parts: int, n_colours: int):
        super().__init__()
        self.features = nn.Sequential(block(3, 32, 1), block(32, 64, 2), block(64, 128, 2), block(128, 192, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.size = nn.Sequential(nn.Linear(1, 32), nn.ReLU(inplace=True))
        self.part = nn.Sequential(nn.Linear(192 + 32, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, n_parts))
        self.colour = nn.Linear(192, n_colours)

    def forward(self, x, crop_m):
        f = self.features(x)
        s = self.size(torch.log(crop_m[:, None] / 0.03))
        return self.part(torch.cat([f, s], 1)), self.colour(f)


def load(paths: str):
    """One or more .npz files (comma-separated) from crops.py or see.py, with the same part list."""
    zs = [np.load(p) for p in paths.split(",")]
    assert all(list(z["parts"]) == list(zs[0]["parts"]) and list(z["colours"]) == list(zs[0]["colours"]) for z in zs)
    cat = lambda k: np.concatenate([z[k] for z in zs])
    return (torch.from_numpy(cat("images")).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(cat("part").astype(np.int64)),
            torch.from_numpy(cat("colour").astype(np.int64)), torch.from_numpy(cat("crop_m")), [str(p) for p in zs[0]["parts"]],
            [int(c) for c in zs[0]["colours"]])


def prep(x, train: bool):
    x = x.float() / 255.0
    if train:
        k = int(torch.randint(4, (1,)))
        x = torch.rot90(x, k, (2, 3))  # a turn, not a mirror: mirrored parts are other parts
        x = x * (1 + 0.1 * torch.randn(x.shape[0], 1, 1, 1, device=x.device))
    return (x - 0.45) / 0.25


def evaluate(net, data, device, batch=1024):
    imgs, part, colour, crop = data[:4]
    net.eval()
    pp, pc = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            a, b = net(prep(imgs[i : i + batch].to(device), False), crop[i : i + batch].to(device))
            pp.append(a.argmax(1).cpu())
            pc.append(b.argmax(1).cpu())
    pp, pc = torch.cat(pp), torch.cat(pc)
    return pp, pc, float((pp == part).float().mean()), float((pc == colour).float().mean())


def train(train_path, val_path, out: Path, epochs=20, batch=256):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load(train_path), load(val_path)
    parts, colours = tr[4], tr[5]
    net = PartsNet(len(parts), len(colours)).to(device)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, {len(tr[0])} training crops, {device}")
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    steps = epochs * (len(tr[0]) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    imgs, part, colour, crop = (t.to(device) for t in tr[:4])
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(imgs), device=device)
        t = time.time()
        for i in range(0, len(imgs) - batch + 1, batch):
            idx = perm[i : i + batch]
            a, b = net(prep(imgs[idx], True), crop[idx] * torch.exp(0.05 * torch.randn(batch, device=device)))
            loss = F.cross_entropy(a, part[idx], label_smoothing=0.05) + 0.5 * F.cross_entropy(b, colour[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        _, _, ap, ac = evaluate(net, va, device)
        print(f"epoch {ep + 1:2d}: loss {loss.item():.3f}, held-out part {ap:.1%}, colour {ac:.1%} ({time.time() - t:.0f} s)")
    torch.save({"state": net.state_dict(), "parts": parts, "colours": colours}, out / "parts_net.pt")
    return net, va, parts, colours, device


def report(net, va, parts, colours, device):
    pp, _, ap, ac = evaluate(net, va, device)
    part = va[1]
    print(f"held out: part {ap:.1%}, colour {ac:.1%}")
    conf = np.zeros((len(parts), len(parts)), int)
    for t, p in zip(part.numpy(), pp.numpy()):
        conf[t, p] += 1
    for i, name in enumerate(parts):
        row = conf[i]
        worst = [(parts[j], row[j]) for j in np.argsort(row)[::-1] if j != i and row[j] > 0][:2]
        print(f"  {name:>6}: {row[i] / max(row.sum(), 1):5.1%} of {row.sum():3d}" + ("   mistaken for " + ", ".join(f"{n} ({c})" for n, c in worst) if worst else ""))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        report(*train(sys.argv[2], sys.argv[3], Path(sys.argv[4]), epochs=int(sys.argv[5]) if len(sys.argv) > 5 else 20))
    else:
        ck = torch.load(sys.argv[2])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = PartsNet(len(ck["parts"]), len(ck["colours"])).to(device)
        net.load_state_dict(ck["state"])
        report(net, load(sys.argv[3]), ck["parts"], ck["colours"], device)
