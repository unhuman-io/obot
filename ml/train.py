"""Trains the small network that runs on the robot, on the labels the teacher made.

    python ml/train.py FOLDER... --out ~/obot-data/train/NAME [--epochs 40] [--from OLD/model.pt]
                       [--labels labels_fixed] [--leave-out 0.3]

FOLDER is a run with labels (ml/label.py). --labels takes a picture's label from that
folder of the run where there is one (ml/review.py --fix writes labels_fixed), else from
labels/. --leave-out leaves out the pictures of which ml/review.py found more than that
share wrong by either of its checks. The network is the one obot-segd runs now, an
FCN-ResNet18: a 512 x 400 picture in, and for each 32 x 32 pixels of it one answer, 16 x 13
in all. It starts from ResNet18 as trained on ImageNet (or from an earlier network of ours,
--from) and is taught to say what the teacher said of each pixel.

Every tenth stretch of each run (20 pictures one after another, so a few metres of the
drive) is kept back and not trained on: how well the network does there, against the
teacher, is what is printed and what "best" means. That says how well it has learnt the
teacher in this garage, not how right the teacher is.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classes  # noqa: E402

WIDTH, HEIGHT = 512, 400          # what the network looks at
MEAN, DEVIATION = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # as obot-segd prepares a picture
STRETCH = 20                      # pictures one after another that stay together, trained on or kept back


def labelled(folders: list[str], better: str = "", leave_out: float = 1.0):
    """(picture, label) file pairs of these runs: to train on, and kept back; and how many
    pictures were left out for what ml/review.py found."""
    train, held, left_out = [], [], 0
    for folder in folders:
        labels = os.path.join(folder, "labels")
        found = {}
        if leave_out < 1.0 and os.path.exists(os.path.join(labels, "review.json")):
            with open(os.path.join(labels, "review.json")) as f:
                found = json.load(f)["pictures"]
        pairs = []
        for file in sorted(os.listdir(folder)):
            stem, extension = os.path.splitext(file)
            label = os.path.join(labels, stem + ".png")
            if better and os.path.exists(os.path.join(folder, better, stem + ".png")):
                label = os.path.join(folder, better, stem + ".png")
            if extension.lower() in (".jpg", ".jpeg") and os.path.exists(label):
                wrong = max(found[stem]["floor"], found[stem]["agreement"]) if stem in found else 0.0
                if wrong > leave_out:
                    left_out += 1
                    label = None   # (it keeps its place in the row, so the stretches stay what they are)
                pairs.append((os.path.join(folder, file), label))
        for n, pair in enumerate(pairs):
            if pair[1] is not None:
                (held if (n // STRETCH) % 10 == 9 else train).append(pair)
    return train, held, left_out


def network(count: int):
    """FCN-ResNet18: ResNet18 without its end, and one answer per class for each place."""
    import torch
    import torchvision

    class Fcn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.body = torch.nn.Sequential(*list(resnet.children())[:-2])
            self.head = torch.nn.Conv2d(512, count, 1)

        def forward(self, x):
            return self.head(self.body(x))

    return Fcn()


def make_dataset(pairs, train: bool):
    import cv2
    import torch

    class Pictures(torch.utils.data.Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, n):
            picture, label = cv2.imread(pairs[n][0]), cv2.imread(pairs[n][1], cv2.IMREAD_UNCHANGED)
            if train:
                # A part of the picture, between all of it and a quarter of it, a little
                # wider or narrower than it is; mirrored half the time; lighter, darker,
                # and tinted, as a garage is at other hours.
                h, w = label.shape
                scale, squeeze = random.uniform(0.5, 1.0), random.uniform(0.85, 1.15)
                cw, ch = int(w * min(1.0, scale * squeeze)), int(h * min(1.0, scale / squeeze))
                x, y = random.randint(0, w - cw), random.randint(0, h - ch)
                picture, label = picture[y:y + ch, x:x + cw], label[y:y + ch, x:x + cw]
                if random.random() < 0.5:
                    picture, label = picture[:, ::-1], label[:, ::-1]
            picture = cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            label = cv2.resize(np.ascontiguousarray(label), (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
            if train:
                gain = np.array([random.uniform(0.8, 1.25) for _ in range(3)], np.float32) * random.uniform(0.6, 1.4)
                picture = np.clip((picture - 128) * random.uniform(0.7, 1.3) + 128, 0, 255) * gain
            rgb = np.clip(picture[:, :, ::-1], 0, 255) / 255.0
            rgb = (rgb - MEAN) / DEVIATION
            return (torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1), np.float32)),
                    torch.from_numpy(label.astype(np.int64)))

    return Pictures()


def measure(model, loader, device, count: int) -> tuple[float, np.ndarray, float]:
    """Against the labels of the pictures kept back: (mean share of each class's pixels that
    the network and the teacher agree on (IoU), that share for each class or NaN where
    there is none of it, and the share of all pixels they agree on)."""
    import torch

    hits = torch.zeros(count, count, dtype=torch.int64, device=device)
    model.eval()
    with torch.inference_mode():
        for pictures, labels in loader:
            pictures, labels = pictures.to(device), labels.to(device)
            said = model(pictures).argmax(1)
            said = torch.nn.functional.interpolate(said[:, None].float(), size=labels.shape[1:], mode="nearest")[:, 0]
            keep = labels != classes.IGNORE
            hits += torch.bincount(labels[keep] * count + said[keep].long(), minlength=count * count).view(count, count)
    hits = hits.cpu().numpy().astype(np.float64)
    both = np.diag(hits)
    either = hits.sum(0) + hits.sum(1) - both
    iou = np.where(hits.sum(1) > 0, both / np.maximum(1, either), np.nan)
    return float(np.nanmean(iou)), iou, float(both.sum() / max(1, hits.sum()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", required=True, help="folder for the trained network (model.pt) and its log")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=5e-4, help="learning rate (5e-4)")
    parser.add_argument("--from", dest="start", help="an earlier model.pt to go on from")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--labels", default="", help="a folder of better labels in each run, used where it has one")
    parser.add_argument("--leave-out", type=float, default=1.0, metavar="SHARE",
                        help="leave out pictures ml/review.py found more than this share wrong of (0..1)")
    args = parser.parse_args()
    import torch

    train, held, left_out = labelled(args.folders, args.labels, args.leave_out)
    if left_out:
        print(f"{left_out} pictures left out for what ml/review.py found")
    if not train:
        print("no labelled pictures in " + ", ".join(args.folders) + " (ml/label.py makes the labels)", file=sys.stderr)
        return 2
    if not held:   # (too few pictures for a stretch to be kept back: then the same ones, said so)
        held = train
        print("fewer than 200 pictures in a run: nothing is kept back, and the numbers below are of pictures "
              "the network was trained on, so they say little")
    count = len(classes.NAMES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = network(count).to(device)
    if args.start:
        model.load_state_dict(torch.load(args.start, map_location=device)["model"])
    loader = torch.utils.data.DataLoader(make_dataset(train, True), batch_size=args.batch, shuffle=True,
                                         num_workers=args.workers, drop_last=len(train) > args.batch,
                                         persistent_workers=args.workers > 0)
    held_loader = torch.utils.data.DataLoader(make_dataset(held, False), batch_size=args.batch,
                                              num_workers=min(2, args.workers))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=1e-4)
    steps = args.epochs * len(loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.rate, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"{len(train)} pictures to train on, {len(held)} kept back, {count} classes, on {device}")
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        began, total = time.monotonic(), 0.0
        for pictures, labels in loader:
            pictures, labels = pictures.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device, enabled=device == "cuda"):
                # (one answer per 32 x 32 pixels, spread over them, against each pixel's label)
                answers = torch.nn.functional.interpolate(model(pictures), size=labels.shape[1:], mode="bilinear",
                                                          align_corners=False)
                loss = torch.nn.functional.cross_entropy(answers, labels, ignore_index=classes.IGNORE)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += float(loss)
        miou, iou, agree = measure(model, held_loader, device, count)
        row = {"epoch": epoch + 1, "loss": total / len(loader), "miou": miou, "agree": agree,
               "iou": {classes.NAMES[k]: round(float(v), 3) for k, v in enumerate(iou) if not np.isnan(v)},
               "seconds": round(time.monotonic() - began, 1)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        mark = ""
        if miou > best:
            best, mark = miou, "  (best so far, kept)"
            torch.save({"model": model.state_dict(), "classes": classes.NAMES, "colours": classes.COLOURS,
                        "width": WIDTH, "height": HEIGHT, "epoch": epoch + 1, "miou": miou, "agree": agree,
                        "pictures": len(train), "folders": [os.path.abspath(f) for f in args.folders]},
                       os.path.join(args.out, "model.pt"))
        print(f"epoch {epoch + 1:3d}: loss {row['loss']:.3f}; kept back: agrees with the teacher on "
              f"{100 * agree:.1f} % of the pixels, mean IoU {100 * miou:.1f} %{mark}")
    print("each class on the pictures kept back (IoU, %): "
          + ", ".join(f"{name} {100 * v:.0f}" for name, v in row["iou"].items()))
    print(os.path.join(args.out, "model.pt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
