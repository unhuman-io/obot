"""Says what is in every colour picture of a run, with a large network: the labels the small
network for the robot is then trained on.

    python ml/label.py FOLDER... [--cameras d435 front] [--preview 20] [--teacher NAME]

FOLDER is a run as `obot collect` leaves it (frames.jsonl and pictures), or any folder of
JPEGs. For each colour picture NAME.jpg this writes FOLDER/labels/NAME.png: a picture of the
same size whose pixels are the class there (ml/classes.py), or 255 where the teacher was
less than --sure of it. Every --preview-th picture is also drawn with its classes laid over
it, to FOLDER/labels/preview/, to be looked at: the labels are only as good as the teacher.

The teacher is a network trained on ADE20K, fetched from the Hugging Face hub the first
time. Pictures that already have a label are left alone (--again labels them anew).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classes  # noqa: E402

TEACHER = "openmmlab/upernet-convnext-large"


def colour_pictures(folder: str, cameras: list[str] | None) -> list[str]:
    """The colour pictures of a run (those of `cameras`, if given), or all JPEGs of a folder."""
    rows = os.path.join(folder, "frames.jsonl")
    if not os.path.exists(rows):
        return sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg")))
    with open(os.path.join(folder, "run.json")) as f:
        depth = {c["name"] for c in json.load(f)["cameras"] if c["depth"]}
    files = []
    with open(rows) as f:
        for line in f:
            for name, picture in json.loads(line)["pictures"].items():
                if name not in depth and (not cameras or name in cameras):
                    files.append(picture["file"])
    return files


class Teacher:
    def __init__(self, name: str = TEACHER, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(name).to(self.device).eval()
        to_ours, self.unused = classes.from_teacher(self.model.config.id2label)
        # (teacher's classes x ours): a 1 where the teacher's class is part of ours
        fold = torch.zeros(len(to_ours), len(classes.NAMES))
        fold[torch.arange(len(to_ours)), torch.tensor(to_ours)] = 1.0
        self.fold = fold.to(self.device)

    def look(self, bgr: np.ndarray, flip: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The class of every pixel of a picture and how sure the teacher is of it (0..1):
        the teacher's shares for its own classes are added up for each of ours first, so
        that "road or floor" counts as floor however the teacher splits it."""
        torch = self.torch
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        with torch.inference_mode():
            pixels = self.processor(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
            batch = torch.cat([pixels, pixels.flip(-1)]) if flip else pixels
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                logits = self.model(pixel_values=batch).logits.float()
            shares = logits.softmax(1)
            if flip:   # (the mirrored picture's answer, mirrored back: the mean of the two)
                shares = (shares[0] + shares[1].flip(-1)) / 2
            else:
                shares = shares[0]
            ours = torch.einsum("thw,tc->chw", shares, self.fold)
            ours = torch.nn.functional.interpolate(ours[None], size=bgr.shape[:2], mode="bilinear",
                                                   align_corners=False)[0]
            sure, said = ours.max(0)
        return said.to(torch.uint8).cpu().numpy(), sure.cpu().numpy()


def overlay(bgr: np.ndarray, said: np.ndarray) -> np.ndarray:
    """The picture with its classes laid over it and named."""
    import cv2

    palette = np.array([c[::-1] for c in classes.COLOURS] + [(255, 255, 255)] * (256 - len(classes.COLOURS)), np.uint8)
    drawn = (0.45 * bgr + 0.55 * palette[said]).astype(np.uint8)
    drawn[said == classes.IGNORE] = bgr[said == classes.IGNORE]
    scale = max(0.4, bgr.shape[1] / 1280)
    for k in np.unique(said):
        if k == classes.IGNORE or k == 0:
            continue
        mask = (said == k).astype(np.uint8)
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[biggest, cv2.CC_STAT_AREA] < 0.004 * mask.size:
            continue
        x, y = (int(v) for v in centres[biggest])
        for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(drawn, classes.NAMES[k], (max(0, x - 30), y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, colour,
                        max(1, round(thick * scale)), cv2.LINE_AA)
    return drawn


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--cameras", nargs="*", help="only these cameras' pictures (default: every colour camera)")
    parser.add_argument("--teacher", default=TEACHER, help=f"a semantic segmentation network on the Hugging Face "
                                                           f"hub, trained on ADE20K (default {TEACHER})")
    parser.add_argument("--sure", type=float, default=0.5, help="less sure than this, a pixel gets no label (0.5)")
    parser.add_argument("--preview", type=int, default=20, help="draw every n-th picture's labels (20; 0: none)")
    parser.add_argument("--again", action="store_true", help="label pictures that have a label already")
    args = parser.parse_args()
    import cv2

    teacher = None
    for folder in args.folders:
        files = colour_pictures(folder, args.cameras)
        out = os.path.join(folder, "labels")
        os.makedirs(os.path.join(out, "preview"), exist_ok=True)
        todo = [f for f in files
                if args.again or not os.path.exists(os.path.join(out, os.path.splitext(f)[0] + ".png"))]
        print(f"{folder}: {len(files)} colour pictures, {len(todo)} to label")
        if not todo:
            continue
        if teacher is None:
            teacher = Teacher(args.teacher)
            print(f"teacher {teacher.name} on {teacher.device}; of its classes these count as 'other': "
                  + ", ".join(teacher.unused))
        seen = np.zeros(256, np.int64)
        began = time.monotonic()
        for n, file in enumerate(todo):
            bgr = cv2.imread(os.path.join(folder, file))
            if bgr is None:
                print(f"  {file}: not a picture, left out")
                continue
            said, sure = teacher.look(bgr)
            said[sure < args.sure] = classes.IGNORE
            stem = os.path.splitext(file)[0]
            cv2.imwrite(os.path.join(out, stem + ".png"), said)
            seen += np.bincount(said.ravel(), minlength=256)
            if args.preview and n % args.preview == 0:
                cv2.imwrite(os.path.join(out, "preview", stem + ".jpg"), overlay(bgr, said))
        took = time.monotonic() - began
        with open(os.path.join(out, "labels.json"), "w") as f:
            json.dump({"teacher": teacher.name, "sure": args.sure, "classes": classes.NAMES,
                       "ignore": classes.IGNORE, "when": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        share = seen / max(1, seen.sum())
        print(f"  {len(todo)} pictures in {took:.0f} s ({took / len(todo):.2f} s each). Of all pixels: "
              + ", ".join(f"{classes.NAMES[k]} {100 * share[k]:.0f} %" for k in np.argsort(-share[:len(classes.NAMES)])
                          if share[k] >= 0.005)
              + f"; no label {100 * share[classes.IGNORE]:.0f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
