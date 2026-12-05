"""How right is a network about the floor, by the depth camera and not by the teacher?

    python ml/floor_check.py ~/obot-data/datasets/<run> MODEL_FOLDER... [--camera d435] [--all]

For the pictures of a run that ml/train.py keeps back (--all: every picture), each place the
depth camera measured is on the floor or stands above it (as in ml/review.py). Each network
(a folder as ml/export.py writes it, or the one the robot has) is asked about the picture,
and the teacher's labels are read: of the places on the floor, how many do they call floor;
of the places that stand, how many do they not call floor. That is the one question about a
picture to which the run itself knows the answer.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classes  # noqa: E402
import export  # noqa: E402
import review  # noqa: E402
import train  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run")
    parser.add_argument("models", nargs="*")
    parser.add_argument("--camera", default="d435")
    parser.add_argument("--all", action="store_true", help="every picture, not only those kept back from training")
    args = parser.parse_args()
    import cv2
    import onnxruntime

    run = args.run.rstrip("/")
    found, colour, depth = review.moments(run, args.camera)
    if not args.all:
        files = sorted(f for f in os.listdir(run) if f.lower().endswith(".jpg")
                       and os.path.exists(os.path.join(run, "labels", os.path.splitext(f)[0] + ".png")))
        kept_back = {os.path.splitext(f)[0] for n, f in enumerate(files) if (n // train.STRETCH) % 10 == 9}
        found = [moment for moment in found if moment[0] in kept_back]
    networks = []
    for folder in args.models:
        session = onnxruntime.InferenceSession(os.path.join(folder, export.FILE), providers=["CPUExecutionProvider"])
        with open(os.path.join(folder, "classes.txt")) as f:
            names = [line.strip() for line in f if line.strip()]
        networks.append((os.path.basename(folder.rstrip("/")), session, names.index("floor")))
    tally = {name: np.zeros(4, np.int64) for name in ["the teacher", *(n for n, _, _ in networks)]}
    for stem, colour_entry, depth_entry in found:
        places, column, row = review.measured(run, colour_entry, depth_entry, colour, depth)
        lies, stands = np.abs(places[:, 2]) < review.ON_FLOOR, places[:, 2] > review.STANDS
        said = cv2.imread(os.path.join(run, "labels", stem + ".png"), cv2.IMREAD_UNCHANGED)[row, column]
        answers = {"the teacher": (said == review.FLOOR, said != classes.IGNORE)}
        bgr = cv2.imread(os.path.join(run, stem + ".jpg"))
        for name, session, floor in networks:
            _, _, height, width = session.get_inputs()[0].shape
            grid = session.run(None, {session.get_inputs()[0].name: export.prepare(bgr, width, height)})[0][0].argmax(0)
            cell = grid[np.minimum(grid.shape[0] - 1, row * grid.shape[0] // bgr.shape[0]),
                        np.minimum(grid.shape[1] - 1, column * grid.shape[1] // bgr.shape[1])]
            answers[name] = (cell == floor, np.ones(len(cell), bool))
        for name, (floor, spoke) in answers.items():
            tally[name] += [(lies & spoke & floor).sum(), (lies & spoke).sum(),
                            (stands & spoke & ~floor).sum(), (stands & spoke).sum()]
    print(f"{run}: {len(found)} pictures of '{args.camera}'" + ("" if args.all else " kept back from training")
          + "; by the depth camera:")
    for name, (a, b, c, d) in tally.items():
        print(f"  {name:28s} calls {100 * a / max(1, b):5.1f} % of the floor floor, and "
              f"{100 * (1 - c / max(1, d)):5.1f} % of what stands on it floor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
