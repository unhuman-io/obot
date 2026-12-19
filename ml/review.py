"""Where are the teacher's labels of a run likely to be wrong?

    python ml/review.py ~/obot-data/datasets/<run> [--camera d435] [--worst 24]

The teacher only sees one picture at a time. The run knows more: every colour picture has a
depth picture and the camera's place on the map. Two things are checked with that, for
every labelled colour picture that has a depth picture of the same moment:

  floor      What the depth camera measured at each place of the picture is either on the
             floor (within 3 cm of it) or stands above it (more than 8 cm). The teacher
             saying "floor" of something that stands, or anything else of the floor, is
             wrong whatever it is. (Glass, and the camera's own noise far away, are not
             the teacher's fault: only readings nearer than 3 m count.)
  agreement  Each measured place is a small cube of the garage (5 cm), and is seen in many
             pictures. What most of them call it is probably what it is; a picture that
             calls much of what it shows something else is one the teacher got wrong, or
             the only one it got right.

Written to <run>/labels/review.json: for each picture the share of its measured places that
fail each check, and the share with no label. The --worst pictures by each are put side by
side in <run>/labels/review_floor.jpg and review_agreement.jpg (and review_unsure.jpg), each
with its label preview, to be looked at. `--fix` also writes <run>/labels_fixed/: the labels
with "floor" put right by the depth camera and, where the pictures agree among themselves
(at least --votes of them, three quarters of one mind), what most of them say.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classes  # noqa: E402
import label as labelling  # noqa: E402

FLOOR = classes.NAMES.index("floor")
ON_FLOOR, STANDS = 0.03, 0.08     # m above the floor: on it, clearly above it
NEAR, FAR = 0.3, 3.0              # m from the camera: the readings that count
CUBE = 0.05                       # m
STRIDE = 4                        # every n-th pixel of the depth picture


def moments(run: str, camera: str):
    """For each moment with a labelled picture of `camera` and its depth picture: (stem of
    the colour file, colour entry, depth entry). And the two cameras as run.json has them."""
    with open(os.path.join(run, "run.json")) as f:
        cameras = {c["name"]: c for c in json.load(f)["cameras"]}
    depth = next((c for c in cameras.values() if c["depth"] and c["color"] == camera), None)
    if depth is None:
        raise SystemExit(f"{run}: no depth camera goes with the colour camera '{camera}'")
    found = []
    with open(os.path.join(run, "frames.jsonl")) as f:
        for line in f:
            pictures = json.loads(line)["pictures"]
            if camera in pictures and depth["name"] in pictures and "pose" in pictures[camera]:
                stem = os.path.splitext(pictures[camera]["file"])[0]
                if os.path.exists(os.path.join(run, "labels", stem + ".png")):
                    found.append((stem, pictures[camera], pictures[depth["name"]]))
    return found, cameras[camera], depth


def measured(run: str, colour_entry: dict, depth_entry: dict, colour: dict, depth: dict):
    """The places the depth camera measured that the colour picture also shows: where they
    are on the map (N x 3) and at which pixel of the colour picture (column, row)."""
    import cv2

    mm = cv2.imread(os.path.join(run, depth_entry["file"]), cv2.IMREAD_UNCHANGED)
    v, u = np.mgrid[STRIDE // 2:mm.shape[0]:STRIDE, STRIDE // 2:mm.shape[1]:STRIDE]
    z = mm[v, u].astype(np.float64) / 1000.0
    ok = (z > NEAR) & (z < FAR)
    u, v, z = u[ok], v[ok], z[ok]
    in_camera = np.stack([(u - depth["cx"]) / depth["fx"] * z, (v - depth["cy"]) / depth["fy"] * z, z,
                          np.ones_like(z)], axis=1)
    in_map = in_camera @ np.array(depth_entry["pose"]).T
    seen = in_map @ np.linalg.inv(np.array(colour_entry["pose"])).T
    depth_there = np.maximum(seen[:, 2], 1e-3)
    column = np.floor(seen[:, 0] / depth_there * colour["fx"] + colour["cx"]).astype(np.int64)
    row = np.floor(seen[:, 1] / depth_there * colour["fy"] + colour["cy"]).astype(np.int64)
    # (a margin: the two cameras are a few centimetres apart and their fields of view are
    # taken from the data sheet, so the edge of a thing is a few pixels off)
    inside = (seen[:, 2] > 0.05) & (column >= 4) & (column < colour["width"] - 4) & (row >= 4) & (
        row < colour["height"] - 4)
    return in_map[inside, :3], column[inside], row[inside]


def sheet(run: str, stems: list[tuple[str, str]], file: str, title: str) -> None:
    """The label previews of these pictures side by side, each with a line of text."""
    import cv2

    tiles = []
    for stem, text in stems:
        bgr = cv2.imread(os.path.join(run, stem + ".jpg"))
        said = cv2.imread(os.path.join(run, "labels", stem + ".png"), cv2.IMREAD_UNCHANGED)
        both = np.hstack([bgr, labelling.overlay(bgr, said)])
        both = cv2.resize(both, (640, 240))
        cv2.rectangle(both, (0, 0), (640, 18), (0, 0, 0), -1)
        cv2.putText(both, f"{stem}  {text}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(both)
    if not tiles:
        return
    columns = 2
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[n:n + columns]) for n in range(0, len(tiles), columns)]
    head = np.zeros((26, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(file, np.vstack([head, *rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run")
    parser.add_argument("--camera", default="d435", help="the colour camera whose labels are checked (d435)")
    parser.add_argument("--worst", type=int, default=24, help="how many pictures to put on each sheet (24)")
    parser.add_argument("--votes", type=int, default=4, help="--fix: pictures that must have seen a cube (4)")
    parser.add_argument("--fix", action="store_true", help="also write labels_fixed/")
    args = parser.parse_args()
    import cv2

    run = args.run.rstrip("/")
    found, colour, depth = moments(run, args.camera)
    if not found:
        raise SystemExit(f"{run}: no labelled pictures of '{args.camera}' with a depth picture (ml/label.py first)")
    count = len(classes.NAMES)
    cubes: dict[tuple[int, int, int], int] = {}     # a cube of the garage -> its row in `votes`
    votes = np.zeros((0, count), np.int32)
    kept = []                                        # per picture: what is needed for the second pass
    for stem, colour_entry, depth_entry in found:
        said = cv2.imread(os.path.join(run, "labels", stem + ".png"), cv2.IMREAD_UNCHANGED)
        places, column, row = measured(run, colour_entry, depth_entry, colour, depth)
        called = said[row, column]
        keys = np.floor(places / CUBE).astype(np.int64)
        rows_of = np.empty(len(keys), np.int64)
        for n, key in enumerate(map(tuple, keys)):
            at = cubes.get(key)
            if at is None:
                at = cubes[key] = len(cubes)
            rows_of[n] = at
        if len(cubes) > len(votes):
            votes = np.vstack([votes, np.zeros((len(cubes) - len(votes) + 4096, count), np.int32)])
        labelled = called != classes.IGNORE
        # (a cube counts once for a picture, however many of its pixels show it)
        once = np.unique(np.stack([rows_of[labelled], called[labelled].astype(np.int64)], axis=1), axis=0)
        np.add.at(votes, (once[:, 0], once[:, 1]), 1)
        kept.append((stem, places[:, 2], column, row, called, rows_of, float(np.mean(said == classes.IGNORE))))

    total = votes.sum(1)
    most = votes.argmax(1)
    of_one_mind = (total >= args.votes) & (votes.max(1) >= 0.75 * np.maximum(1, total))
    report = {}
    fixed_dir = os.path.join(run, "labels_fixed")
    if args.fix:
        os.makedirs(fixed_dir, exist_ok=True)
    changed = 0
    for stem, height, column, row, called, rows_of, unsure in kept:
        labelled = called != classes.IGNORE
        stands, lies = height > STANDS, np.abs(height) < ON_FLOOR
        floor_wrong = labelled & ((stands & (called == FLOOR)) | (lies & (called != FLOOR)))
        sure = of_one_mind[rows_of] & labelled
        disagrees = sure & (called != most[rows_of])
        report[stem] = {
            "places": int(len(called)),
            "floor": round(float(floor_wrong.sum() / max(1, (labelled & (stands | lies)).sum())), 4),
            "agreement": round(float(disagrees.sum() / max(1, sure.sum())), 4),
            "unsure": round(unsure, 4),
        }
        if args.fix:
            said = cv2.imread(os.path.join(run, "labels", stem + ".png"), cv2.IMREAD_UNCHANGED)
            better = called.copy()
            agreed = of_one_mind[rows_of]
            better[agreed] = most[rows_of][agreed]
            better[lies] = FLOOR
            better[stands & (better == FLOOR)] = classes.IGNORE   # (it stands: what it is, nobody said)
            differs = better != called
            # Each measured place speaks for the pixels around it (the depth picture was
            # read every STRIDE-th pixel, and the colour picture is finer than that).
            reach = max(2, round(STRIDE * colour["width"] / depth["width"]))
            for c, r, k in zip(column[differs], row[differs], better[differs], strict=True):
                said[max(0, r - reach):r + reach + 1, max(0, c - reach):c + reach + 1] = k
            changed += int(differs.sum())
            cv2.imwrite(os.path.join(fixed_dir, stem + ".png"), said)
    with open(os.path.join(run, "labels", "review.json"), "w") as f:
        json.dump({"camera": args.camera, "pictures": report}, f, indent=1)

    values = {key: np.array([r[key] for r in report.values()]) for key in ("floor", "agreement", "unsure")}
    print(f"{run}: {len(report)} pictures of '{args.camera}' checked, {len(cubes)} cubes of {CUBE * 100:.0f} cm, "
          f"{int(of_one_mind.sum())} of them seen by {args.votes} pictures or more that agree")
    for key, what in (("floor", "floor called something else, or something that stands called floor"),
                      ("agreement", "called something else than most pictures call that place"),
                      ("unsure", "of the picture has no label")):
        v = values[key]
        print(f"  {key:9s} {what}: {100 * np.median(v):.1f} % of a picture's places in the middle picture, "
              f"{100 * np.percentile(v, 90):.1f} % in the worst tenth, {100 * v.max():.1f} % in the worst")
        worst = sorted(report, key=lambda stem: -report[stem][key])[:args.worst]
        sheet(run, [(stem, f"{key} {100 * report[stem][key]:.0f} %") for stem in worst],
              os.path.join(run, "labels", f"review_{key}.jpg"),
              f"{os.path.basename(run)}: the worst by '{key}' ({what})")
    if args.fix:
        print(f"  {fixed_dir}: {changed} measured places relabelled in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
