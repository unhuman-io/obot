"""Makes a trained network (ml/train.py's model.pt) into what the robot runs: a folder with
the network as ONNX and its classes' names and colours, as obot-segd and the page server
read them ([segmentation] model = ".../NAME/fcn_resnet18.onnx").

    python ml/export.py ~/obot-data/train/NAME/model.pt [--out ~/obot-data/models/NAME]

The ONNX file is written the way the TensorRT 7.1 of a Jetson Nano (L4T R32) reads it:
operator set 11, a fixed size (1 x 3 x 400 x 512 in, 1 x classes x 13 x 16 out). It is then
run here with onnxruntime and compared with the network it was made of.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train  # noqa: E402

FILE = "fcn_resnet18.onnx"


def prepare(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """A picture as obot-segd gives it to the network: 1 x 3 x height x width."""
    import cv2

    if bgr.shape[:2] != (height, width):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - train.MEAN) / train.DEVIATION).transpose(2, 0, 1)[None], np.float32)


def look(onnx_file: str, bgr: np.ndarray) -> np.ndarray:
    """What the network in an ONNX file says of a picture: the class of each part, rows x columns."""
    import onnxruntime

    session = onnxruntime.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
    _, _, height, width = session.get_inputs()[0].shape
    answers = session.run(None, {session.get_inputs()[0].name: prepare(bgr, width, height)})[0]
    return answers[0].argmax(0).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="model.pt from ml/train.py")
    parser.add_argument("--out", help="folder to write (default: ~/obot-data/models/<the name of model.pt's folder>)")
    args = parser.parse_args()
    import onnx
    import onnxruntime
    import torch

    kept = torch.load(args.model, map_location="cpu")
    names, colours, width, height = kept["classes"], kept["colours"], kept["width"], kept["height"]
    model = train.network(len(names))
    model.load_state_dict(kept["model"])
    model.eval()
    out = args.out or os.path.join(os.path.expanduser("~/obot-data/models"),
                                   os.path.basename(os.path.dirname(os.path.abspath(args.model))))
    os.makedirs(out, exist_ok=True)
    file = os.path.join(out, FILE)
    picture = torch.randn(1, 3, height, width)
    torch.onnx.export(model, picture, file, opset_version=11, input_names=["input_0"], output_names=["output_0"],
                      dynamo=False, do_constant_folding=True)
    made = onnx.load(file)
    made.ir_version = min(made.ir_version, 6)   # (what the ONNX of that TensorRT's time knows)
    onnx.checker.check_model(made)
    onnx.save(made, file)
    with open(os.path.join(out, "classes.txt"), "w") as f:
        f.write("".join(name + "\n" for name in names))
    with open(os.path.join(out, "colors.txt"), "w") as f:
        f.write("".join(" ".join(str(v) for v in colour) + "\n" for colour in colours))

    session = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        here = model(picture).numpy()
    there = session.run(None, {"input_0": picture.numpy()})[0]
    worst = float(np.abs(here - there).max())
    print(f"{file}: {tuple(there.shape)} out of {tuple(picture.shape)}, {len(names)} classes, "
          f"operator set {made.opset_import[0].version}; differs from model.pt by at most {worst:.2g}")
    if there.shape != here.shape or worst > 1e-3:
        print("that is not the same network", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
