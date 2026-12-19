"""The detector as an ONNX file, for machines without PyTorch (r1's Jetson has onnxruntime only).

    python detect_onnx.py export DETECT_NET.pt OUT.onnx [PICTURE.jpg]   # needs PyTorch; checks OUT against the network
    python detect_onnx.py time OUT.onnx [RUNS]                          # needs only numpy and onnxruntime

The file takes the prepared picture (1, 3, PAD_H, IN_W), float32, as detect_net.prep makes it, and
gives the grid detect_net.decode reads. It is written for TensorRT 7.1 too, the Jetson Nano's last:
opset 11, and every size in it a constant (`obot-segd --build OUT.onnx` makes it ready for the GPU). r1's picture is 4:3 (LEGO_CAMERA_H=960): 640 x 512 in.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

os.environ.setdefault("LEGO_CAMERA_H", "960")


def export(pt: str, out: str, picture: str | None) -> None:
    import onnxruntime as ort
    import torch

    import detect_net as d

    net = d.DetectNet().eval()
    d.load_into(net, torch.load(pt, map_location="cpu")["model"])
    if picture:
        from PIL import Image
        img = np.asarray(Image.open(picture).convert("RGB").resize((d.IN_W, d.IN_H), Image.BOX))
    else:
        img = np.random.default_rng(0).integers(0, 255, (d.IN_H, d.IN_W, 3), dtype=np.uint8)
    x = d.prep(torch.from_numpy(img.copy())[None])
    # (each level is exactly twice the one below, PAD_H and IN_W being multiples of 32: said as a factor,
    # and not worked out from the picture's shape as it runs, which TensorRT 7.1 does not read)
    by_size = d.F.interpolate
    d.F.interpolate = lambda t, size, mode: by_size(t, scale_factor=2.0, mode=mode)
    try:
        torch.onnx.export(net, x, out, input_names=["picture"], output_names=["grid"], opset_version=11, dynamo=False)
    finally:
        d.F.interpolate = by_size
    with torch.no_grad():
        want = net(x).numpy()
    got = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"picture": x.numpy()})[0]
    print(f"{out}: in {tuple(x.shape)}, out {got.shape}, {os.path.getsize(out) / 1e6:.1f} MB, "
          f"worst difference from PyTorch {np.abs(got - want).max():.2e}")


def timing(path: str, runs: int) -> None:
    import onnxruntime as ort

    print("onnxruntime", ort.__version__, "offers", ort.get_available_providers())
    for providers in (["CPUExecutionProvider"],):
        t = time.perf_counter()
        s = ort.InferenceSession(path, providers=providers)
        load = time.perf_counter() - t
        shape = [n if isinstance(n, int) else 1 for n in s.get_inputs()[0].shape]
        x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        took = []
        for _ in range(runs):
            t = time.perf_counter()
            s.run(None, {s.get_inputs()[0].name: x})
            took.append(time.perf_counter() - t)
        print(f"{providers[0]}: loaded in {load:.2f} s; a picture {shape} takes {np.median(took[1:]):.3f} s "
              f"(first {took[0]:.3f}, best {min(took):.3f}) over {runs} runs")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        timing(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
