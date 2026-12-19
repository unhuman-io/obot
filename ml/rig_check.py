"""Is an exported network the same on a Jetson's GPU as it is here?

    python ml/rig_check.py ~/obot-data/models/NAME PICTURE... [--host tv]

Copies the network (ml/export.py's folder) and the pictures to the Jetson, has obot-segd
there make it ready for that GPU (TensorRT: minutes, the first time) and look at each
picture, and compares what it says with what the same ONNX file says here. The Jetson needs
obot-segd and the obot tools (deploy.sh --gpu); the test rig has them. Nothing that runs
there is touched: the network goes to ~/obot-models/NAME, beside the one in use.

Exit status 0 if they agree on at least 98 % of the parts of every picture.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export  # noqa: E402

THERE = r'''
import json, sys, time
import cv2
from obot.ui import segment
began = time.monotonic()
segd = segment.Segd(segment.find(), sys.argv[1])
ready = time.monotonic() - began
out = {"ready_s": round(ready, 1), "columns": segd.columns, "rows": segd.rows, "names": segd.names, "pictures": {}}
for file in sys.argv[2:]:
    said, sure, ms = segd.look(cv2.imread(file))
    for _ in range(5):
        said, sure, ms = segd.look(cv2.imread(file))
    out["pictures"][file.rsplit("/", 1)[1]] = {"said": said.ravel().tolist(), "ms": round(float(ms), 1)}
segd.close()
print("RESULT " + json.dumps(out))
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="the folder ml/export.py wrote")
    parser.add_argument("pictures", nargs="+")
    parser.add_argument("--host", default="tv", help="the Jetson, as ssh knows it (tv)")
    parser.add_argument("--python", default="obot-venv/bin/python", help="the obot tools' Python there")
    args = parser.parse_args()
    import cv2

    name = os.path.basename(os.path.abspath(args.model))
    there = f"obot-models/{name}"
    ssh = ["ssh", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10", args.host]
    subprocess.run([*ssh, f"mkdir -p {there}/pictures"], check=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o LogLevel=ERROR", "--exclude", "*.engine",
                    args.model.rstrip("/") + "/", f"{args.host}:{there}/"], check=True)
    subprocess.run(["rsync", "-a", "-e", "ssh -o LogLevel=ERROR", *args.pictures, f"{args.host}:{there}/pictures/"],
                   check=True)
    files = " ".join(f"{there}/pictures/{os.path.basename(p)}" for p in args.pictures)
    # (a network that has changed is made ready anew: the engine is of the ONNX file it was made of)
    remote = (f"set -e; cd; m={there}/{export.FILE}; "
              f"if [ ! -s $m.engine ] || [ $m -nt $m.engine ]; then rm -f $m.engine; obot-segd --build $m; fi; "
              f"{args.python} - $m {files}")
    print(f"on {args.host}: making the network ready for its GPU, if it is not, and looking at "
          f"{len(args.pictures)} pictures ...")
    ran = subprocess.run([*ssh, remote], input=THERE, capture_output=True, text=True)
    result = next((line[7:] for line in ran.stdout.splitlines() if line.startswith("RESULT ")), None)
    if ran.returncode != 0 or result is None:
        print(f"it did not work there:\n{ran.stdout[-2000:]}\n{ran.stderr[-3000:]}", file=sys.stderr)
        return 2
    said_there = json.loads(result)
    print(f"ready in {said_there['ready_s']} s; {said_there['columns']} x {said_there['rows']} parts, "
          f"{len(said_there['names'])} classes: {', '.join(said_there['names'])}")
    worst = 1.0
    for picture in args.pictures:
        here = export.look(os.path.join(args.model, export.FILE), cv2.imread(picture)).ravel()
        got = said_there["pictures"][os.path.basename(picture)]
        same = float(np.mean(here == np.array(got["said"], np.uint8)))
        worst = min(worst, same)
        counts = np.bincount(here, minlength=len(said_there["names"]))
        most = ", ".join(f"{said_there['names'][k]} {counts[k]}" for k in np.argsort(-counts)[:4] if counts[k])
        print(f"  {os.path.basename(picture)}: the same on {100 * same:.1f} % of the parts, {got['ms']} ms there "
              f"({most})")
    return 0 if worst >= 0.98 else 1


if __name__ == "__main__":
    sys.exit(main())
