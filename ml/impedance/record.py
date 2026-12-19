"""Record obot-rtd's state (every record, 1 kHz) for a while:  python record.py OUT.npz SECONDS"""
import sys, time, numpy as np
from obot.client import Robot
r = Robot(); r.read(); keep = ["t_mono_ns", "mode", "q", "q_cmd", "qd", "tau", "kp_cmd", "joint_mode", "command_source", "temperature"]
out = {k: [] for k in keep}; end = time.monotonic() + float(sys.argv[2])
while time.monotonic() < end:
    s = r.read()
    for k in keep: out[k].append(s[k].copy())
    time.sleep(0.05)
np.savez_compressed(sys.argv[1], **{k: np.concatenate(v) for k, v in out.items()})
