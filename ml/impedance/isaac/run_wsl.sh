#!/bin/sh
# run.sh for WSL, where Isaac Sim's container is not supported: Isaac Lab without Isaac Sim,
# with standalone PhysX (--engine ovphysx) and MuJoCo Warp. Once:
#
#   git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/isaaclab
#
# uv (https://docs.astral.sh/uv/) installs the rest, 8 GB, the first time. The arm
# (~/obot-data/impedance/so101_isaac) has to have been converted with run.sh on another PC.
#
#   ml/impedance/isaac/run_wsl.sh train.py --engine ovphysx --play ~/obot-data/impedance/NAME
set -e
here=$(cd "$(dirname "$0")" && pwd)
export SO101_ASSET="${SO101_ASSET:-$HOME/obot-data/impedance/so101_isaac}"
# PhysX looks for libcuda.so itself, and without this falls back to the CPU and goes wrong.
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
prog=$here/$1
shift
cd "${ISAACLAB:-$HOME/isaaclab}"
exec uv run --extra ovphysx --extra rsl-rl python "$prog" "$@"
