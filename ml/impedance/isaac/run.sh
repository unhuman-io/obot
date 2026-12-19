#!/bin/sh
# Isaac Lab's container (nvcr.io/nvidia/isaac-lab, 51 GB) with this repository at /obot and
# ~/obot-data at /data, running a Python program of this folder. Needs an NVIDIA GPU.
# ACCEPT_EULA=Y accepts NVIDIA's license for Isaac Sim: set it yourself once you have read it
# (https://docs.isaacsim.omniverse.nvidia.com/latest/common/licenses-isaac-sim.html).
#
#   docker/learn/run.sh python isaac/make_asset.py /data/impedance/so101_isaac     # once
#   ACCEPT_EULA=Y ml/impedance/isaac/run.sh convert /data/impedance/so101_isaac    # once: URDF to USD
#   ACCEPT_EULA=Y ml/impedance/isaac/run.sh train.py --space task --out /data/impedance/isaac1
set -e
repo=$(cd "$(dirname "$0")/../../.." && pwd)
data=${OBOT_DATA:-$HOME/obot-data}
: "${ACCEPT_EULA:?set ACCEPT_EULA=Y to accept the license of Isaac Sim}"
prog=$1
shift
fix=
if [ "$prog" = convert ]; then
    fix=$1
    set -- "$1/arm.urdf" "$1/usd" --fix_base --joint_stiffness 0 --joint_damping 0 --joint_target_type none
    prog=/workspace/isaaclab/scripts/tools/convert_urdf.py
else
    prog=/obot/ml/impedance/isaac/$prog
fi
docker run --rm --gpus all --ipc=host -e ACCEPT_EULA="$ACCEPT_EULA" -v "$repo:/obot:ro" -v "$data:/data" \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    --entrypoint /workspace/isaaclab/isaaclab.sh "${ISAACLAB_IMAGE:-nvcr.io/nvidia/isaac-lab:3.0.0}" \
    -p "$prog" "$@"
if [ -n "$fix" ]; then
    docker run --rm -v "$repo:/obot:ro" -v "$data:/data" --entrypoint /opt/isaaclab-venv/bin/python \
        "${ISAACLAB_IMAGE:-nvcr.io/nvidia/isaac-lab:3.0.0}" /obot/ml/impedance/isaac/fix_root.py "$fix"
fi
