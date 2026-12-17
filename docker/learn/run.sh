#!/bin/sh
# Run a command (default: a shell) in the training container, building the image first if
# this machine does not have it. The repository is mounted at /obot and ~/obot-data at /data.
# The GPU is passed in when Docker has the NVIDIA runtime (the NVIDIA Container Toolkit).
#
#   docker/learn/run.sh python train.py --space task --out /data/impedance/task1
#   IMAGE=obot-learn:dev docker/learn/run.sh       # another tag
set -e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
image=${IMAGE:-obot-learn}
data=${OBOT_DATA:-$HOME/obot-data}
mkdir -p "$data"

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build -t "$image" "$here"
fi

gpu=""
if docker info 2>/dev/null | grep -q -i "runtimes:.*nvidia" || [ -e /etc/cdi/nvidia.yaml ] || [ -e /var/run/cdi/nvidia.yaml ]; then
    gpu="--gpus all"
fi
tty=""
[ -t 0 ] && tty="-it"

[ $# -eq 0 ] && set -- bash
# shellcheck disable=SC2086
exec docker run --rm $tty $gpu --ipc=host --shm-size=2g \
    -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$repo:/obot" -v "$data:/data" \
    "$image" "$@"
