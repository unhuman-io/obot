#!/bin/bash
# Runs on the PC: puts pong on the rig (an Orin with the image of os/) and starts it.
#
#   deploy.sh [HOST] [KVASER_USB.KO]        HOST: default root@192.168.0.5
#   CAN=m2can0 deploy.sh HOST               the motor on another CAN interface than the Kvaser's
#   EXPOSURE=39 deploy.sh HOST              the webcam's exposure in 0.1 ms (play.py: 156 for a C922)
#   CAMERA=1920x1080 deploy.sh HOST         the webcam's picture size (play.py: 1280x720)
#   FOCUS=16 deploy.sh HOST                 the webcam's focus in its own steps (play.py: 0, far)
#
# Needs here: obot-rtd and motor_util for aarch64, linked statically (RTD=, MOTOR_UTIL=; deploy/deploy.sh
# builds the first; for the second, motor-realtime's develop configured with -DBUILD_SHARED_LIBS=OFF and
# -static against libudev-zero), and the image's build directory (gpu/build.sh). motor_util also goes to
# /usr/bin, so that it is there for whoever logs in.
set -eu
here="$(dirname "$(readlink -f "$0")")"; repo="$here/../.."; host="${1:-root@192.168.0.5}"; ko="${2:-}"
rtd="${RTD:-$repo/rt/build/deploy-aarch64/obot-rtd}"; mu="${MOTOR_UTIL:-$HOME/.cache/obot-build/mu-develop-aarch64/src/motor/motor_util}"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT; b="$work/pong"; mkdir -p "$b/python"
cp -r "$here"/{play,page,court,score,clips,rally,mcp}.py "$here"/{page.html,court.png,digits.png,corners.onnx,net} \
    "$here"/{pong,start,rig,install,mcp}.sh "$here/pong.service" "$repo/config/pong.toml" "$rtd" "$mu" "$b"
cp -r "$repo/python/src/obot" "$b/python"; find "$b" -name __pycache__ -prune -exec rm -rf {} +
"$here/gpu/build.sh" "$b/pong-eye" 2> "$work/log" || { cat "$work/log" >&2; exit 1; }
[ -z "$ko" ] || cp "$ko" "$b/kvaser_usb.ko"
can="${CAN:-kvaser0}"; echo "CAN=$can" > "$b/rig.env"; [ -z "${EXPOSURE:-}" ] || echo "PONG_EXPOSURE=$EXPOSURE" >> "$b/rig.env"; [ -z "${CAMERA:-}" ] || echo "PONG_CAMERA=$CAMERA" >> "$b/rig.env"; [ -z "${FOCUS:-}" ] || echo "PONG_FOCUS=$FOCUS" >> "$b/rig.env"; sed -i "s/^interface = .*/interface = \"$can\"/" "$b/pong.toml"
chmod +x "$b"/*.sh "$b"/{obot-rtd,motor_util,pong-eye}
if ! ssh "$host" '[ -d pong/site/cv2 ]'; then      # the image has no pip: its Python's packages, from here
    python3 -m pip download -q --only-binary=:all: --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 \
        --platform manylinux2014_aarch64 --python-version 3.14 --implementation cp -d "$work/wheels" opencv-python-headless aiohttp
    for w in "$work"/wheels/*.whl; do python3 -m zipfile -e "$w" "$b/site"; done
fi
ssh "$host" 'systemctl stop pong 2> /dev/null; mkdir -p pong'
tar cf - -C "$work" pong | ssh "$host" "tar xf - && cp pong/motor_util /usr/bin/ && cd pong && ./install.sh ${ko:+kvaser_usb.ko} && { [ $can != kvaser0 ] || modprobe kvaser_usb; } && systemctl start pong"
