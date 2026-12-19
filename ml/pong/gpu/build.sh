#!/bin/bash
# Builds pong-eye for a Jetson Orin on the PC that built the robot's image (os/), with that
# build's compiler and libraries:  build.sh OUT [YOCTO_TMP]
set -eu
here="$(dirname "$(readlink -f "$0")")"; out="$1"; tmp="${2:-$HOME/obot-os/build/tmp}"; s="$tmp/sysroots-components"
root="$(ls -d "$tmp"/work/*/obot-rt/*/recipe-sysroot | head -1)"; native="$root-native"
cudart="$(find "$s/aarch64_tegra/cuda-cudart" -name 'libcudart.so*' -type f | head -1)"
"$native/usr/bin/aarch64-obot-linux/aarch64-obot-linux-g++" --sysroot="$root" -std=c++17 -O2 -Wall \
    -I"${cudart%/lib/*}/include" -I"$(dirname "$(find "$s/aarch64_tegra/cuda-crt" -name host_config.h | head -1)")/.." \
    -I"$s/aarch64/tensorrt-headers/usr/include" "$here/pong_eye.cpp" -o "$out" \
    "$s/aarch64_tegra234/tensorrt/usr/lib/libnvinfer.so" "$cudart" -Wl,--allow-shlib-undefined \
    -Wl,-rpath,"$(dirname "/usr/${cudart##*/cuda-cudart/usr/}")"
