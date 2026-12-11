#!/bin/bash
# Makes an SD card image for a Jetson Nano (the first one, T210) that comes up as a named robot computer
# by itself: NVIDIA's last release for it (L4T R32.7.6, Ubuntu 18.04) with the kernel built with NVIDIA's
# PREEMPT_RT patches, a login with an ssh key and sudo without a password, the wifi it is to join, no
# first-boot questions and no desktop. The robot's software is not in it: deploy/deploy.sh puts that on
# over ssh once it is up.
#
#   make-image.sh NAME [options]              the image is $WORK/NAME.img
#     --login USER         the login to make (default: yours here)
#     --key FILE           public ssh key(s) that may log in (default: ~/.ssh/id_ed25519.pub)
#     --wifi FILE          a file of two lines: the network's name, and its key as wpa_passphrase gives it
#                          (64 hex digits). Not kept anywhere but in the image.
#     --board a02|b01|2gb  the developer kit: a02 has one camera connector, b01 two, 2gb is the 2 GB one
#                          (default b01)
#
# Needs Docker (the build runs in an Ubuntu 18.04 container, as root, with loop devices: NVIDIA's tools
# are of that time) and 25 GB under $WORK (default ~/obot-data/nano-image), on a Linux filesystem. Half an
# hour the first time; a second image for another name takes a few minutes (rm $WORK/.done-provision
# $WORK/.done-image is done for you).
#
# Writing the image to a card: any imager (balenaEtcher, dd). On first start the Nano grows the filesystem
# to the card's size.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
work="${WORK:-$HOME/obot-data/nano-image}"
[ $# -ge 1 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \?//'; exit 2; }
name="$1"; shift
login="$USER" key="$HOME/.ssh/id_ed25519.pub" wifi="" board=b01
while [ $# -gt 0 ]; do
    case "$1" in
        --login) login="$2"; shift 2 ;;
        --key) key="$2"; shift 2 ;;
        --wifi) wifi="$2"; shift 2 ;;
        --board) board="$2"; shift 2 ;;
        *) echo "make-image.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
case "$board" in
    a02) set_board="BOARD=jetson-nano REV=200" ;;
    b01) set_board="BOARD=jetson-nano REV=300" ;;
    2gb) set_board="BOARD=jetson-nano-2gb-devkit REV=" ;;
    *) echo "make-image.sh: --board is a02, b01 or 2gb" >&2; exit 2 ;;
esac
release=7.6
from="https://developer.nvidia.com/downloads/embedded/l4t/r32_release_v$release"
mkdir -p "$work/dl" "$work/provision"; chmod 700 "$work/provision"
fetch() { [ -s "$work/dl/$1" ] || { curl -L --fail -o "$work/dl/$1.part" "$from/$2" && mv "$work/dl/$1.part" "$work/dl/$1"; }; }
fetch bsp.tbz2 "t210/jetson-210_linux_r32.${release}_aarch64.tbz2"
fetch rootfs.tbz2 "t210/tegra_linux_sample-root-filesystem_r32.${release}_aarch64.tbz2"
fetch sources.tbz2 sources/t210/public_sources.tbz2
{ echo "NAME=$name"; echo "LOGIN=$login"; for s in $set_board; do echo "$s"; done; } > "$work/provision/settings"
cp "$key" "$work/provision/authorized_keys"
rm -f "$work/provision/wifi"; [ -z "$wifi" ] || install -m 600 "$wifi" "$work/provision/wifi"
# The root filesystem is made once and provisioned in place: for another robot it is made anew from the
# kernel on (the unpacking and the kernel build are kept).
if [ -e "$work/.done-provision" ]; then rm -f "$work"/.done-{rootfs,install-kernel,binaries,provision,image}; fi
cp "$here/in-container.sh" "$work/in-container.sh"
docker run --rm --privileged -v "$work:/work" -v /dev:/dev ubuntu:18.04 bash /work/in-container.sh
rm -f "$work/provision/wifi"
echo "$work/$name.img"
