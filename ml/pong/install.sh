#!/bin/bash
# Runs on the rig as root, from the folder it stays in: the CAN adapter's driver (if the kernel
# does not have it) and the pong service at every start. It does not start the service now.
#
#   install.sh [KVASER_USB.KO]        install.sh --remove
set -eu
here="$(dirname "$(readlink -f "$0")")"; extra="/lib/modules/$(uname -r)/extra"
link=/etc/systemd/network/10-pong-kvaser.link load=/etc/modules-load.d/pong-kvaser.conf unit=/etc/systemd/system/pong.service
if [ "${1:-}" = --remove ]; then
    systemctl disable --now pong || true
    rm -f $unit $load $link "$extra/kvaser_usb.ko"
    depmod; systemctl daemon-reload
    exit
fi
if [ "${1:-}" ]; then
    grep -aq "vermagic=$(uname -r) " "$1" || { echo "$1 is for another kernel" >&2; exit 1; }
    mkdir -p "$extra"; cp "$1" "$extra/kvaser_usb.ko"; depmod
fi
echo kvaser_usb > $load
# Its own name: as can2 the robot's daemon would take it for the base's bus.
mkdir -p /etc/systemd/network; printf '[Match]\nDriver=kvaser_usb\n\n[Link]\nName=kvaser0\n' > $link
sed "s|PONG_DIR|$here|" "$here/pong.service" > $unit
systemctl daemon-reload
systemctl enable pong
