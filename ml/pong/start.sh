#!/bin/bash
# Runs on the rig: the CAN interface, the drive's current limit, its electrical zero, then
# the pong daemon in the foreground. Ctrl-C (or SIGTERM) leaves the motor open.
#
#   start.sh [OBOT_RTD [CONFIG]]
set -eu
rtd="${1:-obot-rtd}"; config="${2:-/etc/obot/pong.toml}"; amps=1.5
. "$(dirname "$(readlink -f "$0")")/rig.sh"; can=$CAN
ask() { motor_util -f $can --no-list --set-api "$1" | tail -1; }
lock() { motor_util -f $can --no-list set --mode "$1" --current "$2" > /dev/null; }

if [ "$(basename "$(readlink -f /sys/class/net/$can/device/driver)")" = ctucanfd_pci ]; then
    # The M.2 CAN FD card (os/README.md): its core runs from 80 MHz where the driver says 100,
    # so 5/4 of each rate is asked for, sampled at 0.75 and 0.7 as its own setup does.
    timing="bitrate 1250000 sample-point 0.75 sjw 20 dbitrate 10000000 dsample-point 0.7 dsjw 3"
    is="dbitrate 10000000 dsample-point 0.700"
else
    # Sending at 8 Mbit/s reaches this board only with the data sample point at 0.6 or earlier
    # (a Kvaser U100, a PCAN-USB FD).
    timing="bitrate 1000000 sample-point 0.7 sjw 10 dbitrate 8000000 dsample-point 0.5 dsjw 2"
    is="dbitrate 8000000 dsample-point 0.500"
fi
if ! ip -d link show $can | grep -q "UP.*" || ! ip -d link show $can | grep -q "$is"; then
    ip link set $can down
    ip link set $can type can $timing fd on restart-ms 100
    ip link set $can txqueuelen 100 up
    sleep 0.3
fi
ask "max=$amps" > /dev/null
if [ "$(ask electrical_zero_pos)" = 0 ]; then
    # The drive does not know its electrical zero after a power-up: hold one phase and let it look.
    echo "phase lock"
    trap 'lock open 0' EXIT
    for a in 0.3 0.6 0.9 1.2 1.5 1.5 1.5; do lock phase_lock $a; sleep 0.3; done
    lock open 0
    trap - EXIT
    [ "$(ask electrical_zero_pos)" != 0 ] || { echo "phase lock failed" >&2; exit 1; }
fi
exec "$rtd" --config "$config"
