#!/bin/bash
# Play pong on the rig: starts the motor's daemon, plays, and stops both. Ctrl-C ends it early.
#
#   pong.sh [POLICY [SECONDS [RECORDING]]]     POLICY: net (default) or track
#   pong.sh serve [POLICY]      until stopped: a page on port 8081, whose Enable button starts the play and
#                               whose Disable and Stop buttons end it
cd "$(dirname "$(readlink -f "$0")")" || exit 1
. ./rig.sh
serve=; [ "${1:-}" = serve ] && { serve=1; shift; }
export PYTHONPATH="$PWD/python:$PWD/site"
policy="${1:-net}"; seconds="${2:-120}"; record="${3:+--record rec/$3}"
if ! ip link show $CAN > /dev/null 2>&1; then
    echo "no $CAN: is the adapter plugged in, and its driver loaded?" >&2
    exit 1
fi
if pgrep -f "obot-rtd --config pong.toml" > /dev/null; then echo "pong is already running" >&2; exit 1; fi
sleep 3      # the display leaves the last game, and takes the paddle's place now as the middle
setsid ./start.sh ./obot-rtd pong.toml > rtd.log 2>&1 < /dev/null &
trap 'pkill -TERM -f "obot-rtd --config pong.toml"' EXIT
trap : INT TERM HUP     # the player gets it too and stops by itself; then the daemon is stopped
for _ in $(seq 60); do grep -q "mode idle" rtd.log && break; sleep 0.25; done
grep -q "mode idle" rtd.log || { echo "the daemon did not start:" >&2; tail -5 rtd.log >&2; exit 1; }
if [ "$serve" ]; then
    $PYTHON page.py --port 8081 > page.log 2>&1 &
    page=$!
    trap 'kill $page; pkill -TERM -f "obot-rtd --config pong.toml"' EXIT
    echo "$policy is ready: press Enable on port 8081 of this computer"
    $PYTHON play.py "$policy" --serve
    exit
fi
echo "playing $policy for $seconds s"
$PYTHON play.py "$policy" --seconds "$seconds" $record
