# The rig's settings. rig.env, written by deploy.sh, has what differs on this rig: another CAN
# interface than the Kvaser adapter's (CAN=m2can0 for the first port of the M.2 CAN FD card),
# another exposure, focus or picture size for its webcam (PONG_EXPOSURE, PONG_FOCUS, PONG_CAMERA: play.py).
CAN=kvaser0
[ ! -f "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/rig.env" ] || . "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/rig.env"
[ -z "${PONG_EXPOSURE:-}" ] || export PONG_EXPOSURE
[ -z "${PONG_CAMERA:-}" ] || export PONG_CAMERA
[ -z "${PONG_FOCUS:-}" ] || export PONG_FOCUS
PYTHON=python3
export PATH="$PATH:$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"     # motor_util is there
