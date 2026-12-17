#!/bin/sh
# Runs on the robot as root (deploy.sh copies the bundle to /tmp/obot and calls this).
# Safe to run again: every step leaves the same result.
#   OBOT_CPU      CPU for the control thread, -1 for none
#   OBOT_ARGS     extra obot-rtd arguments, e.g. --sim
#   OBOT_ISOLATE  1: reserve OBOT_CPU on the kernel command line (takes effect after a reboot)
#   OBOT_FORCE_CONFIG  1: replace an existing /etc/obot/robot.toml
#   OBOT_TOOLS    1: install the Python tools and the operator page service
#   OBOT_GPU      1: install TensorRT, and fetch the segmentation network and make it ready
#   OBOT_VOICE    1: install what obot voice needs and its service (kept on later deployments)
#   OBOT_OLED     1: install the service for the small display (obot oled; kept on later deployments)
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
user="${SUDO_USER:?run with sudo from the login user}"
home="$(getent passwd "$user" | cut -d: -f6)"
cpu="${OBOT_CPU:--1}"

echo "== programs"
install -d /usr/local/bin /etc/obot
systemctl stop obot-rtd 2>/dev/null || true
rm -f /dev/shm/obot*.lock   # lock files that earlier versions of the daemon left behind
install -m 0755 "$here"/bin/* /usr/local/bin/
rm -rf /etc/obot/description && cp -r "$here/description" /etc/obot/description
if [ ! -e /etc/obot/robot.toml ] || [ "${OBOT_FORCE_CONFIG:-0}" = 1 ]; then
    [ -e /etc/obot/robot.toml ] && cp /etc/obot/robot.toml /etc/obot/robot.toml.previous
    install -m 0644 "$here/robot.toml" /etc/obot/robot.toml
elif ! cmp -s "$here/robot.toml" /etc/obot/robot.toml; then
    install -m 0644 "$here/robot.toml" /etc/obot/robot.toml.new
    echo "kept the existing /etc/obot/robot.toml; the deployed one is robot.toml.new (--force-config replaces)"
fi
printf 'OBOT_RT_CPU=%s\nOBOT_RTD_ARGS=%s\n' "$cpu" "${OBOT_ARGS:-}" > /etc/default/obot-rtd
obot-rtd --check --config /etc/obot/robot.toml

# obot-segd, the network on the GPU: built here, because it needs TensorRT as NVIDIA installs
# it on this robot. A robot without TensorRT goes without (--gpu installs it).
# libnvinfer7 links against libnvrtc but its package does not say so (the nvidia-jetpack
# meta-package brings it in): a robot without the whole of JetPack needs cuda-nvrtc named.
if [ "${OBOT_GPU:-0}" = 1 ] && { [ ! -e /usr/include/aarch64-linux-gnu/NvInfer.h ] ||
        ! dpkg -s cuda-nvrtc-10-2 >/dev/null 2>&1; }; then
    echo "== TensorRT (NVIDIA's packages for this release; 3.8 GB)"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libnvinfer-dev \
        libnvonnxparsers-dev libnvparsers-dev libnvinfer-plugin-dev cuda-cudart-dev-10-2 \
        cuda-nvrtc-10-2 >/dev/null
fi
# A failure here is reported at the end: obot-rtd is stopped at this point and must still
# be started again.
gpu_failed=0
if [ -e /usr/include/aarch64-linux-gnu/NvInfer.h ] && [ -d "$here/gpu" ]; then
    echo "== obot-segd"
    sum="$(cat "$here"/gpu/* | sha256sum | cut -d' ' -f1)"
    if [ ! -x /usr/local/bin/obot-segd ] || [ "$(cat /usr/local/share/obot-segd.sum 2>/dev/null)" != "$sum" ]; then
        if sh "$here/gpu/build.sh" /usr/local/bin/obot-segd.new; then
            mv /usr/local/bin/obot-segd.new /usr/local/bin/obot-segd
            mkdir -p /usr/local/share && echo "$sum" > /usr/local/share/obot-segd.sum
        else
            rm -f /usr/local/bin/obot-segd.new
            gpu_failed=1
        fi
    fi
    if [ "$gpu_failed" = 0 ] && [ "${OBOT_GPU:-0}" = 1 ]; then
        sh "$here/fetch-segmentation.sh" >/dev/null || gpu_failed=1
    fi
fi

getent group obot >/dev/null || groupadd --system obot
id obot >/dev/null 2>&1 || useradd --system --no-create-home --gid obot --shell /usr/sbin/nologin obot
usermod -aG obot "$user"
install -m 0644 "$here/obot-rtd.service" /etc/systemd/system/obot-rtd.service

# obot voice: asked for now, or installed by an earlier deployment.
voice=0 voice_failed=0 oled=0
if [ "${OBOT_TOOLS:-1}" = 1 ] && { [ "${OBOT_VOICE:-0}" = 1 ] || [ -d /var/lib/obot/voice ]; }; then
    voice=1
    echo "== voice"
    sh "$here/fetch-voice.sh" >/dev/null || voice_failed=1
fi
extras="ui,log"
[ "$voice" = 1 ] && extras="ui,log,voice"

if [ "${OBOT_TOOLS:-1}" = 1 ]; then
    echo "== python tools"
    # uv's installer and the checks use curl, which a new L4T system does not have.
    command -v curl > /dev/null || {
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends curl > /dev/null
    }
    # The OS's own Python may be too old (3.6 on L4T R32); uv brings one.
    sudo -u "$user" -H OBOT_EXTRAS="$extras" \
        OBOT_MOTOR_WHEELS="${OBOT_MOTOR_WHEELS:-https://github.com/unhuman-io/motor-realtime/releases/expanded_assets/develop}" sh -c '
        set -e
        [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
        [ -x "$HOME/obot-venv/bin/python" ] || "$HOME/.local/bin/uv" venv -q --python 3.12 "$HOME/obot-venv"
        install="$HOME/.local/bin/uv pip install -q -p $HOME/obot-venv --reinstall-package obot '"$here"'/python[$OBOT_EXTRAS]"
        # A robot without internet access can still be updated from what uv has cached.
        # If neither works the environment itself may be damaged (an install cut short by
        # a power loss leaves empty files): build it again once.
        $install 2>/dev/null || $install --offline 2>/dev/null || {
            echo "python environment unusable, creating it again" >&2
            rm -rf "$HOME/obot-venv"
            "$HOME/.local/bin/uv" venv -q --python 3.12 "$HOME/obot-venv"
            $install || $install --offline
        }
        # import motor: the Python module of motor-realtime, for talking to the motor drivers
        # directly (not while obot-rtd commands them). From the wheels which the CI of that
        # project adds to its release, and from nowhere else (--no-index: on PyPI the name
        # is not ours). No apostrophes in here: this is inside a quoted sh -c.
        # Never a reason to fail: without internet access, or with no wheel there for this
        # Python, the environment stays as it is.
        if "$HOME/.local/bin/uv" pip install -q -p "$HOME/obot-venv" --no-index --upgrade \
                --find-links "$OBOT_MOTOR_WHEELS" motor-realtime 2>/dev/null; then
            echo "motor module: $("$HOME/obot-venv/bin/python" -c "import motor; print(motor.version())" 2>&1 | tail -n 1)"
        else
            "$HOME/obot-venv/bin/python" -c "import motor" 2>/dev/null \
                && echo "motor module: kept as installed (no newer wheel reached)" \
                || echo "motor module: not installed (no wheel reached at $OBOT_MOTOR_WHEELS)"
        fi
    '
    ln -sf "$home/obot-venv/bin/obot" /usr/local/bin/obot   # (so that `obot services` needs no path)
    sed "s|OBOT_USER|$user|g; s|/home/$user|$home|g" "$here/obot-ui.service" > /etc/systemd/system/obot-ui.service
    if [ "$voice" = 1 ]; then
        sed "s|OBOT_USER|$user|g; s|/home/$user|$home|g" "$here/obot-voice.service" \
            > /etc/systemd/system/obot-voice.service
    fi
    # obot oled: asked for now, or installed by an earlier deployment.
    if [ "${OBOT_OLED:-0}" = 1 ] || [ -e /etc/systemd/system/obot-oled.service ]; then
        oled=1
        sed "s|OBOT_USER|$user|g; s|/home/$user|$home|g" "$here/obot-oled.service" \
            > /etc/systemd/system/obot-oled.service
    fi
fi

reboot_needed=0
if [ "${OBOT_ISOLATE:-0}" = 1 ] && [ "$cpu" -ge 0 ]; then
    echo "== kernel command line"
    conf=/boot/extlinux/extlinux.conf
    want="isolcpus=$cpu nohz_full=$cpu rcu_nocbs=$cpu"
    if [ ! -f "$conf" ]; then
        echo "no $conf: add '$want' to the kernel command line by hand" >&2
    elif ! grep -q "isolcpus=$cpu " "$conf" && ! grep -q "isolcpus=$cpu\$" "$conf"; then
        [ -e "$conf.before-obot" ] || cp "$conf" "$conf.before-obot"
        # Drop any earlier isolation arguments, then add ours to every active APPEND line.
        sed -i -E '/^[[:space:]]*APPEND/ { s/ (isolcpus|nohz_full|rcu_nocbs)=[^ ]*//g; s/[[:space:]]*$/ '"$want"'/ }' "$conf"
        echo "set: $want (original kept as $conf.before-obot)"
    fi
    grep -q "isolcpus=$cpu" /proc/cmdline || reboot_needed=1
fi

install -m 0755 "$here/firmware-update.sh" /usr/local/bin/obot-firmware-update
if [ -s "$here/firmware/manifest" ]; then
    echo "== motor board firmware"
    # obot-rtd is stopped at this point, so nothing else is talking to the boards.
    # A board that could not be loaded is reported at the end; the services still start.
    while read -r board package; do
        sh "$here/firmware-update.sh" "$board" "$here/firmware/$package" || touch "$here/firmware/failed"
    done < "$here/firmware/manifest"
fi

# Everything installed above is on the disk before anything is started: a robot that loses
# power right after an install otherwise comes back with empty programs (seen on a Nano).
sync
systemctl daemon-reload
systemctl enable -q obot-rtd
systemctl restart obot-rtd
if [ "${OBOT_TOOLS:-1}" = 1 ]; then
    systemctl enable -q obot-ui
    systemctl restart obot-ui
    if [ "$voice" = 1 ]; then
        systemctl enable -q obot-voice
        systemctl restart obot-voice
    fi
    if [ "$oled" = 1 ]; then
        systemctl enable -q obot-oled
        systemctl restart obot-oled
    fi
fi
[ "$reboot_needed" = 1 ] && echo "REBOOT NEEDED for the CPU isolation to take effect"
status=0
if [ -e "$here/firmware/failed" ]; then
    echo "FIRMWARE: at least one motor board could not be loaded (see above)" >&2
    status=1
fi
if [ "$voice_failed" = 1 ]; then
    echo "VOICE: what obot voice needs could not be fetched (see above); the rest is installed" >&2
    status=1
fi
if [ "$gpu_failed" = 1 ]; then
    echo "OBOT-SEGD: could not be built or its network made ready (see above); the rest is installed" >&2
    status=1
fi
exit $status
