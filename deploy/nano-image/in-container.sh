#!/bin/bash
# Runs in the Ubuntu 18.04 container that make-image.sh starts (see there). /work is the build folder,
# /work/dl has NVIDIA's three files, /work/provision what is particular to the robot. Each stage leaves a
# stamp and is skipped the next time.
set -euo pipefail
cd /work
L=/work/Linux_for_Tegra
K=/work/kernel/kernel-4.9
OUT=/work/kernel-out
export ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- DEBIAN_FRONTEND=noninteractive
export USER=root      # (flash.sh looks at this, and a container does not set it)
stage() { [ -e "/work/.done-$1" ] && return 1; echo "=== $1"; }
done_() { touch "/work/.done-$1"; }

if [ ! -e /usr/bin/aarch64-linux-gnu-gcc ] || [ ! -e /usr/bin/xmllint ]; then      # (the container is new each time)
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends build-essential bc lbzip2 bzip2 xz-utils python python3 \
        qemu-user-static binfmt-support gcc-aarch64-linux-gnu libssl-dev kmod cpio gdisk dosfstools e2fsprogs \
        libxml2-utils whois sudo udev rsync ca-certificates file device-tree-compiler xxd > /dev/null
fi

if stage sources; then
    rm -rf /work/kernel /work/hardware /work/src-tmp
    mkdir /work/src-tmp
    tar xf dl/sources.tbz2 -C /work/src-tmp Linux_for_Tegra/source/public/kernel_src.tbz2
    tar xf /work/src-tmp/Linux_for_Tegra/source/public/kernel_src.tbz2
    rm -rf /work/src-tmp
    done_ sources
fi

if stage rootfs; then
    rm -rf "$L"
    tar xpf dl/bsp.tbz2
    tar xpf dl/rootfs.tbz2 -C "$L/rootfs"
    done_ rootfs
fi

if stage rt-patch; then
    (cd "$K" && ./scripts/rt-patch.sh apply-patches)
    done_ rt-patch
fi

if stage kernel; then      # (run again after a failure, it goes on from where it was)
    cd "$K"
    mkdir -p "$OUT"
    [ -e "$OUT/.config" ] || make O="$OUT" tegra_defconfig > /dev/null
    make O="$OUT" -j"$(nproc)" Image dtbs modules > /work/kernel-build.log 2>&1 \
        || { grep -n -B3 "Error [0-9]*$" /work/kernel-build.log | grep -v " CC \| LD " | head -n 20; exit 1; }
    done_ kernel
fi
version="$(cat "$OUT/include/config/kernel.release")"
echo "kernel $version"

if stage install-kernel; then
    # As NVIDIA's instructions for a kernel of one's own: flash.sh takes Image and the device trees from
    # kernel/, and the modules go into the root filesystem.
    cp "$OUT/arch/arm64/boot/Image" "$L/kernel/Image"
    cp "$OUT"/arch/arm64/boot/dts/*.dtb "$L/kernel/dtb/"
    make -C "$K" O="$OUT" modules_install INSTALL_MOD_PATH="$L/rootfs" > /dev/null
    rm -f "$L/rootfs/lib/modules/$version/build" "$L/rootfs/lib/modules/$version/source"
    (cd "$L/rootfs" && tar --owner root --group root -cjf "$L/kernel/kernel_supplements.tbz2" lib/modules)
    done_ install-kernel
fi

if stage binaries; then
    cd "$L"
    ./apply_binaries.sh > /work/apply-binaries.log 2>&1 || { tail -n 30 /work/apply-binaries.log; exit 1; }
    done_ binaries
fi

if stage provision; then
    . /work/provision/settings      # NAME, LOGIN, REV, BOARD
    R="$L/rootfs"
    cd "$L/tools"
    # A password nobody knows: logging in is by ssh key, and sudo asks for none. (`sudo passwd LOGIN` sets one.)
    ./l4t_create_default_user.sh -u "$LOGIN" -p "$(head -c 24 /dev/urandom | base64)" -n "$NAME" --accept-license
    uid="$(grep "^$LOGIN:" "$R/etc/passwd" | cut -d: -f3)"; gid="$(grep "^$LOGIN:" "$R/etc/passwd" | cut -d: -f4)"
    install -d -m 700 -o "$uid" -g "$gid" "$R/home/$LOGIN/.ssh"
    install -m 600 -o "$uid" -g "$gid" /work/provision/authorized_keys "$R/home/$LOGIN/.ssh/authorized_keys"
    echo "$LOGIN ALL=(ALL) NOPASSWD:ALL" > "$R/etc/sudoers.d/90-$LOGIN"; chmod 440 "$R/etc/sudoers.d/90-$LOGIN"
    if [ -s /work/provision/wifi ]; then      # two lines: the network's name, and its key as 64 hex digits
        ssid="$(sed -n 1p /work/provision/wifi)"
        ( umask 077; cat > "$R/etc/NetworkManager/system-connections/$ssid" <<NM
[connection]
id=$ssid
type=wifi
autoconnect=true

[wifi]
mode=infrastructure
ssid=$ssid
powersave=2

[wifi-security]
key-mgmt=wpa-psk
psk=$(sed -n 2p /work/provision/wifi)

[ipv4]
method=auto

[ipv6]
method=auto
NM
        )
    fi
    # No desktop: the robot's programs want the memory. (`sudo systemctl set-default graphical.target` brings it back.)
    ln -sf /lib/systemd/system/multi-user.target "$R/etc/systemd/system/default.target"
    # NVIDIA's kernel packages are installed beside this kernel, and an upgrade of them would put theirs
    # back in /boot: held.
    for p in nvidia-l4t-kernel nvidia-l4t-kernel-dtbs nvidia-l4t-kernel-headers; do echo "$p hold"; done \
        | chroot "$R" dpkg --set-selections
    done_ provision
fi

if stage image; then
    . /work/provision/settings
    cd "$L/tools"
    rm -f "/work/$NAME.img"
    ./jetson-disk-image-creator.sh -o "/work/$NAME.img" -b "$BOARD" ${REV:+-r "$REV"} > /work/image.log 2>&1 \
        || { tail -n 30 /work/image.log; exit 1; }
    done_ image
fi
ls -la /work/*.img
