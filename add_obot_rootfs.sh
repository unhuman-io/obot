#!/bin/bash
set -eo pipefail

# ./add_obot_rootfs.sh $(cat $HOME/jetson_nano/module_headers/kernel/kernel-4.9/include/config/kernel.release)

echo "********************** Adding obot stuff ****************************"

if [[ -z $branch ]]; then
    branch=main
fi
echo "repo branch $branch"

script_dir=$(cd ${BASH_SOURCE%/*} && pwd)
cd rootfs
sudo cp /usr/bin/qemu-aarch64-static usr/bin
# the install-obot.sh of this checkout, not the one of main
sudo cp ${script_dir}/install-obot.sh .
sudo cp --remove-destination -L /etc/resolv.conf etc/
sudo systemd-nspawn -D . -M tmpjetson --resolv-conf off --pipe /bin/bash << EOF
set -eo pipefail
apt update || true           # note some nvidia does not have a release file error
apt remove -y blueman || true
apt upgrade -y || true
apt install -y curl || true  # note some blueman error
cd /usr/src/linux-headers-${1}/kernel-4.9
make scripts -j`nproc`   # fix scripts that were not compiled correctly
add-apt-repository universe
add-apt-repository multiverse
add-apt-repository restricted
apt update || true
# The usb_rt driver package reloads udev and the module, and runs depmod and dkms for the
# running kernel. In here there is no udev and the running kernel is the one of the build
# machine: stand-ins for the time of the install, then the module is built for the
# image's kernel.
printf '#!/bin/sh\n[ \$# -eq 0 ] && exec /sbin/depmod ${1} || exec /sbin/depmod "\$@"\n' > /usr/local/sbin/depmod
printf '#!/bin/sh\nexit 0\n' > /usr/local/sbin/udevadm
printf '#!/bin/sh\nexit 0\n' > /usr/local/sbin/modprobe
chmod +x /usr/local/sbin/depmod /usr/local/sbin/udevadm /usr/local/sbin/modprobe
/install-obot.sh
rm /usr/local/sbin/depmod /usr/local/sbin/udevadm /usr/local/sbin/modprobe /install-obot.sh
dkms install usb_rt/\$(dpkg-query -W usb_rt_driver | cut -f2) -k ${1}
dkms status
dpkg -s usb_rt_driver motor-realtime | grep -E "^(Package|Status|Version)"
# obot source
cd /usr/local/src
sh -c 'curl https://storage.googleapis.com/git-repo-downloads/repo > repo'
chmod a+rx repo
git config --global user.name "Root"
git config --global user.email "root@root.com"
git config --global color.ui true
./repo init -b main -u https://github.com/unhuman-io/obot-manifest
./repo sync
EOF
sudo rm usr/bin/qemu-aarch64-static
sudo rm etc/resolv.conf