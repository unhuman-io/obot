#!/bin/bash
set -eo pipefail

# ./add_obot_rootfs.sh $(cat $HOME/jetson_nano/module_headers/kernel/kernel-4.9/include/config/kernel.release)

echo "********************** Adding obot stuff ****************************"

if [[ -z $branch ]]; then
    branch=main
fi
echo "repo branch $branch"

cd rootfs
sudo cp /usr/bin/qemu-aarch64-static usr/bin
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
curl https://raw.githubusercontent.com/unhuman-io/obot/main/install-obot.sh > install-obot.sh
chmod +x install-obot.sh
# The usb_rt driver package builds its module with dkms for the running kernel, and
# reloads udev. In here the running kernel is the one of the build machine and there is
# no udev: stand-ins that name the kernel of the image, for the time of the install.
printf '#!/bin/sh\n[ "\$1" = "-r" ] && echo ${1} || exec /bin/uname "\$@"\n' > /usr/local/sbin/uname
printf '#!/bin/sh\n[ \$# -eq 0 ] && exec /sbin/depmod ${1} || exec /sbin/depmod "\$@"\n' > /usr/local/sbin/depmod
printf '#!/bin/sh\nexit 0\n' > /usr/local/sbin/udevadm
chmod +x /usr/local/sbin/uname /usr/local/sbin/depmod /usr/local/sbin/udevadm
./install-obot.sh
rm /usr/local/sbin/uname /usr/local/sbin/depmod /usr/local/sbin/udevadm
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