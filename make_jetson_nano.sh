#!/bin/bash
set -eo pipefail

# Runs on ubuntu 22.04 (needs qemu-user-static), as the workflow make_jetson.yml does.

# R32.7.6 is the last release of L4T 32, the last that has the Jetson Nano
version=R32.7.6
release=7.6
toolchain=gcc-linaro-7.3.1-2018.05-x86_64_aarch64-linux-gnu

pushd ${BASH_SOURCE%/*}/
script_dir=`pwd`
export branch=`git branch --show-current`
popd
build_dir=${build_dir:-$HOME/jetson_nano}
l4t_dir=${build_dir}/Linux_for_Tegra

sudo apt-get update 
sudo apt-get install -y libncurses-dev wget zip
sudo apt-get install -y build-essential bc 
sudo apt-get install -y lbzip2
sudo apt-get install -y qemu-user-static systemd-container
sudo apt-get install -y libxml2-utils   # the disk image tool of nvidia

# keep sudo alive
while true; do
  sleep 300
  sudo -n true
  kill -0 "$$" 2>/dev/null || exit
done &

# Create build folder. The downloads are listed at
# https://developer.nvidia.com/embedded/linux-tegra-r3276
sudo rm -rf ${build_dir}
mkdir ${build_dir}
cd ${build_dir}
nvidia=https://developer.download.nvidia.com/embedded/L4T/r32_Release_v${release}
wget -nv ${nvidia}/T210/Tegra_Linux_Sample-Root-Filesystem_${version}_aarch64.tbz2
wget -nv ${nvidia}/T210/Tegra210_Linux_${version}_aarch64.tbz2
wget -nv ${nvidia}/sources/T210/public_sources.tbz2
# the compiler that nvidia names for this kernel, linaro no longer has it for download
wget -nv -O ${toolchain}.tar.xz https://developer.nvidia.com/embedded/dlc/l4t-gcc-7-3-1-toolchain-64-bit

sudo tar xpf Tegra210_Linux_${version}_aarch64.tbz2 
cd ${l4t_dir}/rootfs/ 
sudo tar xpf ../../Tegra_Linux_Sample-Root-Filesystem_${version}_aarch64.tbz2 
cd ${build_dir} 
tar -xf ${toolchain}.tar.xz
sudo tar -xjf public_sources.tbz2
tar -xjf Linux_for_Tegra/source/public/kernel_src.tbz2

cd kernel/kernel-4.9/ 
./scripts/rt-patch.sh apply-patches 
#some sort of bug
sed -i 's/YYLTYPE yylloc;//' scripts/dtc/dtc-lexer.lex.c_shipped
#make v4.3: https://forums.developer.nvidia.com/t/failed-to-make-l4t-kernel-dts/116399/7
sed -i 's/the-space :=/E =/' scripts/Kbuild.include 
sed -i 's/the-space += /the-space = $E $E/' scripts/Kbuild.include


# Compile kernel
TEGRA_KERNEL_OUT=jetson_nano_kernel 
mkdir $TEGRA_KERNEL_OUT 
export CROSS_COMPILE=${build_dir}/${toolchain}/bin/aarch64-linux-gnu-
make ARCH=arm64 O=$TEGRA_KERNEL_OUT tegra_defconfig
make ARCH=arm64 O=$TEGRA_KERNEL_OUT -j`nproc`

# Copy results
sudo cp jetson_nano_kernel/arch/arm64/boot/Image ${l4t_dir}/kernel/Image 
sudo cp -r jetson_nano_kernel/arch/arm64/boot/dts/* ${l4t_dir}/kernel/dtb/ 
sudo make ARCH=arm64 O=$TEGRA_KERNEL_OUT modules_install INSTALL_MOD_PATH=${l4t_dir}/rootfs/ 

# lib modules has links to the original source
cd ${build_dir}
mkdir module_headers

cd ${build_dir}/module_headers
tar -xjf ${l4t_dir}/source/public/kernel_src.tbz2

cd ${build_dir}/module_headers/kernel/kernel-4.9
cp ${build_dir}/kernel/kernel-4.9/${TEGRA_KERNEL_OUT}/.config .
cp ${build_dir}/kernel/kernel-4.9/${TEGRA_KERNEL_OUT}/Module.symvers .

${build_dir}/module_headers/kernel/kernel-4.9/scripts/rt-patch.sh apply-patches
make ARCH=arm64 modules_prepare

kernel_ver=$(cat ${build_dir}/module_headers/kernel/kernel-4.9/include/config/kernel.release)

sudo cp -r .. ${l4t_dir}/rootfs/usr/src/linux-headers-${kernel_ver}
cd ${l4t_dir}/rootfs/lib/modules/${kernel_ver}
sudo rm build
sudo ln -s /usr/src/linux-headers-${kernel_ver}/kernel-4.9 build
sudo rm source
sudo ln -s /usr/src/linux-headers-${kernel_ver}/kernel-4.9 source

cd ${l4t_dir}/rootfs/ 
sudo tar --owner root --group root -cjf kernel_supplements.tbz2 lib/modules 
sudo mv kernel_supplements.tbz2  ../kernel/ 
sudo tar --owner root --group root -cjf kernel_headers.tbz2 usr/src
sudo mv kernel_headers.tbz2  ../kernel/ 

# Apply binaries
cd ${l4t_dir}
sudo ./apply_binaries.sh
# todo add_obot_rootfs seems to be failing due to apt sources
${script_dir}/add_obot_rootfs.sh ${kernel_ver}

# Generate Jetson Nano image
cd ${l4t_dir}/tools
sudo ./jetson-disk-image-creator.sh -o jetson_nano_2gb.img -b jetson-nano-2gb-devkit
zip -qdgds 1g jetson_nano_2gb.zip jetson_nano_2gb.img
rm jetson_nano_2gb.img
sudo ./jetson-disk-image-creator.sh -o jetson_nano_4gb.img -b jetson-nano -r 300
zip -qdgds 1g jetson_nano_4gb.zip jetson_nano_4gb.img
rm jetson_nano_4gb.img
sudo ./jetson-disk-image-creator.sh -o jetson_nano_4agb.img -b jetson-nano -r 200
zip -qdgds 1g jetson_nano_4agb.zip jetson_nano_4agb.img
rm jetson_nano_4agb.img