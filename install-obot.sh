#!/bin/bash

set -eo pipefail

tmp_dir=$(mktemp -d -t obot-XXXXXXXX)
arch=${arch:-$(uname -m)}
ubuntu_release=$(lsb_release -rs)
ubuntu_suffix=""
if [ $arch == "x86_64" ]; then
    if [ $ubuntu_release == "26.04" ]; then
        ubuntu_suffix="_ubuntu-26.04"
    elif [ $ubuntu_release == "24.04" ]; then
        ubuntu_suffix="_ubuntu-24.04"
    elif [ $ubuntu_release == "20.04" ]; then
        ubuntu_suffix="_ubuntu-20.04"
    fi
fi

usb_rt_version=0.8.1

# motor-realtime has packages for 32 bit arm up to release 0.19
if [ $arch == "armv6l" ] || [ $arch == "armv7l" ]; then
    if [ "${release:-develop}" == "develop" ] || [ "$release" == "main" ]; then
        echo "motor-realtime has no packages for ${arch} after release 0.19, installing that"
        release=0.19
    fi
fi

echo "install release: ${release:=develop}"
# L4T 32 (a Jetson Nano: ubuntu 18.04 on linux 4.9) has its own motor-realtime package,
# from release 0.19 on
if [ $arch == "aarch64" ] && [ $ubuntu_release == "18.04" ] && [ -f /etc/nv_tegra_release ] && \
   [ "$(printf '%s\n' 0.19 "$release" | sort -V | head -1)" == "0.19" ]; then
    ubuntu_suffix="_jetson-nano"
fi
# the newest build of a motor-realtime branch is in its release <branch>-latest
motor_realtime_release=$release
if [ $release == "develop" ] || [ $release == "main" ]; then
    motor_realtime_release=${release}-latest
fi
system_installs=()
if [ ! -z $1 ] && [ $1 == "--no-driver" ]; then
    echo "not installing usb rt driver"
else
    driver_deps=dkms
    if [ ! "$(modinfo usb_rt 2> /dev/null)" ] || [ $(modinfo -F version usb_rt) != "${usb_rt_version}" ]; then
        system_installs+=(https://github.com/unhuman-io/usb_rt_driver/releases/download/${usb_rt_version}/usb_rt_driver-${usb_rt_version}-${arch}.deb)
    fi
fi

installs=(
    https://github.com/unhuman-io/motor-realtime/releases/download/${motor_realtime_release}/motor-realtime-${arch}${ubuntu_suffix}.deb
)

apt_deps=(libudev1 dfu-util wget libcap2-bin $driver_deps)
apt_installs=()
for dep in ${apt_deps[@]}; do
    # not dpkg -l: it also succeeds for a package that was removed or is only known
    if [ "$(dpkg-query -W -f='${db:Status-Status}' $dep 2> /dev/null)" != "installed" ]; then
        apt_installs+=($dep)
    fi
done
if [ ${#apt_installs[@]} -ne 0 ]; then
    echo "apt installing " ${apt_installs[@]}
    sudo apt install -y ${apt_installs[@]}
fi

mkdir -p $tmp_dir
pushd $tmp_dir

curl https://raw.githubusercontent.com/unhuman-io/obot/main/update-obot.sh > update-obot.sh
chmod +x update-obot.sh
sudo cp update-obot.sh /usr/bin/update-obot

for install in ${system_installs[@]}; do
    wget $install
    sudo dpkg -i $(basename $install)
done

for install in ${installs[@]}; do
    wget $install
    sudo dpkg -i $(basename $install)
done



# todo make package for motor_gui
if [ $arch == "x86_64" ]; then
    if [[ ! -v motor_gui_version ]]; then
        case $release in
        0.14) motor_gui_version=v0.4;;
        0.15) motor_gui_version=v0.5;;
        0.16) motor_gui_version=v0.6;;
        0.18) motor_gui_version=v0.7;;
        develop)
            # the develop gui is built in a ubuntu:24.04 container (python 3.12,
            # glibc 2.38), so it cannot load on older releases
            if [ $ubuntu_release == "22.04" ] || [ $ubuntu_release == "20.04" ]; then
                printf "\nmotor_gui develop targets ubuntu 24.04+, using main on ${ubuntu_release}\n"
                motor_gui_version=main
            else
                motor_gui_version=develop
            fi;;
        *)    motor_gui_version=main;;
        esac
    fi

    printf "\nInstalling motor_gui (${motor_gui_version}) to /usr/bin\n"
    wget https://github.com/unhuman-io/obot-demo-gui/releases/download/${motor_gui_version}/dist.zip
    unzip dist.zip > /dev/null
    rm dist.zip
    chmod +x dist/motor_gui/motor_gui
    sudo rm -rf /usr/bin/motor_gui_lib
    sudo mv dist/motor_gui /usr/bin/motor_gui_lib
    sudo mv /usr/bin/motor_gui_lib/motor_gui /usr/bin/motor_gui_lib/motor_gui_bin
    # the files come out of the zip owned by whoever runs this script, with the modes
    # stored in the zip
    sudo chown -R root:root /usr/bin/motor_gui_lib
    sudo chmod -R go-w /usr/bin/motor_gui_lib
    sudo rm -f /usr/bin/motor_gui # was a link into motor_gui_lib in earlier installs
    if [ -f /usr/bin/motor_gui_lib/motor_gui_launcher ]; then
        # eth l2 motors need raw sockets (cap_net_raw). The capability cannot go on
        # motor_gui_bin itself: a program with file capabilities ignores
        # LD_LIBRARY_PATH and pyinstaller then does not find its bundled libraries.
        # The launcher holds it instead and starts motor_gui_bin with it.
        sudo install -o root -g root -m 755 /usr/bin/motor_gui_lib/motor_gui_launcher /usr/bin/motor_gui
        sudo setcap cap_net_raw+ep /usr/bin/motor_gui || \
            printf "could not set cap_net_raw on motor_gui, eth l2 motors will need sudo\n"
    else
        # motor_gui builds without the launcher: eth l2 motors need sudo
        sudo tee /usr/bin/motor_gui <<- 'EOF'
		#!/bin/bash
		exec /usr/bin/motor_gui_lib/motor_gui_bin "$@"
		EOF
        sudo chmod +x /usr/bin/motor_gui
    fi
    # motor_gui bundles its own motor module and libs; if they are older than the
    # motor-realtime installed above the gui fails with a messages version
    # mismatch. Overlay the system copies (same python abi only) to keep them in step.
    gui_motor_module=$(ls /usr/bin/motor_gui_lib/_internal/motor.cpython-*-${arch}-linux-gnu.so 2>/dev/null | head -1)
    sys_motor_module=$(ls /usr/share/motor-realtime/motor.cpython-*-${arch}-linux-gnu.so 2>/dev/null | head -1)
    if [ -n "$gui_motor_module" ] && [ -n "$sys_motor_module" ] && \
       [ "$(basename $gui_motor_module)" == "$(basename $sys_motor_module)" ]; then
        printf "syncing motor_gui bundled motor-realtime with the system one\n"
        sudo cp -f $sys_motor_module $gui_motor_module
        for lib in libmotor_manager.so libobot-protocol.so; do
            if [ -f /usr/lib/$lib ] && [ -f /usr/bin/motor_gui_lib/_internal/$lib ]; then
                sudo cp -f /usr/lib/$lib /usr/bin/motor_gui_lib/_internal/$lib
            fi
        done
    else
        printf "not syncing motor_gui bundled motor-realtime (python abi differs)\n"
    fi

    sudo rm -f /etc/ld.so.conf.d/motor_gui.conf # this was a bad item, delete it for a while

    # tab completion, in the motor_gui builds that have it
    if [ -f /usr/bin/motor_gui_lib/motor_gui_completion.bash ] && [ -d /etc/bash_completion.d ]; then
        sudo install -o root -g root -m 644 /usr/bin/motor_gui_lib/motor_gui_completion.bash /etc/bash_completion.d/
    fi
    if [ -f /usr/bin/motor_gui_lib/motor_gui_completion.zsh ]; then
        sudo install -D -o root -g root -m 644 /usr/bin/motor_gui_lib/motor_gui_completion.zsh /usr/share/zsh/vendor-completions/_motor_gui
    fi
    if [ -f /usr/bin/motor_gui_lib/motor_gui_completion.fish ]; then
        sudo install -D -o root -g root -m 644 /usr/bin/motor_gui_lib/motor_gui_completion.fish /usr/share/fish/vendor_completions.d/motor_gui.fish
    fi

    # no crash dialog from ubuntu (apport) when motor_gui ends on a python error
    for list in /etc/apport/report-ignore /etc/apport/blacklist.d; do
        if [ -d $list ]; then
            echo /usr/bin/motor_gui_lib/motor_gui_bin | sudo tee $list/motor_gui > /dev/null
            break
        fi
    done
fi

if [ "${PYSTUBGEN}" == "1" ]; then
echo "GENERATING STUBGEN FOR MOTOR REALTIME"
export PATH=$PATH:/usr/share/motor-realtime:/usr/share/
export PYTHONPATH=$PYTHONPATH:/usr/share/motor-realtime:/usr/share/
sudo apt-get update
sudo apt-get install python3 python3-pip -y
sudo pip install pybind11-stubgen
pybind11-stubgen motor -o /tmp/motor-realtime/ --enum-class-locations ModeDesired:motor --enum-class-locations StepperMode:motor
sudo cp /tmp/motor-realtime/motor.pyi /usr/share/motor-realtime/motor.pyi
fi

popd
rm -rf $tmp_dir
