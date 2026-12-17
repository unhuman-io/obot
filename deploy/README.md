# Running on an existing OS

For a robot that keeps its own Linux (for example the v1 robot's Jetson Nano with L4T R32)
instead of the image built in `os/`. CI packages these files with statically linked
programs as the artifact `obot-rt-aarch64-static`.

## From a development machine, over ssh

```sh
sudo apt install cmake ninja-build g++-aarch64-linux-gnu
deploy/deploy.sh --cpu 3 --isolate --reboot user@robot config/obot1.toml
deploy/deploy.sh --cpu 3 --isolate --reboot --sim --force-config user@spare config/obot1.toml
deploy/deploy.sh --jump user@gateway --sim user@behind-it config/obot1.toml
deploy/deploy.sh --verify-only --cpu 3 --isolate user@robot config/obot1.toml
```

One command builds statically linked programs, installs them with the robot description,
the Python tools and both services (`obot-rtd`, `obot-ui`), and then runs the checks in
`verify.sh` on the robot; its exit status is the result. Running it again is safe.

| option | |
|---|---|
| `--cpu N` | CPU for the control thread |
| `--isolate`, `--reboot` | put `isolcpus=N nohz_full=N rcu_nocbs=N` on the kernel command line (`/boot/extlinux/extlinux.conf`, original kept as `.before-obot`) and reboot if that changed |
| `--sim` | simulated actuators: for a board with nothing connected |
| `--force-config` | replace the robot's `/etc/obot/robot.toml` (otherwise an existing one is kept and the new one is left beside it as `robot.toml.new`) |
| `--jump HOST` | reach the robot through another ssh host |
| `--no-tools` | daemon only |
| `--firmware BOARD=PACKAGE.tgz` | load an obot-controller firmware package onto the motor board with that name or serial number, if it does not already run it (repeatable) |
| `--oled` | the robot's state on a small OLED on the computer's header (`obot oled`, docs/host.md): installs its service, which later deployments keep |
| `--verify-only` | change nothing, run the checks |

Cameras read through `v4l2depth:` (a RealSense's depth stream) need `v4l2-ctl` on the
robot (`sudo apt install v4l-utils`).

The robot needs ssh with a key and passwordless sudo for the login user, and internet
access the first time (the tools bring their own Python 3.12 through
[uv](https://docs.astral.sh/uv/), since L4T R32 has Python 3.6). The checks: services
active, realtime priority, the control thread on its CPU, that CPU isolated, the operator
page answering, and ten seconds of the control loop with no overruns and no wake-up later
than 1 ms. A kernel without PREEMPT_RT is reported as a warning.

Tried on two Jetson Nano developer kits: L4T R32.5.0 with a 4.9-rt kernel, and stock
L4T R32.4.4 (not realtime); on both the worst wake-up in the ten seconds was about 20 us
on an idle board.

## A new Jetson Nano: an SD card that comes up as a robot computer

For a Jetson Nano developer kit (the first Nano) with nothing on it. `deploy/nano-image/make-image.sh`
makes an SD card image of NVIDIA's last release for it (L4T R32.7.6, Ubuntu 18.04) with the kernel
built with NVIDIA's PREEMPT_RT patches, already set up: host name, a login with your ssh key and
sudo without a password, the wifi to join, no first-boot questions, no desktop. It starts, grows its
filesystem to the card, joins the network, and `deploy.sh` does the rest:

```sh
wpa_passphrase MYNET > /dev/null     # (asks for the key; its psk= line is the 64 digits wanted below)
printf 'MYNET\n<the 64 hex digits>\n' > wifi.txt
deploy/nano-image/make-image.sh r2 --login lee --board a02 --wifi wifi.txt     # ~/obot-data/nano-image/r2.img
# write r2.img to the card (balenaEtcher, dd; from Windows deploy/nano-image/write-card.ps1), start the Nano
deploy/deploy.sh --cpu 3 --isolate --reboot lee@r2.local config/obot1_base.toml
```

| | |
|---|---|
| `--board` | `a02`: one camera connector; `b01`: two; `2gb`: the 2 GB kit. The wrong one does not start |
| the login | by ssh key only: the password is random. `sudo passwd USER` on the robot sets one |
| the kernel | `4.9.337-rt197`. NVIDIA's own kernel packages stay installed beside it and are held, since an upgrade of them would put their kernel back in `/boot` |
| wifi | a NetworkManager profile, the key in hashed form. An Intel 8265 card works as is; a USB adapter that needs a driver of its own does not |

The build runs in an Ubuntu 18.04 container (Docker), as root with loop devices, because NVIDIA's
tools are of that time: half an hour and 25 GB the first time, a few minutes for the next robot's
image (the kernel build is kept). `make_jetson_nano.sh` at the top of the repository is the older
way (R32.6.1, on the PC itself, with the old software put into the image).

## Motor board firmware

```sh
deploy/deploy.sh --firmware wl=~/fw/motor_wheel_icmu.tgz --firmware 206c36793032=~/fw/motor_icmu.tgz ... user@robot config/obot1.toml
obot-firmware-update wl motor_wheel_icmu.tgz        # the same step by hand, on the robot, as root
```

A package is what the obot-controller build produces for a configuration
(`cmake --build --preset gcc -t obot_g474_<config>_pkg`, or the release artifacts of that
repository). A board is named by what `motor_util` lists it as, or by its serial number,
which is the one to use while a board still carries another name.

A board is written only when it reports a different configuration, or the package's
contents are not the ones last loaded onto it (recorded under `/var/lib/obot/firmware`).
The first time a board is written its whole flash is saved there as
`<serial>.backup-<date>.bin`; `dfu-util -a0 -s 0x08000000 -D <that file>` puts it back.
Before every load the board's calibration, the last 64 KiB of its flash, is saved there too
if it is not blank and has changed, as `<serial>.calibration-<date>.bin`. It was measured on
that board and is in no repository. To write the newest one back, or a given one:
`obot-firmware-update --restore-calibration wl [FILE]`.
A load that fails leaves the board in its bootloader, and running the command again
finishes it. The robot needs `motor_util` and `dfu-util`.

`deploy/tests/test-firmware-update.sh` runs the script against stand-ins for those tools.
On a real board (an obot_g474 motor board on a Jetson Nano) it has loaded a package,
backed the board up first, and reported "up to date" on the next run, by name and by
serial number.

`.github/workflows/deploy-test.yml` runs the same command from a self-hosted runner on
the robots' network (label `obot-lab`), against the board named in the repository
variable `DEPLOY_TEST_TARGET`.

## From the CI artifact

```sh
tar -xzf obot-rt-aarch64-static.tar.gz && cd obot-rt-aarch64
cp config/obot1.toml robot.toml && cp -r ../description . 2>/dev/null
sudo OBOT_CPU=3 OBOT_TOOLS=0 sh ./remote-install.sh
obot-rtd --check --config /etc/obot/robot.toml
sudo systemctl start obot-rtd && journalctl -u obot-rtd -f
```

`install.sh` copies the programs to `/usr/local/bin`, the description to
`/etc/obot/robot.toml` (kept if it already exists), creates the `obot` user and group and
installs `obot-rtd.service`. It does not change the kernel command line: for a quiet
control CPU add `isolcpus=<cpu> nohz_full=<cpu> rcu_nocbs=<cpu>` to the boot arguments
(`/boot/extlinux/extlinux.conf` on L4T) and use a PREEMPT_RT kernel.

USB boards need the `usb_rt` driver (`sudo modprobe usb_rt`; `motor_util` lists the board
names the description refers to) and the `obot` user needs access to the device nodes: the
driver's udev rule makes them world writable.

`import motor`, the Python module of motor-realtime for talking to the motor drivers directly,
is installed into `~/obot-venv` as well when a wheel for it can be reached: the ones that
project's CI adds to its `develop` release, or those at `OBOT_MOTOR_WHEELS` (a folder on the
robot or a page of links) when that is set for `deploy.sh`. The deployment says which it was
and does not fail without one. The text api over USB has a known problem with these wheels on
the Nano's 4.9 kernel (they are built without `SYSFS_REOPEN_AFTER_EMPTY_READ`).

The Python tools need Python 3.10 or newer. Where the OS has none, run them from the
container in `docker/` with `--ipc=host`.
