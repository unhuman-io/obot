# Robot OS image

A Yocto image for the Jetson Orin family: NVIDIA's 6.8 kernel with PREEMPT_RT, one CPU
isolated for the control thread, CAN, `obot-rtd` as a service, and Docker with the NVIDIA
runtime for the Python / ML side.

| | |
|---|---|
| Yocto | 6.0 "wrynose" (LTS to 2030) |
| BSP | [OE4T meta-tegra](https://github.com/OE4T/meta-tegra) `wrynose`: Jetson Linux R39.2.1 (JetPack 7.2.1) |
| Kernel | `linux-noble-nvidia-tegra-rt` 6.8 + `meta-obot/recipes-kernel/linux/files/*.cfg` |
| Build tool | [kas](https://kas.readthedocs.io); every layer pinned in `kas/obot.yml` |

Machines: `kas/orin-nano.yml` (Orin Nano dev kit incl. Super, NVMe), `kas/orin-nano-sd.yml`,
`kas/agx-orin.yml` (AGX Orin dev kit, system on the module's 64 GB eMMC) and
`kas/agx-orin-nvme.yml` (the same with the whole system on an NVMe drive; flashing it erases
the eMMC, and the root filesystem grows to the size of the drive at the first boot).

## Build

On Ubuntu 24.04 or 26.04, on a native Linux filesystem (not `/mnt/c` under WSL), with
about 100 GB free:

```sh
sudo apt install gawk wget git diffstat unzip texinfo gcc build-essential chrpath socat cpio \
    python3 python3-pip python3-pexpect xz-utils debianutils iputils-ping python3-git \
    python3-jinja2 python3-subunit zstd lz4 file locales libacl1
pipx install kas
git submodule update --init --recursive

export KAS_WORK_DIR=~/obot-os        # layers, downloads and build output go here
kas build os/kas/obot.yml:os/kas/orin-nano.yml
```

The image is `$KAS_WORK_DIR/build/tmp/deploy/images/<machine>/obot-image-<machine>.tegraflash-tar.zst`.
`obot-rt` is built from the checkout the kas file is in, so the image always carries the
daemon of the same commit.

## Flash

On a native Linux host (WSL has no USB access without usbipd), with the Jetson in recovery
mode on USB:

```sh
mkdir flash && cd flash && tar -xf .../obot-image-jetson-orin-nano-devkit-nvme.tegraflash-tar.zst
sudo ./initrd-flash
```

See meta-tegra's `docs/Flashing.md`. Recovery mode on the AGX Orin dev kit: hold the middle
button (Force Recovery), press and release Reset, release; the USB-C port next to the 40 pin
header then shows up on the host as `0955:7023 NVIDIA Corp. APX`.

## What the image sets up

- Kernel command line (`meta-obot/conf/distro/obot.conf`):
  `isolcpus=managed_irq,domain,<cpu> nohz_full=<cpu> rcu_nocbs=<cpu> rcu_nocb_poll
  irqaffinity=<others> kthread_cpus=<others>`. The CPU is `OBOT_RT_CPU`: 5 on the Orin
  Nano, 11 on the AGX Orin.
- `obot-can.service`: brings up the CAN interfaces with the bit rates from
  `/etc/obot/robot.toml`.
- `obot-rt-tuning.service`: performance governor, CAN interrupts and their threads moved
  to the control CPU at priority 70.
- `obot-rtd.service`: the daemon as user `obot` with only `CAP_SYS_NICE` and
  `CAP_IPC_LOCK`. Members of group `obot` can attach to `/dev/shm/obot`.
- `motor_util` of motor-realtime (recipe `motor-realtime`, with `motor_util trajectory`) for
  working with the motor drivers by hand, with tab completion in the login shell. On CAN:
  `motor_util -f m2can0`, or `motor_util -f m2can0:2` for a driver whose firmware does not
  answer the search. The same from the image's Python: `import motor` (package
  `motor-realtime-python`), for example `motor.MotorManager().get_motors_can(["m2can0"])`.
- `efi=runtime` is kept on the command line although NVIDIA's realtime guide removes it:
  the A/B boot slot logic needs EFI variables.

The image is a development image: root logs in without a password on the serial console
and over ssh. Remove `EXTRA_IMAGE_FEATURES` in `kas/obot.yml` before the robot leaves the
bench.

## The M.2 CAN FD card

The four-port card of [leemagnusson/fpga](https://github.com/leemagnusson/fpga/tree/main/litefury_canfd)
(`artix_m2_canfd`: an Artix-7 with four CTU CAN FD cores, PCI ID `1760:ff00`) goes into the
M.2 key M slot, or, where an NVMe drive has that slot (`kas/agx-orin-nvme.yml`), into an M.2
adapter in the PCIe slot: the driver and the interface names go by the card, not by the slot.
`meta-obot/recipes-kernel/ctucanfd-fpga2` builds its driver, the copy in that
repository's `litefury_canfd/sw/driver`, at the commit in `SRCREV`:

- **Modules** `ctucanfd` and `ctucanfd_pci`, loaded by udev when the card is there. The
  kernel's own driver of that name is not built. The copy is written for Linux 7.0;
  `0001-ctucanfd-build-on-Linux-6.8-to-6.19-too.patch` is what our 6.8 needs. When `SRCREV`
  moves, set the recipe's version to `CTUCANFD_FPGA2_VERSION` of `ctucanfd.h`, and drop the
  patch once that repository has it.
- **Names:** `m2can0` to `m2can3`, in the order of the card's connectors (a udev rule), so they
  do not depend on what else is called `can0`. Use those in `/etc/obot/robot.toml`.
- **Bit rates:** `obot-can-setup` knows the card. Its core runs from 80 MHz while the driver
  says 100 MHz, so the kernel is asked for 5/4 of each rate (`ip` then shows 1.25 Mbit/s for
  1 Mbit/s on the wire), sampled at 75 % and, in the data phase, 70 %, with the widest jump:
  the same division as that repository's `sw/can-up.sh`. By hand:
  `ip link set m2can0 type can bitrate 1250000 sample-point 0.75 sjw 20 dbitrate 10000000 dsample-point 0.7 dsjw 3 fd on`.
- **`ctucanfd-flash`** (that repository's `sw/flash.py`): `ctucanfd-flash info` for the running
  FPGA image, its temperature and supplies, `ctucanfd-flash update top.bin` for a new one.

Run on an AGX Orin with the card on a PCIe slot adapter: the four interfaces come up under
their names, obot motor drivers answer `motor_util` at 1 Mbit/s with 8 Mbit/s data, and
`ctucanfd-flash update` writes and verifies a new FPGA image. After the FPGA reloads, the
Orin's PCIe port does not bring the link up again (the tool reports that the card did not come
back, and a bus rescan does not help): reboot the Orin, and the new image is running. The
one-lane image runs about 13 C cooler there than the four-lane one (59 C against 72 C).

## Not verified on hardware

The image boots on the AGX Orin dev kit, from the eMMC and from an NVMe drive; the Orin Nano
images have been built but not booted. Not verified: the CAN pins of the Orin Nano
carrier (header J17 needs soldering and an external transceiver; the AGX Orin has two
controllers on the 40 pin header), which add-on CAN adapters the 1 kHz loop tolerates, and
the latency of the isolated CPU. NVIDIA labels its PREEMPT_RT kernel a developer preview.
Run `obot-rt-latency` and `cyclictest` (both in the image) before trusting it.

## The Jetson Nano (v1 robot)

NVIDIA's support for the original Nano ended with L4T R32.7 (kernel 4.9, Ubuntu 18.04), so
it cannot use this image. Two ways to run the same software there:

1. Keep the existing L4T image and copy the statically linked programs that CI builds
   (artifact `obot-rt-aarch64-static`): they need nothing from the OS but the `usb_rt`
   driver. Run the Python tools in a container (`docker run --ipc=host ...`), since the
   OS's Python is too old.
2. A Yocto image from meta-tegra's `kirkstone-l4t-r32.7.x` branch (Yocto 4.0, end of life,
   needs an Ubuntu 22.04 build host or container). Not set up here.
