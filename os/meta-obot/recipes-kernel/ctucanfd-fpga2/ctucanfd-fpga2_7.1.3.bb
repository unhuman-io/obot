SUMMARY = "CTU CAN FD driver for the M.2 CAN FD card (artix_m2_canfd of leemagnusson/fpga)"
DESCRIPTION = "The mainline ctucanfd driver of Linux 7.0 with the card's changes: hardware \
timestamps in host time, frames in bus order, one interrupt read for four cores, a transmit \
timeout. The kernel's own ctucanfd is not built (CONFIG_CAN_CTUCANFD_PCI is off), so these are \
the only modules of that name. The version is CTUCANFD_FPGA2_VERSION in ctucanfd.h."
HOMEPAGE = "https://github.com/leemagnusson/fpga/tree/main/litefury_canfd"
LICENSE = "GPL-2.0-or-later"
LIC_FILES_CHKSUM = "file://ctucanfd_base.c;beginline=1;endline=1;md5=7226e442a172bcf25807246d7ef1eba1"

inherit module

SRC_URI = " \
    git://github.com/leemagnusson/fpga.git;protocol=https;branch=main \
    file://0001-ctucanfd-build-on-Linux-6.8-to-6.19-too.patch;patchdir=${UNPACKDIR}/${BP} \
    file://70-ctucanfd.rules \
    file://ctucanfd-port \
"
SRCREV = "9061b3eed0145d2eac76a489171c077279f39ccf"

SW = "${UNPACKDIR}/${BP}/litefury_canfd/sw"
S = "${SW}/driver"

# The driver's Makefile is the kbuild part only.
EXTRA_OEMAKE += "-C ${STAGING_KERNEL_DIR} M=${S}"
MAKE_TARGETS = "modules"

do_install:append() {
    install -d ${D}${nonarch_base_libdir}/udev/rules.d ${D}${libexecdir} ${D}${sbindir}
    install -m 0644 ${UNPACKDIR}/70-ctucanfd.rules ${D}${nonarch_base_libdir}/udev/rules.d/
    install -m 0755 ${UNPACKDIR}/ctucanfd-port ${D}${libexecdir}/
    # Firmware update over PCIe, the FPGA's temperature and supplies: ctucanfd-flash info
    install -m 0755 ${SW}/flash.py ${D}${sbindir}/ctucanfd-flash
}

# ${PN} itself is the package that pulls in the modules (module.bbclass).
PACKAGES =+ "${PN}-tools"
FILES:${PN}-tools = "${nonarch_base_libdir}/udev ${libexecdir} ${sbindir}"
RDEPENDS:${PN}-tools = "python3-core python3-ctypes python3-mmap"
RRECOMMENDS:${PN} = "${PN}-tools"
