SUMMARY = "Kvaser USB CAN adapters: the kernel's kvaser_usb driver as a module of its own"
DESCRIPTION = "The driver is the one in the kernel tree the image is built from \
(drivers/net/can/usb/kvaser_usb), compiled here and not through the kernel's configuration: \
a change to the kernel configuration rebuilds the kernel and everything built against it, \
while this recipe can be added to an image or dropped from it in a minute. udev loads the \
module when an adapter is plugged in."
LICENSE = "GPL-2.0-only"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/GPL-2.0-only;md5=801f80980d171dd6425610833a22dbe6"

inherit module

# No sources of its own.
S = "${UNPACKDIR}"
KVASER_USB_SRC = "${STAGING_KERNEL_DIR}/drivers/net/can/usb/kvaser_usb"

do_configure:prepend() {
    install -d ${S}
    cp ${KVASER_USB_SRC}/Makefile ${KVASER_USB_SRC}/*.[ch] ${S}/
}

# The kernel's own Makefile for the driver, with the option it asks for given here.
EXTRA_OEMAKE += "-C ${STAGING_KERNEL_DIR} M=${S} CONFIG_CAN_KVASER_USB=m"
MAKE_TARGETS = "modules"
