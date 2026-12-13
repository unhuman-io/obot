SUMMARY = "motor_util and the Python module motor: obot motor drivers by hand"
DESCRIPTION = "Of motor-realtime: motor_util, which lists the motor drivers on USB, CAN and \
Ethernet, reads their status, talks to their text api and sends commands and trajectories; \
and its Python interface (package ${PN}-python), so that 'import motor' works in the \
image's Python. obot-rtd carries its own copy of the library (rt/third_party), which may be \
of another revision."
HOMEPAGE = "https://github.com/unhuman-io/motor-realtime"
LICENSE = "Unlicense & BSD-3-Clause & MIT"
LIC_FILES_CHKSUM = " \
    file://UNLICENSE.txt;md5=1d267ceb3a8d8f75f1be3011ee4cbf53 \
    file://${UNPACKDIR}/LICENSE-CLI11-2.7.2;md5=744e78b25a90f01b35b087d9fb985ed4 \
    file://${UNPACKDIR}/LICENSE-json-3.11.3;md5=f969127d7b7ed0a8a63c2bbeae002588 \
"

# python3native and python3targetconfig: the module is built by the build host's Python with
# the target's configuration (pybind11 asks the interpreter where and what to build). With
# PYBIND11_FINDPYTHON it looks for the headers through CMake, which keeps to the target's
# files; its older way takes the interpreter's /usr/include, the build host's.
# RelWithDebInfo: in a release build pybind11 strips the module itself, which is the
# packaging's work here (QA: already-stripped).
inherit cmake python3native python3targetconfig

DEPENDS = "udev python3"

PV = "0.18+git"
SRCREV = "de32c92e48a4d4170f846b0f10d1f1415d0237d4"
# The two header libraries are what the project's own CMake downloads while it configures,
# which a build here may not do: fetched with the sources and put where it looks for them,
# it finds them with the right checksums and downloads nothing.
SRC_URI = " \
    gitsm://github.com/unhuman-io/motor-realtime.git;protocol=https;branch=develop \
    https://github.com/CLIUtils/CLI11/releases/download/v2.7.2/CLI11.hpp;name=cli11;downloadfilename=CLI11-2.7.2.hpp \
    https://raw.githubusercontent.com/CLIUtils/CLI11/v2.7.2/LICENSE;name=cli11-license;downloadfilename=LICENSE-CLI11-2.7.2 \
    https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp;name=json;downloadfilename=json-3.11.3.hpp \
    https://raw.githubusercontent.com/nlohmann/json/v3.11.3/LICENSE.MIT;name=json-license;downloadfilename=LICENSE-json-3.11.3 \
"
SRC_URI[cli11.sha256sum] = "ffa9a30da295c5858fb5f91f9f45771bab09471d7010a34c7c68c857a330dd76"
SRC_URI[cli11-license.sha256sum] = "cfc76368aef8f51868fa1cda6bcfa26e583406a4cf8e48e725e7624df24d8855"
SRC_URI[json.sha256sum] = "9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6"
SRC_URI[json-license.sha256sum] = "86b998c792894ccb911a1cb7994f7a9652894e7a094c0b5e45be2f553f45cf14"

EXTRA_OECMAKE = " \
    -DBUILD_SHARED_LIBS=OFF -DINSTALL_MOTOR_EMBEDDED=OFF \
    -DBUILD_PYTHON_API=ON \
    -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE=${PYTHON} \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
"
OECMAKE_TARGET_COMPILE = "motor_util motor"

do_configure:prepend() {
    install -d ${B}/3rdparty/LICENSE
    install -m 0644 ${UNPACKDIR}/CLI11-2.7.2.hpp ${B}/3rdparty/CLI11.hpp
    install -m 0644 ${UNPACKDIR}/json-3.11.3.hpp ${B}/3rdparty/json.hpp
    install -m 0644 ${UNPACKDIR}/LICENSE-CLI11-2.7.2 ${B}/3rdparty/LICENSE/LICENSE-CLI11
    install -m 0644 ${UNPACKDIR}/LICENSE-json-3.11.3 ${B}/3rdparty/LICENSE/LICENSE-json
}

# The project's install step wants every program built; this takes the one.
do_install() {
    install -D -m 0755 ${B}/src/motor/motor_util ${D}${bindir}/motor_util
    install -d ${D}${datadir}/motor-realtime
    install -m 0644 ${S}/share/*.json ${D}${datadir}/motor-realtime/
    # Completion for the login shell (bash): the image has no bash-completion package.
    install -D -m 0644 ${S}/src/motor/motor_util_completion.bash ${D}${sysconfdir}/profile.d/motor_util_completion.sh
    # The Python module, where the image's Python looks: import motor
    install -d ${D}${PYTHON_SITEPACKAGES_DIR}
    install -m 0755 ${B}/src/motor.*.so ${D}${PYTHON_SITEPACKAGES_DIR}/
}

PACKAGES =+ "${PN}-python"
FILES:${PN}-python = "${PYTHON_SITEPACKAGES_DIR}"
RDEPENDS:${PN}-python = "python3-core"
FILES:${PN} += "${datadir}/motor-realtime"
RDEPENDS:${PN} += "bash"
