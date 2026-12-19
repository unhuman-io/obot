#!/bin/sh
# firmware-update.sh against stand-ins for motor_util, dfu-util and systemctl: one fake
# board whose state (running firmware, bootloader or not, flash contents) lives in files.
set -eu
here="$(cd "$(dirname "$0")/.." && pwd)"
t="$(mktemp -d)"
trap 'rm -rf "$t"' EXIT
mkdir -p "$t/bin" "$t/state" "$t/pkg/motor_test" "$t/pkg2/motor_test"
export BOARD_DIR="$t/board" OBOT_FIRMWARE_STATE="$t/state" PATH="$t/bin:$PATH" OBOT_SYSFS="$t/sys"
mkdir -p "$BOARD_DIR" "$t/sys/mtr0/device" "$t/sys/usb"
# What the usb_rt driver shows in sysfs for the board: serial number and version string.
ln -s ../usb/serial "$t/sys/mtr0/serial"; ln -s ../usb/configuration "$t/sys/mtr0/configuration"
echo 206C36793032 > "$t/sys/usb/serial"; echo "v0.1-old" > "$t/sys/usb/configuration"
echo old_config > "$BOARD_DIR/config"; echo runtime > "$BOARD_DIR/mode"; : > "$BOARD_DIR/calls"

cat > "$t/bin/motor_util" <<'STUB'
#!/bin/sh
[ "$(cat "$BOARD_DIR/mode")" = runtime ] || exit 0          # in the bootloader: no board listed
case "$*" in
    *--list-names-only*) echo wl ;;
    *--list-serial-number-only*) echo 206C36793032 ;;
    *"--set-api config"*)
        # A board that answers its text interface only every third time.
        n=$(($(cat "$BOARD_DIR/asks" 2>/dev/null || echo 0) + 1)); echo $n > "$BOARD_DIR/asks"
        [ -e "$BOARD_DIR/flaky" ] && [ $((n % 3)) -ne 0 ] && exit 0
        echo "wl: $(cat "$BOARD_DIR/config")" ;;
esac
STUB
cat > "$t/bin/dfu-util" <<'STUB'
#!/bin/sh
echo "$*" >> "$BOARD_DIR/calls"
mode="$(cat "$BOARD_DIR/mode")"
case "$*" in
    -l) if [ "$mode" = runtime ]; then echo 'Found Runtime: [3293:0100] name="ST DFU mode", serial="206C36793032"'
        else echo 'Found DFU: [0483:df11] alt=0, name="@Internal Flash", serial="206C36793032"'; fi ;;
    -e*) echo dfu > "$BOARD_DIR/mode" ;;
    *:leave*) echo runtime > "$BOARD_DIR/mode" ;;
    *0x08070000:65536*-U*) [ "$mode" = dfu ] || exit 1
          [ -e "$BOARD_DIR/fail-upload" ] && exit 1
          cp "$BOARD_DIR/calibration" "$(echo "$*" | sed 's/.*-U \([^ ]*\).*/\1/')" ;;
    *0x08070000*-D*) [ "$mode" = dfu ] || exit 1
          cp "$(echo "$*" | sed 's/.*-D \([^ ]*\).*/\1/')" "$BOARD_DIR/calibration"
          echo "File downloaded successfully" ;;
    *-U*) [ "$mode" = dfu ] || exit 1; f="$(echo "$*" | sed 's/.*-U \([^ ]*\).*/\1/')"; echo flash-image > "$f" ;;
    *-D*) [ "$mode" = dfu ] || exit 1
          [ -e "$BOARD_DIR/fail-download" ] && exit 1
          case "$*" in *_noparam.bin*) echo motor_test > "$BOARD_DIR/config"
                                        echo "v1.2-3 $(cksum < "$(echo "$*" | sed 's/.*-D \([^ ]*\).*/\1/')")" > "$OBOT_SYSFS/usb/configuration" ;; esac
          echo "File downloaded successfully" ;;
esac
STUB
cat > "$t/bin/systemctl" <<'STUB'
#!/bin/sh
echo "systemctl $*" >> "$BOARD_DIR/calls"
[ "$1" = is-active ] && { [ -e "$BOARD_DIR/rtd-active" ]; exit $?; }
exit 0
STUB
chmod +x "$t/bin/"*

blank() { head -c 65536 /dev/zero | tr '\0' '\377'; }
blank > "$BOARD_DIR/calibration"

make_pkg() {   # $1: dir, $2: firmware bytes
    echo "$2" > "$1/motor_test/motor_test_noparam.bin"
    echo param > "$1/motor_test/motor_test_param.bin"
    : > "$1/motor_test/motor_test_calibration.bin"
    tar -C "$1" -czf "$1.tgz" motor_test
}
make_pkg "$t/pkg" firmware-one
make_pkg "$t/pkg2" firmware-two
fail() { echo "FAIL: $*" >&2; cat "$BOARD_DIR/calls" >&2; exit 1; }
run() { sh "$here/firmware-update.sh" "$@" > "$t/out" 2>&1; }

touch "$BOARD_DIR/rtd-active"
run wl "$t/pkg.tgz" || fail "first load failed: $(cat "$t/out")"
grep -q "loaded motor_test (v1.2-3" "$t/out" || fail "no load reported: $(cat "$t/out")"
grep -q "previous contents saved" "$t/out" || fail "no backup on the first write"
ls "$t/state"/206c36793032.backup-*.bin >/dev/null || fail "backup file missing"
[ "$(grep -c -- "-D" "$BOARD_DIR/calls")" = 2 ] || fail "expected firmware and parameters to be written (not the empty calibration)"
grep -q "0x08000000 -D" "$BOARD_DIR/calls" && grep -q "0x08060000 -D" "$BOARD_DIR/calls" || fail "wrong addresses"
[ "$(grep -n 'systemctl stop obot-rtd' "$BOARD_DIR/calls" | cut -d: -f1)" -lt "$(grep -n -- '-D' "$BOARD_DIR/calls" | head -1 | cut -d: -f1)" ] ||
    fail "the daemon was not stopped before writing"
grep -q "systemctl start obot-rtd" "$BOARD_DIR/calls" || fail "the daemon was not started again"

: > "$BOARD_DIR/calls"
run wl "$t/pkg.tgz" || fail "second run failed"
grep -q "up to date" "$t/out" || fail "second run should be a no-op: $(cat "$t/out")"
grep -q -- "-D\|-e\|systemctl stop" "$BOARD_DIR/calls" && fail "an up to date board was touched"

run 206C36793032 "$t/pkg.tgz" && grep -q "up to date" "$t/out" || fail "lookup by serial number"

: > "$BOARD_DIR/calls"
run wl "$t/pkg2.tgz" || fail "load of a changed package failed"
grep -q "loaded motor_test" "$t/out" || fail "a changed package must be loaded"
[ "$(ls "$t/state"/206c36793032.backup-*.bin | wc -l)" = 1 ] || fail "only the first write is backed up"

: > "$BOARD_DIR/calls"
run --force wl "$t/pkg2.tgz" && grep -q "loaded" "$t/out" || fail "--force must load"

# A failed write is an error, leaves no "loaded" record, and the next run recovers from the bootloader.
touch "$BOARD_DIR/fail-download"
run --force wl "$t/pkg.tgz" && fail "a failed write must be an error"
[ ! -e "$t/state/206c36793032.loaded" ] || fail "record kept after a failed write"
rm "$BOARD_DIR/fail-download"
run 206c36793032 "$t/pkg.tgz" || fail "recovery from the bootloader failed: $(cat "$t/out")"
grep -q "loaded motor_test" "$t/out" || fail "recovery did not load"

# A board whose text interface never answers is still loaded and recognised afterwards.
mv "$t/bin/motor_util" "$t/bin/motor_util.real"
sed 's/.*--set-api config.*/    *"--set-api config"*) exit 0 ;;/; /A board that answers/,/echo "wl: /d' "$t/bin/motor_util.real" > "$t/bin/motor_util"; chmod +x "$t/bin/motor_util"
: > "$BOARD_DIR/calls"
run --force wl "$t/pkg.tgz" && grep -q "unconfirmed" "$t/out" || fail "silent text interface, load: $(cat "$t/out")"
: > "$BOARD_DIR/calls"
run wl "$t/pkg.tgz" && grep -q "up to date" "$t/out" || fail "silent text interface, up to date: $(cat "$t/out")"
grep -q -- "-D" "$BOARD_DIR/calls" && fail "a silent but current board was rewritten"
run wl "$t/pkg2.tgz" && grep -q "loaded motor_test" "$t/out" || fail "silent text interface, changed package"
mv "$t/bin/motor_util.real" "$t/bin/motor_util"

# A board whose text interface answers only now and then is asked again, not failed.
touch "$BOARD_DIR/flaky"
run wl "$t/pkg2.tgz" && grep -q "up to date" "$t/out" || fail "flaky text interface, up to date: $(cat "$t/out")"
run wl "$t/pkg.tgz" && grep -q "loaded motor_test" "$t/out" || fail "flaky text interface, load: $(cat "$t/out")"
rm "$BOARD_DIR/flaky"

# The daemon is started again even when a load fails.
touch "$BOARD_DIR/fail-download" "$BOARD_DIR/rtd-active"; : > "$BOARD_DIR/calls"
run --force wl "$t/pkg.tgz" && fail "a failed write must be an error"
grep -q "systemctl start obot-rtd" "$BOARD_DIR/calls" || fail "the daemon was left stopped after a failed load"
rm "$BOARD_DIR/fail-download"
run 206c36793032 "$t/pkg.tgz" || fail "recovery after the failed load"

# The calibration: not saved while it is blank, saved before a load once there is one,
# again only when it has changed, and written back on request.
saved() { ls "$t/state"/206c36793032.calibration-*.bin 2>/dev/null | wc -l; }
[ "$(saved)" = 0 ] || fail "a blank calibration was saved"
calibrate() { { printf 'OBC1 %s' "$1"; blank; } | head -c 65536 > "$BOARD_DIR/calibration"; }
calibrate one; cp "$BOARD_DIR/calibration" "$t/one"
run --force wl "$t/pkg.tgz" || fail "load with a calibration: $(cat "$t/out")"
[ "$(saved)" = 1 ] && cmp -s "$t/state"/206c36793032.calibration-*.bin "$t/one" || fail "the calibration was not saved"
cmp -s "$BOARD_DIR/calibration" "$t/one" || fail "the load changed the calibration"
run --force wl "$t/pkg.tgz" && [ "$(saved)" = 1 ] || fail "the same calibration was saved again"
sleep 1; calibrate two; cp "$BOARD_DIR/calibration" "$t/two"
run --force wl "$t/pkg.tgz" && [ "$(saved)" = 2 ] || fail "a changed calibration was not saved"
blank > "$BOARD_DIR/calibration"; : > "$BOARD_DIR/calls"
run --restore-calibration wl && cmp -s "$BOARD_DIR/calibration" "$t/two" || fail "restore: $(cat "$t/out")"
grep -q "0x08000000 -D\|0x08060000 -D" "$BOARD_DIR/calls" && fail "a restore wrote more than the calibration"
[ -e "$t/state/206c36793032.loaded" ] || fail "a restore lost the record of the loaded firmware"
sleep 1; first="$(ls "$t/state"/206c36793032.calibration-*.bin | head -1)"
run --restore-calibration 206c36793032 "$first" && cmp -s "$BOARD_DIR/calibration" "$t/one" || fail "restore of a file: $(cat "$t/out")"
cp "$first" "$t/state/112233445566.calibration-20260101-000000.bin"
run --restore-calibration wl "$t/state/112233445566.calibration-20260101-000000.bin" && fail "took another board's calibration"
grep -q "not of this board" "$t/out" || fail "unhelpful message for another board's calibration"
touch "$BOARD_DIR/fail-upload"; : > "$BOARD_DIR/calls"
run --force wl "$t/pkg.tgz" && fail "a calibration that cannot be read must stop the load"
grep -q -- "-D" "$BOARD_DIR/calls" && fail "written without the calibration saved"
rm "$BOARD_DIR/fail-upload"; run --force 206c36793032 "$t/pkg.tgz" || fail "load after that"

run nosuchboard "$t/pkg.tgz" && fail "an unknown board must be an error"
grep -q "no board with that name" "$t/out" || fail "unhelpful message for an unknown board"
echo "firmware-update: all checks passed"
