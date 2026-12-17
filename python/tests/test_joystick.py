import os
import struct

import pytest

from obot.teleop import mapper as m
from obot.teleop.joystick import XBOX_BLUETOOTH_BUTTONS, XPAD_AXES, XPAD_BUTTONS, Joystick, layout

EVENT = struct.Struct("<IhBB")
BUTTON, AXIS, INIT = 0x01, 0x02, 0x80


@pytest.fixture
def device(tmp_path):
    """A FIFO standing in for /dev/input/js0: the test writes kernel joystick events to it."""
    path = tmp_path / "js0"
    os.mkfifo(path)
    keep_open = os.open(path, os.O_RDONLY | os.O_NONBLOCK)   # lets the writer open without blocking
    writer = os.open(path, os.O_WRONLY)
    joystick = Joystick(str(path))
    os.close(keep_open)
    yield joystick, writer
    joystick.close()
    if writer is not None:
        try:
            os.close(writer)
        except OSError:
            pass


def send(writer, kind, number, value):
    os.write(writer, EVENT.pack(0, value, kind, number))


def test_xbox_events_become_the_standard_layout(device):
    joystick, writer = device
    # What the kernel sends when the device is opened: the resting state of every control.
    for axis in range(8):
        send(writer, AXIS | INIT, axis, -32767 if axis in (2, 5) else 0)
    pad = joystick.poll()
    assert pad.axes == [0, 0, 0, 0]
    assert pad.buttons[m.BTN_LT] == 0 and pad.buttons[m.BTN_RT] == 0
    assert not any(pad.buttons)

    send(writer, AXIS, 1, -32767)       # left stick forward
    send(writer, AXIS, 3, 16384)        # right stick half right
    send(writer, AXIS, 5, 32767)        # right trigger fully pulled
    send(writer, AXIS, 7, -32767)       # D-pad up
    send(writer, AXIS, 6, 32767)        # D-pad right
    send(writer, BUTTON, 4, 1)          # LB
    send(writer, BUTTON, 7, 1)          # Start
    pad = joystick.poll()
    assert pad.axes[m.AXIS_LY] == pytest.approx(-1.0)
    assert pad.axes[m.AXIS_RX] == pytest.approx(0.5, abs=0.01)
    assert pad.buttons[m.BTN_RT] == pytest.approx(1.0)
    assert pad.pressed(m.BTN_UP) and pad.pressed(m.BTN_RIGHT)
    assert not pad.pressed(m.BTN_DOWN) and not pad.pressed(m.BTN_LEFT)
    assert pad.pressed(m.BTN_LB) and pad.pressed(m.BTN_START)
    assert not pad.pressed(m.BTN_A)

    send(writer, BUTTON, 4, 0)
    assert not joystick.poll().pressed(m.BTN_LB)
    assert joystick.connected


def test_a_stick_nothing_was_heard_of_yet_is_centred(device):
    """The joystick API gives the low end for it; believed, LB alone drove r1's wheels."""
    joystick, writer = device
    for axis in range(8):
        send(writer, AXIS | INIT, axis, -32767)
    send(writer, BUTTON, 4, 1)          # LB
    pad = joystick.poll()
    assert pad.axes == [0, 0, 0, 0] and pad.pressed(m.BTN_LB)
    assert pad.buttons[m.BTN_LT] == 0 and pad.buttons[m.BTN_RT] == 0      # (a trigger does rest there)
    send(writer, AXIS, 1, -32767)       # and once it moves it is believed, at the end too
    assert joystick.poll().axes[m.AXIS_LY] == pytest.approx(-1.0)


def test_a_controller_that_goes_away_reads_as_neutral(device):
    joystick, writer = device
    send(writer, BUTTON, 4, 1)
    send(writer, AXIS, 1, -32767)
    assert joystick.poll().pressed(m.BTN_LB)
    os.close(writer)                    # unplugged
    pad = joystick.poll()
    assert not joystick.connected
    assert pad.axes == [0, 0, 0, 0]
    assert not any(pad.buttons)


def test_the_layout_follows_what_the_kernel_calls_the_controls():
    # An Xbox controller on USB or the wireless dongle: the numbers the tests above use.
    axes, buttons = layout(XPAD_AXES, XPAD_BUTTONS)
    assert axes == {"lx": 0, "ly": 1, "lt": 2, "rx": 3, "ry": 4, "rt": 5, "dpad_x": 6, "dpad_y": 7}
    assert buttons == {0: m.BTN_A, 1: m.BTN_B, 2: m.BTN_X, 3: m.BTN_Y, 4: m.BTN_LB, 5: m.BTN_RB,
                       6: m.BTN_BACK, 7: m.BTN_START, 9: m.BTN_LS, 10: m.BTN_RS}

    # The same controller paired over Bluetooth with a Jetson Nano (kernel 4.9, hid-generic):
    # X Y Z RZ GAS BRAKE HAT0X HAT0Y MISC, and fifteen buttons from BTN_A on with none left
    # out. Read with the numbers above, Y would be the deadman and RB would enable.
    axes, buttons = layout([0, 1, 2, 5, 9, 10, 16, 17, 40], list(range(0x130, 0x13F)))
    assert axes == {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "rt": 4, "lt": 5, "dpad_x": 6, "dpad_y": 7}
    assert buttons == {0: m.BTN_A, 1: m.BTN_B, 3: m.BTN_X, 4: m.BTN_Y, 6: m.BTN_LB, 7: m.BTN_RB,
                       10: m.BTN_BACK, 11: m.BTN_START, 13: m.BTN_LS, 14: m.BTN_RS}


def test_the_view_button_that_comes_as_a_key(tmp_path):
    # Over Bluetooth on such a kernel the View button is the Back key of the controller's
    # event device, not a joystick button.
    input_event = struct.Struct("llHHi")
    fds = []
    for name in ("js0", "event0"):
        os.mkfifo(tmp_path / name)
        fds.append(os.open(tmp_path / name, os.O_RDONLY | os.O_NONBLOCK))
        fds.append(os.open(tmp_path / name, os.O_WRONLY))
    joystick = Joystick(str(tmp_path / "js0"), keys=str(tmp_path / "event0"))
    keys = fds[3]
    try:
        assert not joystick.poll().pressed(m.BTN_BACK)
        os.write(keys, input_event.pack(0, 0, 3, 0, 123))       # a stick moved: not a key
        os.write(keys, input_event.pack(0, 0, 1, 0x130, 1))     # A, which the joystick API has
        assert not joystick.poll().pressed(m.BTN_BACK)
        os.write(keys, input_event.pack(0, 0, 1, 158, 1))
        assert joystick.poll().pressed(m.BTN_BACK)
        os.write(keys, input_event.pack(0, 0, 1, 158, 0))
        pad = joystick.poll()
        assert not pad.pressed(m.BTN_BACK) and not any(pad.buttons)
        assert joystick.connected
    finally:
        joystick.close()
        for fd in fds:
            os.close(fd)


def test_missing_device():
    with pytest.raises(FileNotFoundError):
        Joystick("/dev/input/obot-no-such-js")


# What the kernel names of an Xbox controller over Bluetooth taken as a plain HID gamepad.
BLUETOOTH_AXES = [0, 1, 2, 5, 9, 10, 16, 17, 40]


def bluetooth(device):
    joystick, writer = device
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    return joystick, writer


def press(joystick, writer, number):
    send(writer, BUTTON, number, 1)
    pad = joystick.poll()
    send(writer, BUTTON, number, 0)
    joystick.poll()
    return pad


def test_a_bluetooth_controller_that_sends_its_buttons_as_it_names_them(device):
    joystick, writer = bluetooth(device)
    assert joystick.order is None
    assert press(joystick, writer, 4).pressed(m.BTN_Y)        # believed, until a button tells otherwise
    assert press(joystick, writer, 6).pressed(m.BTN_LB)
    assert joystick.order is None
    assert press(joystick, writer, 11).pressed(m.BTN_START)   # Menu: a button only this way
    assert joystick.order == "names"
    assert press(joystick, writer, 7).pressed(m.BTN_RB)       # and RB stays RB from then on
    assert joystick.order == "names"


def test_a_bluetooth_controller_that_sends_its_buttons_one_after_another(device):
    """As r1's did on 2026-12-05: LB came as the button named Y, the emergency stop, and
    neither View nor Menu as anything that undoes it."""
    joystick, writer = bluetooth(device)
    assert press(joystick, writer, 4).pressed(m.BTN_Y)        # LB, taken for Y: the robot stops
    pad = press(joystick, writer, 7)                          # Menu, while the robot is not enabled
    assert joystick.order == "numbers"
    assert pad.pressed(m.BTN_START) and not pad.pressed(m.BTN_RB)
    assert press(joystick, writer, 6).pressed(m.BTN_BACK)     # View clears the stop
    pad = press(joystick, writer, 4)
    assert pad.pressed(m.BTN_LB) and not pad.pressed(m.BTN_Y)
    assert press(joystick, writer, 3).pressed(m.BTN_Y)
    assert press(joystick, writer, 1).pressed(m.BTN_B)        # B is B both ways


def test_which_way_a_bluetooth_controller_sends_its_buttons_is_told_by_the_buttons(device):
    joystick, writer = bluetooth(device)
    for number in (2, 5, 8, 9):                               # X, RB and the sticks, in order
        joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
        press(joystick, writer, number)
        assert joystick.order == "numbers", number
    # RB by name does not, while the robot is enabled; a later button can still tell.
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    joystick.robot_active = True
    assert press(joystick, writer, 7).pressed(m.BTN_RB)
    assert joystick.order is None
    assert press(joystick, writer, 4).pressed(m.BTN_Y)        # so Y is still the emergency stop
    press(joystick, writer, 13)
    assert joystick.order == "names"
    # What was taken one way is taken the other when a button says so.
    press(joystick, writer, 2)
    assert joystick.order == "numbers"


def test_which_way_a_controller_sent_its_buttons_is_remembered(device, tmp_path):
    joystick, writer = device
    joystick._remembered = str(tmp_path / "state" / "controllers.json")
    joystick.uniq, joystick.where = "ec:83:50:aa:c2:29", "boot1 /sys/devices/hci0:256/input3"
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    assert joystick.order is None and press(joystick, writer, 4).pressed(m.BTN_Y)   # never seen: its names
    press(joystick, writer, 7)                                                      # Menu, in order
    assert joystick.order == "numbers"

    # The page server starts again with the controller still on: the same connection. Known.
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    assert joystick.order == "numbers"
    assert press(joystick, writer, 4).pressed(m.BTN_LB)

    # It connects anew (the robot was off): assumed to be as it was, so LB does not stop
    # the robot, and what a button tells still counts.
    joystick.where = "boot2 /sys/devices/hci0:12/input5"
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    assert joystick.order is None
    pad = press(joystick, writer, 4)
    assert pad.pressed(m.BTN_LB) and not pad.pressed(m.BTN_Y)
    assert press(joystick, writer, 11).pressed(m.BTN_START)                         # Menu, by name
    assert joystick.order == "names"
    assert press(joystick, writer, 4).pressed(m.BTN_Y)

    # And that is remembered in its turn; another controller is not this one.
    joystick.where = "boot3 /sys/devices/hci0:40/input7"
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    assert press(joystick, writer, 4).pressed(m.BTN_Y)
    press(joystick, writer, 2)
    assert joystick.order == "numbers"
    joystick.uniq, joystick.where = "11:22:33:44:55:66", "boot3 /sys/devices/hci0:41/input8"
    joystick.use_codes(BLUETOOTH_AXES, XBOX_BLUETOOTH_BUTTONS)
    assert joystick.order is None and press(joystick, writer, 4).pressed(m.BTN_Y)


def test_other_controllers_are_what_the_kernel_names_them(device):
    joystick, writer = device
    assert joystick.order == "names" and not joystick.two_orders
    assert press(joystick, writer, 7).pressed(m.BTN_START)
    assert joystick.order == "names"
