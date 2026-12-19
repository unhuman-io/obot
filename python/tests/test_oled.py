"""`obot oled`: what is drawn for a state, the bytes the display gets, and the program on a
simulated robot with a file for the display."""

import os

import pytest

from obot import oled
from obot.config import load


def lit(frame, x0, y0, width, height):
    return sum(frame.get(x, y) for y in range(y0, y0 + height) for x in range(x0, x0 + width))


def test_letters_are_the_controllers():
    frame = oled.Frame(32)
    assert frame.text(0, 0, "a1") == 12                 # small letters as capitals, 6 points a letter
    assert frame.rows()[0][:11] == ".###....#.."
    assert frame.rows()[6][:11] == "#...#..###."
    assert oled.text_width("RUN", 2) == 34 and oled.text_width("") == 0
    frame.clear()
    frame.text(0, 0, "~ ")                              # what the font does not have is a gap
    assert lit(frame, 0, 0, 128, 32) == 0
    frame.text(0, 0, "1", 2)
    assert frame.rows()[0][:10] == "....##...." and frame.rows()[1][:10] == "....##...."
    frame.text(120, 28, "W")                            # off the edge: cut, not wrapped
    assert lit(frame, 0, 16, 100, 16) == 0


def test_what_is_shown_for_a_state():
    fine = {"mode": "active", "faults": [], "joints": [{"name": "left_wheel_joint", "faults": []},
                                                      {"name": "right_wheel_joint", "faults": []}],
            "bus_voltage": [40.12, 39.8], "temperature": [38.0, 41.2]}
    assert oled.status_of(fine) == oled.Status("RUN", False, 39.8, "MOTORS 2   41C")
    assert oled.status_of({**fine, "mode": "idle", "temperature": [0.0, None]}).banner == "IDLE"
    assert oled.status_of({**fine, "mode": "idle", "temperature": [0.0, None]}).detail == "MOTORS 2"
    assert oled.status_of({**fine, "bus_voltage": [0.0, None]}).volts is None
    stopped = oled.status_of({**fine, "mode": "estop", "faults": ["estop"]})
    assert (stopped.banner, stopped.bad, stopped.detail) == ("STOP", True, "ESTOP")
    joints = [{"name": "left_wheel_joint", "faults": []},
              {"name": "right_wheel_joint", "faults": ["comm_timeout", "drive"]}]
    broken = oled.status_of({**fine, "mode": "fault", "faults": ["joint"], "joints": joints})
    assert (broken.banner, broken.bad) == ("FAULT", True)
    assert broken.detail == "RIGHT W: COMM TIMEOUT" and len(broken.detail) == oled.MOST
    assert oled.status_of({**fine, "mode": "init"}).banner == "START"
    gone = oled.status_of(None)
    assert (gone.banner, gone.bad, gone.volts, gone.detail) == ("FAULT", True, None, "CONTROL PROGRAM ?")
    assert oled.status_of(None, "NO BOARD NAMED WL").detail == "NO BOARD NAMED WL"


@pytest.mark.parametrize("height", [32, 64])
def test_the_picture(height):
    frame = oled.Frame(height)
    good = oled.Status("RUN", False, 40.12, "MOTORS 2", "R2 192.168.0.90", alive=True)
    oled.draw(frame, good)
    top = 16 if height == 32 else 27
    whole = lit(frame, 0, 0, 128, height)
    assert 300 < whole < 128 * height // 3
    assert frame.get(127, height - 1)                              # the point that blinks
    oled.draw(frame, oled.Status("RUN", False, 40.12, "MOTORS 2", "R2 192.168.0.90", alive=False))
    assert not frame.get(127, height - 1) and lit(frame, 0, 0, 128, height) == whole - 1
    # Not good: the state is white on black, and nothing else is.
    banner = 64 if height == 32 else 128
    before = lit(frame, 0, 0, banner, top)
    oled.draw(frame, oled.Status("STOP", True, 40.12, "ESTOP", "R2 192.168.0.90"))
    assert lit(frame, 0, 0, banner, top) > banner * top // 2 > before
    assert lit(frame, 0, top, 128, height - top) < 128 * (height - top) // 3
    # A voltage that is not known is not made up.
    oled.draw(frame, oled.Status("IDLE", False, None, "MOTORS 2", "R2"))
    known = oled.Frame(height)
    oled.draw(known, oled.Status("IDLE", False, 0.0, "MOTORS 2", "R2"))
    assert frame.rows() != known.rows()
    assert oled.png(frame)[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_bytes_the_display_gets(tmp_path):
    device = tmp_path / "i2c"
    device.write_bytes(b"")
    seen = 0

    def new():
        """What was sent since the last look."""
        nonlocal seen
        everything = device.read_bytes()
        sent, seen = everything[seen:], len(everything)
        return sent

    display = oled.Ssd1306(height=32, device=str(device))
    start = new()
    setup = start[: start.index(b"\x00\x21")]                      # up to the first page
    assert setup[0] == 0x00 and setup[1] == 0xAE                   # commands; off while it is set up
    assert bytes([0xA8, 31]) in setup and bytes([0xDA, 0x02]) in setup and bytes([0xA1, 0xC8]) in setup
    assert start.endswith(b"\x00\xaf")                             # on, after its memory was cleared
    assert start.count(b"\x40" + bytes(128)) == 4                  # four dark pages
    frame = oled.Frame(32)
    frame.set(0, 0)
    frame.set(127, 15)
    assert frame.pages()[0][0] == 0x01 and frame.pages()[1][127] == 0x80 and frame.pages()[2] == bytes(128)
    display.show(frame)
    sent = new()
    assert len(sent) == 2 * (7 + 129)                              # the two pages that changed, no more
    assert sent[:7] == bytes([0x00, 0x21, 0, 127, 0x22, 0, 0]) and sent[7:9] == b"\x40\x01"
    assert sent[136:143] == bytes([0x00, 0x21, 0, 127, 0x22, 1, 1]) and sent[-1] == 0x80
    display.show(frame)
    assert new() == b""                                            # nothing new: nothing sent
    display.close()
    assert new().endswith(b"\x00\xae")                             # dark and off at the end
    device.write_bytes(b"")
    seen = 0
    tall = oled.Ssd1306(height=64, flip=True, device=str(device))
    setup = new()
    assert bytes([0xA8, 63]) in setup and bytes([0xDA, 0x12]) in setup and bytes([0xA0, 0xC0]) in setup
    tall.close()


def test_the_program_on_a_robot(robot, daemon, tmp_path, monkeypatch):
    device = tmp_path / "i2c"
    device.write_bytes(b"")
    monkeypatch.setattr(oled, "place", lambda: "R2 192.168.0.90")
    watch = oled.Watch(daemon)
    status = watch.status()
    assert (status.banner, status.bad, status.detail) == ("IDLE", False, "MOTORS 6   30C")
    assert status.volts == pytest.approx(48.0)
    robot.enable()
    assert watch.status().banner == "RUN"
    robot.estop()
    robot.wait_mode(4, 1.0)
    assert (watch.status().banner, watch.status().bad) == ("STOP", True)
    assert oled.run(daemon, height=32, device=str(device), seconds=0.6) == 0
    sent = device.read_bytes()
    assert sent.count(b"\x00\x21") >= 8 and sent.endswith(b"\x00\xae")   # cleared, drawn, cleared again

    picture = tmp_path / "now.png"
    assert oled.run(daemon, picture=str(picture)) == 0 and picture.read_bytes()[:4] == b"\x89PNG"

    # No daemon: said as a fault, with what its log says if that is known.
    monkeypatch.setattr(oled, "last_words", lambda unit="obot-rtd": "NO BOARD NAMED WL")
    gone = oled.Watch(daemon + "_gone").status()
    assert (gone.banner, gone.bad, gone.detail) == ("FAULT", True, "NO BOARD NAMED WL")


def test_why_the_daemon_is_not_running(monkeypatch):
    import subprocess

    def journal(text):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, text, ""))

    journal("Started obot realtime actuator daemon.\nobot-rtd: bus usb   4 frames/cycle\n"
            "obot-rtd: usb: no board named wl; boards present: none\nobot-rtd.service: Failed\n")
    assert oled.last_words() == "NO BOARD NAMED WL"
    journal("obot-rtd: mode idle, fault 0x0\n")
    assert oled.last_words() == "MODE IDLE, FAULT 0X0"
    journal("-- No entries --\n")
    assert oled.last_words() == ""

    def missing(*a, **k):
        raise FileNotFoundError("journalctl")

    monkeypatch.setattr(subprocess, "run", missing)
    assert oled.last_words() == ""


def test_configuration(tmp_path):
    path = tmp_path / "robot.toml"
    path.write_text('[robot]\nname = "x"\n')
    assert load(str(path)).oled == type(load(str(path)).oled)()        # the defaults
    assert (load(str(path)).oled.bus, load(str(path)).oled.address, load(str(path)).oled.height) == (1, 0x3C, 32)
    path.write_text('[oled]\nbus = 0\naddress = 0x3d\nheight = 64\nflip = true\ncontrast = 200\n')
    c = load(str(path)).oled
    assert (c.bus, c.address, c.height, c.flip, c.contrast) == (0, 0x3D, 64, True, 200)
    path.write_text("[oled]\nheight = 48\n")
    with pytest.raises(ValueError, match="height is 32 or 64"):
        load(str(path))
    assert os.path.exists(path)
