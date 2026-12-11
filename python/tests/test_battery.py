"""The battery, from the motor boards' voltage: on its charger or not, too low or not."""

import pytest

from obot.battery import Battery, text


def feed(b, t0, seconds, volts, still=True):
    for t in range(int(seconds)):
        b.update(t0 + t, volts(t0 + t), still)
    return t0 + int(seconds)


def test_climbing_while_still_is_charging_and_a_drop_is_the_charger_off():
    b = Battery()
    t = feed(b, 0, 60, lambda t: 36.8 + 0.00055 * t)           # (r1 on its charger: 2 V an hour)
    assert not b.charging and b.rate is None                     # (not still long enough to tell)
    t = feed(b, t, 140, lambda t: 36.8 + 0.00055 * t)
    assert b.charging and b.rate * 3600 == pytest.approx(2.0, abs=0.1)
    assert "charger" in b.refuse() and "charging" in text(b.describe())
    t = feed(b, t, 10, lambda t: 36.8 + 0.00055 * t - 0.3)      # unplugged: down at once
    assert not b.charging and b.refuse() is None


def test_a_jump_up_standing_still_is_the_charger_put_on():
    b = Battery()
    t = feed(b, 0, 200, lambda t: 36.0)
    assert not b.charging and b.percent is not None
    feed(b, t, 10, lambda t: 36.4)
    assert b.charging


def test_coming_back_up_after_a_drive_is_not_charging():
    b = Battery()
    t = feed(b, 0, 60, lambda t: 35.0, still=False)              # driving: the voltage sags
    rest = 35.0
    # Standing after it: back up quickly at first, then hardly at all.
    t = feed(b, t, 400, lambda s: rest + 0.4 * (1 - 0.5 ** ((s - 60) / 30)) + 0.00002 * (s - 60))
    assert not b.charging, b.describe()


def test_too_low_to_set_off():
    b = Battery(low=34.0, empty=33.0)
    feed(b, 0, 5, lambda t: 33.6)
    assert b.describe()["low"] and not b.describe()["empty"] and b.refuse() is None
    feed(b, 5, 5, lambda t: 32.8, still=False)
    assert "too low" in b.refuse() and "TOO LOW" in text(b.describe())


def test_readings_that_are_no_readings_change_nothing():
    b = Battery()
    for v in (None, 0.0, float("nan")):
        b.update(1.0, v, True)
    assert b.volts is None and text(b.describe()) == "battery: not known" and b.refuse() is None
