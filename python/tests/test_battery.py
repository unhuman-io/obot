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
    t = feed(b, t, 300, lambda t: 36.8 + 0.00055 * t)           # (settled, and climbing for CONFIRM_S)
    assert b.charging and b.rate * 3600 == pytest.approx(2.0, abs=0.1)
    assert "charger" in b.refuse() and "charging" in text(b.describe())
    t = feed(b, t, 10, lambda t: 36.8 + 0.00055 * t - 0.3)      # unplugged: down at once
    assert not b.charging and b.refuse() is None


def test_near_full_the_climb_slows_and_it_is_still_on_its_charger():
    b = Battery()
    t = feed(b, 0, 900, lambda t: 40.0 + 0.0006 * t)             # climbing (no jump seen: on since boot)
    assert b.charging
    top = 40.0 + 0.0006 * t
    t = feed(b, t, 1200, lambda s: top + 0.00001 * (s - 900))     # the charger tapers off: hardly climbs
    assert b.charging, b.describe()
    t = feed(b, t, 600, lambda s: top + 0.012 - 0.0004 * (s - t))  # sinking: it was taken off
    assert not b.charging


def test_sinking_back_after_the_charger_is_not_counted_as_use():
    e = Battery()
    wall = 1000.0
    for s in range(600):                                         # on the charger
        e.update(s, 38.0 + 0.0006 * s, True, wall=wall + s)
    top = 38.0 + 0.0006 * 600
    for s in range(600, 600 + 2400):                             # off: sinks back fast, then barely
        e.update(s, top - 0.3 - 0.6 * (1 - 0.5 ** ((s - 600) / 600)), True, wall=wall + s)
    assert not e.charging and e.use_per_h() is None              # (too soon after the charger to tell)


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


def test_coming_back_up_after_a_drive_from_before_it_started_is_not_charging():
    b = Battery()                                                # (the page server restarted just after a drive)
    said = set()
    for s in range(400):
        b.update(s, 35.4 - 0.25 * 0.5 ** (s / 40), True)
        said.add(b.charging)
    assert said == {False}, b.describe()


def test_the_load_coming_off_after_a_drive_is_not_the_charger():
    b = Battery()                                                # (r1 on 2026-12-11, after exploring)
    t = feed(b, 0, 300, lambda t: 39.0)
    for s in range(t, t + 60):                                   # driving, enabled: the voltage sags
        b.update(s, 38.7, False, enabled=True)
    t += 60
    for s in range(t, t + 5):                                    # stopped, still enabled
        b.update(s, 38.75, True, enabled=True)
    t += 5
    said = set()
    for s in range(t, t + 400):                                  # switched off: back up 0.3 V at once
        b.update(s, 39.05 - 0.0004 * (s - t), True, enabled=False)
        said.add(b.charging)
    assert said == {False} and b.refuse() is None, b.describe()


def test_sinking_is_off_the_charger_however_it_came_to_be_thought_on():
    b = Battery()
    t = feed(b, 0, 200, lambda t: 38.0)
    t = feed(b, t, 10, lambda t: 38.4)                           # a jump up: the charger, it seems
    assert b.charging
    feed(b, t, 400, lambda s: 38.4 - 0.0004 * (s - t))           # but it sinks, 1.4 V an hour
    assert not b.charging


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


def test_how_full_at_rest_on_the_charger_and_while_driving():
    from obot.battery import percent_at

    b = Battery()
    feed(b, 0, 150, lambda t: 37.0)                              # at rest: by the curve
    assert b.percent == pytest.approx(percent_at(37.0, 10)) and b.describe()["state"] == "resting"
    t = feed(b, 150, 10, lambda t: 37.4)                         # charger on: up 0.4 V at once
    assert b.charging and b.offset == pytest.approx(0.4)
    assert b.percent == pytest.approx(percent_at(37.0, 10), abs=1.0)   # (what the charger adds, taken off)
    feed(b, t, 10, lambda t: 37.0)                               # off again
    b2 = Battery()
    feed(b2, 0, 150, lambda t: 37.0)
    before = b2.percent
    feed(b2, 150, 30, lambda t: 35.5, still=False)               # driving: it sags, the estimate stands
    assert b2.percent == before and b2.describe()["held"] and b2.describe()["state"] == "in use"
    assert "as at rest before driving" in text(b2.describe())


def test_time_to_full_and_to_empty():
    b = Battery()
    feed(b, 0, 360, lambda t: 37.0 + 0.0006 * t)                 # charging, 2.2 V/h
    assert b.to_full_h() == pytest.approx((41.5 - b.volts) / (0.0006 * 3600) + 0.5, rel=0.05)
    assert "full in about" in text(b.describe())
    # Off the charger, used for an hour from 39 V down to 37 V, readings every second with the time of day.
    e = Battery()
    for s in range(3600):
        e.update(s, 39.0 - 2.0 * s / 3600, True, wall=1000.0 + s)
    use = e.use_per_h()
    assert use == pytest.approx(percent_at_(39.0) - percent_at_(37.0), rel=0.15)
    assert e.to_empty_h() == pytest.approx((e.percent - percent_at_(33.0)) / use, rel=0.01)
    assert len(e.history()) == pytest.approx(3600 / e.EVERY_S, abs=2)


def percent_at_(volts):
    from obot.battery import percent_at
    return percent_at(volts, 10)


def test_readings_kept_from_before_are_taken_up():
    b = Battery()
    kept = [{"t": 100.0 + 30 * k, "volts": 37.0, "percent": 40.0, "charging": False, "still": True} for k in range(5)]
    b.take_up(kept)
    assert b.history() == kept and b.percent == 40.0             # (until it has one of its own)
    b.update(1.0, 38.0, True, wall=400.0)
    assert b.history()[-1]["t"] == 400.0


def test_a_current_sensor_says_it_outright():
    b = Battery()
    b.update(0.0, 37.6, True, amps=-2.0)                         # 2 A into it: charging
    assert b.charging and b.resting == pytest.approx(37.6 - 2.0 * b.RESISTANCE)
    b.update(1.0, 36.5, False, amps=5.0)                         # driving, 5 A out: no need to wait
    assert not b.charging and b.percent == pytest.approx(percent_at_(36.5 + 5.0 * b.RESISTANCE))
    assert b.describe()["measured"] and "estimated" not in text(b.describe())
