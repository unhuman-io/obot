import asyncio
import json
import math
import time

import numpy as np
import pytest

from obot.config import VoiceConfig
from obot.voice import audio
from obot.voice.announce import Announcer, status
from obot.voice.commands import Command, amount_words, parse, words
from obot.voice.service import CAREFUL, Voice, act, seen


def test_what_a_sentence_asks_for():
    assert parse("robot forward one meter") == Command("forward", 1.0)
    assert parse("robot forward") == Command("forward", 0.5)
    assert parse("robot go forward a meter") == Command("forward", 1.0)
    assert parse("robot forward half a meter") == Command("forward", 0.5)
    assert parse("robot forward one and a half meters") == Command("forward", 1.5)
    assert parse("robot forward thirty centimeters") == Command("forward", 0.3)
    assert parse("robot forward one hundred twenty five centimeters") == Command("forward", 1.25)
    assert parse("robot forward two feet") == Command("forward", 0.61)
    assert parse("robot forward a foot") == Command("forward", 0.305)
    assert parse("robot go ahead eighteen inches") == Command("forward", 0.457)
    assert parse("robot forward five hundred millimeters") == Command("forward", 0.5)
    assert parse("robot forward a yard") == Command("forward", 0.914)
    assert parse("robot turn left") == Command("turn", 90.0)
    assert parse("robot turn right forty five degrees") == Command("turn", -45.0)
    assert parse("robot turn left one hundred eighty degrees") == Command("turn", 180.0)
    assert parse("robot turn left five degrees") == Command("turn", 5.0)
    assert parse("robot turn right twelve degrees") == Command("turn", -12.0)
    assert parse("robot turn around") == Command("turn", 180.0)
    assert parse("robot look around") == Command("turn", 360.0)
    assert parse("robot left") == Command("turn", 90.0)
    assert parse("robot turn") == Command("unknown", why="left or right?")
    for said, kind in (("robot enable", "enable"), ("robot wake up", "enable"), ("robot disable", "disable"),
                       ("robot reset", "clear"), ("robot clear faults", "clear"), ("robot explore", "explore"),
                       ("robot map the room", "explore"), ("robot go home", "home"), ("robot come back", "home"),
                       ("robot cancel", "cancel"), ("robot status", "status"), ("robot battery", "battery"),
                       ("robot what do you see", "see"), ("robot quiet", "quiet"), ("robot speak", "speak")):
        assert parse(said) == Command(kind), said


def test_what_it_does_not_do_is_said_and_not_changed_into_something_else():
    # As heard on r1: "forward one seven meter" was driven as three metres, "one degrees" turned as 36.
    assert parse("robot forward one seven meter") == Command("unknown", why="sorry, how much?")
    assert parse("robot forward ten meters") == Command("unknown", why="3 metres at most")
    assert parse("robot forward five centimeters") == Command("unknown", why="10 centimetres at least")
    assert parse("robot turn right one degrees") == Command("unknown", why="5 degrees at least")
    assert parse("robot turn left four hundred degrees") == Command("unknown", why="one turn at most")
    assert parse("robot turn left two meters") == Command("unknown")
    assert parse("robot forward forty forty meters") == Command("unknown", why="sorry, how much?")
    assert parse("robot forward two hundred") == Command("unknown", why="3 metres at most")
    assert act(Command("unknown", why="5 degrees at least"), state("active"), {}) == ([], "5 degrees at least")


def test_backwards_the_map_and_numbers_with_a_point():
    assert parse("robot back") == Command("back", 0.2)
    assert parse("robot move back ten centimeters") == Command("back", 0.1)
    assert parse("robot reverse a foot") == Command("back", 0.305)
    assert parse("robot go backwards half a meter") == Command("back", 0.5)
    assert parse("robot back one centimeter") == Command("unknown", why="2 centimetres at least")
    assert parse("robot back two meters") == Command("unknown", why="50 centimetres at most backwards")
    assert parse("robot come back") == Command("home") and parse("robot go back home") == Command("home")
    assert parse("robot clear map") == Command("newmap") and parse("robot forget the map") == Command("newmap")
    assert parse("robot clear faults") == Command("clear") and parse("robot map the room") == Command("explore")
    assert parse("robot go forward point five meters") == Command("forward", 0.5)
    assert parse("robot forward one point two five meters") == Command("forward", 1.25)
    assert parse("robot forward zero point five meters") == Command("forward", 0.5)
    assert parse("robot turn left twelve point five degrees") == Command("turn", 12.5)
    assert parse("robot forward one point meters") == Command("unknown", why="sorry, how much?")
    assert parse("robot forward point half meters") == Command("unknown", why="sorry, how much?")
    assert {"move", "back", "backwards", "reverse", "forget", "point"} <= set(words("robot"))
    assert act(Command("back", 0.1), state("active"), {}) == (
        [{"type": "nav", "action": "back", "distance": 0.1}], "back 10 centimetres")
    assert act(Command("back", 0.1), state("estop"), {})[0] == []          # (stopped: it does not move)
    assert act(Command("newmap"), state("idle"), {}) == (
        [{"type": "nav", "action": "cancel"}, {"type": "world", "action": "clear"}], "map cleared")
    a = Announcer(battery_low=0.0)
    a.update(state("active"), 0.0)
    assert a.update(state("active", "backing"), 1.0) == []
    assert a.update(state("active", "arrived"), 2.0) == ["arrived"]
    assert a.update(state("active", "backing"), 3.0) == []
    assert a.update(state("active", "failed", "no room behind"), 4.0) == ["I can't: no room behind"]


def test_only_stopping_needs_no_name():
    assert parse("stop") == Command("stop")
    assert parse("robot stop") == Command("stop")
    assert parse("[unk] stop [unk]") == Command("stop")
    assert parse("halt") is None                             # (heard in "voltage", and in noise)
    assert parse("emergency stop") == Command("estop")
    assert parse("forward one meter") is None
    assert parse("enable") is None
    assert parse("[unk] [unk]") is None
    assert parse("") is None
    assert parse("robot [unk]") == Command("unknown")           # spoken to, and not understood
    assert parse("robot") == Command("name")                    # spoken to: "yes?"
    assert parse("robot turn left [unk]") == Command("turn", 90.0)
    assert parse("rosie turn left", name="rosie") == Command("turn", 90.0)
    assert parse("robot turn left", name="rosie") is None


def test_the_name_counts_at_the_start_of_a_sentence_only():
    for about in ("stay away from the robot", "move the robot back a little", "[unk] robot", "the robot turn left",
                  "robot is going to turn left", "robot likes to go forward"):
        assert parse(about) in (None, Command("unknown")), about
    assert parse("move the robot back a little") is None
    assert parse("hey robot turn left") == Command("turn", 90.0) and parse("a robot status") == Command("status")
    assert parse("r one is going forward", name="r1") == Command("unknown")
    assert parse("get the robot to stop") == Command("stop")                  # (stopping: wherever it is said)


def test_talk_about_the_robot_is_not_answered():
    """Pairs from r1's microphone on 2026-12-16 (and some made with Piper), in a room with people
    talking: it had answered each with "yes?" or "sorry?", or moved."""
    from obot.voice.service import choose

    def both(heard, again, score=-0.6, **more):
        return choose(heard, again, score, ["r1", "robot"], ["around"], **more)

    for heard, again, score in (
            ("robot", "Grab it.", -0.81), ("robot", "Drow on stats.", -1.42), ("robot", "Here.", -2.24),
            ("robot", "We have to pick up the USB drive and put it on the cable.", -0.77),
            ("[unk] robot", "And he can throw the robot.", -0.62), ("robot", "First. R1 turn up the robot.", -0.72),
            ("robot", "R1 enable. R1. R1 get the bad.", -0.97), ("robot [unk]", "Robot is in the way again.", -0.07),
            ("around", "And stay away from the robot. R1 go on the right.", -0.7),
            ("robot turn left", "The robot likes to turn left.", -0.2),
            ("move robot back a", "Can you move the robot back a little?", -0.1),
            ("around [unk]", "R1 built since we were last woken", -0.2), ("one", "R1 flat. R1 flat. R1 flat.", -0.48),
            ("one", "R1 is good. I won't get it. I won't get it. R1", -0.81), ("one", "R1.", -1.28),
            ("r one [unk]", "R1 is so funny.", -0.07), ("right", "R1 turn. R1 turn. Scary.", -1.19)):
        assert both(heard, again, score) is None, (heard, again)
    # (after a "yes?" that was for nobody, a word alone took the power off, and let the arm fall)
    assert both("relax", "R1 I understand what R1 is.", -1.46, awake=True) is None
    assert both("relax", "Relax.", awake=True) == Command("disable")
    assert both("robot disable", "") == Command("disable") == both("r nine disable", "R1 to save.", -0.42)
    # Spoken to, it answers.
    assert both("robot", "Robot.") == both("a robot", "Hey robot.") == Command("name")
    assert both("one", "R1. R1. R1. R1. R1. R1. R", -0.39) == both("r one", "L1", -0.84) == Command("name")
    assert both("r one [unk]", "R1 wichus.") == Command("unknown")
    assert both("robot status", "Robot status.") == both("robot status", "", 0.0) == Command("status")
    assert both("a robot status", "Hey robot, status.") == Command("status")
    # With a pause after the name, the second writes two sentences: it is one command.
    assert both("robot forward one meter", "Robot. Forward one meter.") == Command("forward", 1.0)
    assert both("robot", "Robot. What do you see?", -0.32) == Command("see")
    # "robot" is a word the first makes of other talk: by itself it moves nothing.
    assert both("robot turn left", "") is None and both("robot enable", "Who ate the table?") is None
    assert both("robot enable", "Robot, enable.") == Command("enable")


def test_a_request_to_the_assistant_after_a_part_of_the_name():
    from obot.voice.commands import asked_in_part, asked_plainly

    names = ["r1", "robot"]
    assert asked_in_part("one ask quiet [unk]", "r one s quad", names)        # ("R1, ask Claude. Can you ...")
    assert asked_in_part("around ask claude what do see", "r one s quad", names, ["around"])
    assert asked_in_part("five robot ask claude [unk]", "high robot as claw to pick up the lego", names)
    assert not asked_in_part("one ask quiet [unk]", "this is one ask", names)
    assert not asked_in_part("inches left robot an ask", "let us just go up to the robot mask", names)
    assert asked_plainly("[unk] robot ask claude", names) and not asked_plainly("see the robot ask claude", names)


def test_a_robot_answers_to_its_own_name_and_to_robot():
    from obot.config import VoiceConfig
    from obot.voice.commands import asked_plainly, name_words
    from obot.voice.service import choose
    from obot.voice.whisper import as_heard, expect

    names = VoiceConfig(name="r2").names
    assert names == ["r2", "robot"] and VoiceConfig().names == ["robot"]
    assert VoiceConfig(name="r2", also_called=[]).names == ["r2"]
    assert name_words(names) == [("r", "two"), ("are", "two"), ("robot",)]
    assert parse("r two turn left", name=names) == Command("turn", 90.0)
    assert parse("robot turn left", name=names) == Command("turn", 90.0)
    assert parse("robot", name=names) == Command("name")
    assert parse("two forward", name=names) == Command("forward", 0.5)   # (a part of the short name, as before)
    assert parse("rosie forward", name=names) is None
    assert {"r", "are", "two", "robot"} <= set(words(names))
    assert asked_plainly("robot ask claude [unk]", names) and asked_plainly("r two ask claude [unk]", names)
    assert as_heard("R2, turn left. Robot, stop.", names) == ["r two turn left", "robot stop"]
    assert expect(names).startswith("R2 status.") and expect(names).endswith(" Robot status.")
    assert choose("robot enable", "Robot, enable.", -0.3, names) == Command("enable")


def test_a_name_of_letters_and_digits():
    from obot.voice.commands import name_words

    assert name_words("robot") == [("robot",)]
    assert name_words("R1") == [("r", "one"), ("are", "one")]
    assert name_words("r2d2") == [("r", "two", "d", "two"), ("are", "two", "d", "two")]
    assert {"r", "are", "one"} <= set(words("r1")) and "robot" not in words("r1")
    assert parse("r one forward one meter", name="r1") == Command("forward", 1.0)   # its "one" is not a distance
    assert parse("are one forward", name="r1") == Command("forward", 0.5)
    assert parse("are one turn left", name="r1") == Command("turn", 90.0)
    assert parse("[unk] r one status", name="r1") == Command("status")
    assert parse("r one", name="r1") == Command("name")
    assert parse("r one [unk]", name="r1") == Command("unknown")
    assert parse("robot forward", name="r1") is None
    assert parse("stop", name="r1") == Command("stop")


def test_a_name_heard_in_part_counts_at_the_start_of_a_command():
    # As heard on r1, for "r one ...": the recogniser often gives half of a short name, or another word.
    assert parse("one turn left five degrees", name="r1") == Command("turn", 5.0)
    assert parse("are turn left five degrees", name="r1") == Command("turn", 5.0)
    assert parse("r turn right five degrees", name="r1") == Command("turn", -5.0)
    assert parse("one forward one meter", name="r1") == Command("forward", 1.0)
    assert parse("around enable", name="r1", heard_as=["around"]) == Command("enable")
    assert parse("around enable", name="r1") is None
    assert "around" in words("r1", ["around"])
    # ... and nowhere else, and not by itself, and not before what is no command.
    assert parse("turn around", name="r1", heard_as=["around"]) is None
    assert parse("around", name="r1", heard_as=["around"]) is None
    assert parse("one", name="r1") is None
    assert parse("one seven", name="r1") is None
    assert parse("forward one meter", name="r1") is None
    assert parse("half one enable", name="r1") is None
    assert parse("robot forward", name="r1") is None
    # The name was said a moment ago: what comes now needs none.
    assert parse("forward one meter", name="r1", awake=True) == Command("forward", 1.0)
    assert parse("[unk]", name="r1", awake=True) is None
    assert parse("half", name="r1", awake=True) == Command("unknown")


def test_the_recogniser_is_told_every_word_a_command_can_have():
    known = set(words("rosie"))
    for said in ("rosie forward one and a half meters", "rosie turn right one hundred eighty degrees",
                 "emergency stop", "rosie voltage", "rosie what do you see", "rosie map the room",
                 "rosie come back home",
                 "rosie clear faults", "rosie wake up", "rosie look around", "rosie forward thirty centimeters",
                 "rosie forward two feet", "rosie go ahead eighteen inches", "rosie turn left twelve degrees"):
        assert set(said.split()) <= known, said


def test_amounts_said_back():
    assert amount_words(0.5) == "50 centimetres"
    assert amount_words(0.305) == "30 centimetres"
    assert amount_words(1.0) == "1 metre"
    assert amount_words(1.5) == "1.5 metres"
    assert amount_words(degrees=90.0) == "90 degrees"
    assert amount_words(degrees=5.0) == "5 degrees"


def state(mode="idle", nav="idle", note="", **more):
    return {"type": "state", "mode": mode, "faults": ["estop"] if mode == "estop" else [], "warnings": [],
            "nav": {"state": nav, "note": note, "exploring": False}, "bus_voltage": [40.6, 40.7],
            "joints": [{"name": "left_wheel_joint", "faults": []}], "odom": [1.0, 2.0, math.pi / 2],
            "cameras": {"d435": {"error": None}}, **more}


def test_what_is_said_of_what_happens():
    a = Announcer(battery_low=34.0)
    assert a.update(state("idle"), 0.0) == []                    # nothing has changed yet
    assert a.update(state("idle"), 0.1) == []
    assert a.update(state("active"), 1.0) == ["enabled"]
    assert a.update(state("active"), 1.1) == []                  # said once
    assert a.update(state("idle"), 2.0) == ["disabled"]
    assert a.update(state("estop"), 3.0) == ["emergency stop"]
    assert a.update(state("idle"), 4.0) == ["faults cleared"]
    fault = state("fault", faults=["bus_timeout"],
                  joints=[{"name": "left_wheel_joint", "faults": ["over_temperature"]}])
    assert a.update(fault, 5.0) == ["fault: bus timeout, left wheel joint over temperature"]
    # The daemon's warnings are not said: an enabled robot nobody drives always has one.
    assert a.update(state("idle", warnings=["command_stale"]), 6.0) == ["faults cleared"]

    # A robot that is stopped when this starts: said, since nobody may know.
    assert Announcer().update(state("estop"), 0.0) == ["emergency stop"]
    assert Announcer().update(state("active"), 0.0) == ["enabled"]


def test_how_a_drive_ends_is_said():
    a = Announcer()
    a.update(state("active"), 0.0)
    assert a.update(state("active", "planning"), 1.0) == []
    assert a.update(state("active", "driving"), 2.0) == []
    assert a.update(state("active", "driving", "something in the way"), 3.0) == ["something in the way"]
    assert a.update(state("active", "driving", ""), 4.0) == []
    assert a.update(state("active", "arrived"), 5.0) == ["arrived"]
    assert a.update(state("active", "arrived"), 5.1) == []
    a.update(state("active", "looking"), 6.0)
    assert a.update(state("active", "failed", "no room to turn here"), 7.0) == ["I can't: no room to turn here"]
    a.update(state("active", "planning", "mapping: choosing where to look next"), 8.0)
    assert a.update(state("active", "arrived", "mapped all it can reach"), 9.0) == ["mapped all it can reach"]
    a.update(state("active", "driving"), 10.0)
    assert a.update(state("active", "idle", "stopped"), 11.0) == []               # somebody said stop: they know
    a.update(state("active", "driving"), 12.0)
    assert a.update(state("active", "idle", "stopped: someone took the controls"), 13.0) == [
        "stopped: someone took the controls"]


def test_a_low_battery_is_said_and_said_again():
    a = Announcer(battery_low=34.0)
    low = state("active", bus_voltage=[33.4, 33.9])
    assert a.update(state("active"), 0.0) == ["enabled"]
    assert a.update(low, 1.0) == []                               # a dip under load is not yet low
    assert a.update(low, 5.0) == []
    assert a.update(low, 6.5) == ["battery low: 33 volts"]
    assert a.update(low, 30.0) == []
    assert a.update(low, 130.0) == ["battery low: 33 volts"]
    assert a.update(state("active"), 131.0) == []
    assert Announcer().update(low, 100.0) == ["enabled"]          # no threshold set: never said
    assert a.update(state("active", bus_voltage=[0.0, 0.0]), 140.0) == []   # boards that do not say


def test_what_else_is_said():
    a = Announcer()
    a.update(state("idle"), 0.0)
    lost = state("idle", cameras={"d435": {"error": "no frames"}, "front": {"error": None}})
    assert a.update(lost, 1.0) == []                             # it may only be starting
    assert a.update(lost, 8.0) == []
    assert a.update(lost, 9.5) == ["camera d435 is not working"]
    assert a.update(lost, 20.0) == []
    assert a.update(state("idle"), 21.0) == []
    assert a.update(lost, 22.0) == [] and a.update(state("idle"), 25.0) == []    # back before it was said
    assert a.update({"type": "state", "status": {"robot": "waiting"}}, 30.0) == ["the control program is not running"]
    assert a.update(state("idle"), 31.0) == ["the control program is running"]
    assert status(state("active", "driving")) == "enabled. battery 41 volts. driving"
    assert status(state("estop")) == "emergency stop is on. battery 41 volts"
    assert status({"type": "state"}) == "the control program is not running"


def test_what_is_asked_of_the_page_server():
    world = {"correction": [0.0, 0.0, 0.0]}
    messages, reply = act(Command("forward", 1.0), state("idle"), world)
    assert reply == "forward 1 metre"
    assert messages[0]["action"] == "goto"
    assert messages[0]["x"] == pytest.approx(1.0) and messages[0]["y"] == pytest.approx(3.0)   # it faces along y
    # The map's correction of the odometry counts: turned a quarter, and moved.
    messages, _ = act(Command("forward", 1.0), state("idle"), {"correction": [10.0, 0.0, math.pi / 2]})
    assert messages[0]["x"] == pytest.approx(10.0 - 2.0 - 1.0) and messages[0]["y"] == pytest.approx(1.0)

    assert act(Command("turn", -90.0), state("active"), world) == (
        [{"type": "nav", "action": "look", "turns": -0.25}], "turning right 90 degrees")
    assert act(Command("turn", 180.0), state("active"), world)[1] == "turning around"
    assert act(Command("explore"), state("idle"), world, explore_radius=3.0) == (
        [{"type": "nav", "action": "explore", "radius": 3.0}], "mapping")
    assert act(Command("home"), state("idle"), world)[0] == [{"type": "nav", "action": "goto", "x": 0.0, "y": 0.0}]
    assert act(Command("enable"), state("idle"), world) == ([{"type": "request", "request": "enable"}], "")
    assert act(Command("clear"), state("estop"), world) == ([{"type": "request", "request": "clear_faults"}], "")
    assert act(Command("status"), state("active"), world) == ([], "enabled. battery 41 volts")
    assert act(Command("battery"), state("active"), world) == ([], "battery 40.6 volts")
    assert act(Command("unknown"), state("active"), world) == ([], "sorry?")
    assert act(Command("name"), state("active"), world) == ([], "yes?")
    assert act(Command("forward", 0.3), state("idle"), world)[1] == "forward 30 centimetres"
    assert act(Command("turn", 5.0), state("idle"), world) == (
        [{"type": "nav", "action": "look", "turns": 5.0 / 360.0}], "turning left 5 degrees")


def test_stopping_always_goes_through_and_moving_does_not_when_stopped():
    for mode in ("idle", "active", "estop", "fault"):
        messages, _ = act(Command("stop"), state(mode), {})
        assert {"type": "request", "request": "disable"} in messages and {"type": "nav", "action": "cancel"} in messages
        assert act(Command("estop"), state(mode), {})[0] == [{"type": "request", "request": "estop"}]
    assert act(Command("stop"), {"type": "state"}, {})[0]         # even with no state to go by
    for command in (Command("forward", 1.0), Command("turn", 90.0), Command("explore"), Command("home")):
        messages, reply = act(command, state("estop"), {}, name="rosie")
        assert messages == [] and reply == "I can't move: emergency stop is on. say rosie reset"
        assert act(command, state("fault"), {})[0] == []
        assert act(command, {"type": "state"}, {}) == ([], "the control program is not running")
    assert act(Command("enable"), state("estop"), {}) == ([], "I can't: emergency stop is on. say robot reset")


def test_what_the_camera_sees_in_a_sentence():
    names = ["other", "floor", "wall", "shelves", "box"]
    said = [1] * 100 + [2] * 60 + [3] * 30 + [4] * 12 + [0] * 6
    assert seen({"ready": True, "names": names, "said": said}) == "mostly floor, then wall and shelves"
    assert seen({"ready": True, "names": names, "said": [1] * 208}) == "mostly floor"
    assert seen({"ready": True, "names": names, "said": [0] * 208}) == "nothing I know"
    assert seen({"ready": False, "names": [], "said": []}) == "I have no network that tells me what I see"


class Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def make_voice():
    spoken = []
    speaker = audio.Speaker(play=spoken.append)
    voice = Voice(VoiceConfig(), "http://robot:8080", speaker)
    voice.ws = Socket()
    voice.on_state(state("active", "driving"))
    return voice, speaker, spoken


def test_stop_is_done_before_the_sentence_is_over():
    voice, speaker, spoken = make_voice()

    async def said():
        await voice.on_heard("robot", False)                    # so far: nothing to do
        assert voice.ws.sent == []
        await voice.on_heard("robot stop", False)               # the word is there: done at once
        assert {"type": "request", "request": "disable"} in voice.ws.sent
        done = len(voice.ws.sent)
        await voice.on_heard("robot stop", False)
        await voice.on_heard("robot stop", True)                # and not done again when the sentence ends
        assert len(voice.ws.sent) == done
        await voice.on_heard("robot turn left", False)          # nothing else is done early
        assert len(voice.ws.sent) == done
        await voice.on_heard("robot turn left", True)
        assert voice.ws.sent[-1] == {"type": "nav", "action": "look", "turns": 0.25}
        # A "stop" the recogniser then took back still leaves the next sentence heard.
        await voice.on_heard("stop", False)
        await voice.on_heard("", True)
        await voice.on_heard("robot status", True)

    asyncio.run(said())
    speaker.wait()
    speaker.close()
    assert spoken[0] == "enabled" and "stopping" in spoken and "turning left 90 degrees" in spoken
    assert spoken[-1].startswith("enabled. battery")


def test_quiet_says_only_what_is_asked_for_and_what_is_urgent():
    voice, speaker, spoken = make_voice()

    async def said():
        speaker.wait()
        await voice.on_heard("robot quiet", True)
        voice.on_state(state("idle"))                           # "disabled": not said
        await voice.on_heard("robot battery", True)             # an answer: said
        speaker.wait()
        voice.on_state(state("estop"))                          # urgent: said
        speaker.wait()
        await voice.on_heard("robot speak", True)
        speaker.wait()
        voice.on_state(state("idle"))                           # "faults cleared": said again

    asyncio.run(said())
    speaker.wait()
    speaker.close()
    assert spoken == ["enabled", "ok, quiet", "battery 40.6 volts", "emergency stop", "ok", "faults cleared"]


def test_the_speaker_does_not_repeat_itself_and_says_what_is_urgent_first():
    spoken = []
    hold = {"on": True}

    def play(text):
        while hold["on"]:
            time.sleep(0.01)
        spoken.append(text)

    speaker = audio.Speaker(play=play)
    speaker.say("one")
    time.sleep(0.05)                 # "one" is being said
    assert speaker.speaking
    speaker.say("two")
    speaker.say("two")               # waiting already
    speaker.say("one")               # said a moment ago
    speaker.say("emergency stop", urgent=True)
    hold["on"] = False
    speaker.wait()
    speaker.close()
    assert spoken == ["one", "emergency stop", "two"]


def test_the_first_usb_sound_card_is_found(tmp_path, monkeypatch):
    cards = tmp_path / "cards"
    cards.write_text(" 0 [tegrahda       ]: tegra-hda - tegra-hda\n"
                     "                      tegra-hda at 0x70038000 irq 83\n"
                     " 2 [USB            ]: USB-Audio - Jabra SPEAK 410 USB\n"
                     "                      Jabra SPEAK 410 USB at usb-70090000.xusb-2.2.1, full speed\n")
    real_open = open
    monkeypatch.setattr("builtins.open",
                        lambda path, *a, **k: real_open(cards if path == "/proc/asound/cards" else path, *a, **k))
    assert audio.find_device() == "plughw:CARD=USB,DEV=0"


def test_a_recording_at_another_rate_keeps_its_s():
    import numpy as np

    t = np.arange(22050) / 22050.0
    low = audio.resample(np.sin(2 * np.pi * 1000 * t), 22050)
    high = audio.resample(np.sin(2 * np.pi * 9500 * t), 22050)     # more than 16 kHz can hold
    assert len(low) == pytest.approx(16000, abs=2)
    assert np.sqrt(np.mean(low[500:-500] ** 2)) == pytest.approx(0.707, abs=0.03)
    assert np.sqrt(np.mean(high[500:-500] ** 2)) < 0.03             # gone, not turned into a 6.5 kHz tone
    same = np.arange(10.0)
    assert audio.resample(same, audio.RATE) is same


class FakePiper:
    def __init__(self):
        self.made = []

    def synthesize_wav(self, text, recording):
        if "fail" in text:
            raise RuntimeError("no")
        self.made.append(text)
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(22050)
        recording.writeframes(b"\0\0" * 10)


def test_a_sentence_is_played_after_a_moment_of_silence():
    import io
    import wave

    made = io.BytesIO()
    with wave.open(made, "wb") as recording:
        recording.setparams((1, 2, 22050, 0, "NONE", "NONE"))
        recording.writeframes(b"\1\0" * 100)
    longer = audio.with_lead_in(made.getvalue(), 0.5)
    with wave.open(io.BytesIO(longer), "rb") as recording:
        assert recording.getframerate() == 22050 and recording.getnframes() == 11025 + 100
        frames = recording.readframes(recording.getnframes())
    assert frames == bytes(2 * 11025) + b"\1\0" * 100
    assert audio.with_lead_in(made.getvalue(), 0.0) == made.getvalue()
    assert audio.with_lead_in(b"not a recording", 0.5) == b"not a recording"


def test_piper_speaks_keeps_what_it_made_and_espeak_stands_in(tmp_path, monkeypatch):
    piper = FakePiper()
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"")
    monkeypatch.setattr(audio, "load_piper", lambda path: piper)
    monkeypatch.setattr(audio, "SAME_AGAIN_S", 0.0)
    monkeypatch.setattr(audio.Speaker, "_espeak", lambda self, text: b"espeak:" + text.encode())
    played = []
    speaker = audio.Speaker(piper=str(model), kept=str(tmp_path / "kept"), out=played.append)
    speaker.wait_for_piper()
    for text in ("enabled", "enabled", "this will fail", "arrived"):
        speaker.say(text)
        time.sleep(0.02)
        speaker.wait()
    assert piper.made == ["enabled", "arrived"]                   # the second "enabled" was kept
    assert played[0][:4] == b"RIFF" and played[1] == played[0]
    assert played[2] == b"espeak:this will fail" and speaker.piper_error == "RuntimeError: no"
    assert played[3][:4] == b"RIFF"
    assert len(list((tmp_path / "kept").glob("*.wav"))) == 2

    # What is said often is made ahead of time, and then comes without Piper being asked.
    speaker.prepare(["disabled", "enabled"])
    for _ in range(100):
        if "disabled" in piper.made:
            break
        time.sleep(0.05)
    assert piper.made == ["enabled", "arrived", "disabled"]
    speaker.say("disabled")
    time.sleep(0.02)
    speaker.wait()
    speaker.close()
    assert piper.made == ["enabled", "arrived", "disabled"] and played[4][:4] == b"RIFF"

    # No voice file, or no Piper: the plain voice, and nothing said about it.
    plain = audio.Speaker(piper=str(tmp_path / "missing.onnx"), out=played.append)
    plain.say("hello")
    time.sleep(0.02)
    plain.wait()
    plain.close()
    assert played[-1] == b"espeak:hello" and plain.piper_error is None


def test_what_the_microphone_hears_can_be_kept(tmp_path):
    import json
    import wave

    recorder = audio.Recorder(str(tmp_path / "sound"), most_mb=0.01)
    recorder.note(heard="robot status", final=True)
    for _ in range(10):
        recorder.sound(bytes(3200))          # 32 kB in all, and no more than 10 kB are kept
    recorder.close()
    files = sorted((tmp_path / "sound").glob("*.wav"))
    assert len(files) == 1
    with wave.open(str(files[0])) as w:
        assert w.getframerate() == audio.RATE and 3200 <= w.getnframes() * 2 <= 12800
    notes = [json.loads(line) for line in (tmp_path / "sound" / "notes.jsonl").read_text().splitlines()]
    assert notes[0]["heard"] == "robot status" and notes[0]["t"] > 1e9


def test_the_name_alone_is_answered_and_then_no_name_is_needed(monkeypatch):
    from obot.voice import service

    voice, speaker, spoken = make_voice()

    async def said():
        await voice.on_heard("robot", True)
        speaker.wait()
        await voice.on_heard("turn left", True)                 # within a few seconds: taken
        assert voice.ws.sent[-1] == {"type": "nav", "action": "look", "turns": 0.25}
        done = len(voice.ws.sent)
        await voice.on_heard("turn right", True)                # the one after it is not
        assert len(voice.ws.sent) == done
        await voice.on_heard("robot", True)
        monkeypatch.setattr(service, "AWAKE_S", -1.0)
        await voice.on_heard("robot", True)                     # ... nor one that comes too late
        await voice.on_heard("turn right", True)
        assert len(voice.ws.sent) == done

    asyncio.run(said())
    speaker.wait()
    speaker.close()
    assert spoken[1] == "yes?" and "turning left 90 degrees" in spoken and "turning right 90 degrees" not in spoken


def test_it_does_not_take_its_own_voice_for_a_command():
    from obot.voice.service import echo

    assert echo("robot reset", "I can't: emergency stop is on. say robot reset")
    assert echo("r one reset", "I can't move: emergency stop is on. say r1 reset")
    assert echo("[unk] left ninety degrees", "turning left 90 degrees")
    assert echo("one meter", "forward 1 metre")
    assert not echo("robot turn left", "turning left 90 degrees")
    assert not echo("", "enabled") and not echo("[unk]", "enabled")

    voice, speaker, spoken = make_voice()
    hold = {"on": True}
    speaker._play = lambda text: [time.sleep(0.01) for _ in iter(lambda: hold["on"], False)]

    async def said():
        voice.on_state(state("estop"))
        voice.say("I can't: emergency stop is on. say robot reset")
        time.sleep(0.05)
        assert speaker.speaking
        await voice.on_heard("robot reset", True)               # itself, through the microphone: not done
        assert voice.ws.sent == []
        await voice.on_heard("robot status", True)              # somebody else, while it talks: answered
        await voice.on_heard("stop", True)                      # and stopping is always heard
        assert {"type": "request", "request": "disable"} in voice.ws.sent
        hold["on"] = False

    asyncio.run(said())
    speaker.wait()
    speaker.close()


def test_two_recognisers_and_which_is_believed():
    """Pairs as they came from one robot's microphone: what Vosk made of a sentence, and Whisper."""
    from obot.voice.service import choose

    def both(heard, again, score=-0.2, **more):
        return choose(heard, again, score, "r1", ["around"], **more)

    # The second is right where the first is not.
    assert both("r one forward turn centimeters", "R1 forward ten centimeters.") == Command("forward", 0.1)
    assert both("around status", "R1 status.") == Command("status")
    assert both("status", "R1 status.") == Command("status")
    assert both("[unk]", "R1, what do you see?") == Command("see")
    assert both("r what enable", "R1 enable.") == Command("enable")
    assert both("r one turn right degrees", "R1 turn right 5 degrees.") == Command("turn", -5.0)
    # In a short window it says a sentence over and over: once counts.
    assert both("one turn right degrees", "R1 turn right five degrees. R1 turn right five degrees. R1 turn right five"
                ) == Command("turn", -5.0)
    assert both("r what", "R1 R1 R1 R1 R1 R1 R") == Command("name")
    assert both("around voltage", "R1 voltage.") == Command("battery")
    # It was told to expect commands, and makes them of other talk and of noise. What puts
    # power on the motors needs the first to have heard the command's words too: two of
    # them, or the one there is, or one and something of the name.
    assert both("[unk]", "R1 turn left.") is None
    assert both("", "R1 turn left.") is None
    assert both("half", "R1 turn left.") is None                # (a compressor: this enabled a robot)
    assert both("half", "R1 forward.") is None
    assert both("up", "R1 turn left. R1 enable. R1 enable.") is None
    assert both("one", "R1 enable.") is None
    assert both("drive five degrees", "R1 left five degrees.") == Command("turn", 5.0)
    assert both("around yard right", "R1 turn right five degrees.") == Command("turn", -5.0)
    assert both("are ten centimeter", "R1 forward ten centimeters.") == Command("forward", 0.1)
    assert both("around enable", "R1 enable.") == Command("enable")
    assert both("[unk] centimeters", "R1 go forward ten centimeters.", score=-0.09) == Command("forward", 0.1)
    assert both("[unk] centimeters", "R1 go forward ten centimeters.", score=-0.5) is None
    # Not borne out: the first's own, if it heard the whole name before it.
    assert both("r one enable", "R1 turn left.") == Command("enable")
    assert both("r one back", "") == Command("back", 0.2)
    assert both("one enable", "R1 turn left.") is None
    assert both("r back", "") is None                             # ("back": a word it makes of noise)
    assert both("around turn left", "This boss is part of the game.") is None
    # Both heard the same kind of command: as the second has it.
    assert both("r one back", "R1 move back ten centimeters.") == Command("back", 0.1)
    assert both("back cancel", "Move back ten centimeters.", score=-0.72, awake=True) == Command("back", 0.1)
    assert both("r one forward one meter", "R1 go forward 0.5 meters.") == Command("forward", 0.5)
    # Clearing the map cannot be taken back: as careful as with a move.
    assert both("r one clear map", "R1 clear map.") == Command("newmap")
    assert both("forward clear map", "R1 clear the map.") == Command("newmap")
    assert both("half", "R1 clear map.") is None
    # "stop" from the second alone: where there is something to stop.
    assert both("half", "Stop.") is None
    assert both("half", "Stop.", stoppable=True) == Command("stop")
    # "yes?" and "sorry?" need something of the name in what the first heard.
    assert both("[unk]", "R1 is classified reflection. The perfection and dispersion") is None
    assert both("[unk]", "R1 R1 R1 R1 R1") is None
    assert both("r what", "R1") == Command("name")
    assert both("around [unk]", "R1 built since we were last woken") is None
    assert both("are one battery", "R1 better.") == Command("battery")
    assert both("are quiet", "R1 turn left.") is None                         # (noise; and it would go unnoticed)
    assert both("r one quiet", "R1 quiet.") == Command("quiet")
    # A sentence the first cut in two: what it heard in the piece before counts too.
    assert both("meters", "Go forward point five meters.", score=-0.46, awake=True) == Command("unknown")
    assert both("meters", "Go forward point five meters.", score=-0.46, awake=True,
                before="go forward quiet") == Command("forward", 0.5)
    assert both("r one clear map", "R1 cream app.") == Command("unknown")     # (not what cannot be taken back)
    # Where it guessed (a low score), or has nothing, or is not there: the first decides.
    assert both("r one status", "R1 turn left.", score=-1.6) == Command("status")
    assert both("half", "R1 turn left.", score=-1.6) is None
    assert both("r one status", "This boss is part of the game.") == Command("status")
    assert both("r one status", "") == Command("status")
    assert both("[unk]", "") is None
    # The name was said a moment ago.
    assert both("forward", "Forward.", awake=True) == Command("forward", 0.5)
    assert both("room forward turn centimeters", "Move forward ten centimeters.", awake=True) == Command("forward", 0.1)
    assert both("forward", "Forward.") is None
    # (or noise was taken for it: then a word of the first's alone moves nothing)
    assert both("map", "R1 turn left.", awake=True) is None
    assert both("map", "", awake=True) is None
    assert both("map", "Thank you.", awake=True) is None
    assert both("status", "", awake=True) == Command("status")
    assert both("map", None, awake=True) == Command("explore")    # no second recogniser: as the first says


def test_what_whisper_writes_becomes_the_words_commands_are_made_of():
    from obot.voice.whisper import as_heard, expect, log_mel, loud_part

    assert as_heard("R1, turn left 45 degrees. Stop!", "r1") == ["r one turn left forty five degrees", "stop"]
    assert as_heard("R1 forward 1.5 metres", "r1") == ["r one forward one point five meters"]
    assert as_heard("Go forward .5 meters. Stop.", "r1") == ["go forward point five meters", "stop"]
    assert as_heard("Robot, what do you see?", "robot") == ["robot what do you see"]
    assert as_heard("  ", "r1") == []
    assert expect("r1").startswith("R1 status. R1 forward") and expect("rosie").startswith("Rosie status.")

    import numpy as np

    sound = np.zeros(48000, np.int16)
    sound[16000:24000] = (3000 * np.sin(np.arange(8000) * 0.3)).astype(np.int16)
    part = loud_part(sound)
    assert abs(len(part) - (8000 + 2 * 0.3 * 16000)) <= 1600    # the sound, 0.3 s either side
    assert len(loud_part(np.zeros(48000, np.int16))) == 48000   # nothing loud: all of it
    mel = log_mel(sound.astype(np.float32) / 32768)
    assert mel.shape == (80, 800) and mel.dtype == np.float32
    assert mel[:, 100:150].mean() > mel[:, 200:290].mean() + 0.1   # where the sound is
    assert not mel[:, 310:].any()                                  # after it: nothing


def bare_listener(recogniser, got, spotter=None, driving=None):
    listener = audio.Listener.__new__(audio.Listener)
    listener._recogniser, listener._partial, listener.heard = recogniser, "", lambda *a: got.append(a)
    listener._sound, listener._fed, listener._since = __import__("collections").deque(), 0, 0
    listener._lock = __import__("threading").Lock()
    listener._spotter, listener.driving = spotter, driving
    listener._spotting, listener._spotter_rests, listener._spotted = False, 0.0, 0
    return listener


class EveryFourth:
    """A recogniser that ends a sentence with every fourth piece of sound."""

    def __init__(self, text="robot status", partial="robot"):
        self.fed, self.text, self.partial = 0, text, partial

    def AcceptWaveform(self, sound):
        self.fed += 1
        return self.fed % 4 == 0

    def Result(self):
        return json.dumps({"text": self.text})

    def PartialResult(self):
        return json.dumps({"partial": self.partial})

    def FinalResult(self):
        return '{"text": ""}'

    def Reset(self):
        self.fed = 0


def test_a_finished_sentence_comes_with_the_sound_not_yet_understood():
    got = []
    listener = bare_listener(EveryFourth(), got)
    for n in range(4):
        listener.feed(bytes([n]) * 3200)
    assert [g[:2] for g in got] == [("robot", False), ("robot status", True)]
    assert got[0][2] is None
    assert got[1][2] == b"".join(bytes([n]) * 3200 for n in range(4))
    assert listener.fed == pytest.approx(0.4)
    # Nothing was made of it (the recogniser cut a sentence in two, over noise): the next
    # sentence comes with that sound as well.
    for n in range(4, 8):
        listener.feed(bytes([n]) * 3200)
    assert got[3][2] == b"".join(bytes([n]) * 3200 for n in range(8))
    # It was understood: the next comes without.
    listener.understood(listener.fed)
    for n in range(8, 12):
        listener.feed(bytes([n]) * 3200)
    assert got[5][2] == b"".join(bytes([n]) * 3200 for n in range(8, 12))
    # And never with more than the last SENTENCE_S.
    for n in range(100):
        listener.feed(bytes([n]) * 3200)
    assert len(got[-1][2]) == audio.SENTENCE_S * audio.RATE * 2
    assert got[-1][2][-3200:] == bytes([99]) * 3200


def test_stop_is_listened_for_by_itself_while_the_robot_drives():
    got, driving = [], [False]
    spotter = EveryFourth(text="stop", partial="stop")
    listener = bare_listener(EveryFourth(text="", partial=""), got, spotter, lambda: driving[0])
    for _ in range(8):
        listener.feed(bytes(3200))
    assert got == [] and spotter.fed == 0                 # standing: it is not asked
    driving[0] = True
    for _ in range(audio.SPOTTER_STANDS - 1):
        listener.feed(bytes(3200))
    assert got == []                                      # the word has to stand
    listener.feed(bytes(3200))
    assert got == [("stop", False, None)]
    for _ in range(8):
        listener.feed(bytes(3200))
    assert len(got) == 1                                  # and is said once
    for _ in range(int(audio.SPOTTER_REST_S * 10)):
        listener.feed(bytes(3200))
    assert len(got) == 2


def test_what_the_spotter_hears_stops_the_robot_and_the_sentence_is_not_answered_twice():
    voice, speaker, spoken = make_voice()
    assert voice.driving and voice.stoppable
    answered = []
    voice.understood = answered.append

    async def said():
        await voice.on_heard("stop", False, None, 3.0)            # the spotter
        assert {"type": "request", "request": "disable"} in voice.ws.sent
        done = len(voice.ws.sent)
        await voice.on_heard("r one status", True, b"", 3.5)      # what the other made of the same sentence
        assert len(voice.ws.sent) == done
        assert answered == [3.0, 3.5]                             # that sound is not heard again

    asyncio.run(said())
    speaker.close()
    voice.on_state(state("idle"))
    assert not voice.driving and not voice.stoppable
    voice.on_state(state("active"))
    assert not voice.driving and voice.stoppable


# --- asking the assistant ---------------------------------------------------------------------


def test_a_sentence_for_the_assistant_is_not_a_command():
    assert {"ask", "claude"} <= set(words("robot"))
    for said in ("robot ask claude what do you see", "robot ask claude to turn left and go forward two meters",
                 "robot ask [unk] the [unk]", "robot ask"):
        assert parse(said) == Command("ask"), said
    assert parse("ask claude what do you see") is None                   # not without the name
    assert parse("robot what do you see") == Command("see")              # and "ask" has to be said
    assert parse("robot ask claude to stop") == Command("stop")          # stopping comes first, always
    assert "ask" in CAREFUL


class Ear:
    """A second recogniser that says what it is told to."""

    def __init__(self, command="", free="", score=-0.2):
        self.command, self.free, self.score, self.asked = command, free, score, []

    def hear(self, sound, asked=False):
        self.asked.append(asked)
        return (self.free if asked else self.command), self.score


def test_what_is_asked_goes_to_the_assistant_and_its_answer_is_spoken():
    voice, speaker, spoken = make_voice()
    sound = (np.zeros(16000, np.int16) + 1000).tobytes()
    speaker.wait()
    spoken.clear()

    async def said():
        # Both recognisers heard "ask": the sentence is heard once more as plain speech, and that is passed on.
        voice.whisper = Ear("R1 ask Claude to count the boxes.", "Robot, ask Claude to count the boxes in this room.")
        voice.config.name = "robot"
        voice.whisper.command = "Robot ask Claude to count the boxes."
        await voice.on_heard("robot ask claude [unk] the [unk] [unk] room", True, sound)
        assert voice.whisper.asked == [False, True]
        assert voice.ws.sent == [{"type": "ask", "text": "Robot, ask Claude to count the boxes in this room.",
                                  "heard": "robot ask claude [unk] the [unk] [unk] room"}]
        # Nothing drives, enables or is said for it by the voice itself ...
        speaker.wait()
        assert spoken == []
        # ... until the page server says whether an assistant took it.
        voice.on_message({"type": "asked", "listeners": 1})
        voice.on_message({"type": "say", "text": "I count four boxes."})
        speaker.wait()
        assert spoken == ["asking Claude", "I count four boxes."]
        voice.on_message({"type": "asked", "listeners": 0})
        voice.on_message({"type": "say"})                    # (nothing to say: nothing said)
        voice.on_message({"type": "info"})
        speaker.wait()
        assert spoken[2:] == ["Claude is not listening"]

        # Only one of them heard "ask", and not the name before it: talk in the room, not a request.
        voice.ws.sent.clear()
        voice.whisper = Ear("I'll ask Claude about the boxes.", "I'll ask Claude about the boxes.")
        await voice.on_heard("[unk] [unk] the [unk]", True, sound)
        assert voice.ws.sent == []
        # A request the second recogniser makes nothing of is not passed on as noise.
        voice.whisper = Ear("", "")
        await voice.on_heard("robot ask claude [unk]", True, sound)
        speaker.wait()
        assert voice.ws.sent == [] and spoken[-1] == "sorry?"
        # What the robot says itself is not taken for a request (its own voice comes back in the microphone).
        voice.whisper = Ear("Robot ask Claude to count.", "Robot ask Claude to count.")
        voice.on_message({"type": "say", "text": "you can say robot ask claude to count"})
        await voice.on_heard("robot ask claude", True, sound)
        assert voice.ws.sent == []

    asyncio.run(said())


def test_a_long_request_is_taken_whole_and_once():
    from obot.voice.commands import asked_plainly

    assert asked_plainly("r one ask claude [unk] the [unk]", "r1") and asked_plainly("[unk] robot ask claude")
    assert asked_plainly("are one ask claude", "r1")                    # (the name as it is also heard)
    assert not asked_plainly("reset ask claude [unk]", "r1") and not asked_plainly("r one [unk] ask claude", "r1")
    assert not asked_plainly("r one ask", "r1") and not asked_plainly("", "r1")

    voice, speaker, spoken = make_voice()
    voice.config.name = "robot"
    piece = (np.zeros(32000, np.int16) + 1000).tobytes()                # the 2 s the first piece came with
    whole = (np.zeros(96000, np.int16) + 1000).tobytes()                # the 6 s the request took
    asked_for = []

    def recent(since):
        asked_for.append(since)
        return whole

    class LongEar(Ear):
        def hear(self, sound, asked=False):
            self.lengths = [*getattr(self, "lengths", []), (asked, len(sound))]
            return super().hear(sound, asked)

    async def said():
        voice.recent, voice.fed, understood = recent, lambda: 16.0, []
        voice.understood = understood.append
        # The second recogniser, expecting commands, makes "battery" of it: the first heard the name and
        # "ask claude" in a row, and that decides.
        voice.whisper = LongEar("Robot as clawed how much battery is left.",
                                "Robot, ask Claude how much battery is left and how long that will last.")
        began = time.monotonic()
        await voice.on_heard("robot ask claude home up battery left", True, piece, 12.0)
        assert time.monotonic() - began >= 1.0                           # it waited for the speaker to finish
        assert asked_for == [10.0]                                       # from where the first piece began
        assert voice.whisper.lengths == [(False, 32000), (True, 96000)]  # the whole of it, heard as plain speech
        assert voice.ws.sent == [{"type": "ask", "heard": "robot ask claude home up battery left",
                                  "text": "Robot, ask Claude how much battery is left and how long that will last."}]
        assert understood[-1] == 16.0
        # The pieces that follow belong to the same request: nothing more is done with them.
        await voice.on_heard("battery [unk]", True, whole, 14.5)
        await voice.on_heard("robot battery", True, whole, 16.0)
        assert len(voice.ws.sent) == 1 and len(voice.whisper.lengths) == 2
        # What is said after that is heard as ever.
        voice.whisper = Ear("Robot battery.")
        await voice.on_heard("robot battery", True, piece, 20.0)
        speaker.wait()
        assert spoken[-1].startswith("battery") or spoken[-1] == "I don't know"

    asyncio.run(said())
