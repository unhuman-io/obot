"""What a spoken sentence asks of the robot.

The recogniser (obot.voice.audio) only knows the words in `words()`, and gives back what
was said as those words, with "[unk]" for anything else. `parse` makes a `Command` of that:

    stop                             stop moving and disable (no name needed)
    emergency stop                   emergency stop (no name needed)
    robot enable | disable | reset   reset clears faults and an emergency stop
    robot forward [two meters]       half a metre if no distance is said; 10 cm to 3 m.
                                     Also in centimeters, millimeters, feet, inches, yards
    robot back [ten centimeters]     straight backwards, slowly: 20 cm if no distance is
                                     said; 2 cm to half a metre. Also "move back", "reverse"
    robot turn left | right [ninety degrees], robot turn around, robot look around
                                     a quarter turn if no angle is said; 5 degrees at least
    robot explore                    map by itself
    robot clear map                  forget the map and begin a new one
    robot go home                    drive to where the map began
    robot cancel                     give up the drive, stay enabled
    robot status | battery | voltage | what do you see
    robot quiet | speak              stop and start announcing what happens
    robot ask claude ...             the rest of the sentence is for an AI assistant that has
                                     the robot as its tools (obot.mcp), and answers aloud

Everything but stopping needs the robot's name first, so that talk in the room is not taken
for commands. The name counts at the start of a sentence only ("robot status", "hey robot"), for
people also talk about the robot ("stay away from the robot"). Stopping needs no name: said by
mistake it costs a press of a button, not said when meant it costs more. The name alone
("robot") is answered ("yes?"), and what is said next is taken without it.

The name is `[voice] name`: a word ("robot", "rosie"), or letters and digits as they are
said ("r1" is heard as "r one", and as "are one", which sounds the same). A robot can also
answer to other names (`[voice] also_called`: "robot", unless told otherwise), so that one
need not know which robot it is: wherever a name is taken, a list of them is too. A short name is
often heard in part ("one turn left" for "r one turn left"), or as another word (`[voice]
heard_as`): a part of it, or such a word, counts as the name at the start of a sentence
that is a command, and not otherwise.

Numbers are said as words, also with a point ("point five", "one point two five").
A number that makes no sense ("one seven meters": something was misheard) is not guessed
at, and an amount the robot does not do (ten metres, one degree) is not changed into one it
does: both are answered, and nothing moves.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass

# ("halt" was one too, until it was heard in "voltage" and in a compressor, and never said)
STOP_WORDS = ("stop",)
_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORDS = {"zero", "hundred", "half", "point", *_ONES, *_TEENS, *_TENS}
LENGTHS = {"meter": 1.0, "meters": 1.0, "centimeter": 0.01, "centimeters": 0.01, "millimeter": 0.001,
           "millimeters": 0.001, "foot": 0.3048, "feet": 0.3048, "inch": 0.0254, "inches": 0.0254, "yard": 0.9144,
           "yards": 0.9144}   # m
_OTHER = ("emergency enable disable reset clear faults forward ahead go drive turn rotate left right around look "
          "explore map the room home come back cancel status report battery what do you see quiet silence speak "
          "talk degrees a an and wake up relax voltage volts move back backward backwards reverse forget "
          "ask claude").split()
MIN_FORWARD, MAX_FORWARD = 0.1, 3.0   # m: less is within where the base stops; more is not asked for blind
MIN_BACK, MAX_BACK = 0.02, 0.5        # m: backwards the camera does not look (obot.ui.navigate.Navigator.back)
MIN_TURN, MAX_TURN = 5.0, 360.0       # degrees
# May come before the name; and what the recognisers make of "hey" ("a robot", "high robot").
GREETINGS = ("hey", "hi", "hello", "ok", "okay", "a", "high")
# Right after the name: said about the robot, and not to it ("R1 is going to turn left").
ABOUT = ("is", "was", "has", "had", "will", "does", "did", "goes", "likes")
_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
# Letters that are also words: the recogniser gives one or the other for the same sound.
_SOUNDS_LIKE = {"b": "be", "c": "see", "i": "eye", "o": "oh", "p": "pea", "q": "queue", "r": "are", "t": "tea",
                "u": "you", "y": "why"}


def name_words(name: str | Sequence[str]) -> list[tuple[str, ...]]:
    """The ways the recogniser may give the robot's name: ("robot",) for "robot"; ("r", "one")
    and ("are", "one") for "r1"; for several names, the ways of each."""
    if not isinstance(name, str):
        ways = [way for each in name for way in name_words(each)]
        return list(dict.fromkeys(ways)) or [("robot",)]
    parts: list[tuple[str, ...]] = []
    for part in re.findall(r"[a-z]+|\d", name.lower()):
        if part.isdigit():
            parts.append((_DIGITS[int(part)],))
        elif len(part) == 1:
            parts.append((part, _SOUNDS_LIKE[part]) if part in _SOUNDS_LIKE else (part,))
        else:
            parts.append((part,))
    return list(itertools.product(*parts)) if parts else [("robot",)]


def words(name: str | Sequence[str] = "robot", heard_as: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Every word the recogniser needs to know."""
    return sorted({*itertools.chain(*name_words(name)), *" ".join(heard_as).lower().split(), *STOP_WORDS,
                   *_NUMBER_WORDS, *LENGTHS, *_OTHER})


@dataclass(frozen=True)
class Command:
    # stop estop enable disable clear forward back turn explore home cancel status battery see quiet speak
    # newmap; ask: what follows is for the assistant (the words are not looked at here);
    # name: the name and nothing else; unknown: the name, and nothing that is understood or done
    kind: str
    amount: float = 0.0   # forward, back: metres; turn: degrees, left is positive
    why: str = ""         # unknown: what to say, if it is known what is wrong


def number(said: list[str]) -> float | None:
    """The number in these words ("two", "forty five", "one and a half", "half a", "one
    hundred eighty", "point five", "one point two five"), None if there is none. Raises
    ValueError for number words that are not a number ("one seven")."""
    total, last, after = 0.0, "", 0.0
    found = [word for word in said if word in _NUMBER_WORDS]
    whole = found
    if "point" in found:   # what comes after it: digits, one by one
        at = found.index("point")
        whole, digits = found[:at], found[at + 1:]
        if not digits or any(word not in _DIGITS for word in digits):
            raise ValueError(" ".join(found))
        after = sum(_DIGITS.index(word) * 10.0 ** -(place + 1) for place, word in enumerate(digits))
        if whole == ["zero"]:
            whole = []
    for word in whole:
        if word in _ONES and last in ("", "tens", "hundred"):
            total, last = total + _ONES[word], "ones"
        elif word in _TEENS and last in ("", "hundred"):
            total, last = total + _TEENS[word], "teens"
        elif word in _TENS and last in ("", "hundred"):
            total, last = total + _TENS[word], "tens"
        elif word == "hundred" and last in ("", "ones"):
            total, last = max(total, 1.0) * 100.0, "hundred"
        elif word == "half" and last in ("", "ones", "teens", "tens", "hundred"):
            total, last = total + 0.5, "half"
        elif word == "zero" and len(whole) == 1:
            last = "zero"
        else:
            raise ValueError(" ".join(found))
    return total + after if found else None


def _command(said: list[str]) -> Command:
    """The command in the words after the name."""
    has = said.__contains__
    if not said:
        return Command("name")
    if said[0] == "ask":   # (before anything else: what is asked may have any of the words below in it)
        return Command("ask")
    try:
        amount = number(said)
    except ValueError:
        return Command("unknown", why="sorry, how much?")
    length = next((LENGTHS[word] for word in said if word in LENGTHS), None)
    if has("enable") or has("wake"):
        return Command("enable")
    if has("disable") or has("relax"):
        return Command("disable")
    if has("map") and (has("clear") or has("forget") or has("reset")):
        return Command("newmap")
    if has("reset") or has("clear"):
        return Command("clear")
    if has("around") and has("look"):
        return Command("turn", 360.0)
    if has("turn") or has("rotate") or said[0] in ("left", "right"):
        if has("around"):
            return Command("turn", 180.0)
        if not (has("left") or has("right")):
            return Command("unknown", why="left or right?")
        if length is not None:
            return Command("unknown")
        degrees = 90.0 if amount is None else amount
        if degrees < MIN_TURN:
            return Command("unknown", why=f"{MIN_TURN:g} degrees at least")
        if degrees > MAX_TURN:
            return Command("unknown", why="one turn at most")
        return Command("turn", degrees if has("left") else -degrees)
    if has("forward") or has("ahead"):
        if amount is None:
            amount = 1.0 if length is not None else 0.5   # "forward a foot"; "forward": half a metre
        metres = round(amount * (length or 1.0), 3)
        if metres < MIN_FORWARD:
            return Command("unknown", why=f"{amount_words(MIN_FORWARD)} at least")
        if metres > MAX_FORWARD:
            return Command("unknown", why=f"{amount_words(MAX_FORWARD)} at most")
        return Command("forward", metres)
    if has("explore") or has("map"):
        return Command("explore")
    if has("home") or (has("come") and has("back")):
        return Command("home")
    if has("back") or has("backward") or has("backwards") or has("reverse"):
        if amount is None:
            amount = 1.0 if length is not None else 0.2   # "back a foot"; "back": 20 cm
        metres = round(amount * (length or 1.0), 3)
        if metres < MIN_BACK:
            return Command("unknown", why=f"{amount_words(MIN_BACK)} at least")
        if metres > MAX_BACK:
            return Command("unknown", why=f"{amount_words(MAX_BACK)} at most backwards")
        return Command("back", metres)
    if has("cancel"):
        return Command("cancel")
    if has("status") or has("report"):
        return Command("status")
    if has("battery") or has("voltage") or has("volts"):
        return Command("battery")
    if has("see"):
        return Command("see")
    if has("quiet") or has("silence"):
        return Command("quiet")
    if has("speak") or has("talk"):
        return Command("speak")
    return Command("unknown")


def parse(text: str, name: str | Sequence[str] = "robot", heard_as: tuple[str, ...] | list[str] = (),
          awake: bool = False) -> Command | None:
    """The command in what the recogniser heard, or None if it is not for the robot.
    `awake`: the name was said a moment ago, and need not be said again."""
    heard = text.split()
    while heard and heard[0] in GREETINGS:
        heard = heard[1:]
    said = [word for word in heard if word != "[unk]"]
    if any(word in STOP_WORDS for word in said):
        return Command("estop" if "emergency" in said else "stop")
    ways = name_words(name)
    way = next((way for way in ways if tuple(heard[:len(way)]) == way), None)
    if way:
        rest = heard[len(way):]
        if rest and rest[0] in ABOUT:
            return Command("unknown")
        command = _command([word for word in rest if word != "[unk]"])
        # (the name and something that was not understood is not the name alone)
        return Command("unknown") if command.kind == "name" and rest else command
    # Not the whole name. A part of it, or a word it is taken for, at the start of what is
    # a command all the same:
    weak = [tuple(other.lower().split()) for other in heard_as] + [(word,) for way in ways for word in way]
    for way in weak:
        if way and tuple(said[:len(way)]) == way:
            command = _command(said[len(way):])
            if command.kind not in ("name", "unknown"):
                return command
    if awake and said:
        return _command(said)
    return None


def asked_plainly(text: str, name: str | Sequence[str] = "robot") -> bool:
    """Whether the recogniser heard the whole name and "ask claude" right after it: four words
    or so in a row that it knows, which is not what it makes of noise or of other talk. (So they
    need not be the first it heard; but a name of one word, which it does make of other talk, has
    at most one word before it that it did not know: "hey robot, ask Claude".)"""
    heard = text.split()
    return any(tuple(heard[at:at + len(way) + 2]) == (*way, "ask", "claude")
               for way in name_words(name)
               for at in (range(len(heard)) if len(way) > 1 else range(2 if heard[:1] in (["[unk]"], ["a"]) else 1)))


def asked_in_part(text: str, again: str, name: str | Sequence[str], heard_as: Sequence[str] = ()) -> bool:
    """Whether it was a request to the assistant of which the recogniser heard a part of the name,
    and the second one the name at the start: "one ask claude" and "r one s quad can you" (which is
    what that one, told to expect commands, makes of "ask Claude"). `again` as whisper.as_heard
    gives it."""
    heard, sentence, ways = text.split(), again.split(), name_words(name)
    while sentence and sentence[0] in GREETINGS:
        sentence = sentence[1:]
    parts = {word for way in ways for word in way} | {word for other in heard_as for word in other.lower().split()}
    asks = any(heard[at] in parts and heard[at + 1] == "ask" and (heard[at + 2:at + 3] or ["[unk]"])[0] in
               ("claude", "quiet", "[unk]") for at in range(min(3, len(heard) - 1)))
    return asks and any(tuple(sentence[:len(way)]) == way for way in ways)


def number_words(n: int) -> list[str]:
    """A whole number below a thousand as it is said: 90 is ["ninety"], 145 ["one", "hundred", "forty", "five"]."""
    by_value = {v: k for k, v in {**_ONES, **_TEENS, **_TENS}.items()}
    out = [by_value[n // 100], "hundred"] if n >= 100 else []
    n %= 100
    if n in by_value:
        out.append(by_value[n])
    elif n:
        out += [by_value[n - n % 10], by_value[n % 10]]
    return out or ["zero"]


def amount_words(metres: float | None = None, degrees: float | None = None) -> str:
    """"50 centimetres", "1 metre", "1.5 metres", "90 degrees": for saying back."""
    if degrees is not None:
        return f"{degrees:g} degree{'' if degrees == 1 else 's'}"
    if metres < 0.995:
        return f"{metres * 100:.0f} centimetres"
    return f"{metres:.3g} metre{'' if abs(metres - 1.0) < 0.005 else 's'}"
