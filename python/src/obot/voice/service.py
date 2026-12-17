"""`obot voice`: hears commands and does them, and says what happens to the robot.

It is one more operator of the page server (obot ui), like a browser: it reads the states
the page server sends and asks for the same things a page's buttons do. So a spoken
"forward one meter" is the page's drive to a point on the map, with its plan, its margins
and its stopping for what is in the way; and nothing here writes to the motors.

The parts: obot.voice.commands (what a sentence asks for), obot.voice.announce (what is
worth saying of a state), obot.voice.audio (microphone, recogniser, loudspeaker), and `act`
below (what to ask of the page server for a command, and what to say back).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import time

import numpy as np

from .announce import NAV_ACTIVE, Announcer, battery_of, status
from .commands import (
    _DIGITS,
    ABOUT,
    GREETINGS,
    STOP_WORDS,
    Command,
    amount_words,
    asked_in_part,
    asked_plainly,
    name_words,
    number_words,
    parse,
)

URGENT = ("emergency stop", "fault", "battery low", "the control program")
AWAKE_S = 7.0    # after the name alone: what is said within this needs no name
ECHO_S = 1.5     # what is heard this long after the robot spoke may be the robot
# What puts power on the motors, what cannot be taken back, and what would go unnoticed (a robot
# that no longer says what happens): not done on one recogniser's word
# (and "ask": an assistant that takes noise for a request may drive the robot on it)
CAREFUL = ("forward", "back", "turn", "explore", "home", "enable", "clear", "newmap", "quiet", "ask")
# What the first recogniser heard this long ago still counts with what it hears now (audio.SENTENCE_S).
PIECES_S = 6.0
NAMED = -1.0        # and below this, its "R1" is no reason to answer where the first heard a part of the name only
SURE = -0.3         # mean log probability of the second recogniser's words: above, it is seldom wrong
STOP_ONCE_S = 2.5   # after a "stop" acted on while it was said: the sentence it was in is not heard again
ASK_QUIET_S = 1.2   # a request to the assistant is over when nothing has been heard for this long
ASK_MOST_S = 12.0   # and is not waited for longer than this
# What is said often, whatever happens: made ready when the voice starts (obot.voice.audio.Speaker.prepare).
OFTEN = ("enabled", "disabled", "emergency stop", "faults cleared", "arrived", "stopping", "sorry?", "cancelled",
         "yes?", "sorry, how much?", "left or right?", "5 degrees at least", "3 metres at most",
         "10 centimetres at least", "mapping", "going home", "turning around", "looking around",
         "turning left 90 degrees", "turning right 90 degrees", "turning left 45 degrees",
         "turning right 45 degrees", "forward 50 centimetres", "forward 1 metre", "already enabled",
         "back 10 centimetres", "back 20 centimetres", "map cleared", "2 centimetres at least",
         "50 centimetres at most backwards", "I can't: no room behind",
         "already disabled", "no faults", "ok", "ok, quiet", "something in the way", "mapped all it can reach",
         "I can't: no room to turn here", "I can't: no way there that has been seen to be free",
         "I have lost the robot's program", "the control program is not running",
         "the control program is running", "asking Claude", "Claude is not listening")


def pose(state: dict, world: dict) -> tuple[float, float, float] | None:
    """Where the base is on the map: x, y (m), yaw (rad); None if the state does not say."""
    odom = state.get("odom")
    if not odom:
        return None
    cx, cy, cyaw = (world or {}).get("correction", (0.0, 0.0, 0.0))
    x, y, yaw = odom
    c, s = math.cos(cyaw), math.sin(cyaw)
    return cx + c * x - s * y, cy + s * x + c * y, yaw + cyaw


def act(command: Command, state: dict, world: dict, name: str = "robot",
        explore_radius: float = 4.0) -> tuple[list[dict], str]:
    """For a command: the messages to send to the page server, and what to say back
    ("" where the change that follows is announced anyway)."""
    mode = state.get("mode")
    kind = command.kind
    if kind == "estop":
        return [{"type": "request", "request": "estop"}], "emergency stop"
    if kind == "stop":
        return [{"type": "nav", "action": "cancel"}, {"type": "request", "request": "disable"}], "stopping"
    if kind in ("status", "battery", "quiet", "speak", "see", "unknown"):
        if kind == "status":
            return [], status(state)
        if kind == "battery":
            volts = battery_of(state)
            return [], f"battery {volts:.1f} volts" if volts is not None else "I don't know"
        return [], {"quiet": "ok, quiet", "speak": "ok", "see": "", "unknown": command.why or "sorry?"}[kind]
    if kind == "name":
        return [], "yes?"
    if mode is None:
        return [], "the control program is not running"
    stopped = "emergency stop is on" if mode == "estop" else "there is a fault" if mode == "fault" else ""
    if kind == "enable":
        if stopped:
            return [], f"I can't: {stopped}. say {name} reset"
        return [{"type": "request", "request": "enable"}], "already enabled" if mode == "active" else ""
    if kind == "disable":
        return ([{"type": "nav", "action": "cancel"}, {"type": "request", "request": "disable"}],
                "" if mode == "active" else "already disabled")
    if kind == "clear":
        return [{"type": "request", "request": "clear_faults"}], "" if stopped else "no faults"
    if kind == "newmap":
        return [{"type": "nav", "action": "cancel"}, {"type": "world", "action": "clear"}], "map cleared"
    if kind == "cancel":
        return [{"type": "nav", "action": "cancel"}], "cancelled"
    if stopped:   # what is left moves the robot
        return [], f"I can't move: {stopped}. say {name} reset"
    if kind == "turn":
        degrees = command.amount
        said = ("turning around" if abs(degrees) == 180 else "looking around" if abs(degrees) == 360 else
                f"turning {'left' if degrees > 0 else 'right'} {amount_words(degrees=abs(degrees))}")
        return [{"type": "nav", "action": "look", "turns": degrees / 360.0}], said
    if kind == "explore":
        return [{"type": "nav", "action": "explore", "radius": explore_radius}], "mapping"
    if kind == "home":
        return [{"type": "nav", "action": "goto", "x": 0.0, "y": 0.0}], "going home"
    if kind == "back":
        return [{"type": "nav", "action": "back", "distance": command.amount}], f"back {amount_words(command.amount)}"
    if kind == "forward":
        here = pose(state, world)
        if here is None:
            return [], "I don't know where I am"
        x, y, yaw = here
        return ([{"type": "nav", "action": "goto", "x": x + command.amount * math.cos(yaw),
                  "y": y + command.amount * math.sin(yaw)}], f"forward {amount_words(command.amount)}")
    return [], "sorry?"


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("s") and len(word) > 3 else word   # "meters" is "meter"


def _sentences(again: str, name: str | list[str]) -> list[str]:
    """What the second recogniser wrote, sentence by sentence; a name that stands by itself
    belongs to what follows it ("Robot. Forward one meter." is one command, said with a pause)."""
    from .whisper import as_heard

    ways, out = name_words(name), []
    for sentence in as_heard(again, name):
        words = sentence.split()
        before = [word for word in out[-1].split() if word not in GREETINGS] if out else []
        if any(tuple(before) == way for way in ways) and not any(tuple(words[:len(way)]) == way for way in ways):
            out[-1] += " " + sentence
        else:
            out.append(sentence)
    return out


def choose(heard: str, again: str | None, score: float, name: str | list[str] = "robot", heard_as=(),
           awake: bool = False, least: float = -1.3, stoppable: bool = False, before: str = "") -> Command | None:
    """The command in a sentence that two recognisers heard: `heard` by the one that listens
    all the time and knows only the commands' words (Vosk), `again` with its `score` by the
    one that hears a whole sentence afterwards (obot.voice.whisper; "" if it made out
    nothing, None if there is none). `before`: what the first made of the pieces before
    this one that the second heard again with it (over noise it cuts a sentence up).

    The second is right far more often, so what it says goes, as far as the first bears it
    out. For it was told to expect commands, and makes them of other talk and of noise: of
    a compressor it made "R1 turn left" while the first made "half", and a robot enabled
    itself and tried to turn. So:

    - Where both heard the same kind of command, it is done as the second has it (the
      first heard "back", the second "move back ten centimeters").
    - What puts power on the motors, cannot be taken back or would go unnoticed (CAREFUL:
      a move, enable, reset, clearing the map, quiet) is done if the first heard, of the
      words that make the command, two (or the one there is); or one, and something of
      the name, or the second is sure of itself (SURE).
    - "stop" is taken from the second alone if there is something to stop (`stoppable`).
    - "yes?" and "sorry?" are for who speaks to the robot, and not about it (`_answers`);
      but where the second made nothing of what came after the name, and the first
      something that only makes the robot speak ("r one battery", "R1 better"), that is done.
    - What only makes it speak is done as the second says.

    Where the second has nothing, or is not borne out, the first decides: but nothing
    CAREFUL unless it heard the whole name before it. A word without the name (`awake`),
    or after a part of it, the second has to have heard as that kind of command too. So it
    has after a name of one word ("robot"): knowing only the commands' words, the first
    makes that of much that is said. And "disable", without any name: it lets the arm fall.
    (Noise was taken for the name, answered, and the next noise, "map", would have set
    the robot exploring; and "back" is a word the first makes of noise often.)"""
    first = parse(heard, name, heard_as, awake)
    words = heard.split()
    ways = name_words(name)
    whole = any(tuple(words[:len(way)]) == way for way in ways if len(way) > 1 or again is None)
    # (not after the whole name, something to be careful with, and a second recogniser to ask)
    unnamed = again is not None and first is not None and not whole and (
        first.kind in CAREFUL or (first.kind == "disable" and parse(heard, name, heard_as) is None))
    second, said = None, []
    for sentence in _sentences(again, name) if again and score >= least else []:
        # (said twice over, as it does in a short window: once)
        tokens = sentence.split()
        for way in name_words(name):
            while tuple(tokens[len(way):2 * len(way)]) == way == tuple(tokens[:len(way)]):
                tokens = tokens[len(way):]
            if tuple(tokens[:len(way)]) == way and all(word in way for word in tokens[len(way):]):
                tokens = tokens[:len(way)]   # ("R1 R1 R", cut off in the middle of the next)
        second = parse(" ".join(tokens), name, heard_as, awake)
        if second is not None:
            said = tokens
            break
    answers = again is None or _answers(heard, again if score >= least else "", score, name, heard_as, whole)
    unclear = awake and first is not None and first.kind == "unknown"
    if first is not None and first.kind in ("name", "unknown") and not first.why and not answers:
        first = None
    if second is None or (second == first and second.kind not in ("name", "unknown")):
        return None if unnamed and second is None else first
    if first is not None and second.kind == first.kind:
        return second
    if unnamed:
        first = None
    names = {_stem(word) for way in name_words(name) for word in way}
    names |= {_stem(word) for other in heard_as for word in other.lower().split()}
    own_words = {_stem(word) for word in f"{before} {heard}".split() if word != "[unk]"}
    of_the_name = bool(own_words & names)
    if second.kind == "unknown" and not second.why and first is not None and first.kind not in CAREFUL:
        return first   # (the second made nothing of it, and the first something that only makes it speak)
    if second.kind == "unknown" and second.why:   # (a command, but for how much or which way)
        bears = bool(own_words & ({_stem(word) for word in said} - names))
        return second if bears and (of_the_name or first is not None) else None
    if second.kind in ("name", "unknown"):
        return second if answers else None
    if second.kind in ("stop", "estop"):
        return second if stoppable else first
    if second.kind in CAREFUL:
        asked = {_stem(word) for word in said} - names
        both = own_words & asked
        if len(both) >= min(2, len(asked)) or (both and (of_the_name or score >= SURE)):
            return second
        # (just after "yes?", a command that was not borne out: "sorry?", so that it is said again)
        return Command("unknown") if first is None and unclear else first
    return second


def _answers(heard: str, again: str, score: float, name: str | list[str], heard_as, whole: bool) -> bool:
    """Whether a sentence in which there was a name and no command is to be answered ("yes?",
    "sorry?"): whether the robot was spoken to, and not about.

    - `whole`, the first recogniser heard the whole of a name like "r one" at the start: yes.
    - It heard a part of it ("one"): if all the second heard is the name, and it was not guessing.
    - It heard a name of one word ("robot"): if that is all the second heard too. ("Robot is
      stuck again" is said about it; and the first makes "robot" of "grab it".)"""
    ways = name_words(name)
    sentences = [sentence.split() for sentence in _sentences(again, name)]
    for sentence in sentences:
        while sentence and sentence[0] in GREETINGS:
            del sentence[0]
    if any(tuple(sentence[:len(way)]) == way and sentence[len(way):len(way) + 1] and sentence[len(way)] in ABOUT
           for way in ways for sentence in sentences[:1]):
        return False
    if whole:
        return True
    words = set(heard.split())
    if not sentences:
        return False
    if any(len(way) == 1 and way[0] in words and sentences[0] == list(way) for way in ways):
        return True
    own = {word for way in ways if len(way) > 1 for word in way}
    parts = own | {word for other in heard_as for word in other.lower().split()}
    return score >= NAMED and bool(words & parts) and all(set(sentence) <= own for sentence in sentences)


def echo(heard: str, spoken: str) -> bool:
    """Whether what was heard may be the robot's own sentence come back through the
    microphone: every word of it is one the robot just said (its figures as words)."""
    said = set()
    for word in re.findall(r"[a-z]+|\d+", spoken.lower()):
        if word.isdigit():   # ("r1" is said "r one", "90" "ninety")
            said.update(_DIGITS[int(d)] for d in word)
            said.update(number_words(int(word)) if int(word) < 1000 else [])
        else:
            said.add(word)
    said |= {word.replace("metre", "meter") for word in said}   # (as the recogniser spells it)
    words = [word for word in heard.split() if word != "[unk]"]
    return bool(words) and all(word in said for word in words)


def seen(labels: dict) -> str:
    """What the segmentation network says of the newest picture, in a sentence."""
    names, said = labels.get("names") or [], labels.get("said") or []
    if not labels.get("ready") or not said:
        return "I have no network that tells me what I see"
    counts: dict[str, int] = {}
    for k in said:
        if 0 <= k < len(names) and names[k] != "other":
            counts[names[k]] = counts.get(names[k], 0) + 1
    most = [n for n, c in sorted(counts.items(), key=lambda item: -item[1]) if c >= max(2, len(said) // 20)][:3]
    if not most:
        return "nothing I know"
    return "mostly " + most[0] + (", then " + " and ".join(most[1:]) if len(most) > 1 else "")


class Voice:
    """Everything between the microphone, the page server and the loudspeaker."""

    def __init__(self, config, url: str, speaker, session=None):
        self.config, self.url, self.speaker = config, url.rstrip("/"), speaker
        self.session = session
        self.state: dict = {}
        self.world: dict = {}
        self.ws = None
        self.announcer = Announcer(config.battery_low)
        self._stopped = -1e9          # when a "stop" still being said was acted on (time.monotonic)
        self.understood = None        # told up to where the sound has been answered (audio.Listener.understood)
        self._awake_until = 0.0       # the name was said by itself: until then no name is needed
        self._spoken: list[tuple[float, str]] = []   # what it said lately, and when
        self._pieces: list[tuple[float, str]] = []   # what was heard and not answered lately, and when
        self.whisper = None           # the recogniser that hears a sentence again (obot.voice.whisper), if any
        self._one_at_a_time = asyncio.Lock()
        self.recorder = None          # keeps what is heard and said, if there is one (obot voice --keep-sound)
        self.recent = None            # the sound since a time (audio.Listener.recent), and that time now
        self.fed = None
        self._heard_at = 0.0          # when the recogniser last made out anything (time.monotonic)
        self._asked_until = -1.0      # up to where the sound was a request that has been passed on
        self._noted = 0.0

    def say(self, text: str, always: bool = False) -> None:
        """`always`: an answer, said quiet or not."""
        if text:
            print(f"obot voice: says \"{text}\"", file=sys.stderr, flush=True)
            if self.recorder is not None:
                self.recorder.note(says=text)
            self._spoken = [(t, s) for t, s in self._spoken if time.monotonic() - t < 30.0] + [(time.monotonic(), text)]
            self.speaker.say(text, urgent=text.startswith(URGENT), always=always)

    def own_voice(self, text: str) -> bool:
        """Whether this, just heard, is what the robot itself is saying or has just said
        (a speakerphone takes its own sound out of its microphone, and not all of it)."""
        if not (self.speaker.speaking or time.monotonic() - self.speaker.spoke_at < ECHO_S):
            return False
        lately = " ".join(s for t, s in self._spoken if time.monotonic() - t < 20.0)
        return echo(text, lately)

    @property
    def driving(self) -> bool:
        """Whether the robot is on a drive of its own (and not driven by hand)."""
        return (self.state.get("nav") or {}).get("state") in NAV_ACTIVE

    @property
    def stoppable(self) -> bool:
        """Whether there is anything "stop" would do."""
        return self.driving or self.state.get("mode") == "active"

    def on_state(self, data: dict) -> None:
        if data.get("world"):
            self.world = data["world"]
        self.state = data
        for text in self.announcer.update(data, time.monotonic()):
            self.say(text)
        if self.recorder is not None and time.monotonic() - self._noted >= 0.25:
            self._noted = time.monotonic()
            self.recorder.note(mode=data.get("mode"), v=data.get("base_v"), w=data.get("base_omega"),
                               qd=data.get("qd"), speaking=self.speaker.speaking,
                               nav=(data.get("nav") or {}).get("state"))

    async def on_heard(self, text: str, final: bool, sound: bytes | None = None, at: float | None = None) -> None:
        """What the recogniser made out, and with a finished sentence its sound. Stopping
        is acted on as soon as the word is there. `at`: how far the listener was then
        (audio.Listener.fed), for telling it what has been answered."""
        if self.recorder is not None and (final or text):
            self.recorder.note(heard=text, final=final)
        if text:
            self._heard_at = time.monotonic()
        stops = any(word in STOP_WORDS for word in text.split())
        lately = time.monotonic() - self._stopped < STOP_ONCE_S
        if not final:
            if stops and lately:    # (still the same "stop")
                self._stopped = time.monotonic()
            if not stops or lately:
                return
            self._stopped = time.monotonic()
        elif lately:    # (the sentence that "stop" was in, now over)
            self._stopped = -1e9
            self._answered(at)
            return
        if not text:
            return
        if not stops and self.own_voice(text):
            return
        async with self._one_at_a_time:   # (sentences are answered in the order they were said)
            await self._sentence(text, stops, sound, at)

    def _answered(self, at: float | None) -> None:
        if self.understood is not None and at is not None:
            self.understood(at)

    async def _sentence(self, text: str, stops: bool, sound: bytes | None, at: float | None = None) -> None:
        if at is not None and at <= self._asked_until:   # a later piece of a request that has been passed on
            return
        awake = time.monotonic() < self._awake_until
        again, score = (None if self.whisper is None else ""), 0.0
        if self.whisper is not None and sound and not stops:
            import numpy as np

            from .whisper import loud_part

            began = time.monotonic()
            again, score = await asyncio.get_running_loop().run_in_executor(
                None, self.whisper.hear, loud_part(np.frombuffer(sound, np.int16)))
            if self.recorder is not None:
                self.recorder.note(again=again, score=round(score, 2), took=round(time.monotonic() - began, 2))
            if self.own_voice(" ".join(re.findall(r"[a-z]+", again.lower()))):
                again = ""
        self._pieces = [(t, s) for t, s in self._pieces if time.monotonic() - t < PIECES_S]
        command = choose(text, again, score, self.config.names, self.config.heard_as, awake,
                         stoppable=self.stoppable, before=" ".join(s for _, s in self._pieces))
        sentences = _sentences(again, self.config.names) if again else []
        if not stops and (asked_plainly(text, self.config.names) or any(
                asked_in_part(text, sentence, self.config.names, self.config.heard_as) for sentence in sentences[:1])):
            # (the second recogniser, told to expect commands, writes "as Claude", or a command)
            command = Command("ask")
        if command is None:
            self._pieces.append((time.monotonic(), text))
            if again:
                print(f"obot voice: heard \"{text}\", again \"{again}\" ({score:.2f}): nothing for me",
                      file=sys.stderr, flush=True)
            return
        self._answered(at)
        self._pieces = []
        self._awake_until = time.monotonic() + AWAKE_S if command.kind == "name" else 0.0
        print(f"obot voice: heard \"{text}\"" + (f", again \"{again}\" ({score:.2f})" if again else "")
              + f": {command.kind}" + (f" {command.amount:g}" if command.amount else ""), file=sys.stderr, flush=True)
        if command.kind == "ask":
            await self.ask(text, again, sound, at)
            return
        messages, reply = act(command, self.state, self.world, self.config.name, self.config.explore_radius)
        if self.ws is None and messages:
            self.speaker.say("I have lost the robot's program", urgent=True)
            return
        for message in messages:
            await self.ws.send_json(message)
        if command.kind in ("quiet", "speak"):
            self.speaker.quiet = command.kind == "quiet"
        if command.kind == "see":
            reply = await self.see()
        self.say(reply, always=True)

    async def ask(self, heard: str, again: str | None, sound: bytes | None, at: float | None = None) -> None:
        """A sentence for the assistant: pass on what was said, as well as it can be made out.
        The page server hands it to whoever listens for such (obot.mcp), and says how many do.

        The recogniser that listens all the time gives a long sentence in pieces, and this is
        called with the first that has "ask" in it: so it waits until the speaker has finished
        (nothing heard for ASK_QUIET_S), and takes the sound of all of it."""
        asked = again or ""
        if self.recent is not None and at is not None and sound is not None:
            began, waited = at - len(sound) / 32000.0, time.monotonic()
            while time.monotonic() - self._heard_at < ASK_QUIET_S and time.monotonic() - waited < ASK_MOST_S:
                await asyncio.sleep(0.1)
            sound = self.recent(began)
            self._asked_until = self.fed()
            self._answered(self._asked_until)
        if self.whisper is not None and sound:   # once more, as plain speech and not as a command
            import numpy as np

            from .whisper import loud_part

            free, score = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self.whisper.hear(loud_part(np.frombuffer(sound, np.int16)), asked=True))
            if self.recorder is not None:
                self.recorder.note(asked=free, score=round(score, 2))
            asked = free or asked
        if not asked.strip():
            self.say("sorry?", always=True)
        elif self.ws is None:
            self.speaker.say("I have lost the robot's program", urgent=True)
        else:
            print(f"obot voice: asks \"{asked}\"", file=sys.stderr, flush=True)
            await self.ws.send_json({"type": "ask", "text": asked.strip(), "heard": heard})

    def on_message(self, data: dict) -> None:
        """What the page server passes on that is not a state: the assistant's words to say,
        and whether anybody took what was asked."""
        if data.get("type") == "say" and isinstance(data.get("text"), str):
            self.say(data["text"], always=True)
        elif data.get("type") == "asked":
            self.say("asking Claude" if data.get("listeners") else "Claude is not listening", always=True)

    async def see(self) -> str:
        try:
            async with self.session.get(self.url + "/api/labels") as response:
                if response.status != 200:
                    return "I have no network that tells me what I see"
                return "I see " + seen(await response.json())
        except OSError:
            return "I have lost the robot's program"

    async def follow(self) -> None:
        """Read the page server's states, for as long as this runs: connect again when it goes."""
        import aiohttp

        lost_said = False
        while True:
            try:
                async with self.session.ws_connect(self.url + "/ws", heartbeat=10) as ws:
                    self.ws, lost_said = ws, False
                    await ws.send_json({"type": "speaks"})   # (what an assistant says goes to this one)
                    async for message in ws:
                        if message.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(message.data)
                            if data.get("type") == "state":
                                self.on_state(data)
                            else:
                                self.on_message(data)
            except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
                pass
            self.ws = None
            if not lost_said and self.state:
                lost_said = True
                self.speaker.say("I have lost the robot's program", urgent=True)
            await asyncio.sleep(2.0)


async def run(config, url: str, device: str | None = None, hear: str | None = None,
              keep_sound: str | None = None) -> int:
    """`config` is the [voice] part of the configuration. `hear`: a WAV file in place of
    the microphone, after which this ends (for trying it without anybody speaking).
    `keep_sound`: a folder to keep what the microphone hears in (audio.Recorder)."""
    import aiohttp

    from . import audio
    from .commands import words

    device = device or config.device or audio.find_device()
    speaker = audio.Speaker(device, config.voice, config.rate, piper=config.piper, lead_in=config.lead_in)
    speaker.prepare([*OFTEN, f"voice ready. my name is {config.name}",
                     f"I can't move: emergency stop is on. say {config.name} reset",
                     f"I can't: emergency stop is on. say {config.name} reset"])
    loop = asyncio.get_running_loop()
    async with aiohttp.ClientSession() as session:
        voice = Voice(config, url, speaker, session)
        voice.recorder = audio.Recorder(keep_sound) if keep_sound else None

        def heard(text: str, final: bool, sound: bytes | None) -> None:   # (on the listener's thread)
            asyncio.run_coroutine_threadsafe(voice.on_heard(text, final, sound, listener.fed), loop)

        def driving() -> bool:   # (while the robot speaks, its own voice is not asked for "stop")
            return voice.driving and not speaker.speaking and time.monotonic() - speaker.spoke_at > 0.5

        if config.whisper and os.path.isdir(config.whisper):
            try:
                from .whisper import Whisper

                voice.whisper = Whisper(config.whisper, config.names, config.whisper_threads)
                voice.whisper.hear(np.zeros(16000, np.int16))   # (its first sentence takes longest)
            except (ImportError, OSError, RuntimeError) as e:
                print(f"obot voice: no second recogniser: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

        try:
            # (A speakerphone hears a person while it speaks; a plain microphone hears the robot.)
            busy = (lambda: speaker.speaking) if config.mute_while_speaking else (lambda: False)
            listener = audio.Listener(config.model, words(config.names, config.heard_as), heard, device, busy=busy,
                                      recorder=voice.recorder, driving=driving)
            voice.understood, voice.recent, voice.fed = listener.understood, listener.recent, lambda: listener.fed
        except (ImportError, OSError) as e:
            print(f"obot voice: cannot listen: {e}", file=sys.stderr)
            speaker.say("I can speak, and not hear", urgent=True)
            listener = None
        print(f"obot voice: sound device {device or 'the default'}, page server {url}", file=sys.stderr, flush=True)
        following = asyncio.create_task(voice.follow())
        try:
            if hear:
                for _ in range(50):   # until the page server has said where the robot is
                    if voice.state:
                        break
                    await asyncio.sleep(0.1)
                if listener is None:
                    return 2
                await loop.run_in_executor(None, listener.hear_file, hear)
                await asyncio.sleep(2.0)
                await loop.run_in_executor(None, speaker.wait)
                return 0
            if listener is not None:
                listener.start()
                await loop.run_in_executor(None, speaker.wait_for_piper)   # (so that it says this itself)
                speaker.say(f"voice ready. my name is {config.name}")
            said_error = None
            while True:
                await asyncio.sleep(1.0)
                error = (listener.error if listener else None) or speaker.error or speaker.piper_error
                if error and error != said_error:
                    print(f"obot voice: {error}", file=sys.stderr, flush=True)
                said_error = error
        finally:
            following.cancel()
            if listener is not None:
                listener.close()
            if voice.recorder is not None:
                voice.recorder.close()
            speaker.close()
