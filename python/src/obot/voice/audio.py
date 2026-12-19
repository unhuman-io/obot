"""The robot's ears and mouth: a microphone into a speech recogniser, sentences out of a
loudspeaker.

Through programs that are there on any Linux with sound: `arecord` gives the microphone's
sound and `aplay` plays what is said. Speech is made of text by Piper (a neural network,
on the processor: a sentence takes two thirds of the time it takes to say on a Jetson
Nano) where it and a voice for it are installed, and by `espeak-ng` (at once, and it
sounds like a machine) where not, while Piper's voice is still being read in, and whenever
Piper fails. What Piper has said once it has kept, so what is said often comes at once.
The recogniser
is Vosk (offline, a 40 MB model for English), told the few words it has to know
(obot.voice.commands.words): with those alone it hears a command right and takes other
talk for nothing. On a Jetson Nano it needs an eighth of one core while somebody speaks.

Vosk's library needs a newer C++ runtime than Ubuntu 18.04 has (the Nano's L4T R32).
deploy/fetch-voice.sh puts one beside the model, and `obot voice` starts itself again with
that one ahead of the system's, if it is there (`use_newer_runtime`).
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time

RATE = 16000                    # Hz: what the recogniser's model was trained on
CHUNK = RATE // 10 * 2          # bytes: a tenth of a second, 16 bit, one channel
AFTER_SPEAKING_S = 0.4          # the microphone is not listened to for this long after the robot spoke
SENTENCE_S = 6.0                # the sound of a sentence that is kept for whoever wants to hear it again
KEPT_S = 16.0                   # the sound that is kept in all: a request to the assistant is longer (recent)
SPOTTER_REST_S = 2.0            # after the stop spotter heard "stop": it is not asked again for this long
SPOTTER_STANDS = 4              # pieces of sound (CHUNK) running that it has to say "stop" in, to be believed
SAME_AGAIN_S = 4.0              # a sentence is not said twice within this
KEPT = 500                      # sentences Piper has made that are kept, at most
VOICE_DIR = "/var/lib/obot/voice"


def find_device() -> str | None:
    """The first USB sound card (a speakerphone, a headset), as ALSA names it."""
    try:
        with open("/proc/asound/cards") as f:
            for line in f:
                head = line.split("]")[0].split("[")
                if len(head) == 2 and "USB-Audio" in line:
                    return f"plughw:CARD={head[1].strip()},DEV=0"
    except OSError:
        pass
    return None


def without_pulse() -> dict:
    """The environment for a sound program that is to leave PulseAudio alone. On a robot
    nobody is logged in to, arecord, aplay and espeak-ng each start a PulseAudio server
    when they find none (ALSA's configuration on Ubuntu asks whether one runs, and asking
    starts it), and that server then holds the sound card they were about to open: "device
    or resource busy". Pointed at a server that cannot be there, they start none."""
    return {**os.environ, "PULSE_SERVER": "unix:/nonexistent"}


def use_newer_runtime(folder: str = VOICE_DIR) -> None:
    """Start this program again with the C++ runtime in `folder`/lib ahead of the system's,
    if there is one there and that has not been done. Only the dynamic loader can put a
    library ahead of one of the same name, and only when a program starts."""
    lib = os.path.join(folder, "lib")
    before = os.environ.get("LD_LIBRARY_PATH", "")
    if os.path.exists(os.path.join(lib, "libstdc++.so.6")) and lib not in before.split(":"):
        os.environ["LD_LIBRARY_PATH"] = lib + (":" + before if before else "")
        os.execv(sys.executable, [sys.executable, *sys.argv])


def load_vosk():
    import vosk

    vosk.SetLogLevel(-1)
    return vosk


def resample(sound, rate: int):
    """Sound at `rate` samples a second (an array of numbers) as it is at the recogniser's.
    What the lower rate cannot hold is taken out first: left in, it comes back as other
    sound (an "s" then is not an "s", and "stop" is not heard)."""
    import numpy as np

    if rate == RATE:
        return sound
    if rate > RATE:
        cutoff = 0.45 * RATE / rate          # of the sampling rate
        n = np.arange(-64, 65)
        kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(len(n))
        sound = np.convolve(sound, kernel / kernel.sum(), mode="same")
    return np.interp(np.arange(0, len(sound), rate / RATE), np.arange(len(sound)), sound)


def load_piper(model: str):
    """Piper's voice in this file (an .onnx with its .json beside it)."""
    try:
        from piper_tts import PiperVoice
    except ImportError:   # (its name before 1.9)
        from piper import PiperVoice
    return PiperVoice.load(model)


class Speaker:
    """Says sentences one after another, on a thread of its own."""

    def __init__(self, device: str | None = None, voice: str = "en-us", rate: int = 160, play=None,
                 piper: str = "", kept: str | None = None, out=None, lead_in: float = 0.0):
        """`piper`: a Piper voice (.onnx), used if the file and Piper are there. `kept`: the
        folder for what it has made (default: under ~/.cache/obot/voice). `lead_in`: seconds
        of silence played before each sentence (a loudspeaker that wakes when sound comes
        cuts off the first of it). For tests: `play` in place of everything from a sentence
        on, `out` in place of the loudspeaker."""
        self.device, self.voice, self.rate, self.lead_in = device, voice, rate, lead_in
        self.quiet = False            # only what is urgent is said
        self.error: str | None = None
        self._play = play or self._speak
        self._out = out or self._aplay
        self._piper_model = piper if piper and os.path.exists(piper) else ""
        self._piper = None            # the voice, once it has been read in
        self._piper_lock = threading.Lock()
        self.piper_error: str | None = None
        name = os.path.splitext(os.path.basename(self._piper_model))[0]
        self._kept = kept or os.path.join(os.path.expanduser("~/.cache/obot/voice"), name)
        self._prepare: list[str] = []
        self._waiting: collections.deque[str] = collections.deque()
        self._wake = threading.Condition()
        self._busy_until = 0.0
        self._speaking = False
        self.spoke_at = -1e9          # when it last finished a sentence (time.monotonic)
        self._recent: dict[str, float] = {}   # what was asked for a moment ago, and when
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="obot-voice-speaker", daemon=True)
        self._thread.start()
        self._piper_loader = None
        if self._piper_model:
            self._piper_loader = threading.Thread(target=self._piper_thread, name="obot-voice-piper", daemon=True)
            self._piper_loader.start()

    def say(self, text: str, urgent: bool = False, always: bool = False) -> None:
        """`urgent` is said before what waits; it and `always` (an answer) also while quiet."""
        text = text.strip()
        if not text or (self.quiet and not (urgent or always)):
            return
        with self._wake:
            now = time.monotonic()
            self._recent = {said: when for said, when in self._recent.items() if now - when < SAME_AGAIN_S}
            if text in self._recent or text in self._waiting:
                return
            if urgent:
                self._waiting.appendleft(text)
            else:
                self._waiting.append(text)
            while len(self._waiting) > 6:    # (it has fallen behind: the oldest news goes)
                self._waiting.pop() if urgent else self._waiting.popleft()
            self._recent[text] = now
            self._wake.notify()

    @property
    def speaking(self) -> bool:
        """Whether the loudspeaker is making sound, or has until a moment ago."""
        return self._speaking or bool(self._waiting) or time.monotonic() < self._busy_until

    def wait(self, timeout: float = 20.0) -> None:
        """Until everything asked for has been said."""
        end = time.monotonic() + timeout
        while (self._speaking or self._waiting) and time.monotonic() < end:
            time.sleep(0.05)

    def close(self) -> None:
        with self._wake:
            self._stop = True
            self._wake.notify()
        self._thread.join(timeout=3)
        if self._piper_loader is not None:   # (a program that ends while Piper's network is being
            self._piper_loader.join(timeout=40)   # read in is ended by that library, with a core dump)

    def _run(self) -> None:
        while True:
            with self._wake:
                while not self._waiting and not self._stop:
                    self._wake.wait()
                if self._stop:
                    return
                text = self._waiting.popleft()
                self._speaking = True
            try:
                self._play(text)
                self.error = None
            except (OSError, subprocess.SubprocessError) as e:
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.spoke_at = time.monotonic()
                self._busy_until = self.spoke_at + AFTER_SPEAKING_S
                self._speaking = False

    def prepare(self, sentences: list[str]) -> None:
        """Have Piper make these now, in the background, so that they come at once when
        they are to be said (what the robot says of itself is a short list)."""
        self._prepare = list(sentences)

    def wait_for_piper(self, timeout: float = 40.0) -> None:
        """Until Piper's voice has been read in (seconds), or cannot be."""
        end = time.monotonic() + timeout
        while self._piper_model and self._piper is None and not self.piper_error and time.monotonic() < end:
            time.sleep(0.1)

    def _speak(self, text: str) -> None:
        sound = None
        if self._piper_model:
            try:
                sound = self._kept_sound(text) or (self._piper_sound(text) if self._piper is not None else None)
            except Exception as e:   # (whatever Piper or its network does: the plain voice says it)
                self.piper_error = f"{type(e).__name__}: {e}"
        self._out(sound or self._espeak(text))

    def _kept_file(self, text: str) -> str:
        return os.path.join(self._kept, hashlib.sha1(text.encode()).hexdigest() + ".wav")

    def _kept_sound(self, text: str) -> bytes | None:
        try:
            with open(self._kept_file(text), "rb") as f:
                return f.read()
        except OSError:
            return None

    def _piper_sound(self, text: str) -> bytes:
        import wave

        made = io.BytesIO()
        recording = wave.open(made, "wb")
        try:
            with self._piper_lock:
                self._piper.synthesize_wav(text, recording)
        except Exception:
            recording.setparams((1, 2, RATE, 0, "NONE", "NONE"))   # (so that it can be closed)
            raise
        finally:
            recording.close()
        sound = made.getvalue()
        try:   # kept for the next time; a robot that cannot keep it still speaks
            os.makedirs(self._kept, exist_ok=True)
            files = sorted((os.path.join(self._kept, f) for f in os.listdir(self._kept)), key=os.path.getmtime)
            for old in files[:max(0, len(files) - KEPT + 1)]:
                os.unlink(old)
            part = self._kept_file(text) + ".part"
            with open(part, "wb") as f:
                f.write(sound)
            os.replace(part, self._kept_file(text))
        except OSError:
            pass
        return sound

    def _piper_thread(self) -> None:
        try:
            self._piper = load_piper(self._piper_model)
        except Exception as e:
            self.piper_error = f"{type(e).__name__}: {e}"
            return
        done: set[str] = set()
        while not self._stop:
            for text in [t for t in self._prepare if t not in done]:
                done.add(text)
                if self._stop:
                    return
                while self._speaking or self._waiting:   # (not while something is to be said)
                    time.sleep(0.2)
                try:
                    if self._kept_sound(text) is None:
                        self._piper_sound(text)
                except Exception as e:
                    self.piper_error = f"{type(e).__name__}: {e}"
            time.sleep(0.5)

    def _espeak(self, text: str) -> bytes:
        return subprocess.run(["espeak-ng", "-v", self.voice, "-s", str(self.rate), "--stdout", text],
                              check=True, capture_output=True, timeout=20, env=without_pulse()).stdout

    def _aplay(self, sound: bytes) -> None:
        device = ["-D", self.device] if self.device else []
        subprocess.run(["aplay", "-q", *device], input=with_lead_in(sound, self.lead_in), check=True,
                       capture_output=True, timeout=60, env=without_pulse() if self.device else None)


def with_lead_in(sound: bytes, seconds: float) -> bytes:
    """A WAV recording with this much silence before it (as it was, if it is not one that
    can be read)."""
    import wave

    if seconds <= 0:
        return sound
    try:
        with wave.open(io.BytesIO(sound), "rb") as recording:
            params = recording.getparams()
            frames = recording.readframes(recording.getnframes())
    except (wave.Error, EOFError):
        return sound
    out = io.BytesIO()
    with wave.open(out, "wb") as longer:
        longer.setparams(params)
        longer.writeframes(bytes(int(seconds * params.framerate) * params.sampwidth * params.nchannels) + frames)
    return out.getvalue()


class Recorder:
    """Keeps what the microphone hears, to find out afterwards why something was not
    understood: WAV files of five minutes in a folder, named by when they begin, and
    notes.jsonl beside them with what else was known at each moment (what was heard and
    said, how fast the base moved). It ends by itself at `most_mb`."""

    def __init__(self, folder: str, most_mb: float = 300.0, minutes: float = 5.0):
        os.makedirs(folder, exist_ok=True)
        self.folder, self._most, self._each = folder, most_mb * 1e6, int(minutes * 60 * RATE * 2)
        self._kept = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
        self._file = None
        self._in_file = 0
        self._lock = threading.Lock()

    def sound(self, sound: bytes) -> None:
        import wave

        with self._lock:
            if self._kept >= self._most:
                return self._close()
            if self._file is None or self._in_file >= self._each:
                self._close()
                self._file = wave.open(os.path.join(self.folder, time.strftime("%Y%m%d-%H%M%S") + ".wav"), "wb")
                self._file.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                self._in_file = 0
            self._file.writeframes(sound)
            self._in_file += len(sound)
            self._kept += len(sound)

    def note(self, **what) -> None:
        with self._lock, open(os.path.join(self.folder, "notes.jsonl"), "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), **what}) + "\n")

    def _close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def close(self) -> None:
        with self._lock:
            self._close()


class Listener:
    """Hears: gives every sentence the recogniser makes out to `heard(text, final, sound)`,
    on a thread of its own. `final` is false for what it thinks so far of a sentence still
    being spoken (which is how "stop" is acted on before the speaker has finished); with a
    finished sentence comes sound for a better recogniser to hear it again: 16 bit, the
    last SENTENCE_S at most, and nothing from before what `understood` was told of.

    That sound is not just the sentence the recogniser has finished. Over the noise of
    motors it ends a sentence in the middle, or starts it late, and the piece it had was
    then no use to the better one (of 82 commands said over the sound of slow driving, 38
    were understood from the pieces, 55 from the last six seconds).

    `driving`: while it says so, a second recogniser that knows the one word "stop" listens
    too, and its "stop" is given to `heard` as a sentence still being spoken. Knowing no
    other word, it hears that one over the motors where the first does not (29 of 42 over
    the sound of slow driving, against 20), and hears it in "status" as well, and now and
    then in the noise of fast driving, where it hears no real one: which is why it is only
    asked while the robot drives by itself, and believed when the word stands for
    SPOTTER_STANDS pieces."""

    def __init__(self, model: str, words: list[str], heard, device: str | None = None, busy=lambda: False,
                 recorder: Recorder | None = None, driving=None):
        vosk = load_vosk()
        if not os.path.isdir(model):
            raise FileNotFoundError(f"no speech model at {model} (deploy.sh --voice fetches it)")
        model = vosk.Model(model)
        self._recogniser = vosk.KaldiRecognizer(model, RATE, json.dumps([*words, "[unk]"]))
        self._spotter = vosk.KaldiRecognizer(model, RATE, json.dumps(["stop", "[unk]"])) if driving else None
        self._spotting, self._spotter_rests, self._spotted = False, 0.0, 0
        self.device, self.heard, self.busy, self.recorder, self.driving = device, heard, busy, recorder, driving
        self.error: str | None = None
        self._stop = False
        self._partial = ""
        self._sound: collections.deque[bytes] = collections.deque()   # the last KEPT_S
        self._fed = 0           # bytes of sound so far
        self._since = 0         # what was fed before this has been understood: it is not given again
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def fed(self) -> float:
        """How much sound it has been given so far (s): the time `understood` takes."""
        return self._fed / (RATE * 2)

    def understood(self, fed: float) -> None:
        """What was said up to then (`fed` as it was when the sentence came) has been
        answered: later sentences do not come with that sound again."""
        with self._lock:
            self._since = max(self._since, int(fed * RATE) * 2)

    def recent(self, since: float) -> bytes:
        """The sound from `since` (as `fed` counts) until now, the last KEPT_S of it at most:
        a whole request to the assistant, which the recogniser gives in pieces."""
        with self._lock:
            kept = b"".join(self._sound)
            return kept[max(0, int(since * RATE) * 2 - (self._fed - len(kept))):]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="obot-voice-listener", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=3)

    def feed(self, sound: bytes) -> None:
        """A piece of sound (16 kHz, 16 bit, one channel) into the recogniser."""
        with self._lock:
            self._sound.append(sound)
            self._fed += len(sound)
            while sum(map(len, self._sound)) - len(self._sound[0]) >= KEPT_S * RATE * 2:
                self._sound.popleft()
        self._spot(sound)
        if self._recogniser.AcceptWaveform(sound):
            text = json.loads(self._recogniser.Result()).get("text", "")
            self._sentence(text)
        else:
            text = json.loads(self._recogniser.PartialResult()).get("partial", "")
            if text and text != self._partial:
                self._partial = text
                self.heard(text, False, None)

    def _spot(self, sound: bytes) -> None:
        """The same sound into the recogniser that only knows "stop", while the robot drives."""
        if self._spotter is None:
            return
        if not self.driving():
            self._spotting = False
            return
        if not self._spotting:   # (it starts from nothing each time)
            self._spotter.Reset()
            self._spotting, self._spotted = True, 0
        over = self._spotter.AcceptWaveform(sound)
        text = json.loads(self._spotter.Result() if over else self._spotter.PartialResult())
        self._spotted = self._spotted + 1 if "stop" in text.get("text" if over else "partial", "").split() else 0
        if self._spotted >= SPOTTER_STANDS or (over and self._spotted):
            self._spotter.Reset()
            self._spotted = 0
            if self.fed >= self._spotter_rests:
                self._spotter_rests = self.fed + SPOTTER_REST_S
                self.heard("stop", False, None)

    def _sentence(self, text: str) -> None:
        had, self._partial = self._partial, ""
        with self._lock:
            kept = b"".join(self._sound)
            sound = kept[max(0, self._since - (self._fed - len(kept))):][-int(SENTENCE_S * RATE) * 2:]
        if text or had:   # (also a sentence that came to nothing: whoever heard its start is told)
            self.heard(text, True, sound)

    def finish(self) -> None:
        """The end of the sound: what was being said is taken as said."""
        self._sentence(json.loads(self._recogniser.FinalResult()).get("text", ""))

    def hear_file(self, path: str) -> None:
        """A WAV file (16 bit) in place of the microphone."""
        import wave

        import numpy as np

        with wave.open(path) as recording:
            if recording.getsampwidth() != 2:
                raise ValueError(f"{path}: not 16 bit")
            sound = np.frombuffer(recording.readframes(recording.getnframes()), np.int16).astype(np.float32)
            sound = sound.reshape(-1, recording.getnchannels()).mean(axis=1)
            sound = resample(sound, recording.getframerate())
        sound = bytes(RATE) + sound.astype(np.int16).tobytes()   # (half a second of silence first)
        for at in range(0, len(sound), CHUNK):
            self.feed(sound[at:at + CHUNK])
        self.feed(bytes(RATE * 2))   # (a second of silence: the sentence is over)
        self.finish()

    def _run(self) -> None:
        silence = bytes(CHUNK)
        while not self._stop:
            device = ["-D", self.device] if self.device else []
            try:
                microphone = subprocess.Popen(["arecord", "-q", *device, "-f", "S16_LE", "-r", str(RATE), "-c", "1",
                                               "-t", "raw"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                              env=without_pulse() if self.device else None)
            except OSError as e:
                self.error = f"arecord: {e}"
                time.sleep(2.0)
                continue
            try:
                while not self._stop:
                    sound = microphone.stdout.read(CHUNK)
                    if len(sound) < CHUNK:
                        break
                    self.error = None
                    # What the robot says itself is not listened to: silence in its place.
                    if self.recorder is not None:
                        self.recorder.sound(sound)
                    self.feed(silence if self.busy() else sound)
            finally:
                microphone.kill()
                said = microphone.stderr.read().decode(errors="replace").strip()
                microphone.wait()
            if not self._stop:   # the microphone went away (unplugged): try again in a while
                self.error = said or "the microphone stopped"
                time.sleep(2.0)
