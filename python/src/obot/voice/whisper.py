"""A second, better ear for whole sentences: Whisper (OpenAI's speech recogniser, MIT), the
smallest English one, run by CTranslate2 on the processor.

Vosk with a word list (obot.voice.audio) hears as it is spoken and costs little, which is
what "stop" needs; but of 49 commands kept from one robot's microphone it got 29 right:
"ten" came out as "turn", the name "r one" as "around", "what", or not at all. This model
got 43 right, and takes one to two seconds for a sentence on a Jetson Nano. So Vosk listens
all the time, stops the robot, and says when a sentence is over; and the sentence's sound
is then given to this one for what was said (obot.voice.service).

Two things make it fit for that:

- It is told what to expect: a few commands in the robot's own words come before the sound
  as if they had just been said (`expect`). Without, "R1 status" is "our one status" or "I
  want status"; with, it is "R1 status". The price: now and then it makes a command of talk
  that was none ("enable" said by itself becomes "R1 enable").
- It is given a window of 8 s and not the 30 s it was trained on, which is where the time
  goes; and is cut off after a sentence's worth of words, because in a short window it
  tends to say the sentence again and again.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

import numpy as np

RATE = 16000
N_FFT, HOP, MELS = 400, 160, 80
WINDOW_S = 8.0     # what the network is given: the sentence, and silence up to this
MOST_TOKENS = 18   # of an answer: a command is no longer
MOST_ASKED = 64    # of a request to the assistant, which is in the speaker's own words
WINDOW_ASKED_S = 16.0   # and the window for one (obot.voice.audio.KEPT_S)
MIN_SCORE = -1.0   # mean log probability of its words: below, it was guessing


def mel_filters() -> np.ndarray:
    """The 80 bands Whisper hears in (Slaney's mel scale, as librosa makes it): 80 x 201."""
    fft = np.fft.rfftfreq(N_FFT, 1.0 / RATE)
    mels = np.linspace(0.0, 45.245640471924965, MELS + 2)
    freqs = 200.0 / 3 * mels
    log = mels >= 15.0   # above 1 kHz the scale is logarithmic
    freqs[log] = 1000.0 * np.exp(np.log(6.4) / 27.0 * (mels[log] - 15.0))
    ramps = freqs[:, None] - fft[None, :]
    width = np.diff(freqs)
    weights = np.maximum(0.0, np.minimum(-ramps[:-2] / width[:-1, None], ramps[2:] / width[1:, None]))
    return (weights * (2.0 / (freqs[2:MELS + 2] - freqs[:MELS]))[:, None]).astype(np.float32)


def log_mel(sound: np.ndarray, seconds: float = WINDOW_S) -> np.ndarray:
    """Sound (floats, 16 kHz) as Whisper takes it: 80 bands x 100 frames a second, the
    sound first and nothing after it up to `seconds` (what is longer is cut)."""
    sound = np.pad(sound.astype(np.float32), (0, HOP))
    padded = np.pad(sound, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(N_FFT + 1)[:-1].astype(np.float32), axis=1)) ** 2
    spec = np.log10(np.maximum(mel_filters() @ power[:-1].T.astype(np.float32), 1e-10))
    spec = (np.maximum(spec, spec.max() - 8.0) + 4.0) / 4.0
    wanted = int(seconds * RATE / HOP)
    spec = spec[:, :wanted]
    return np.pad(spec, ((0, 0), (0, wanted - spec.shape[1]))).astype(np.float32)


def _written(name: str) -> str:
    return name.upper() if any(c.isdigit() for c in name) else name.capitalize()


def _names(name: str | Sequence[str]) -> list[str]:
    return [name] if isinstance(name, str) else list(dict.fromkeys(name)) or ["robot"]


def expect(name: str | Sequence[str]) -> str:
    """What the network is told to expect: commands, in the robot's name (the first of
    several, and a sentence in each of the others)."""
    said, *others = map(_written, _names(name))
    return (f"{said} status. {said} forward ten centimeters. {said} turn left five degrees. Stop. {said} enable. "
            f"{said} what do you see? {said} move back ten centimeters. {said} clear map. "
            f"{said} forward point five meters." + "".join(f" {other} status." for other in others))


def as_heard(text: str, name: str | Sequence[str]) -> list[str]:
    """What Whisper wrote, as the sentences of words obot.voice.commands takes: "R1, turn
    left 45 degrees. Stop!" is ["r one turn left forty five degrees", "stop"]."""
    from .commands import _DIGITS, name_words, number_words

    spoken = {each.lower(): " ".join(name_words(each)[0]) for each in _names(name)}
    out = []
    # ("0.5" is "zero point five", and not the end of a sentence)
    text = re.sub(r"(\d*)\.(\d+)",
                  lambda m: f"{m.group(1) or ''} point " + " ".join(_DIGITS[int(d)] for d in m.group(2))
                  + " ", text.lower())
    for sentence in re.split(r"[.?!]+", text):
        for written, said in spoken.items():
            sentence = re.sub(rf"\b{re.escape(written)}\b", f" {said} ", sentence)
        sentence = sentence.replace("metre", "meter")
        sentence = re.sub(r"\d+", lambda m: " " + " ".join(number_words(int(m.group()))) + " "
                          if int(m.group()) < 1000 else " ", sentence)
        words = re.findall(r"[a-z]+", sentence)
        if words:
            out.append(" ".join(words))
    return out


def expect_asked(name: str | Sequence[str]) -> str:
    """What the network is told to expect of a sentence that began "<name> ask": plain speech."""
    said = _written(_names(name)[0])
    return (f"{said}, ask Claude what time it is. {said}, ask Claude to look around the room and tell me "
            f"what is on the table.")


class Whisper:
    def __init__(self, folder: str, name: str | Sequence[str] = "robot", threads: int = 3):
        """`folder`: the model as CTranslate2 has it (model.bin, tokenizer.json, ...)."""
        import ctranslate2
        import tokenizers

        if not os.path.exists(os.path.join(folder, "model.bin")):
            raise FileNotFoundError(f"no Whisper model in {folder} (deploy.sh --voice fetches it)")
        self.model = ctranslate2.models.Whisper(folder, device="cpu", compute_type="int8", intra_threads=threads)
        self.tokens = tokenizers.Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self._storage = ctranslate2.StorageView
        token = self.tokens.token_to_id
        start = [token("<|startoftranscript|>")]
        if self.model.is_multilingual:
            start += [token("<|en|>"), token("<|transcribe|>")]
        before = self.tokens.encode(" " + expect(name), add_special_tokens=False).ids
        self.prompt = [token("<|startofprev|>"), *before, *start, token("<|notimestamps|>")]
        asked = self.tokens.encode(" " + expect_asked(name), add_special_tokens=False).ids
        self.prompt_asked = [token("<|startofprev|>"), *asked, *start, token("<|notimestamps|>")]

    def hear(self, sound: np.ndarray, asked: bool = False) -> tuple[str, float]:
        """What was said in this sound (16 bit, 16 kHz), and how sure it is of it: the mean
        log probability of its words (MIN_SCORE: below, it was guessing). `asked`: it is a
        request to the assistant, in any words and longer than a command."""
        features = log_mel(sound.astype(np.float32) / 32768.0, WINDOW_ASKED_S if asked else WINDOW_S)[None]
        prompt, most = (self.prompt_asked, MOST_ASKED) if asked else (self.prompt, MOST_TOKENS)
        result = self.model.generate(self._storage.from_array(features), [prompt], beam_size=1,
                                     max_length=len(prompt) + most, suppress_blank=True,
                                     return_scores=True)[0]
        return self.tokens.decode(result.sequences_ids[0]).strip(), float(result.scores[0])


def loud_part(sound: np.ndarray, pad: float = 0.3) -> np.ndarray:
    """From where there is sound to where it ends, and a little either side: what a tenth
    as loud as the loudest twentieth of a second, or louder, counts as sound."""
    n = RATE // 20
    if len(sound) < 2 * n:
        return sound
    level = np.sqrt(np.mean(sound[:len(sound) // n * n].reshape(-1, n).astype(np.float64) ** 2, axis=1))
    loud = np.nonzero(level > max(150.0, 0.1 * level.max()))[0]
    if len(loud) == 0:
        return sound
    return sound[max(0, int(loud[0] * n - pad * RATE)):int((loud[-1] + 1) * n + pad * RATE)]
