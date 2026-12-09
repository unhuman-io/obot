#!/bin/sh
# Runs on the robot as root: what `obot voice` needs besides the Python tools. Safe to run
# again. Needs the internet the first time.
#
#   espeak-ng, alsa-utils   from the OS's packages: speech from text, arecord and aplay
#   the recogniser's model  Vosk's small model for English (alphacephei.com/vosk/models,
#                           Apache 2.0), 40 MB, to /var/lib/obot/voice
#   a C++ runtime           only where the OS's is older than Vosk's library needs (GCC 9's;
#                           Ubuntu 18.04 on a Jetson Nano has GCC 7's): conda-forge's
#                           libstdc++ for aarch64, to /var/lib/obot/voice/lib, where `obot
#                           voice` alone looks for it. Nothing else on the robot uses it.
#
#   a second recogniser     Whisper's smallest English model as CTranslate2 has it
#                           (huggingface.co/Systran/faster-whisper-tiny.en, MIT), 78 MB: it
#                           hears each finished sentence again, and far more often right
#   a voice                 for Piper, the neural network that speaks (the Python package
#                           comes with the tools): en_US-lessac-medium from
#                           huggingface.co/rhasspy/piper-voices (MIT), 63 MB
#
# Every download is checked against its sum.
set -eu
dir=/var/lib/obot/voice
model=vosk-model-small-en-us-0.15
model_sha256=30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498
speaker=en_US-lessac-medium
speaker_from=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium
speaker_sha256=5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f
speaker_json_sha256=efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0
whisper=whisper-tiny.en
whisper_from=https://huggingface.co/Systran/faster-whisper-tiny.en/resolve/0d3d19a32d3338f10357c0889762bd8d64bbdeba
whisper_sha256="model.bin:1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a
config.json:14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5
tokenizer.json:929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt:ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"
runtime=libstdcxx-ng-12.2.0-hc13a102_19
runtime_sha256=db906f0ad19acc6aefcd5409a7a72fea76302f72013dce7593467ae07dbf54f3

if ! command -v espeak-ng >/dev/null || ! command -v arecord >/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends espeak-ng alsa-utils >/dev/null
fi
mkdir -p "$dir"
if [ ! -s "$dir/$model/am/final.mdl" ]; then
    archive="$(mktemp)"
    curl -fsSL -o "$archive" "https://alphacephei.com/vosk/models/$model.zip"
    echo "$model_sha256  $archive" | sha256sum -c - >/dev/null
    # (unpacked beside where it goes, and moved there whole)
    unpacked="$(mktemp -d -p "$dir")"
    python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$archive" "$unpacked"
    [ -e "$dir/$model" ] && mv "$dir/$model" "$unpacked/previous"
    mv "$unpacked/$model" "$dir/$model"
    rm -rf "$unpacked" "$archive"
fi
for part in onnx onnx.json; do
    if [ ! -s "$dir/$speaker.$part" ]; then
        archive="$(mktemp)"
        curl -fsSL -o "$archive" "$speaker_from/$speaker.$part"
        if [ "$part" = onnx ]; then sum="$speaker_sha256"; else sum="$speaker_json_sha256"; fi
        echo "$sum  $archive" | sha256sum -c - >/dev/null
        mv "$archive" "$dir/$speaker.$part"
    fi
done
mkdir -p "$dir/$whisper"
for entry in $whisper_sha256; do
    file="${entry%%:*}"
    if [ ! -s "$dir/$whisper/$file" ]; then
        archive="$(mktemp)"
        curl -fsSL -o "$archive" "$whisper_from/$file"
        echo "${entry#*:}  $archive" | sha256sum -c - >/dev/null
        mv "$archive" "$dir/$whisper/$file"
    fi
done
system="$(ls /usr/lib/"$(uname -m)"-linux-gnu/libstdc++.so.6 2>/dev/null || true)"
if [ "$(uname -m)" = aarch64 ] && [ -n "$system" ] && ! grep -q GLIBCXX_3.4.26 "$system" &&
    [ ! -s "$dir/lib/libstdc++.so.6" ]; then
    archive="$(mktemp)"
    curl -fsSL -o "$archive" "https://conda.anaconda.org/conda-forge/linux-aarch64/$runtime.tar.bz2"
    echo "$runtime_sha256  $archive" | sha256sum -c - >/dev/null
    mkdir -p "$dir/lib"
    tar -C "$dir/lib" --no-same-owner --strip-components=1 -xjf "$archive" --wildcards 'lib/libstdc++.so.6*'
    rm -f "$archive"
fi
chmod -R a+rX "$dir"
echo "$dir/$model"
