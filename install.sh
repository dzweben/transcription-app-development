#!/bin/bash
# Transcriber installer — sets up dependencies, models, and the app.
# Usage: /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/dzweben/transcription-app-development/main/install.sh)"
set -euo pipefail

REPO="dzweben/transcription-app-development"
BASE="$HOME/whisper-transcriber"
MODELS="$BASE/models"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }

[ "$(uname -sm)" = "Darwin arm64" ] || {
  echo "Transcriber requires an Apple Silicon Mac."; exit 1; }

bold "1/4 Homebrew dependencies"
if ! command -v brew >/dev/null; then
  echo "Homebrew is required. Install it first:"
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  exit 1
fi
brew list ffmpeg >/dev/null 2>&1 || brew install ffmpeg
brew list whisper-cpp >/dev/null 2>&1 || brew install whisper-cpp
brew list switchaudio-osx >/dev/null 2>&1 || brew install switchaudio-osx
if ! system_profiler SPAudioDataType 2>/dev/null | grep -q BlackHole; then
  echo "Installing the BlackHole audio driver (your password may be requested)…"
  brew install --cask blackhole-2ch
  sudo killall coreaudiod 2>/dev/null || true
fi

bold "2/4 Models (~1.7 GB, one time)"
mkdir -p "$MODELS/diarization" "$BASE/transcripts"
[ -f "$MODELS/ggml-large-v3-turbo.bin" ] || curl -L --progress-bar \
  -o "$MODELS/ggml-large-v3-turbo.bin" \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
[ -f "$MODELS/diarization/segmentation.onnx" ] || {
  curl -sL -o /tmp/seg.tar.bz2 \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
  tar xjf /tmp/seg.tar.bz2 -C /tmp
  mv /tmp/sherpa-onnx-pyannote-segmentation-3-0/model.onnx "$MODELS/diarization/segmentation.onnx"
  rm -rf /tmp/seg.tar.bz2 /tmp/sherpa-onnx-pyannote-segmentation-3-0
}
[ -f "$MODELS/diarization/embedding.onnx" ] || curl -L --progress-bar \
  -o "$MODELS/diarization/embedding.onnx" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx"

bold "3/4 Transcriber.app"
curl -L --progress-bar -o /tmp/Transcriber.zip \
  "https://github.com/$REPO/releases/latest/download/Transcriber.zip"
rm -rf /Applications/Transcriber.app
ditto -x -k /tmp/Transcriber.zip /Applications
rm -f /tmp/Transcriber.zip
# The app is unsigned; clear the download quarantine so Gatekeeper allows it.
xattr -cr /Applications/Transcriber.app

bold "4/4 Done"
echo "Transcriber is installed. Open it from /Applications."
echo "First record press will ask for microphone access — approve it."
open -R /Applications/Transcriber.app
