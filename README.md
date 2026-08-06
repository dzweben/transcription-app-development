# Transcriber

A tiny Mac app that live-transcribes whatever is playing through your speakers —
locked-down web players included — entirely on-device. Nothing is ever uploaded.

**[Download & install →](https://dzweben.github.io/transcription-app-development/)**

## What it does

- Press record → system audio is silently routed into the
  [BlackHole](https://github.com/ExistentialAudio/BlackHole) virtual device
  (your Mac can stay muted), captured by ffmpeg, and transcribed live by
  [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (large-v3-turbo).
- Text streams into the window every ~7 seconds while the audio plays.
- A **By speaker** view labels who's talking (built for 1-on-1 sessions, two
  speakers) using [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
  speaker diarization — labels appear live during the recording and finalize
  when you stop. Speakers are renameable.
- Save writes plain and speaker-labeled transcripts to
  `~/whisper-transcriber/transcripts/` — or anywhere you like, via
  `{"transcriptsDir": "/path"}` in `~/whisper-transcriber/config.json`.

Everything — audio, models, transcripts — stays on your machine.

## Install

Use the [download page](https://dzweben.github.io/transcription-app-development/),
or run the installer directly:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/dzweben/transcription-app-development/main/install.sh)"
```

The installer sets up the Homebrew dependencies (ffmpeg, whisper-cpp,
switchaudio-osx, the BlackHole audio driver), downloads the models (~1.7 GB),
and installs Transcriber.app into /Applications.

Requirements: Apple Silicon Mac, macOS 14+.

## Development

```bash
npm install        # also patches sherpa-onnx dylib rpaths (fix-sherpa.js)
npm start          # run in dev
npm run package    # build dist/Transcriber-darwin-arm64/Transcriber.app
```

The models are expected at `~/whisper-transcriber/models/`:

| File | Purpose |
|------|---------|
| `ggml-large-v3-turbo.bin` | Whisper speech-to-text |
| `diarization/segmentation.onnx` | pyannote voice-activity segmentation |
| `diarization/embedding.onnx` | TitaNet-small speaker embeddings |

`install.sh` shows the exact download URLs.

### Architecture

- `engine.js` — recording + transcription + rolling diarization pipeline
  (plain Node, testable without Electron)
- `diarize-worker.js` — speaker diarization in a child process
- `main.js` / `preload.js` / `renderer/` — Electron shell and UI
- `app.py` — the original pre-Electron prototype (browser UI, kept for reference)

Note: sherpa-onnx is pinned to 1.12.14 — newer prebuilt binaries require
macOS 15.5+. `fix-sherpa.js` (postinstall) adds the missing `@loader_path`
rpath to its dylibs.
