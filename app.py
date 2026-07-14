#!/usr/bin/env python3
"""
Local live transcriber.

Press Record in the browser -> system output is switched to BlackHole
(nothing audible, mute is fine), ffmpeg captures the speaker audio in
short chunks, whisper.cpp transcribes each chunk locally, and the text
streams into the page as it goes. Nothing ever leaves this machine.

Run:  python3 app.py   then open http://localhost:8321
"""

import atexit
import json
import os
import queue
import re
import shutil
import signal
import struct
import subprocess
import threading
import time
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(APP_DIR, "models", "ggml-large-v3-turbo.bin")
WHISPER = shutil.which("whisper-cli") or "/opt/homebrew/bin/whisper-cli"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
SWITCH = shutil.which("SwitchAudioSource") or "/opt/homebrew/bin/SwitchAudioSource"
CAPTURE_DEVICE = "BlackHole 2ch"
CHUNK_SECONDS = 7
PORT = 8321
TRANSCRIPTS_DIR = os.path.join(APP_DIR, "transcripts")
CHUNKS_DIR = os.path.join(APP_DIR, "chunks")

# Chunks quieter than this RMS (16-bit scale) are treated as silence and
# skipped, because whisper hallucinates phrases like "thank you" on silence.
SILENCE_RMS = 120


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.recording = False
        self.ffmpeg = None
        self.watcher = None
        self.listeners = []  # one SSE queue per connected browser tab
        self.prev_output = None
        self.prev_volume = None
        self.session_text = []
        self.prompt_tail = ""

    # ---- SSE plumbing ----

    def subscribe(self):
        q = queue.Queue()
        with self.lock:
            self.listeners.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.listeners:
                self.listeners.remove(q)

    def emit(self, event, data):
        with self.lock:
            for q in self.listeners:
                q.put((event, data))

    # ---- audio routing ----

    def _current_output(self):
        return subprocess.run([SWITCH, "-c"], capture_output=True, text=True).stdout.strip()

    def _set_output(self, name):
        subprocess.run([SWITCH, "-s", name], capture_output=True)

    def _get_volume(self):
        r = subprocess.run(
            ["osascript", "-e", "output volume of (get volume settings)"],
            capture_output=True, text=True)
        try:
            return int(r.stdout.strip())
        except ValueError:
            return None

    def _set_volume(self, vol):
        subprocess.run(["osascript", "-e", f"set volume output volume {vol}"],
                       capture_output=True)

    def restore_audio(self):
        if self.prev_output:
            self._set_output(self.prev_output)
            self.prev_output = None
        if self.prev_volume is not None:
            self._set_volume(self.prev_volume)
            self.prev_volume = None

    # ---- recording ----

    def start(self):
        with self.lock:
            if self.recording:
                return {"ok": False, "error": "already recording"}
            self.recording = True
            self.session_text = []
            self.prompt_tail = ""

        shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
        os.makedirs(CHUNKS_DIR, exist_ok=True)

        # Route system audio into BlackHole at full level. Nothing is
        # audible while recording; stop() puts everything back.
        self.prev_output = self._current_output()
        self.prev_volume = self._get_volume()
        self._set_output(CAPTURE_DEVICE)
        self._set_volume(100)

        self.ffmpeg = subprocess.Popen(
            [FFMPEG, "-hide_banner", "-loglevel", "error",
             "-f", "avfoundation", "-i", f":{CAPTURE_DEVICE}",
             "-ac", "1", "-ar", "16000",
             "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
             "-reset_timestamps", "1",
             os.path.join(CHUNKS_DIR, "chunk%05d.wav")],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        self.watcher = threading.Thread(target=self._watch, daemon=True)
        self.watcher.start()
        self.emit("status", "recording")
        return {"ok": True}

    def stop(self):
        with self.lock:
            if not self.recording:
                return {"ok": False, "error": "not recording"}
            self.recording = False

        if self.ffmpeg and self.ffmpeg.poll() is None:
            self.ffmpeg.send_signal(signal.SIGINT)  # lets ffmpeg finalize the last chunk
            try:
                self.ffmpeg.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.ffmpeg.kill()
        self.restore_audio()
        self.emit("status", "finishing")
        if self.watcher:
            self.watcher.join(timeout=300)
        self.emit("status", "stopped")
        return {"ok": True}

    # ---- transcription pipeline ----

    def _chunk_is_silent(self, path):
        try:
            with wave.open(path, "rb") as w:
                frames = w.readframes(w.getnframes())
            if not frames:
                return True
            n = len(frames) // 2
            samples = struct.unpack(f"<{n}h", frames[:n * 2])
            rms = (sum(s * s for s in samples) / max(n, 1)) ** 0.5
            return rms < SILENCE_RMS
        except Exception:
            return False

    def _transcribe(self, path):
        cmd = [WHISPER, "-m", MODEL, "-f", path, "-l", "en",
               "--no-timestamps", "--no-prints"]
        if self.prompt_tail:
            cmd += ["--prompt", self.prompt_tail]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        text = re.sub(r"\s+", " ", r.stdout).strip()
        # Drop bracketed non-speech markers whisper sometimes emits.
        text = re.sub(r"[\[\(](?:silence|music|blank_audio|inaudible)[\]\)]",
                      "", text, flags=re.I).strip()
        return text

    def _watch(self):
        done = set()
        while True:
            chunks = sorted(
                f for f in os.listdir(CHUNKS_DIR)
                if f.endswith(".wav") and f not in done
            ) if os.path.isdir(CHUNKS_DIR) else []
            still_recording = self.recording or (self.ffmpeg and self.ffmpeg.poll() is None)

            ready = []
            for i, f in enumerate(chunks):
                # While ffmpeg runs, a chunk is complete once the next one exists.
                if not still_recording or i < len(chunks) - 1:
                    ready.append(f)

            for f in ready:
                done.add(f)
                path = os.path.join(CHUNKS_DIR, f)
                if self._chunk_is_silent(path):
                    os.remove(path)
                    continue
                try:
                    text = self._transcribe(path)
                except Exception as e:
                    self.emit("err", f"transcription failed on {f}: {e}")
                    continue
                os.remove(path)
                if text:
                    self.session_text.append(text)
                    self.prompt_tail = " ".join(self.session_text)[-200:]
                    self.emit("text", text)

            if not ready and not still_recording:
                shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
                return
            if not ready:
                time.sleep(0.5)


REC = Recorder()
atexit.register(REC.restore_audio)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = REC.subscribe()
            try:
                while True:
                    try:
                        event, data = q.get(timeout=15)
                        payload = json.dumps(data)
                        self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                REC.unsubscribe(q)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/start":
            self._json(REC.start())
        elif self.path == "/stop":
            self._json(REC.stop())
        elif self.path == "/save":
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            text = data.get("text", "").strip()
            if not text:
                self._json({"ok": False, "error": "nothing to save"})
                return
            os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
            name = datetime.now().strftime("session-%Y-%m-%d-%H%M%S.txt")
            path = os.path.join(TRANSCRIPTS_DIR, name)
            with open(path, "w") as f:
                f.write(text + "\n")
            self._json({"ok": True, "path": path})
        else:
            self.send_error(404)


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Transcriber</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {
    --bg: #0f1115; --panel: #191c23; --text: #e8eaf0; --dim: #8a90a0;
    --accent: #e5484d; --green: #46a758;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 16px/1.6 -apple-system, "SF Pro Text", Helvetica, sans-serif;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 32px 20px;
  }
  h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
  .sub { color: var(--dim); font-size: 13px; margin-bottom: 28px; }
  #recBtn {
    width: 96px; height: 96px; border-radius: 50%; border: 4px solid #2a2e3a;
    background: var(--accent); cursor: pointer; outline: none;
    transition: transform .1s, border-radius .2s, background .2s;
  }
  #recBtn:active { transform: scale(.95); }
  #recBtn.recording {
    border-radius: 22%; animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse {
    0%,100% { box-shadow: 0 0 0 0 rgba(229,72,77,.45); }
    50% { box-shadow: 0 0 0 18px rgba(229,72,77,0); }
  }
  #status { margin: 16px 0 4px; font-size: 14px; color: var(--dim); min-height: 22px; }
  #timer { font-variant-numeric: tabular-nums; font-size: 14px; color: var(--dim); min-height: 22px; }
  #transcript {
    width: 100%; max-width: 760px; flex: 1; margin-top: 24px;
    background: var(--panel); border: 1px solid #262a35; border-radius: 12px;
    padding: 20px 24px; min-height: 260px; max-height: 55vh; overflow-y: auto;
    white-space: pre-wrap; font-size: 17px; line-height: 1.7;
  }
  #transcript:empty::before {
    content: "Transcript will appear here as audio plays\2026";
    color: var(--dim); font-style: italic;
  }
  .bar { display: flex; gap: 10px; margin-top: 16px; }
  .bar button {
    background: var(--panel); color: var(--text); border: 1px solid #2e3340;
    border-radius: 8px; padding: 8px 18px; font-size: 14px; cursor: pointer;
  }
  .bar button:hover { border-color: var(--dim); }
  .flash { color: var(--green) !important; }
</style>
</head>
<body>
  <h1>Local Transcriber</h1>
  <div class="sub">captures speaker audio &middot; runs entirely on this Mac &middot; mute is fine</div>
  <button id="recBtn" title="Record"></button>
  <div id="status">idle</div>
  <div id="timer"></div>
  <div id="transcript"></div>
  <div class="bar">
    <button id="copyBtn">Copy</button>
    <button id="saveBtn">Save to file</button>
    <button id="clearBtn">Clear</button>
  </div>
<script>
  const btn = document.getElementById('recBtn');
  const statusEl = document.getElementById('status');
  const timerEl = document.getElementById('timer');
  const out = document.getElementById('transcript');
  let recording = false, startedAt = null, tick = null;

  const es = new EventSource('/events');
  es.addEventListener('text', e => {
    out.textContent += (out.textContent ? ' ' : '') + JSON.parse(e.data);
    out.scrollTop = out.scrollHeight;
  });
  es.addEventListener('status', e => {
    const s = JSON.parse(e.data);
    if (s === 'finishing') statusEl.textContent = 'finishing last chunk…';
    if (s === 'stopped') { statusEl.textContent = 'idle'; setRec(false); }
    if (s === 'recording') { statusEl.textContent = 'recording — transcribing as it plays'; setRec(true); }
  });
  es.addEventListener('err', e => statusEl.textContent = JSON.parse(e.data));

  function setRec(on) {
    recording = on;
    btn.classList.toggle('recording', on);
    if (on && !tick) {
      startedAt = Date.now();
      tick = setInterval(() => {
        const s = Math.floor((Date.now() - startedAt) / 1000);
        timerEl.textContent = String(Math.floor(s/60)).padStart(2,'0') + ':' + String(s%60).padStart(2,'0');
      }, 1000);
    }
    if (!on && tick) { clearInterval(tick); tick = null; }
  }

  btn.onclick = async () => {
    if (!recording) {
      statusEl.textContent = 'starting…';
      const r = await fetch('/start', {method: 'POST'}).then(r => r.json());
      if (!r.ok) statusEl.textContent = r.error;
    } else {
      statusEl.textContent = 'stopping…';
      fetch('/stop', {method: 'POST'});
    }
  };

  document.getElementById('copyBtn').onclick = function () {
    navigator.clipboard.writeText(out.textContent);
    flash(this, 'Copied');
  };
  document.getElementById('saveBtn').onclick = async function () {
    const r = await fetch('/save', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: out.textContent})
    }).then(r => r.json());
    flash(this, r.ok ? 'Saved' : r.error);
    if (r.ok) statusEl.textContent = 'saved to ' + r.path;
  };
  document.getElementById('clearBtn').onclick = () => out.textContent = '';

  function flash(el, msg) {
    const old = el.textContent;
    el.textContent = msg; el.classList.add('flash');
    setTimeout(() => { el.textContent = old; el.classList.remove('flash'); }, 1200);
  }
</script>
</body>
</html>
"""


def main():
    if not os.path.exists(MODEL):
        raise SystemExit(f"model not found: {MODEL}")
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Transcriber running at http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if REC.recording:
            REC.stop()
        REC.restore_audio()


if __name__ == "__main__":
    main()
