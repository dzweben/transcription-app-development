// Recording + transcription + live speaker-labeling engine. Plain Node (no
// Electron APIs) so it can be tested standalone. Events:
//   'text'      – new live transcript text (string)
//   'labeled'   – full speaker-labeled transcript ([{speaker, text}])
//   'labelinfo' – {upTo, final} progress of the labeling pass
//   'status'    – 'recording' | 'finishing' | 'stopped'
//   'err'       – error string

const { EventEmitter } = require('events');
const { execFile, spawn, execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const HOME_BASE = path.join(os.homedir(), 'whisper-transcriber');
const MODEL = path.join(HOME_BASE, 'models', 'ggml-large-v3-turbo.bin');
const DIAR_MODELS = path.join(HOME_BASE, 'models', 'diarization');
// Save location: ~/whisper-transcriber/transcripts by default, overridable
// via {"transcriptsDir": "/path"} in ~/whisper-transcriber/config.json.
let TRANSCRIPTS_DIR = path.join(HOME_BASE, 'transcripts');
try {
  const cfg = JSON.parse(fs.readFileSync(path.join(HOME_BASE, 'config.json'), 'utf8'));
  if (cfg.transcriptsDir) TRANSCRIPTS_DIR = cfg.transcriptsDir;
} catch { /* no config file — use default */ }
const WORK_DIR = path.join(os.tmpdir(), 'transcriber-work');
const CHUNKS_DIR = path.join(WORK_DIR, 'chunks');
const SESSION_PCM = path.join(WORK_DIR, 'session.pcm');

const CAPTURE_DEVICE = 'BlackHole 2ch';
const CHUNK_SECONDS = 7;
const NUM_SPEAKERS = 2;
const DIAR_MIN_AUDIO_S = 15;   // don't bother labeling less than this
const DIAR_PAUSE_MS = 15000;   // breather between rolling label passes
// Chunks quieter than this RMS (16-bit scale) are treated as silence and
// skipped, because whisper hallucinates phrases like "thank you" on silence.
const SILENCE_RMS = 120;

function which(name, fallback) {
  try {
    return execFileSync('/usr/bin/which', [name]).toString().trim() || fallback;
  } catch {
    return fallback;
  }
}

const FFMPEG = which('ffmpeg', '/opt/homebrew/bin/ffmpeg');
const WHISPER = which('whisper-cli', '/opt/homebrew/bin/whisper-cli');
const SWITCH = which('SwitchAudioSource', '/opt/homebrew/bin/SwitchAudioSource');

function run(cmd, args) {
  return new Promise((resolve) => {
    execFile(cmd, args, { timeout: 120000 }, (err, stdout) => {
      resolve(err ? '' : stdout.toString());
    });
  });
}

function wavHeader(dataLen, sampleRate = 16000) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0);
  h.writeUInt32LE(36 + dataLen, 4);
  h.write('WAVE', 8);
  h.write('fmt ', 12);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);            // PCM
  h.writeUInt16LE(1, 22);            // mono
  h.writeUInt32LE(sampleRate, 24);
  h.writeUInt32LE(sampleRate * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write('data', 36);
  h.writeUInt32LE(dataLen, 40);
  return h;
}

function overlap(a0, a1, b0, b1) {
  return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

// Whisper sometimes falls into a repetition loop ("I'm trying to bring it
// up." x40). Collapse consecutive duplicate sentences and report whether the
// text looked hallucinated, so the caller can retry and reset the prompt
// chain instead of feeding the loop back in as context.
function collapseRepeats(text) {
  const sentences = text.split(/(?<=[.?!])\s+/);
  const out = [];
  const counts = new Map();
  let maxRun = 1, run = 1;
  for (let i = 0; i < sentences.length; i++) {
    const norm = sentences[i].toLowerCase().replace(/[^a-z0-9 ]/g, '').trim();
    if (norm) counts.set(norm, (counts.get(norm) || 0) + 1);
    if (i > 0 && norm && norm === sentences[i - 1].toLowerCase().replace(/[^a-z0-9 ]/g, '').trim()) {
      run++;
      maxRun = Math.max(maxRun, run);
      continue; // drop the duplicate
    }
    run = 1;
    out.push(sentences[i]);
  }
  const maxCount = Math.max(1, ...counts.values());
  return {
    text: out.join(' '),
    hallucinated: maxRun >= 3 || maxCount >= 4,
  };
}

class Engine extends EventEmitter {
  constructor() {
    super();
    this.recording = false;
    this.ffmpeg = null;
    this.prevOutput = null;
    this.prevVolume = null;
    this.promptTail = '';
    this.recentSentences = []; // normalized recent output, for loop dedupe
    this.segments = [];       // [{t0, t1, text}] live transcript with times
    this.diarSegments = null; // [{start, end, speaker}] latest labeling
    this.watcherActive = false;
    this.diarActive = false;
    this.diarFinal = false;
    this.transcribeDone = false;
  }

  modelPath() { return MODEL; }
  transcriptsDir() { return TRANSCRIPTS_DIR; }

  // ---- audio routing ----

  async currentOutput() {
    return (await run(SWITCH, ['-c'])).trim();
  }

  async setOutput(name) {
    await run(SWITCH, ['-s', name]);
  }

  async getVolume() {
    const out = await run('osascript', ['-e', 'output volume of (get volume settings)']);
    const v = parseInt(out.trim(), 10);
    return Number.isNaN(v) ? null : v;
  }

  async setVolume(vol) {
    await run('osascript', ['-e', `set volume output volume ${vol}`]);
  }

  async restoreAudio() {
    if (this.prevOutput) {
      await this.setOutput(this.prevOutput);
      this.prevOutput = null;
    }
    if (this.prevVolume !== null) {
      await this.setVolume(this.prevVolume);
      this.prevVolume = null;
    }
  }

  // ---- recording ----

  async start() {
    if (this.recording) return { ok: false, error: 'already recording' };
    this.recording = true;
    this.promptTail = '';
    this.recentSentences = [];
    this.segments = [];
    this.diarSegments = null;
    this.diarFinal = false;
    this.transcribeDone = false;

    fs.rmSync(WORK_DIR, { recursive: true, force: true });
    fs.mkdirSync(CHUNKS_DIR, { recursive: true });

    // Route system audio into BlackHole at full level. Nothing is audible
    // while recording; stop() puts everything back.
    this.prevOutput = await this.currentOutput();
    this.prevVolume = await this.getVolume();
    await this.setOutput(CAPTURE_DEVICE);
    await this.setVolume(100);

    // One capture, two outputs: 7s chunks for live transcription, plus a
    // continuously growing raw PCM copy of the whole session for labeling.
    this.ffmpeg = spawn(FFMPEG, [
      '-hide_banner', '-loglevel', 'error',
      '-f', 'avfoundation', '-i', `:${CAPTURE_DEVICE}`,
      '-ac', '1', '-ar', '16000',
      '-f', 'segment', '-segment_time', String(CHUNK_SECONDS),
      '-reset_timestamps', '1',
      path.join(CHUNKS_DIR, 'chunk%05d.wav'),
      '-ac', '1', '-ar', '16000', '-f', 's16le', SESSION_PCM,
    ], { stdio: ['ignore', 'ignore', 'pipe'] });

    this.ffmpeg.stderr.on('data', (d) => {
      const msg = d.toString().split('\n')
        .filter((l) => l.trim() && !l.includes('WARNING:'))
        .join(' ').trim();
      if (msg) this.emit('err', `capture: ${msg}`);
    });

    this.watch();
    this.diarLoop();
    this.emit('status', 'recording');
    return { ok: true };
  }

  async stop() {
    if (!this.recording) return { ok: false, error: 'not recording' };
    this.recording = false;
    this.emit('status', 'finishing');

    if (this.ffmpeg && this.ffmpeg.exitCode === null) {
      const exited = new Promise((resolve) => this.ffmpeg.once('exit', resolve));
      this.ffmpeg.kill('SIGINT'); // lets ffmpeg finalize outputs
      await Promise.race([exited, new Promise((r) => setTimeout(r, 10000))]);
      if (this.ffmpeg.exitCode === null) this.ffmpeg.kill('SIGKILL');
    }
    await this.restoreAudio();
    return { ok: true };
  }

  // ---- live transcription ----

  chunkIsSilent(file) {
    try {
      const buf = fs.readFileSync(file);
      const dataIdx = buf.indexOf('data');
      if (dataIdx < 0) return true;
      const start = dataIdx + 8;
      const n = Math.floor((buf.length - start) / 2);
      if (n <= 0) return true;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const s = buf.readInt16LE(start + i * 2);
        sum += s * s;
      }
      return Math.sqrt(sum / n) < SILENCE_RMS;
    } catch {
      return false;
    }
  }

  transcribeChunk(file, offsetS, usePrompt = true) {
    return new Promise((resolve, reject) => {
      const outBase = file.replace(/\.wav$/, '');
      // --no-fallback: skip temperature fallback, the main source of
      // hallucinated text on difficult audio.
      const args = ['-m', MODEL, '-f', file, '-l', 'en',
        '--no-prints', '--no-fallback', '-oj', '-of', outBase];
      if (usePrompt && this.promptTail) args.push('--prompt', this.promptTail);
      execFile(WHISPER, args, { timeout: 120000 }, (err) => {
        if (err) return reject(err);
        try {
          const j = JSON.parse(fs.readFileSync(outBase + '.json', 'utf8'));
          fs.rmSync(outBase + '.json', { force: true });
          const segs = [];
          for (const s of j.transcription || []) {
            let text = s.text.replace(/\s+/g, ' ').trim();
            text = text.replace(/[\[(](?:silence|music|blank_audio|inaudible)[\])]/gi, '').trim();
            if (!text) continue;
            segs.push({
              t0: offsetS + s.offsets.from / 1000,
              t1: offsetS + s.offsets.to / 1000,
              text,
            });
          }
          resolve(segs);
        } catch (e) {
          reject(e);
        }
      });
    });
  }

  // Cross-chunk loop guard: drop any long sentence that exactly repeats
  // recent output. Slow repetition loops (2-3 echoes per chunk, spanning
  // many chunks) never trip the per-chunk detector, but they always repeat
  // verbatim — which real speech essentially never does at length. Short
  // backchannels ("Yeah." "Okay.") are exempt.
  dedupeAcrossChunks(segs) {
    const norm = (s) => s.toLowerCase().replace(/[^a-z0-9 ]/g, '').replace(/\s+/g, ' ').trim();
    let dropped = 0, kept = 0;
    const out = [];
    for (const seg of segs) {
      const keep = [];
      for (const s of seg.text.split(/(?<=[.?!])\s+/)) {
        const n = norm(s);
        if (n.split(' ').length >= 4 && this.recentSentences.includes(n)) {
          dropped++;
          continue;
        }
        keep.push(s);
        if (n) kept++;
      }
      if (keep.length) out.push({ ...seg, text: keep.join(' ') });
    }
    for (const seg of out) {
      for (const s of seg.text.split(/(?<=[.?!])\s+/)) {
        const n = norm(s);
        if (n) this.recentSentences.push(n);
      }
    }
    this.recentSentences = this.recentSentences.slice(-40);
    // The whole chunk was an echo of earlier output: break the context chain.
    if (dropped && !kept) this.promptTail = '';
    return out;
  }

  async watch() {
    if (this.watcherActive) return;
    this.watcherActive = true;
    const done = new Set();
    try {
      for (;;) {
        let chunks = [];
        if (fs.existsSync(CHUNKS_DIR)) {
          chunks = fs.readdirSync(CHUNKS_DIR)
            .filter((f) => f.endsWith('.wav') && !done.has(f))
            .sort();
        }
        const stillRecording = this.recording ||
          (this.ffmpeg && this.ffmpeg.exitCode === null);

        // While ffmpeg runs, a chunk is complete once the next one exists.
        const ready = chunks.filter((f, i) => !stillRecording || i < chunks.length - 1);

        for (const f of ready) {
          done.add(f);
          const file = path.join(CHUNKS_DIR, f);
          const idx = parseInt((f.match(/chunk(\d+)/) || [])[1] || '0', 10);
          if (this.chunkIsSilent(file)) {
            fs.rmSync(file, { force: true });
            continue;
          }
          let segs, clean = true;
          try {
            segs = await this.transcribeChunk(file, idx * CHUNK_SECONDS);
            if (collapseRepeats(segs.map((s) => s.text).join(' ')).hallucinated) {
              // Repetition loop — the context prompt may be poisoned. Break
              // the chain and retry the chunk with no prompt at all.
              this.promptTail = '';
              segs = await this.transcribeChunk(file, idx * CHUNK_SECONDS, false);
              if (collapseRepeats(segs.map((s) => s.text).join(' ')).hallucinated) {
                // Still looping on clean context: keep the de-duplicated
                // text but never feed it forward as context.
                clean = false;
                segs = segs
                  .map((s) => ({ ...s, text: collapseRepeats(s.text).text }))
                  .filter((s) => s.text);
              }
            }
          } catch (e) {
            this.emit('err', `transcription failed on ${f}: ${e.message}`);
            continue;
          }
          fs.rmSync(file, { force: true });
          // Always collapse consecutive duplicates, then drop echoes of
          // recent output — even "clean" chunks can carry slow loops.
          segs = segs
            .map((s) => ({ ...s, text: collapseRepeats(s.text).text }))
            .filter((s) => s.text);
          segs = this.dedupeAcrossChunks(segs);
          if (segs.length) {
            this.segments.push(...segs);
            const joined = segs.map((s) => s.text).join(' ');
            if (clean) this.promptTail = (this.promptTail + ' ' + joined).slice(-200);
            this.emit('text', joined);
            if (this.diarSegments) this.emitLabeled();
          }
        }

        if (!ready.length && !stillRecording) {
          this.transcribeDone = true;
          this.emit('status', 'stopped');
          return;
        }
        if (!ready.length) await new Promise((r) => setTimeout(r, 500));
      }
    } finally {
      this.watcherActive = false;
    }
  }

  // ---- rolling speaker labeling ----

  snapshotWav() {
    let pcm;
    try {
      pcm = fs.readFileSync(SESSION_PCM);
    } catch {
      return null;
    }
    if (pcm.length < DIAR_MIN_AUDIO_S * 16000 * 2) return null;
    const wav = path.join(WORK_DIR, 'snapshot.wav');
    fs.writeFileSync(wav, Buffer.concat([wavHeader(pcm.length), pcm]));
    return { wav, seconds: pcm.length / (16000 * 2) };
  }

  runDiarWorker(wavPath) {
    return new Promise((resolve, reject) => {
      const worker = path.join(__dirname, 'diarize-worker.js');
      const child = spawn(process.execPath, [worker, wavPath, DIAR_MODELS, String(NUM_SPEAKERS)], {
        env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let out = '';
      child.stdout.on('data', (d) => { out += d; });
      child.on('exit', () => {
        try {
          const j = JSON.parse(out);
          if (!j.ok) return reject(new Error(j.error));
          resolve(j.segments);
        } catch (e) {
          reject(new Error(`diarization worker: ${e.message}`));
        }
      });
      child.on('error', reject);
    });
  }

  alignLabels(prev, next) {
    // Keep "who is speaker 0" stable across rolling refreshes: flip the new
    // labels if swapping agrees better with the previous pass.
    if (!prev) return next;
    let agree = 0, swap = 0;
    for (const p of prev) {
      for (const n of next) {
        const o = overlap(p.start, p.end, n.start, n.end);
        if (!o) continue;
        if (p.speaker === n.speaker) agree += o; else swap += o;
      }
    }
    if (swap > agree) {
      return next.map((s) => ({ ...s, speaker: s.speaker === 0 ? 1 : 0 }));
    }
    return next;
  }

  speakerFor(seg) {
    let best = null, bestO = 0;
    for (const d of this.diarSegments) {
      const o = overlap(seg.t0, seg.t1, d.start, d.end);
      if (o > bestO) { bestO = o; best = d.speaker; }
    }
    if (best === null) {
      // No overlap (short interjection between labeled regions): nearest wins.
      let bestDist = Infinity;
      const mid = (seg.t0 + seg.t1) / 2;
      for (const d of this.diarSegments) {
        const dist = mid < d.start ? d.start - mid : mid > d.end ? mid - d.end : 0;
        if (dist < bestDist) { bestDist = dist; best = d.speaker; }
      }
    }
    return best;
  }

  emitLabeled() {
    if (!this.diarSegments || !this.diarSegments.length || !this.segments.length) return;
    // Present speakers in order of first appearance: first voice heard = 1.
    const order = [];
    const blocks = [];
    for (const seg of this.segments) {
      const raw = this.speakerFor(seg);
      if (!order.includes(raw)) order.push(raw);
      const speaker = order.indexOf(raw) + 1;
      const last = blocks[blocks.length - 1];
      if (last && last.speaker === speaker) last.text += ' ' + seg.text;
      else blocks.push({ speaker, text: seg.text });
    }
    this.emit('labeled', blocks);
  }

  async diarLoop() {
    if (this.diarActive) return;
    this.diarActive = true;
    try {
      for (;;) {
        const sessionOver = !this.recording && this.transcribeDone &&
          (!this.ffmpeg || this.ffmpeg.exitCode !== null);
        // If live transcription is falling behind (queued chunks piling up),
        // give whisper the CPU and skip this labeling round.
        let backlog = 0;
        try {
          backlog = fs.readdirSync(CHUNKS_DIR).filter((f) => f.endsWith('.wav')).length;
        } catch { /* chunks dir gone */ }
        const snap = (sessionOver || backlog < 3) ? this.snapshotWav() : null;
        if (snap) {
          try {
            const raw = await this.runDiarWorker(snap.wav);
            this.diarSegments = this.alignLabels(this.diarSegments, raw);
            this.emitLabeled();
            this.emit('labelinfo', { upTo: snap.seconds, final: sessionOver });
          } catch (e) {
            this.emit('err', `speaker labeling: ${e.message}`);
          }
        }
        if (sessionOver) {
          // Keep session.pcm around until the next recording starts, so a
          // bad transcription can be re-run against the original audio.
          fs.rmSync(CHUNKS_DIR, { recursive: true, force: true });
          fs.rmSync(path.join(WORK_DIR, 'snapshot.wav'), { force: true });
          return;
        }
        await new Promise((r) => setTimeout(r, DIAR_PAUSE_MS));
      }
    } finally {
      this.diarActive = false;
    }
  }

  // ---- saving ----

  saveTranscript(live, labeled, name) {
    if (!(live || '').trim() && !(labeled || '').trim()) {
      return { ok: false, error: 'nothing to save' };
    }
    fs.mkdirSync(TRANSCRIPTS_DIR, { recursive: true });
    const stamp = new Date().toISOString().replace(/[:T]/g, '-').slice(0, 17);
    let base = (name || '').trim().replace(/[/\\:]/g, '-').slice(0, 80) || `session-${stamp}`;
    if (fs.existsSync(path.join(TRANSCRIPTS_DIR, `${base}.txt`))) {
      base = `${base}-${stamp}`; // never overwrite an earlier save
    }
    const saved = [];
    if ((live || '').trim()) {
      const f = path.join(TRANSCRIPTS_DIR, `${base}.txt`);
      fs.writeFileSync(f, live.trim() + '\n');
      saved.push(f);
    }
    if ((labeled || '').trim()) {
      const f = path.join(TRANSCRIPTS_DIR, `${base}-speakers.txt`);
      fs.writeFileSync(f, labeled.trim() + '\n');
      saved.push(f);
    }
    return { ok: true, path: saved.join(', ') };
  }
}

module.exports = { Engine, MODEL };
