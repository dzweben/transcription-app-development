// Speaker diarization worker. Runs in its own process so the heavy ONNX
// work never blocks the app. Usage:
//   node diarize-worker.js <session.wav> <modelsDir> <numSpeakers>
// Prints JSON to stdout: { ok, segments: [{ start, end, speaker }] }

const path = require('path');

function main() {
  const [wavPath, modelsDir, numSpeakers] = process.argv.slice(2);
  const sherpa = require('sherpa-onnx-node');

  const sd = new sherpa.OfflineSpeakerDiarization({
    segmentation: {
      pyannote: { model: path.join(modelsDir, 'segmentation.onnx') },
      numThreads: 4,
    },
    embedding: {
      model: path.join(modelsDir, 'embedding.onnx'),
      numThreads: 4,
    },
    clustering: { numClusters: parseInt(numSpeakers, 10) || 2 },
    minDurationOn: 0.3,
    minDurationOff: 0.5,
  });

  // false = no external buffers; Electron's memory cage forbids them.
  const wave = sherpa.readWave(wavPath, false);
  if (wave.sampleRate !== sd.sampleRate) {
    throw new Error(`expected ${sd.sampleRate} Hz wav, got ${wave.sampleRate}`);
  }

  const segments = sd.process(wave.samples).map((s) => ({
    start: s.start,
    end: s.end,
    speaker: s.speaker,
  }));
  process.stdout.write(JSON.stringify({ ok: true, segments }));
}

try {
  main();
} catch (e) {
  process.stdout.write(JSON.stringify({ ok: false, error: e.message }));
  process.exitCode = 1;
}
