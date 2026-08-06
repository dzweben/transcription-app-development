const { app, BrowserWindow, ipcMain, systemPreferences } = require('electron');
const fs = require('fs');
const path = require('path');
const { Engine, MODEL } = require('./engine');

const engine = new Engine();
let win = null;

function send(channel, data) {
  if (win && !win.isDestroyed()) win.webContents.send(channel, data);
}

engine.on('text', (t) => send('text', t));
engine.on('labeled', (blocks) => send('labeled', blocks));
engine.on('labelinfo', (info) => send('labelinfo', info));
engine.on('status', (s) => send('status', s));
engine.on('err', (e) => send('err', e));

function createWindow() {
  win = new BrowserWindow({
    width: 560,
    height: 760,
    minWidth: 420,
    minHeight: 520,
    title: 'Transcriber',
    backgroundColor: '#0f1115',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.loadFile(path.join(__dirname, 'renderer', 'index.html'));
}

ipcMain.handle('start', async () => {
  if (!fs.existsSync(MODEL)) {
    return { ok: false, error: `model not found: ${MODEL}` };
  }
  // Surfaces the macOS microphone prompt under this app's identity the
  // first time, instead of ffmpeg failing silently.
  const access = await systemPreferences.askForMediaAccess('microphone');
  if (!access) {
    return { ok: false, error: 'microphone access denied — enable it in System Settings → Privacy & Security → Microphone' };
  }
  return engine.start();
});

ipcMain.handle('stop', () => engine.stop());
ipcMain.handle('save', (_e, data) => engine.saveTranscript(data?.live || '', data?.labeled || '', data?.name || ''));

app.whenReady().then(createWindow);

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) createWindow();
});

app.on('window-all-closed', () => app.quit());

app.on('before-quit', async (e) => {
  if (engine.recording || engine.watcherActive) {
    // Don't drop queued chunks: stop capture, let transcription drain,
    // then exit. app.exit() avoids re-triggering before-quit.
    e.preventDefault();
    if (engine.recording) await engine.stop();
    const deadline = Date.now() + 10 * 60 * 1000;
    while (engine.watcherActive && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 500));
    }
    await engine.restoreAudio();
    app.exit(0);
  } else {
    await engine.restoreAudio();
  }
});
