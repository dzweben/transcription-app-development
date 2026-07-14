const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('api', {
  start: () => ipcRenderer.invoke('start'),
  stop: () => ipcRenderer.invoke('stop'),
  save: (data) => ipcRenderer.invoke('save', data),
  onText: (cb) => ipcRenderer.on('text', (_e, t) => cb(t)),
  onLabeled: (cb) => ipcRenderer.on('labeled', (_e, b) => cb(b)),
  onLabelInfo: (cb) => ipcRenderer.on('labelinfo', (_e, i) => cb(i)),
  onStatus: (cb) => ipcRenderer.on('status', (_e, s) => cb(s)),
  onErr: (cb) => ipcRenderer.on('err', (_e, m) => cb(m)),
});
