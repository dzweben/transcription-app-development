// sherpa-onnx's prebuilt macOS binaries ship without an @loader_path rpath,
// so the addon can't find its sibling dylibs. Runs after npm install.
const { execFileSync } = require('child_process');
const path = require('path');
const fs = require('fs');

const dir = path.join(__dirname, 'node_modules', 'sherpa-onnx-darwin-arm64');
if (!fs.existsSync(dir)) process.exit(0);

for (const f of ['sherpa-onnx.node', 'libsherpa-onnx-c-api.dylib']) {
  const file = path.join(dir, f);
  if (!fs.existsSync(file)) continue;
  try {
    execFileSync('install_name_tool', ['-add_rpath', '@loader_path', file], { stdio: 'ignore' });
  } catch { /* rpath already present */ }
  try {
    execFileSync('codesign', ['-f', '-s', '-', file], { stdio: 'ignore' });
  } catch { /* best effort */ }
}
console.log('sherpa-onnx rpath patched');
