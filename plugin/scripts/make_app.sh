#!/bin/sh
# Bundles the standalone app as VocalSynth.app (double-click in Finder).
# Usage: scripts/make_app.sh   (after `cargo build --release --bin vocalsynth`)
set -eu
cd "$(dirname "$0")/.."
APP=target/bundled/VocalSynth.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Helpers"
cp assets/VocalSynth.icns "$APP/Contents/Resources/VocalSynth.icns"
cp target/release/vocalsynth "$APP/Contents/MacOS/vocalsynth"
if [ -x "../client/target/release/vocalsynth-mcp" ]; then
  cp ../client/target/release/vocalsynth-mcp "$APP/Contents/Helpers/vocalsynth-mcp"
  mkdir -p "$HOME/.local/bin"
  ln -sf "$(pwd)/$APP/Contents/Helpers/vocalsynth-mcp" "$HOME/.local/bin/vocalsynth-mcp"
fi
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>VocalSynth</string>
  <key>CFBundleIdentifier</key><string>com.vocalsynth.standalone</string>
  <key>CFBundleExecutable</key><string>vocalsynth</string>
  <key>CFBundleIconFile</key><string>VocalSynth</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>VocalSynth only plays audio; it does not record.</string>
</dict></plist>
PLIST
codesign --force --sign - "$APP" >/dev/null 2>&1 || true
echo "✓ $APP"
