#!/usr/bin/env bash
# Build a styled macOS DMG for LT2 Maze Nav.
# Usage: packaging/make_dmg.sh [version]
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:-${LT2_VERSION:-0.0.0-dev}}"
APP="dist/LT2 Maze Nav.app"
OUT="dist/LT2MazeNav-${VERSION}-macOS-arm64.dmg"
VOL="LT2 Maze Nav"
BG_SRC="packaging/dmg_bg.png"
STAGE="$(mktemp -d /tmp/lt2dmg.XXXXXX)"
RW="$(mktemp -u /tmp/lt2dmg-rw.XXXXXX).dmg"

[[ -d "$APP" ]] || { echo "missing $APP (build first)"; exit 1; }

# Stage contents
mkdir -p "$STAGE/.background"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp "$BG_SRC" "$STAGE/.background/bg.png"

# Create writable DMG
hdiutil create -volname "$VOL" -srcfolder "$STAGE" -ov -format UDRW "$RW" >/dev/null

# Mount and style
MOUNT_DIR="$(hdiutil attach -readwrite -noverify -noautoopen "$RW" | awk '/Volumes/ {print substr($0, index($0,$3)); exit}')"
[[ -n "$MOUNT_DIR" ]] || { echo "failed to mount"; exit 1; }

# Give Finder a moment
sleep 2

osascript <<OSA || true
tell application "Finder"
  tell disk "$VOL"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set bounds of container window to {120, 120, 780, 520}
    set theViewOptions to icon view options of container window
    set arrangement of theViewOptions to not arranged
    set icon size of theViewOptions to 112
    set text size of theViewOptions to 13
    try
      set background picture of theViewOptions to file ".background:bg.png"
    end try
    set position of item "LT2 Maze Nav.app" of container window to {170, 205}
    set position of item "Applications" of container window to {490, 205}
    close
    open
    update without registering applications
    delay 1
    close
  end tell
end tell
OSA

# Finalize
sync
hdiutil detach "$MOUNT_DIR" >/dev/null || hdiutil detach "$MOUNT_DIR" -force >/dev/null
mkdir -p dist
hdiutil convert "$RW" -format ULMO -imagekey lzma-level=9 -ov -o "$OUT" >/dev/null
rm -rf "$STAGE" "$RW"
echo "$OUT"
ls -lh "$OUT"
