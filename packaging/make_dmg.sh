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
ATTACH_OUT="$(hdiutil attach -readwrite -noverify -noautoopen "$RW")"
MOUNT_DIR="$(echo "$ATTACH_OUT" | awk -F'\t' '/\/Volumes\// {print $NF; exit}')"
DEV="$(echo "$ATTACH_OUT" | awk '/^\/dev\// {print $1; exit}')"
[[ -n "$MOUNT_DIR" ]] || { echo "failed to mount: $ATTACH_OUT"; exit 1; }
echo "Mounted: $MOUNT_DIR ($DEV)"

# Give Finder a moment to notice the volume
sleep 3

osascript <<OSA
tell application "Finder"
  tell disk "$VOL"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set bounds of container window to {120, 120, 780, 520}
    set opts to the icon view options of container window
    set arrangement of opts to not arranged
    set icon size of opts to 128
    set text size of opts to 14
    try
      set background picture of opts to (POSIX file "$MOUNT_DIR/.background/bg.png" as alias)
    end try
    set position of item "LT2 Maze Nav.app" of container window to {175, 210}
    set position of item "Applications" of container window to {495, 210}
    update without registering applications
    delay 2
    close
    open
    update without registering applications
    delay 2
    close
  end tell
end tell
OSA

# ensure Finder writes .DS_Store
sleep 2
sync

# Finalize
sync
hdiutil detach "$MOUNT_DIR" >/dev/null || hdiutil detach "$MOUNT_DIR" -force >/dev/null
mkdir -p dist
hdiutil convert "$RW" -format ULMO -imagekey lzma-level=9 -ov -o "$OUT" >/dev/null
rm -rf "$STAGE" "$RW"
echo "$OUT"
ls -lh "$OUT"
