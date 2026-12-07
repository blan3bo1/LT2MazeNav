#!/usr/bin/env bash
# Publish a built version to the public download page (a DRAFT release; nothing is public until you publish it).
#
#   tools/release.sh v0.1.0          app builds from the CI run for tag v0.1.0
#   tools/release.sh models-2        the model files (models/*.f16.onnx, from tools/export_onnx.py)
#
# Then review the draft on GitHub and publish it there (or: gh release edit <tag> --repo $REPO --draft=false).
# Uploads only the archives, checksums and signatures (or model files) to the release.
set -euo pipefail
REPO="${LT2_RELEASE_REPO:-lt2wiki/LT2MazeNav}"
SRC_REPO="${LT2_SOURCE_REPO:-lt2wiki/LT2MazeNav}"
TAG="${1:?usage: tools/release.sh <vX.Y.Z | models-N>}"
cd "$(dirname "$0")/.."
OUT="dist/release/$TAG"
rm -rf "$OUT"; mkdir -p "$OUT"

if [[ "$TAG" == models-* ]]; then
  for k in bev_v2 bev_entr; do
    f="models/$k.f16.onnx"
    [[ -f "$f" ]] || { echo "missing $f (run tools/export_model.py, then tools/export_onnx.py)"; exit 1; }
    cp "$f" "$OUT/"
  done
  python3 - "$OUT" <<'EOF'
import hashlib, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
pins = dict(re.findall(r'"([\w.]+\.(?:onnx|safetensors))",\s*\n?\s*"([0-9a-f]{64})"', pathlib.Path("lt2nav/modelstore.py").read_text()))
for f in sorted(out.glob("*.onnx")):
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    if pins.get(f.name) != h:
        sys.exit(f"{f.name}: sha256 {h} doesn't match the hash pinned in lt2nav/modelstore.py")
print("model hashes match the pins in lt2nav/modelstore.py")
EOF
  NOTES="Model files the app downloads on first launch. The app checks each file's SHA-256 before using it; you don't need to download these yourself."
else
  RUN=$(gh run list --repo "$SRC_REPO" --workflow build.yml --branch "$TAG" --status success --limit 1 --json databaseId --jq '.[0].databaseId')
  [[ -n "$RUN" && "$RUN" != "null" ]] || { echo "no successful build for $TAG yet (push the tag, wait for the build)"; exit 1; }
  gh run download "$RUN" --repo "$SRC_REPO" --dir "$OUT/_artifacts"
  find "$OUT/_artifacts" -type f -exec mv {} "$OUT/" \;
  rm -rf "$OUT/_artifacts"
  NOTES="$(git show "$TAG:packaging/RELEASE_NOTES.md" | sed "s/{{VERSION}}/${TAG#v}/g")"   # notes as of that tag
fi

(cd "$OUT" && for f in *.zip *.tar.gz *.tar.xz *.dmg *.onnx *.safetensors; do
   if [[ -e "$f" ]]; then sha256sum "$f" 2>/dev/null || shasum -a 256 "$f"; fi
 done) > "$OUT/SHA256SUMS.txt"
rm -f "$OUT"/*.sha256
echo "== files"; ls -la "$OUT"; cat "$OUT/SHA256SUMS.txt"

gh release create "$TAG" --repo "$REPO" --draft --title "${TAG}" --notes "$NOTES" "$OUT"/*
echo "Draft release $TAG created on $REPO. Review it, then publish it on GitHub."
