#!/bin/bash
set -euo pipefail

# Get the directory of this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
# Callers that stage a Pages/demo bundle can override this without changing
# the default source-checkout destination.
ASSETS_DIR="${ASSETS_DIR:-$PROJECT_DIR/assets}"
DICT_DIR="$ASSETS_DIR/dict"

echo "=== OpenJTalk Dictionary Preparation ==="
echo "Project directory: $PROJECT_DIR"

# The legacy C-WASM wrapper consumes the same eight MeCab files as the native
# runtimes, but its old preparation script used an unpinned SourceForge mirror.
# Keep the generated output name and archive root for the manual/pages tests;
# only the verified source artifact changes.
DICT_VERSION="0.4.1.post9"
DICT_URL="https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/pyopenjtalk_plus-0.4.1.post9.tar.gz"
DICT_SHA256="cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99"
DICT_ROOT="open_jtalk_dic_utf_8-1.11"
DICT_FILES=(
    "char.bin"
    "matrix.bin"
    "sys.dic"
    "unk.dic"
    "left-id.def"
    "pos-id.def"
    "rewrite.def"
    "right-id.def"
    "COPYING"
)

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
SDIST_ARCHIVE="$TMP_DIR/pyopenjtalk_plus-$DICT_VERSION.tar.gz"

mkdir -p "$DICT_DIR"
echo "Downloading verified pyopenjtalk-plus $DICT_VERSION source..."
curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 \
    -o "$SDIST_ARCHIVE" "$DICT_URL"

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA256="$(sha256sum "$SDIST_ARCHIVE" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256="$(shasum -a 256 "$SDIST_ARCHIVE" | awk '{print $1}')"
else
    echo "Neither sha256sum nor shasum is available" >&2
    exit 1
fi
if [ "$ACTUAL_SHA256" != "$DICT_SHA256" ]; then
    echo "Dictionary source SHA-256 mismatch: $ACTUAL_SHA256" >&2
    exit 1
fi

echo "Extracting dictionary files..."
tar -xzf "$SDIST_ARCHIVE" -C "$TMP_DIR"
SOURCE_DICT="$TMP_DIR/pyopenjtalk_plus-$DICT_VERSION/pyopenjtalk/dictionary"
for file in "${DICT_FILES[@]}"; do
    if [ ! -s "$SOURCE_DICT/$file" ]; then
        echo "Dictionary source is missing or empty: $file" >&2
        exit 1
    fi
done

# Preserve the legacy archive name and top-level directory expected by the
# hand-run C-WASM pages tests. The archive is generated from the verified
# source, rather than downloaded from an unpinned mirror.
ARCHIVE_ROOT="$TMP_DIR/$DICT_ROOT"
mkdir -p "$ARCHIVE_ROOT"
for file in "${DICT_FILES[@]}"; do
    cp "$SOURCE_DICT/$file" "$ARCHIVE_ROOT/$file"
done
ARCHIVE_OUTPUT="$TMP_DIR/dict.tar.gz"
tar -czf "$ARCHIVE_OUTPUT" -C "$TMP_DIR" "$DICT_ROOT"
mv "$ARCHIVE_OUTPUT" "$ASSETS_DIR/dict.tar.gz"

for file in "${DICT_FILES[@]}"; do
    cp "$SOURCE_DICT/$file" "$DICT_DIR/$file"
done

# List extracted files
echo "Dictionary files:"
ls -la "$DICT_DIR/"

# Create metadata file
cat > "$ASSETS_DIR/assets.json" << EOF
{
  "dictionary": {
    "version": "1.11",
    "format": "utf-8",
    "files": [
      "char.bin",
      "matrix.bin",
      "sys.dic",
      "unk.dic",
      "left-id.def",
      "pos-id.def",
      "rewrite.def",
      "right-id.def"
    ]
  }
}
EOF

echo "Assets metadata created at: $ASSETS_DIR/assets.json"
echo "Dictionary preparation complete!"
