#!/bin/bash
set -eu

# Kept for old instructions that call it. It used to copy the r9y9
# open_jtalk_dic 1.11 dictionary out of a clone of hrhr49/wasm_open_jtalk;
# the legacy C-WASM dictionary now comes from the pinned pyopenjtalk-plus
# post9 sdist, which prepare-dictionary.sh downloads and verifies (#1075).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/prepare-dictionary.sh" "$@"
