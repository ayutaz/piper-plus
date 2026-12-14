"""Make ``mecari_frontend`` importable (it lives under tools/, outside any package)."""

import sys
from pathlib import Path


TOOLS_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TOOLS_DIR.parent
MECARI_EVAL = REPO_ROOT.parent / "mecari-eval"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
