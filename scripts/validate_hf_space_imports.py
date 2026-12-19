#!/usr/bin/env python3
"""Import every module the HF Space needs, from the prepared deploy bundle.

``deploy-huggingface.yml`` runs this right before it uploads the bundle, and
``test-hf-space.yml`` runs the same command on pull requests. Both install
the dependencies with ``pip install -r hf-space-deploy/requirements.txt``
first, so a module that needs a package the Space does not install fails
here on the PR instead of on the dev push (#1098: ``defusedxml`` was missing
from the deploy check's hand-listed ``pip install`` for five days and no PR
noticed, because the PR check installed a different set of packages).

The bundle directory goes first on ``sys.path`` and becomes the working
directory, the same as the Space's ``app.py`` sees it. Bytecode writing is
off so the check does not leave ``__pycache__`` in the bundle it is about to
upload.

Usage:
    python scripts/validate_hf_space_imports.py hf-space-deploy

Exit codes:
    0 -- every module imported and has the listed attribute
    1 -- an import failed or an attribute is missing
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


# (module, attribute that must exist on it). Add entries; do not remove them
# (tests/scripts/test_hf_space_deploy_deps.py pins the list from #1098).
MODULES: list[tuple[str, str | None]] = [
    ("piper_train.infer_onnx", "text_to_phoneme_ids_and_prosody"),
    ("piper_plus_g2p", "get_phonemizer"),
    ("piper_plus_g2p.base", "Phonemizer"),
    ("piper_plus_g2p.multilingual", "UnicodeLanguageDetector"),
    ("piper_plus_g2p.registry", "get_phonemizer"),
    ("piper_plus_g2p.encode.encoder", "PiperEncoder"),
    ("piper_train.vits.utils", "audio_float_to_int16"),
    ("piper_train.vits.wavfile", "write"),
    ("piper_plus.voice", "PiperVoice"),
    ("piper_plus.phonemize.multilingual", "MultilingualPhonemizer"),
    ("zero_shot", "ZeroShotEngine"),
    ("fetch_nltk_data", "main"),
]


def validate(bundle_dir: Path, modules: list[tuple[str, str | None]]) -> list[str]:
    """Import ``modules`` from ``bundle_dir`` and return the failures."""
    sys.dont_write_bytecode = True
    bundle = str(Path(bundle_dir).resolve())
    sys.path.insert(0, bundle)
    previous_cwd = os.getcwd()
    os.chdir(bundle)
    failed: list[str] = []
    try:
        for mod_name, attr_name in modules:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError as e:
                failed.append(f"{mod_name} -- {e}")
                print(f"  FAIL {mod_name} -- {e}")
                continue
            if attr_name and not hasattr(mod, attr_name):
                failed.append(f"{mod_name}.{attr_name} not found")
                print(f"  FAIL {mod_name}.{attr_name} -- attribute missing")
            else:
                label = f"{mod_name}.{attr_name}" if attr_name else mod_name
                print(f"  OK {label}")
    finally:
        os.chdir(previous_cwd)
        sys.path.remove(bundle)
    return failed


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    bundle_dir = Path(argv[0])
    if not bundle_dir.is_dir():
        print(f"bundle directory not found: {bundle_dir}", file=sys.stderr)
        return 2
    # `python scripts/validate_hf_space_imports.py` puts scripts/ first on
    # sys.path; drop it so only the bundle and installed packages resolve.
    script_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(script_dir)]

    print("=== Pre-deployment import validation ===")
    failed = validate(bundle_dir, MODULES)
    if failed:
        print(f"\nFAILED: {len(failed)} import(s) failed. Aborting deployment.")
        for f in failed:
            print(f"  - {f}")
        return 1
    print(f"\nPASSED: All {len(MODULES)} imports validated. Safe to deploy.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
