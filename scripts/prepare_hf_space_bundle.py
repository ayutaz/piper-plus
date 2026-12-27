#!/usr/bin/env python3
"""Build the exact HF Space upload bundle used by PR and deploy checks."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
APP_FILES = (
    "app.py",
    "app_imports.py",
    "download_models.py",
    "requirements.txt",
    "README.md",
    "zero_shot.py",
)
# Repository files the Space imports from its root: source -> bundle name.
REPO_FILES = {
    # app.py fetches the pinned NLTK data with it (#1076).
    "scripts/fetch_nltk_data.py": "fetch_nltk_data.py",
}


def _copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _ignore_python_cache(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name == "__pycache__" or name.endswith(".pyc")}


def prepare_bundle(output: Path, model: str = "multilingual-test-medium") -> None:
    """Create ``output`` from repository sources and required release inputs."""
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    space = REPO_ROOT / "huggingface-space"

    for name in APP_FILES:
        _copy_file(space / name, output / name)
    for source, name in REPO_FILES.items():
        _copy_file(REPO_ROOT / source, output / name)
    shutil.copytree(space / "zs-v1", output / "zs-v1", ignore=_ignore_python_cache)

    model_source = REPO_ROOT / "test" / "models" / f"{model}.onnx"
    config_source = REPO_ROOT / "test" / "models" / f"{model}.onnx.json"
    _copy_file(model_source, output / "models" / model_source.name)
    _copy_file(config_source, output / "models" / config_source.name)

    _copy_file(
        REPO_ROOT / "src/python/piper_train/infer_onnx.py",
        output / "piper_train/infer_onnx.py",
    )
    _copy_file(
        REPO_ROOT / "src/python/piper_train/ort_utils.py",
        output / "piper_train/ort_utils.py",
    )
    # ort_utils imports onnxruntime through ort_import, and infer_onnx imports
    # the output-file writer (docs/spec/output-file-contract.toml).
    _copy_file(
        REPO_ROOT / "src/python/piper_train/ort_import.py",
        output / "piper_train/ort_import.py",
    )
    _copy_file(
        REPO_ROOT / "src/python/piper_train/output_file.py",
        output / "piper_train/output_file.py",
    )
    (output / "piper_train/__init__.py").touch()
    _copy_file(
        REPO_ROOT / "src/python/piper_train/vits/utils.py",
        output / "piper_train/vits/utils.py",
    )
    _copy_file(
        REPO_ROOT / "src/python/piper_train/vits/wavfile.py",
        output / "piper_train/vits/wavfile.py",
    )
    (output / "piper_train/vits/__init__.py").touch()

    shutil.copytree(
        REPO_ROOT / "src/python/g2p/piper_plus_g2p",
        output / "piper_plus_g2p",
        ignore=_ignore_python_cache,
    )
    shutil.copytree(
        REPO_ROOT / "src/python_run/piper_plus",
        output / "piper_plus",
        ignore=_ignore_python_cache,
    )

    generator = REPO_ROOT / "scripts/generate_model_card.py"
    subprocess.run(
        [sys.executable, str(generator), "validate"], cwd=REPO_ROOT, check=True
    )
    subprocess.run(
        [
            sys.executable,
            str(generator),
            "generate",
            "--model",
            model,
            "--model-card",
            str(output / "MODEL_CARD.md"),
            "--attributions",
            str(output / "LICENSE_ATTRIBUTIONS.md"),
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="multilingual-test-medium")
    args = parser.parse_args(argv)
    try:
        prepare_bundle(args.output, args.model)
    except (FileNotFoundError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: could not prepare HF Space bundle: {exc}", file=sys.stderr)
        return 1
    print(f"Prepared HF Space bundle at {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
