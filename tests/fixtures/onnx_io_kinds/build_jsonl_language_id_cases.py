#!/usr/bin/env python3
"""Build tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json.

How a CLI's JSONL entry point reads a line's integer ``language_id``
against the model's config.json (docs/spec/cli-flag-contract.toml
``[language_resolution]`` / ``[language_resolution.jsonl_language_id]``).
The expected outcomes come from the canonical training-side Python
(``piper_train.infer_onnx._resolve_jsonl_languages``), never from a runtime.

    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_jsonl_language_id_cases.py
    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_jsonl_language_id_cases.py --check
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "jsonl_language_id_cases.json"

sys.path.insert(0, str(REPO / "src" / "python"))

# (model, config patch, label). A patch value None removes the key.
CONFIGS = [
    ("lid-without-language-map", {"num_languages": None}, "no-map-no-num-languages"),
    ("lid-without-language-map", {"num_languages": 1}, "no-map-one-language"),
    ("lid-without-language-map", {"num_languages": 2}, "no-map-two-languages"),
    ("multilingual-prosody", {}, "map-two-languages"),
]
LANGUAGE_IDS = [0, 1, 5]
PHONEME_IDS = [1, 8, 9, 10, 2]
LINE_PREFIX = re.compile(r"piper-plus: language_id: [a-z0-9-]+")


def _patched_config(model: str, patch: dict) -> dict:
    config = json.loads((HERE / f"{model}.onnx.json").read_text(encoding="utf-8"))
    for key, value in patch.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    return config


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())


def _outcome(config: dict, language_id: int) -> dict:
    from piper_train import infer_onnx

    utterance = {"phoneme_ids": list(PHONEME_IDS), "language_id": language_id}
    handler = _Collect()
    logger = logging.getLogger("piper_train.infer_onnx")
    logger.addHandler(handler)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "model.onnx.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            try:
                infer_onnx._resolve_jsonl_languages(
                    [utterance], str(Path(tmp) / "model.onnx"), str(config_path)
                )
            except SystemExit as exc:
                # One line "piper-plus: language_id: <code> (...)"
                # (inference-input-contract.toml [language_id.error_codes]).
                match = LINE_PREFIX.match(str(exc.code))
                if match is None:
                    raise AssertionError(
                        f"the canonical error is not a coded line: {exc.code!r}"
                    ) from None
                return {"result": "error", "line_prefix": match.group(0)}
    finally:
        logger.removeHandler(handler)
    lid = utterance.get("language_id")
    if handler.records:
        if lid is not None:
            raise AssertionError(f"warned but kept lid {lid}: {handler.records}")
        return {"result": "warn", "lid": 0}
    if lid is None:
        raise AssertionError("dropped the id without a warning")
    return {"result": "pass", "lid": lid}


def build() -> dict:
    cases = []
    for model, patch, label in CONFIGS:
        config = _patched_config(model, patch)
        for language_id in LANGUAGE_IDS:
            cases.append(
                {
                    "id": f"{label}-id-{language_id}",
                    "model": model,
                    "config_patch": patch,
                    "jsonl": {"phoneme_ids": PHONEME_IDS, "language_id": language_id},
                    "expect": _outcome(config, language_id),
                }
            )
    return {
        "schema_version": 1,
        "description": (
            "A CLI's JSONL line with an integer language_id, read against the "
            "model's config.json. Each case runs <model>.onnx with "
            "<model>.onnx.json after config_patch (a null value removes the "
            "key). expect.result: 'warn' = one warning line on stderr (none "
            "with --quiet), exit 0, the graph's lid is fed expect.lid (0); "
            "'pass' = no warning, exit 0, lid is fed expect.lid; 'error' = one "
            "stderr line that starts with expect.line_prefix, exit 1, no audio "
            "written (an existing file is left as it was) and no inference."
        ),
        "spec": "docs/spec/cli-flag-contract.toml [language_resolution.jsonl_language_id]",
        "generator": "tests/fixtures/onnx_io_kinds/build_jsonl_language_id_cases.py",
        "source": "piper_train.infer_onnx._resolve_jsonl_languages",
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the file differs")
    args = parser.parse_args()
    text = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print(f"{OUT.relative_to(REPO)} is stale; rerun {Path(__file__).name}")
            return 1
        print(f"{OUT.relative_to(REPO)}: OK")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
