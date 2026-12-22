#!/usr/bin/env python3
"""Drift check between docs/spec/short-text-contract.toml and Python canonical.

The contract toml lists canonical constants (min_phoneme_ids,
min_body_for_strategy_a, short_text_chars, silence_pad_ms, threshold_rms,
noise_scale_min_ratio, noise_w_min_ratio) that all 7 runtimes must agree on.
This script verifies the Python canonical implementations match the contract.

Two source files are checked:
  - src/python_run/piper_plus/voice.py (runtime — Strategy A/B/C)
  - src/python/piper_train/infer_onnx.py (training — Strategy A/B)

It also checks that the other Python synthesis paths (docker server, WebUI,
PiperPlus API engine and Strategy C, Wyoming) call the shared short-text
steps (PYTHON_SHORT_TEXT_CALLERS, issue #1078), and that the Rust synthesis
path pads the audio for Strategy C (issue #694).

Usage:
    python scripts/check_short_text_contract.py            # CI mode
    python scripts/check_short_text_contract.py --verbose  # show all values
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/short-text-contract.toml"
VOICE_PATH = REPO_ROOT / "src/python_run/piper_plus/voice.py"
INFER_ONNX_PATH = REPO_ROOT / "src/python/piper_train/infer_onnx.py"
TIMING_PATH = REPO_ROOT / "src/python_run/piper_plus/timing.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from gate_source import strip_comments_and_docstrings  # noqa: E402

# Python synthesis paths that must call the shared short-text steps
# (issue #1078): (path, [(regex that finds the call, what it does)]). A call
# regex never matches the ``def`` of the same name.
def _call(name: str) -> str:
    return rf"(?<!def )\b{re.escape(name)}\("


PYTHON_SHORT_TEXT_CALLERS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "docker/python-inference/inference.py",
        [
            (_call("prepare_short_text_input"), "Strategy A/B"),
            (_call("trim_short_text_output"), "Strategy A trim / EOS trim"),
        ],
    ),
    (
        "docker/webui/app.py",
        [
            (_call("prepare_short_text_input"), "Strategy A/B"),
            (_call("trim_short_text_output"), "Strategy A trim / EOS trim"),
        ],
    ),
    (
        "src/python_run/piper_plus/api/engine.py",
        [
            (_call("_pad_phoneme_ids"), "Strategy A"),
            (_call("_short_text_noise_scales"), "Strategy B"),
            (_call("_trim_padding_by_durations"), "Strategy A trim"),
            (_call("_rms_trim_range"), "Strategy A RMS trim (#1084)"),
            (_call("_trim_eos_region"), "EOS trim"),
        ],
    ),
    (
        "src/python_run/piper_plus/api/api.py",
        [(_call("is_short_text"), "Strategy C")],
    ),
    (
        # Wyoming has no synthesis of its own: it hands the text to
        # PiperPlus.synthesize, which runs the steps above.
        "src/python/piper_wyoming/__main__.py",
        [(r"\bself\.tts\.synthesize\b", "synthesis through PiperPlus")],
    ),
]


# The default hop of every runtime: (path, regex whose group 1 is the value).
# [trim] default_hop_size (#1084). Each runtime resolves audio.hop_size with
# these constants; a hop default written as a bare 256 elsewhere is caught by
# HOP_LITERAL_RE below.
DEFAULT_HOP_CONSTANTS: list[tuple[str, str]] = [
    (
        "src/python_run/piper_plus/timing.py",
        r"^DEFAULT_HOP_LENGTH\s*:\s*int\s*=\s*(\d+)",
    ),
    ("src/python/piper_train/infer_onnx.py", r"^DEFAULT_HOP_SIZE\s*=\s*(\d+)"),
    (
        "src/rust/piper-core/src/timing.rs",
        r"pub const DEFAULT_HOP_LENGTH: usize = (\d+);",
    ),
    ("src/rust/piper-core/src/engine.rs", r"pub const DEFAULT_HOP_SIZE: u32 = (\d+);"),
    ("src/go/piperplus/timing.go", r"^const DefaultHopLength = (\d+)"),
    (
        "src/csharp/PiperPlus.Core/Inference/ShortTextProcessor.cs",
        r"const int DefaultHopSize = (\d+);",
    ),
    (
        "src/wasm/openjtalk-web/src/short-text.js",
        r"export const DEFAULT_HOP_SIZE = (\d+);",
    ),
    (
        "src/wasm/openjtalk-web/src/timing.js",
        r"export const DEFAULT_HOP_LENGTH = (\d+);",
    ),
    ("src/cpp/hop_size.hpp", r"constexpr int kDefaultHopSize = (\d+);"),
]

# Runtime sources where a hop default must name the constant: an assignment
# or default argument of 256 to a hop-named variable outside the constant
# definitions above fails the gate.
HOP_LITERAL_SCAN: list[tuple[str, tuple[str, ...]]] = [
    ("src/python_run/piper_plus", (".py",)),
    ("docker/python-inference", (".py",)),
    ("docker/webui", (".py",)),
    ("src/rust/piper-core/src", (".rs",)),
    ("src/rust/piper-cli/src", (".rs",)),
    ("src/go/piperplus", (".go",)),
    ("src/go/cmd", (".go",)),
    ("src/csharp/PiperPlus.Core", (".cs",)),
    ("src/csharp/PiperPlus.Cli", (".cs",)),
    ("src/wasm/openjtalk-web/src", (".js",)),
    ("src/wasm/openjtalk-web/bin", (".js",)),
    ("src/cpp", (".cpp", ".hpp", ".h")),
]
HOP_LITERAL_RE = re.compile(
    r"\b(?:hop_?size|hop_?length)\b"
    r"(?:[^=\n;,(){}]*?(?<![=!<>])=(?!=)|\s*:)\s*256\b",
    re.IGNORECASE,
)


def _is_test_path(path: Path) -> bool:
    parts = set(path.parts)
    name = path.name
    return bool(
        parts
        & {"tests", "test", "Tests", "obj", "bin", "target", "node_modules"}
        - ({"bin"} if "openjtalk-web" in parts else set())
        or name.endswith(("_test.go", "Tests.cs"))
        or name.startswith("test_")
    )


def check_default_hop(expected: int) -> list[str]:
    """[trim] default_hop_size against every runtime's constant, and no bare
    256 hop default in the runtime sources (#1084)."""
    errors: list[str] = []
    definitions: set[tuple[str, int]] = set()
    for rel_path, pattern in DEFAULT_HOP_CONSTANTS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            errors.append(f"  {rel_path}: not found (default hop constant)")
            continue
        text = path.read_text(encoding="utf-8")
        m = re.search(pattern, text, flags=re.MULTILINE)
        if m is None:
            errors.append(
                f"  {rel_path}: no match for /{pattern}/ (default hop constant)"
            )
            continue
        if int(m.group(1)) != expected:
            errors.append(
                f"  {rel_path}: default hop {m.group(1)} != contract "
                f"[trim] default_hop_size {expected}"
            )
        definitions.add((rel_path, text.count("\n", 0, m.start()) + 1))

    for rel_dir, suffixes in HOP_LITERAL_SCAN:
        root = REPO_ROOT / rel_dir
        if not root.is_dir():
            errors.append(f"  {rel_dir}: not found (hop literal scan)")
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if _is_test_path(path.relative_to(REPO_ROOT)):
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            code = strip_comments_and_docstrings(
                path.read_text(encoding="utf-8", errors="replace"), path.suffix
            )
            for lineno, line in enumerate(code.splitlines(), start=1):
                if HOP_LITERAL_RE.search(line) and (rel, lineno) not in definitions:
                    errors.append(
                        f"  {rel}:{lineno}: hop default written as 256; use the "
                        "runtime's default hop constant (DEFAULT_HOP_CONSTANTS)"
                    )
    return errors


def _read_constant(path: Path, name: str) -> str | None:
    """Extract a top-level module constant by name via regex (no import).

    Returns the literal as a string, or None if not found. Importing
    voice.py / infer_onnx.py at check-time pulls heavy dependencies
    (torch, onnxruntime), so we read the source directly.
    """
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"^{re.escape(name)}\s*[:=][^=].*?=\s*([^\s#]+)",
        text,
        flags=re.MULTILINE,
    )
    if m is None:
        m = re.search(rf"^{re.escape(name)}\s*=\s*([^\s#]+)", text, flags=re.MULTILINE)
    return m.group(1).rstrip(",") if m else None


def _coerce(literal: str | None) -> int | float | None:
    if literal is None:
        return None
    try:
        return int(literal)
    except ValueError:
        try:
            return float(literal)
        except ValueError:
            return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true", help="Print all checked values")
    args = parser.parse_args()

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    expectations: list[tuple[str, str, str, object]] = [
        # (label, source path, constant name, expected value)
        ("voice.py MIN_PHONEME_IDS", VOICE_PATH, "MIN_PHONEME_IDS", contract["padding"]["min_phoneme_ids"]),
        ("voice.py MIN_BODY_FOR_STRATEGY_A", VOICE_PATH, "MIN_BODY_FOR_STRATEGY_A", contract["padding"]["min_body_for_strategy_a"]),
        ("voice.py SHORT_TEXT_CHARS", VOICE_PATH, "SHORT_TEXT_CHARS", contract["ssml_injection"]["short_text_chars"]),
        ("voice.py SILENCE_PAD_MS", VOICE_PATH, "SILENCE_PAD_MS", contract["ssml_injection"]["silence_pad_ms"]),
        ("voice.py TRIM_THRESHOLD_RMS", VOICE_PATH, "TRIM_THRESHOLD_RMS", contract["trim"]["threshold_rms"]),
        ("voice.py NOISE_SCALE_MIN_RATIO", VOICE_PATH, "NOISE_SCALE_MIN_RATIO", contract["scales"]["noise_scale_min_ratio"]),
        ("voice.py NOISE_W_MIN_RATIO", VOICE_PATH, "NOISE_W_MIN_RATIO", contract["scales"]["noise_w_min_ratio"]),
        ("infer_onnx.py MIN_PHONEME_IDS", INFER_ONNX_PATH, "MIN_PHONEME_IDS", contract["padding"]["min_phoneme_ids"]),
        ("infer_onnx.py MIN_BODY_FOR_STRATEGY_A", INFER_ONNX_PATH, "MIN_BODY_FOR_STRATEGY_A", contract["padding"]["min_body_for_strategy_a"]),
        ("infer_onnx.py TRIM_THRESHOLD_RMS", INFER_ONNX_PATH, "TRIM_THRESHOLD_RMS", contract["trim"]["threshold_rms"]),
        ("infer_onnx.py NOISE_SCALE_MIN_RATIO", INFER_ONNX_PATH, "NOISE_SCALE_MIN_RATIO", contract["scales"]["noise_scale_min_ratio"]),
        ("infer_onnx.py NOISE_W_MIN_RATIO", INFER_ONNX_PATH, "NOISE_W_MIN_RATIO", contract["scales"]["noise_w_min_ratio"]),
        # [trim] min_samples / eos_max_frames / default_hop_size (#1084).
        ("voice.py TRIM_MIN_SAMPLES", VOICE_PATH, "TRIM_MIN_SAMPLES", contract["trim"]["min_samples"]),
        ("infer_onnx.py TRIM_MIN_SAMPLES", INFER_ONNX_PATH, "TRIM_MIN_SAMPLES", contract["trim"]["min_samples"]),
        ("voice.py TRIM_EOS_MAX_FRAMES", VOICE_PATH, "TRIM_EOS_MAX_FRAMES", contract["trim"]["eos_max_frames"]),
        ("infer_onnx.py TRIM_EOS_MAX_FRAMES", INFER_ONNX_PATH, "TRIM_EOS_MAX_FRAMES", contract["trim"]["eos_max_frames"]),
        ("infer_onnx.py DEFAULT_HOP_SIZE", INFER_ONNX_PATH, "DEFAULT_HOP_SIZE", contract["trim"]["default_hop_size"]),
        ("timing.py DEFAULT_HOP_LENGTH", TIMING_PATH, "DEFAULT_HOP_LENGTH", contract["trim"]["default_hop_size"]),
    ]

    errors: list[str] = []

    # Strategy C must be applied to the AUDIO, not by handing SSML text to a
    # phonemizer.
    #
    # `[ssml_injection].silence_pad_ms` is defined as silence "prepended and
    # appended to short text audio". The Rust synthesis path instead called
    # `wrap_short_text_ssml(text)` and passed the resulting string to
    # `phonemize_with_prosody`, which does not parse SSML -- so `<speak>`,
    # `<break` and `time=` were phonemised and SPOKEN (issue #694, visible in
    # `--timing json` as `s p ˈ i ː k` / `b ɹ ˈ e ɪ k` / `t ˈ a ɪ m`). The
    # text wrapper stays available for pipelines that do parse SSML, which is
    # why its mere existence cannot be the check; what matters is that the
    # synthesis path does not use it.
    rust_voice = REPO_ROOT / "src/rust/piper-core/src/voice.rs"
    if not rust_voice.is_file():
        errors.append(f"  rust voice.rs not found at {rust_voice}")
    else:
        source = rust_voice.read_text(encoding="utf-8", errors="replace")
        code = re.sub(r"//[^\n]*", "", source)
        if "wrap_short_text_ssml(" in code:
            errors.append(
                "  rust voice.rs: synthesis path calls wrap_short_text_ssml(); "
                "Strategy C must pad the AUDIO (pad_silence_for_short_text) -- "
                "passing the SSML string to the phonemizer makes the markup "
                "audible (issue #694)"
            )
        if "pad_silence_for_short_text(" not in code:
            errors.append(
                "  rust voice.rs: synthesis path does not call "
                "pad_silence_for_short_text(); short-text silence padding is "
                "not being applied at all"
            )

    # The Python synthesis paths other than PiperVoice must run the same
    # short-text steps (issue #1078): the docker server, the WebUI, the
    # PiperPlus API engine and its Strategy C, and Wyoming, which synthesizes
    # through PiperPlus. Like the Rust check above, this looks for the CALL
    # (not a definition) in the code with comments and docstrings removed, so
    # deleting the call or leaving it in a comment fails the gate.
    for rel_path, calls in PYTHON_SHORT_TEXT_CALLERS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            errors.append(f"  {rel_path}: not found")
            continue
        code = strip_comments_and_docstrings(
            path.read_text(encoding="utf-8", errors="replace"), ".py"
        )
        for pattern, step in calls:
            if re.search(pattern, code) is None:
                errors.append(
                    f"  {rel_path}: no match for /{pattern}/ ({step}); the "
                    "short-text steps of PiperVoice are not applied on this "
                    "path (issue #1078)"
                )
            elif args.verbose:
                print(f"  OK {rel_path}: {step}")

    errors.extend(check_default_hop(contract["trim"]["default_hop_size"]))

    for label, path, name, expected in expectations:
        literal = _read_constant(path, name)
        actual = _coerce(literal)
        if actual is None:
            errors.append(f"  {label}: not found in {path.relative_to(REPO_ROOT)}")
        elif actual != expected:
            errors.append(
                f"  {label}: source={actual!r} (raw={literal!r}) != contract={expected!r}"
            )
        elif args.verbose:
            print(f"  OK {label} = {actual!r}")

    if errors:
        print("ERROR: short-text contract drift detected:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"Update {CONTRACT_PATH.relative_to(REPO_ROOT)} or the Python source so they agree.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: short-text contract ({CONTRACT_PATH.relative_to(REPO_ROOT)}) matches "
        "Python canonical implementations (voice.py, infer_onnx.py)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
