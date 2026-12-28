#!/usr/bin/env python3
"""Three-way drift check for the SSML subset contract.

Verifies byte-for-byte agreement across the three sources of truth:
    1. ``docs/spec/ssml-contract.toml``                        — human-edited spec
    2. ``src/python/g2p/piper_plus_g2p/ssml.py``               — Python canonical
    3. ``tests/fixtures/ssml/contract.json``                   — JSON fixture
                                                                consumed by
                                                                every runtime's
                                                                tests

If any of the three drifts from the others, this script exits non-zero. The
JSON fixture is checked via ``regenerate_ssml_fixture.py --check`` (which
also performs an internal toml ↔ Python comparison before writing); this
script duplicates the toml ↔ Python comparison so a missing/stale fixture
does not mask a Python ↔ toml drift.

It also checks that the fixture carries ``cases`` (SSML input -> segments),
``size_cases`` and ``envelope_cases`` and no ``divergent_cases`` (#1091,
#1080), that the test of each runtime in ``RUNTIME_FIXTURE_READERS`` opens
the fixture and reads ``cases``, ``size_cases`` and the ceilings / defaults,
and that the test of each runtime in ``ENVELOPE_FIXTURE_READERS`` reads
``envelope_cases``. A runtime whose test stops reading one of them fails.

Usage:
    python scripts/check_ssml_contract.py            # CI mode
    python scripts/check_ssml_contract.py --verbose  # show all checked values
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/ssml-contract.toml"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/ssml/contract.json"
SSML_PY_PATH = REPO_ROOT / "src/python/g2p/piper_plus_g2p/ssml.py"
SSML_WASM_PATH = REPO_ROOT / "src/wasm/g2p/src/ssml.js"
REGEN_SCRIPT = REPO_ROOT / "scripts/regenerate_ssml_fixture.py"

# The test of each runtime that parses every entry of the fixture's ``cases``
# and ``size_cases`` and compares its ceilings and defaults with the fixture
# (Issue #1091, #1080). Renaming one of these files, or a test that stops
# opening the fixture or stops reading one of PARSER_READER_KEYS, fails this
# gate.
RUNTIME_FIXTURE_READERS: dict[str, Path] = {
    "python_g2p": REPO_ROOT / "src/python/g2p/tests/test_ssml_contract_fixture.py",
    "python_runtime": REPO_ROOT / "src/python_run/tests/test_ssml_parser_runtime.py",
    "rust": REPO_ROOT / "src/rust/piper-plus-g2p/tests/ssml_contract.rs",
    "go": REPO_ROOT / "src/go/piperplus/ssml/contract_fixture_test.go",
    "csharp": REPO_ROOT
    / "src/csharp/PiperPlus.Core.Tests/Ssml/SsmlContractFixtureTests.cs",
    "cpp": REPO_ROOT / "src/cpp/tests/test_ssml.cpp",
    "wasm": REPO_ROOT / "src/wasm/g2p/test/test-ssml.js",
}
PARSER_READER_KEYS: tuple[str, ...] = (
    "cases",
    "xml_cases",
    "size_cases",
    "max_ms",
    "max_rate",
    "max_code_points",
    "code_points",
    "segment_defaults",
    "walk_semantics",
)

# The test of each runtime that runs the fixture's ``envelope_cases`` through
# its sentence splitter (the SSML envelope rule, #1080).
ENVELOPE_FIXTURE_READERS: dict[str, Path] = {
    "python_g2p": REPO_ROOT / "src/python/g2p/tests/test_ssml_contract_fixture.py",
    "python_runtime": REPO_ROOT / "src/python_run/tests/test_ssml_envelope_contract.py",
    "rust": REPO_ROOT / "src/rust/piper-core/tests/test_ssml_envelope_contract.rs",
    "go": REPO_ROOT / "src/go/piperplus/ssml_envelope_contract_test.go",
    "csharp": REPO_ROOT
    / "src/csharp/PiperPlus.Core.Tests/Ssml/SsmlEnvelopeContractTests.cs",
    "cpp": REPO_ROOT / "src/cpp/tests/test_ssml.cpp",
    "openjtalk_web": REPO_ROOT
    / "src/wasm/openjtalk-web/test/js/test-piper-plus-ssml.js",
    "docker_inference": REPO_ROOT / "docker/python-inference/test_openai_api.py",
}
# The WebUI (docker/webui/app.py) has no envelope reader: it splits plain
# text into sentences (#1503) but synthesizes an SSML document whole through
# the SSML path (a synthesis reader below) and skips SSML in the short-text
# check (tests/fixtures/short_text/contract.json in docker/webui/test_app.py).
ENVELOPE_READER_KEYS: tuple[str, ...] = ("envelope_cases",)

# The test of each runtime that runs the fixture's ``synthesis_cases`` through
# its SSML synthesis function with a fake model (#1080).
SYNTHESIS_FIXTURE_READERS: dict[str, Path] = {
    "python_runtime": REPO_ROOT
    / "src/python_run/tests/test_ssml_synthesis_contract.py",
    # The public PiperPlus API (api.py / engine.py, used by Wyoming) is a
    # second Python entry point with its own synthesis loop.
    "python_piper_plus_api": REPO_ROOT
    / "src/python_run/tests/test_piper_plus_api_ssml.py",
    "rust": REPO_ROOT / "src/rust/piper-core/tests/test_ssml_synthesis_contract.rs",
    "go": REPO_ROOT / "src/go/piperplus/ssml_synthesis_contract_test.go",
    "csharp": REPO_ROOT / "src/csharp/PiperPlus.Core.Tests/SsmlSynthesizerTests.cs",
    "cpp": REPO_ROOT / "src/cpp/tests/test_ssml_synth.cpp",
    "openjtalk_web": REPO_ROOT
    / "src/wasm/openjtalk-web/test/js/test-piper-plus-ssml.js",
    # The Docker images synthesize with piper_train, not PiperVoice, so their
    # SSML paths are separate entry points too.
    "docker_inference": REPO_ROOT / "docker/python-inference/test_openai_api.py",
    "docker_webui": REPO_ROOT / "docker/webui/test_app.py",
    # The Hugging Face Space (main and zero-shot tabs) synthesizes with the
    # ONNX session directly; it is not a RUNTIME_PATHS runtime.
    "hf_space": REPO_ROOT / "huggingface-space/tests/test_ssml_synthesis.py",
}
SYNTHESIS_READER_KEYS: tuple[str, ...] = ("synthesis_cases",)

# The test of each runtime that runs the fixture's
# ``plain_sentence_silence_cases`` through the function of its plain-text path
# that adds the sentence silence (#1080). Rust adds it only in the CLI, whose
# functions are private to the binary, so the reader is its inline test.
PLAIN_SILENCE_FIXTURE_READERS: dict[str, Path] = {
    "python_runtime": REPO_ROOT
    / "src/python_run/tests/test_ssml_synthesis_contract.py",
    "rust": REPO_ROOT / "src/rust/piper-cli/src/main.rs",
    "go": REPO_ROOT / "src/go/piperplus/ssml_synthesis_contract_test.go",
    "csharp": REPO_ROOT / "src/csharp/PiperPlus.Core.Tests/SsmlSynthesizerTests.cs",
    "cpp": REPO_ROOT / "src/cpp/tests/test_ssml_synth.cpp",
    "openjtalk_web": REPO_ROOT
    / "src/wasm/openjtalk-web/test/js/test-piper-plus-ssml.js",
}
PLAIN_SILENCE_READER_KEYS: tuple[str, ...] = ("plain_sentence_silence_cases",)


def _reads_key(src: str, key: str) -> bool:
    """A test reads ``key`` as a quoted key or as ``.key`` (JS)."""
    return (
        re.search(rf"""["']{re.escape(key)}["']|\.{re.escape(key)}\b""", src)
        is not None
    )


MIN_CASES = 20


def _load_python_canonical() -> dict[str, Any]:
    """Load the Python ``SSMLParser`` and ``_MAX_SSML_SIZE`` directly from the
    .py file so this checker has no third-party dependency.
    """
    mod_name = "_piper_plus_g2p_ssml_check"
    spec = importlib.util.spec_from_file_location(mod_name, SSML_PY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module spec from {SSML_PY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
    parser_cls = module.SSMLParser
    return {
        "BREAK_STRENGTH_MS": dict(parser_cls.BREAK_STRENGTH_MS),
        "RATE_NAMES": dict(parser_cls.RATE_NAMES),
        "RE_SSML_PATTERN": parser_cls._RE_SSML.pattern,
        "RE_SSML_FLAGS_DOTALL": bool(parser_cls._RE_SSML.flags & re.DOTALL),
        "MAX_SSML_SIZE": int(module._MAX_SSML_SIZE),
        "MAX_BREAK_MS": int(module.MAX_BREAK_MS),
        "MAX_RATE": float(module.MAX_RATE),
        "UNICODE_WHITE_SPACE": [ord(c) for c in module.UNICODE_WHITE_SPACE],
        "NUMBER_GRAMMAR": "^" + module._RE_NUMBER.pattern + "$",
    }


def _load_wasm_canonical() -> dict[str, Any]:
    """Extract SSML constants from `src/wasm/g2p/src/ssml.js` via regex.

    Why parse JS with regex instead of evaluating it? The CI runners that
    invoke this script have Python but not necessarily Node; the JS file
    only uses literal-only constants (`Object.freeze({...})` with string
    keys and numeric values) so regex extraction is safe and avoids adding
    a `node` dependency to the contract gate.
    """
    src = SSML_WASM_PATH.read_text(encoding="utf-8")

    def _parse_frozen_object(name: str, value_kind: str) -> dict[str, Any]:
        # name = "BREAK_STRENGTH_MS" → matches:
        #   const BREAK_STRENGTH_MS = Object.freeze({  ...  });
        block = re.search(
            rf"const\s+{name}\s*=\s*Object\.freeze\s*\(\s*\{{([^}}]*)\}}\s*\)\s*;",
            src,
            flags=re.DOTALL,
        )
        if not block:
            raise RuntimeError(f"could not locate {name} in {SSML_WASM_PATH}")
        body = block.group(1)
        out: dict[str, Any] = {}
        # Each line: optional-quoted key : value,
        for entry in re.finditer(r"""['"]?([\w-]+)['"]?\s*:\s*([-\d.]+)""", body):
            key, raw = entry.group(1), entry.group(2)
            out[key] = int(raw) if value_kind == "int" else float(raw)
        return out

    max_size_m = re.search(r"const\s+MAX_SSML_SIZE\s*=\s*([\d_]+)\s*;", src)
    if not max_size_m:
        raise RuntimeError(f"could not locate MAX_SSML_SIZE in {SSML_WASM_PATH}")
    max_size = int(max_size_m.group(1).replace("_", ""))

    # RE_SSML regex literal: `/^\s*<speak[\s>]/s` → pattern + flags.
    re_m = re.search(r"const\s+RE_SSML\s*=\s*/(.+?)/([a-z]*)\s*;", src)
    if not re_m:
        raise RuntimeError(f"could not locate RE_SSML in {SSML_WASM_PATH}")
    regex_pattern, regex_flags = re_m.group(1), re_m.group(2)

    return {
        "BREAK_STRENGTH_MS": _parse_frozen_object("BREAK_STRENGTH_MS", "int"),
        "RATE_NAMES": _parse_frozen_object("RATE_NAMES", "float"),
        "RE_SSML_PATTERN": regex_pattern,
        "RE_SSML_FLAGS_DOTALL": "s" in regex_flags,
        "MAX_SSML_SIZE": max_size,
    }


def _check_python_vs_wasm(
    py: dict[str, Any], wasm: dict[str, Any], verbose: bool
) -> list[str]:
    """Verify the WASM SSML parser carries the same constants as Python.

    The existing ssml-parity workflow gates Python / toml / JSON fixture
    triples per-runtime, but the npm `@piper-plus/g2p` package's SSML.js
    was previously not gated. Browser callers could silently see different
    `<break strength>` durations or `<prosody rate>` multipliers.
    """
    errors: list[str] = []

    def cmp(label: str, py_val: Any, wasm_val: Any) -> None:
        if py_val == wasm_val:
            if verbose:
                print(f"  OK python ↔ wasm {label} = {py_val!r}")
        else:
            errors.append(f"python ↔ wasm {label}: python={py_val!r} wasm={wasm_val!r}")

    cmp("BREAK_STRENGTH_MS", py["BREAK_STRENGTH_MS"], wasm["BREAK_STRENGTH_MS"])
    cmp(
        "RATE_NAMES",
        {k: float(v) for k, v in py["RATE_NAMES"].items()},
        {k: float(v) for k, v in wasm["RATE_NAMES"].items()},
    )
    cmp("MAX_SSML_SIZE", int(py["MAX_SSML_SIZE"]), int(wasm["MAX_SSML_SIZE"]))
    cmp(
        "RE_SSML pattern",
        py["RE_SSML_PATTERN"],
        wasm["RE_SSML_PATTERN"],
    )
    cmp(
        "RE_SSML DOTALL flag",
        py["RE_SSML_FLAGS_DOTALL"],
        wasm["RE_SSML_FLAGS_DOTALL"],
    )
    return errors


def _check_toml_vs_python(
    contract: dict[str, Any],
    py: dict[str, Any],
    verbose: bool,
) -> list[str]:
    errors: list[str] = []

    def cmp(label: str, toml_val: Any, py_val: Any) -> None:
        if toml_val == py_val:
            if verbose:
                print(f"  OK toml ↔ python {label} = {toml_val!r}")
        else:
            errors.append(f"toml ↔ python {label}: toml={toml_val!r} python={py_val!r}")

    cmp(
        "break_strength.map",
        {k: int(v) for k, v in contract["break_strength"]["map"].items()},
        py["BREAK_STRENGTH_MS"],
    )
    cmp(
        "break_strength.default_ms",
        int(contract["break_strength"]["default_ms"]),
        int(py["BREAK_STRENGTH_MS"]["medium"]),
    )
    cmp(
        "break_strength.unknown_strength_fallback_ms",
        int(contract["break_strength"]["unknown_strength_fallback_ms"]),
        int(py["BREAK_STRENGTH_MS"]["medium"]),
    )
    cmp(
        "prosody_rate.named_map",
        {k: float(v) for k, v in contract["prosody_rate"]["named_map"].items()},
        {k: float(v) for k, v in py["RATE_NAMES"].items()},
    )
    cmp(
        "detection.regex",
        str(contract["detection"]["regex"]),
        py["RE_SSML_PATTERN"],
    )
    cmp(
        "detection.flags=DOTALL",
        contract["detection"]["flags"] == "DOTALL",
        py["RE_SSML_FLAGS_DOTALL"],
    )
    cmp(
        "size_limit.max_code_points",
        int(contract["size_limit"]["max_code_points"]),
        py["MAX_SSML_SIZE"],
    )
    cmp("break_time.max_ms", int(contract["break_time"]["max_ms"]), py["MAX_BREAK_MS"])
    cmp(
        "prosody_rate.max_rate",
        float(contract["prosody_rate"]["max_rate"]),
        py["MAX_RATE"],
    )
    cmp(
        "whitespace.code_points",
        [int(c) for c in contract["whitespace"]["code_points"]],
        py["UNICODE_WHITE_SPACE"],
    )
    cmp("number.grammar", str(contract["number"]["grammar"]), py["NUMBER_GRAMMAR"])

    return errors


def _check_fixture_vs_toml(
    contract: dict[str, Any],
    fixture: dict[str, Any],
    verbose: bool,
) -> list[str]:
    """Spot-check that fixture values are consistent with the toml.

    The byte-for-byte fixture verification is delegated to
    ``regenerate_ssml_fixture.py --check``; here we only assert a few
    cross-references so that a fixture-only edit is also caught when this
    checker runs without the regenerate script.
    """
    errors: list[str] = []

    def cmp(label: str, toml_val: Any, fix_val: Any) -> None:
        if toml_val == fix_val:
            if verbose:
                print(f"  OK toml ↔ fixture {label} = {toml_val!r}")
        else:
            errors.append(
                f"toml ↔ fixture {label}: toml={toml_val!r} fixture={fix_val!r}"
            )

    cmp(
        "break_strength.map",
        {k: int(v) for k, v in contract["break_strength"]["map"].items()},
        {k: int(v) for k, v in fixture["break_strength"]["map"].items()},
    )
    cmp(
        "prosody_rate.named_map",
        {k: float(v) for k, v in contract["prosody_rate"]["named_map"].items()},
        {k: float(v) for k, v in fixture["prosody_rate"]["named_map"].items()},
    )
    cmp(
        "detection.regex",
        str(contract["detection"]["regex"]),
        str(fixture["detection"]["regex"]),
    )
    cmp(
        "size_limit.max_code_points",
        int(contract["size_limit"]["max_code_points"]),
        int(fixture["size_limit"]["max_code_points"]),
    )
    cmp(
        "break_time.max_ms",
        int(contract["break_time"]["max_ms"]),
        int(fixture["break_time"]["max_ms"]),
    )
    cmp(
        "prosody_rate.max_rate",
        float(contract["prosody_rate"]["max_rate"]),
        float(fixture["prosody_rate"]["max_rate"]),
    )
    cmp(
        "whitespace.code_points",
        [int(c) for c in contract["whitespace"]["code_points"]],
        [int(c) for c in fixture["whitespace"]["code_points"]],
    )
    cmp(
        "schema_version",
        2,
        int(fixture["schema_version"]),
    )

    return errors


def _check_fixture_byte_for_byte(verbose: bool) -> list[str]:
    """Delegate the byte-for-byte fixture check to the regenerate script."""
    proc = subprocess.run(
        [sys.executable, str(REGEN_SCRIPT), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        if verbose:
            print(f"  OK fixture byte-for-byte: {proc.stdout.strip()}")
        return []
    return [
        "fixture byte-for-byte: regenerate_ssml_fixture.py --check failed:\n"
        + (proc.stdout or "")
        + (proc.stderr or "")
    ]


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return f"<outside-repository>/{path.name}"


def _check_readers(
    readers: dict[str, Path], keys: tuple[str, ...], what: str
) -> list[str]:
    errors: list[str] = []
    for runtime, path in readers.items():
        if not path.exists():
            errors.append(f"{runtime}: SSML {what} test missing: {_display(path)}")
            continue
        src = path.read_text(encoding="utf-8")
        if "contract.json" not in src or "ssml" not in src:
            errors.append(
                f"{runtime}: {_display(path)} does not open "
                "tests/fixtures/ssml/contract.json"
            )
            continue
        missing = [key for key in keys if not _reads_key(src, key)]
        if missing:
            errors.append(
                f"{runtime}: {_display(path)} does not read the fixture's "
                + ", ".join(missing)
            )
    return errors


def check_runtime_fixture_readers() -> list[str]:
    """Return errors for runtime tests that do not read the fixture."""
    return (
        _check_readers(RUNTIME_FIXTURE_READERS, PARSER_READER_KEYS, "fixture")
        + _check_readers(ENVELOPE_FIXTURE_READERS, ENVELOPE_READER_KEYS, "envelope")
        + _check_readers(SYNTHESIS_FIXTURE_READERS, SYNTHESIS_READER_KEYS, "synthesis")
        + _check_readers(
            PLAIN_SILENCE_FIXTURE_READERS,
            PLAIN_SILENCE_READER_KEYS,
            "plain sentence silence",
        )
    )


def _check_fixture_cases(fixture: dict[str, Any]) -> list[str]:
    """The fixture must carry enough cases of each kind, and no divergence."""
    cases = fixture.get("cases")
    if not isinstance(cases, list) or len(cases) < MIN_CASES:
        count = len(cases) if isinstance(cases, list) else 0
        return [f"fixture cases: expected at least {MIN_CASES}, found {count}"]
    errors: list[str] = []
    for case in cases:
        if not case.get("expected"):
            errors.append(f"fixture cases: {case.get('id')!r} has no expected segments")
    size_cases = fixture.get("size_cases") or []
    if {bool(c.get("error")) for c in size_cases} != {True, False}:
        errors.append("fixture size_cases: need inputs both over and within the limit")
    if len(fixture.get("synthesis_cases") or []) < 5:
        errors.append("fixture synthesis_cases: expected at least 5")
    if len(fixture.get("plain_sentence_silence_cases") or []) < 5:
        errors.append("fixture plain_sentence_silence_cases: expected at least 5")
    envelope_cases = fixture.get("envelope_cases") or []
    if {bool(c.get("whole_unit")) for c in envelope_cases} != {True, False}:
        errors.append(
            "fixture envelope_cases: need inputs both kept whole and not kept whole"
        )
    if fixture.get("divergent_cases"):
        errors.append(
            "fixture divergent_cases: every runtime must agree on every case "
            "(#1080); fix the runtime instead of listing a divergence"
        )
    return errors


def check_required_runtime_files() -> list[str]:
    """Return errors for runtime sources required by the three-way gate."""
    if SSML_WASM_PATH.exists():
        return []
    try:
        display_path = str(SSML_WASM_PATH.relative_to(REPO_ROOT))
    except ValueError:
        # Tests and callers may point the constant at an external checkout or
        # temporary path. Keep the check fail-closed without allowing the
        # diagnostic itself to raise while formatting that path.
        display_path = f"<outside-repository>/{SSML_WASM_PATH.name}"
    return [f"required SSML runtime file missing: {display_path}"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print all checked values"
    )
    args = parser.parse_args()

    if not CONTRACT_PATH.exists():
        print(f"ERROR: missing {CONTRACT_PATH.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    if not SSML_PY_PATH.exists():
        print(f"ERROR: missing {SSML_PY_PATH.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    if not FIXTURE_PATH.exists():
        print(
            f"ERROR: missing {FIXTURE_PATH.relative_to(REPO_ROOT)}. "
            f"Run `python scripts/regenerate_ssml_fixture.py`.",
            file=sys.stderr,
        )
        return 1

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    py = _load_python_canonical()

    all_errors: list[str] = []
    all_errors.extend(_check_toml_vs_python(contract, py, args.verbose))
    all_errors.extend(_check_fixture_vs_toml(contract, fixture, args.verbose))
    all_errors.extend(_check_fixture_byte_for_byte(args.verbose))
    all_errors.extend(_check_fixture_cases(fixture))
    all_errors.extend(check_runtime_fixture_readers())

    required_file_errors = check_required_runtime_files()
    all_errors.extend(required_file_errors)
    if not required_file_errors:
        wasm = _load_wasm_canonical()
        all_errors.extend(_check_python_vs_wasm(py, wasm, args.verbose))

    if all_errors:
        print("ERROR: SSML contract drift detected:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        print(
            f"\nUpdate {CONTRACT_PATH.relative_to(REPO_ROOT)}, "
            f"{SSML_PY_PATH.relative_to(REPO_ROOT)}, or rerun "
            f"`python scripts/regenerate_ssml_fixture.py` so all three agree.",
            file=sys.stderr,
        )
        return 1

    print(
        "OK: SSML contract toml ↔ Python canonical (ssml.py) ↔ JSON fixture "
        "(tests/fixtures/ssml/contract.json) all agree; "
        f"{len(fixture['cases'])} cases and {len(fixture['size_cases'])} size "
        f"cases are read by {', '.join(RUNTIME_FIXTURE_READERS)}; "
        f"{len(fixture['envelope_cases'])} envelope cases by "
        f"{', '.join(ENVELOPE_FIXTURE_READERS)}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
