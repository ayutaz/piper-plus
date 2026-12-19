#!/usr/bin/env python3
"""Regenerate the SSML contract JSON fixture used by per-runtime parity tests.

Source of truth: ``docs/spec/ssml-contract.toml``  (canonical text)
                 ``src/python/g2p/piper_plus_g2p/ssml.py``  (canonical Python)
Output:          ``tests/fixtures/ssml/contract.json``

The Rust, Go, C#, C++ and WASM tests load this JSON, compare their own
constants with it, and parse every entry of ``cases`` (SSML input -> expected
segments, produced here by the Python canonical parser). The Python runtime's
fallback parser is tested on the same cases. Using JSON avoids a toml
dependency in five different languages.

The fixture is built by reading the toml AND comparing against the live Python
``SSMLParser`` constants — if the toml drifts from the Python source the script
exits non-zero, before any fixture is written. This makes the toml the
human-edited spec while the Python module remains the runtime canonical.

Usage:
    python scripts/regenerate_ssml_fixture.py            # regenerate
    python scripts/regenerate_ssml_fixture.py --check    # CI mode: drift check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/ssml-contract.toml"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/ssml/contract.json"
SSML_PY_PATH = REPO_ROOT / "src/python/g2p/piper_plus_g2p/ssml.py"


def _load_python_parser() -> Any:
    """Load ``piper_plus_g2p/ssml.py`` as a standalone module.

    The whole ``piper_plus_g2p`` package is not imported (that would require
    all its runtime deps installed); an isolated importlib spec on the single
    .py file is enough for the constants and for ``SSMLParser.parse``.
    """
    mod_name = "_piper_plus_g2p_ssml"
    spec = importlib.util.spec_from_file_location(mod_name, SSML_PY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module spec from {SSML_PY_PATH}")
    module = importlib.util.module_from_spec(spec)
    # `@dataclass` resolves type hints via sys.modules[<__module__>], so the
    # module must be registered before exec_module runs.
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # Don't pollute sys.modules for subsequent calls (e.g. test runs).
        sys.modules.pop(mod_name, None)
    return module


def _load_python_canonical() -> dict[str, Any]:
    """Return the Python ``SSMLParser`` constants and ``_MAX_SSML_SIZE``."""
    module = _load_python_parser()
    parser_cls = module.SSMLParser
    return {
        "BREAK_STRENGTH_MS": dict(parser_cls.BREAK_STRENGTH_MS),
        "RATE_NAMES": dict(parser_cls.RATE_NAMES),
        "RE_SSML_PATTERN": parser_cls._RE_SSML.pattern,
        "RE_SSML_FLAGS_DOTALL": bool(parser_cls._RE_SSML.flags & 16),  # re.DOTALL == 16
        "MAX_SSML_SIZE": int(module._MAX_SSML_SIZE),
    }


# ---------------------------------------------------------------------------
# SSML input -> segment cases (Issue #1091)
# ---------------------------------------------------------------------------
# Each case is (id, ssml). The expected segments are produced by the Python
# canonical ``SSMLParser.parse`` at generation time, never typed by hand.
# Every runtime's tests (Rust / Go / C# / C++ / WASM and the Python runtime
# fallback parser) parse ``ssml`` and compare text, break_ms and rate.
#
# Only inputs on which every runtime agrees go here. An input on which a
# runtime differs goes to DIVERGENT_CASES with the reason, until #1080 decides
# the spec and the runtimes are fixed.

CASES: list[tuple[str, str]] = [
    # Detection
    ("plain_text", "Hello world"),
    ("not_ssml_speakers_tag", "<speakers>Hello</speakers>"),
    ("not_ssml_uppercase_speak", "<SPEAK>Hello</SPEAK>"),
    ("leading_whitespace", "  \n <speak>Hello</speak>"),
    ("speak_with_attributes", '<speak version="1.0">Hello</speak>'),
    (
        "namespaced_speak",
        '<speak xmlns="http://www.w3.org/2001/10/synthesis">Hello</speak>',
    ),
    # Plain <speak> content
    ("speak_text", "<speak>Hello world</speak>"),
    ("speak_text_trimmed", "<speak>\n   Hello world  \n</speak>"),
    ("speak_japanese", "<speak>こんにちは世界</speak>"),
    ("empty_speak", "<speak></speak>"),
    ("whitespace_only_speak", "<speak>   </speak>"),
    # <break time>
    ("break_time_ms", '<speak>Hello<break time="500ms"/>world</speak>'),
    ("break_time_seconds", '<speak>Hello<break time="1s"/>world</speak>'),
    ("break_time_fractional_seconds", '<speak>Hello<break time="1.5s"/>world</speak>'),
    ("break_time_fractional_ms", '<speak>Hello<break time="250.9ms"/>world</speak>'),
    ("break_time_bare_number", '<speak>Hello<break time="300"/>world</speak>'),
    (
        "break_time_uppercase_suffix",
        '<speak>A<break time="300MS"/>B<break time="2S"/>C</speak>',
    ),
    ("break_time_padded", '<speak>Hello<break time=" 200ms "/>world</speak>'),
    ("break_time_zero", '<speak>Hello<break time="0ms"/>world</speak>'),
    ("break_time_unparseable", '<speak>Hello<break time="soon"/>world</speak>'),
    ("break_time_negative", '<speak>Hello<break time="-1s"/>world</speak>'),
    ("break_time_nan", '<speak>Hello<break time="nanms"/>world</speak>'),
    # <break strength>
    ("break_strength_none", '<speak>A<break strength="none"/>B</speak>'),
    ("break_strength_x_weak", '<speak>A<break strength="x-weak"/>B</speak>'),
    ("break_strength_weak", '<speak>A<break strength="weak"/>B</speak>'),
    ("break_strength_medium", '<speak>A<break strength="medium"/>B</speak>'),
    ("break_strength_strong", '<speak>A<break strength="strong"/>B</speak>'),
    ("break_strength_x_strong", '<speak>A<break strength="x-strong"/>B</speak>'),
    ("break_strength_uppercase", '<speak>A<break strength="STRONG"/>B</speak>'),
    ("break_strength_unknown", '<speak>A<break strength="loud"/>B</speak>'),
    ("break_no_attributes", "<speak>A<break/>B</speak>"),
    (
        "break_time_wins_over_strength",
        '<speak>A<break time="50ms" strength="x-strong"/>B</speak>',
    ),
    ("break_only", '<speak><break time="300ms"/></speak>'),
    (
        "consecutive_breaks",
        '<speak>A<break time="100ms"/><break time="200ms"/>B</speak>',
    ),
    ("leading_break", '<speak><break time="100ms"/>Hello</speak>'),
    # <prosody rate>
    ("prosody_x_slow", '<speak><prosody rate="x-slow">Hello</prosody></speak>'),
    ("prosody_slow", '<speak><prosody rate="slow">Hello</prosody></speak>'),
    ("prosody_medium", '<speak><prosody rate="medium">Hello</prosody></speak>'),
    ("prosody_fast", '<speak><prosody rate="fast">Hello</prosody></speak>'),
    ("prosody_x_fast", '<speak><prosody rate="x-fast">Hello</prosody></speak>'),
    ("prosody_uppercase_named", '<speak><prosody rate="SLOW">Hello</prosody></speak>'),
    ("prosody_padded_named", '<speak><prosody rate=" fast ">Hello</prosody></speak>'),
    ("prosody_percent_200", '<speak><prosody rate="200%">Hello</prosody></speak>'),
    ("prosody_percent_50", '<speak><prosody rate="50%">Hello</prosody></speak>'),
    ("prosody_percent_120", '<speak><prosody rate="120%">Hello</prosody></speak>'),
    ("prosody_percent_zero", '<speak><prosody rate="0%">Hello</prosody></speak>'),
    ("prosody_percent_negative", '<speak><prosody rate="-50%">Hello</prosody></speak>'),
    ("prosody_percent_invalid", '<speak><prosody rate="abc%">Hello</prosody></speak>'),
    ("prosody_bare_float", '<speak><prosody rate="1.5">Hello</prosody></speak>'),
    ("prosody_bare_zero", '<speak><prosody rate="0">Hello</prosody></speak>'),
    ("prosody_unrecognized", '<speak><prosody rate="warp">Hello</prosody></speak>'),
    ("prosody_without_rate", '<speak><prosody pitch="high">Hello</prosody></speak>'),
    # Walk semantics
    (
        "tail_inherits_parent_rate",
        '<speak><prosody rate="slow">A<prosody rate="fast">B</prosody>C</prosody>D</speak>',
    ),
    (
        "break_inside_prosody",
        '<speak><prosody rate="slow">A<break time="100ms"/>B</prosody></speak>',
    ),
    ("unknown_tag_keeps_text", "<speak>Hello <emphasis>big</emphasis> world</speak>"),
    (
        "unknown_nested_in_prosody",
        '<speak><prosody rate="fast">A <emphasis>B</emphasis> C</prosody></speak>',
    ),
    ("break_then_tail", '<speak>A<break time="100ms"/> tail text </speak>'),
    (
        "multiple_sentences",
        '<speak>First.<break strength="weak"/>Second!<break time="1s"/>Third?</speak>',
    ),
    # Malformed XML -> stripped plain text
    ("malformed_unclosed", "<speak>Hello <broken>"),
    ("malformed_mismatched", "<speak>Hello <b>world</i></speak>"),
]

# (id, ssml, reason, runtimes): runtimes maps a runtime name to what it
# returns instead of the Python canonical result. Fixed after #1080. An input
# too large to keep in the fixture is given as a SsmlParts.
SsmlParts = dict[str, Any]

DIVERGENT_CASES: list[tuple[str, str | SsmlParts, str, dict[str, str]]] = [
    (
        "speak_entities",
        "<speak>Tom &amp; Jerry &lt;3</speak>",
        "the Rust parser ends a text segment at each XML entity reference, "
        "so one text run becomes several segments",
        {"rust": 'three segments "Tom", "Jerry", "3" (entities dropped)'},
    ),
    (
        "malformed_tags_only",
        "<speak><oops></speak>",
        "malformed XML whose stripped text is empty: Python returns the "
        "original input as the text, WASM returns an empty text",
        {"wasm": 'one segment with text ""'},
    ),
    (
        "break_time_empty",
        '<speak>Hello<break time=""/>world</speak>',
        "an empty time attribute is unparseable (0 ms) in Python, but Go "
        "treats it as absent and uses the default strength",
        {"go": "break_ms 400 (default medium) instead of dropping the break"},
    ),
    (
        "break_time_over_60s",
        '<speak>Hello<break time="120s"/>world</speak>',
        "Rust and C++ clamp one break to 60000 ms; the Python parser has no "
        "per-break ceiling (the Python runtime limits the total of all "
        "breaks to 60 s in process_ssml instead)",
        {
            "cpp": "break_ms 60000",
            "python_runtime_fallback": (
                "SSMLParser.parse matches; process_ssml raises SSMLInputError "
                "(60 s limit on the total of all breaks)"
            ),
            "rust": "break_ms 60000",
        },
    ),
    (
        "input_over_size_limit",
        {"prefix": "<speak>", "repeat": "a", "count": 100_000, "suffix": "</speak>"},
        "only Python (ValueError) and WASM (RangeError) reject an SSML input "
        "over 100000 characters; the other parsers parse it",
        {
            "cpp": "one segment with the text",
            "csharp": "one segment with the text",
            "go": "one segment with the text",
            "python_runtime_fallback": (
                "SSMLParser.parse returns one segment; process_ssml raises "
                "SSMLInputError (limit counted in UTF-8 bytes)"
            ),
            "rust": "one segment with the text",
            "wasm": "RangeError",
        },
    ),
]


def _segments_to_json(segments: list[Any]) -> list[dict[str, Any]]:
    return [
        {"text": str(s.text), "break_ms": int(s.break_ms), "rate": float(s.rate)}
        for s in segments
    ]


def build_cases(module: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse every case with the Python canonical parser."""
    parser = module.SSMLParser
    cases = [
        {"id": case_id, "ssml": ssml, "expected": _segments_to_json(parser.parse(ssml))}
        for case_id, ssml in CASES
    ]
    divergent: list[dict[str, Any]] = []
    for case_id, source, reason, runtimes in DIVERGENT_CASES:
        entry: dict[str, Any] = {"id": case_id}
        if isinstance(source, str):
            ssml = source
            entry["ssml"] = ssml
        else:
            ssml = (
                source["prefix"] + source["repeat"] * source["count"] + source["suffix"]
            )
            entry["ssml_parts"] = source
        try:
            entry["expected"] = _segments_to_json(parser.parse(ssml))
        except ValueError as exc:
            entry["expected_error"] = f"ValueError: {exc}"
        entry["reason"] = reason
        entry["runtimes"] = dict(sorted(runtimes.items()))
        divergent.append(entry)
    ids = [c["id"] for c in cases] + [c["id"] for c in divergent]
    if len(ids) != len(set(ids)):
        raise SystemExit("ERROR: duplicate SSML case id")
    return cases, divergent


def _verify_toml_matches_python(
    contract: dict[str, Any], py: dict[str, Any]
) -> list[str]:
    """Return a list of mismatch messages (empty list = OK)."""
    errors: list[str] = []

    # break_strength.map
    toml_break = {k: int(v) for k, v in contract["break_strength"]["map"].items()}
    if toml_break != py["BREAK_STRENGTH_MS"]:
        errors.append(
            f"break_strength.map drift: toml={toml_break} python={py['BREAK_STRENGTH_MS']}"
        )

    # default + unknown_strength fallback should match python's "medium"
    if (
        int(contract["break_strength"]["default_ms"])
        != py["BREAK_STRENGTH_MS"]["medium"]
    ):
        errors.append(
            f"break_strength.default_ms ({contract['break_strength']['default_ms']}) "
            f"!= python medium ({py['BREAK_STRENGTH_MS']['medium']})"
        )
    if (
        int(contract["break_strength"]["unknown_strength_fallback_ms"])
        != py["BREAK_STRENGTH_MS"]["medium"]
    ):
        errors.append(
            "break_strength.unknown_strength_fallback_ms drift vs python medium"
        )

    # prosody_rate.named_map
    toml_rate = {k: float(v) for k, v in contract["prosody_rate"]["named_map"].items()}
    py_rate = {k: float(v) for k, v in py["RATE_NAMES"].items()}
    if toml_rate != py_rate:
        errors.append(
            f"prosody_rate.named_map drift: toml={toml_rate} python={py_rate}"
        )

    # detection regex
    if contract["detection"]["regex"] != py["RE_SSML_PATTERN"]:
        errors.append(
            f"detection.regex drift: toml={contract['detection']['regex']!r} "
            f"python={py['RE_SSML_PATTERN']!r}"
        )

    # detection flags — python uses re.DOTALL
    if (contract["detection"]["flags"] == "DOTALL") != py["RE_SSML_FLAGS_DOTALL"]:
        errors.append(
            f"detection.flags drift: toml={contract['detection']['flags']!r} "
            f"python DOTALL={py['RE_SSML_FLAGS_DOTALL']}"
        )

    # size_limit
    if int(contract["size_limit"]["python_max_ssml_bytes"]) != py["MAX_SSML_SIZE"]:
        errors.append(
            f"size_limit.python_max_ssml_bytes drift: "
            f"toml={contract['size_limit']['python_max_ssml_bytes']} "
            f"python={py['MAX_SSML_SIZE']}"
        )

    return errors


def build_fixture() -> dict[str, Any]:
    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    py = _load_python_canonical()
    cases, divergent_cases = build_cases(_load_python_parser())

    drift = _verify_toml_matches_python(contract, py)
    if drift:
        msg = (
            "ERROR: toml ↔ Python canonical drift detected before fixture write:\n"
            + "\n".join(f"  - {e}" for e in drift)
        )
        raise SystemExit(msg)

    # Stable, language-neutral projection. Keys are sorted within each table
    # so the JSON is deterministic. Numeric types preserved (int vs float).
    return {
        "schema_version": 1,
        "comment": (
            "SSML contract fixture. Regenerate via "
            "`python scripts/regenerate_ssml_fixture.py`. "
            "Sources: docs/spec/ssml-contract.toml + "
            "src/python/g2p/piper_plus_g2p/ssml.py. "
            "The Rust, Go, C#, C++ and WASM tests compare their constants "
            "with these values and parse every entry of `cases`; the Python "
            "runtime's fallback parser (piper_plus_g2p not importable) does "
            "the same. `expected` comes from the Python canonical parser. "
            "`divergent_cases` lists inputs on which a runtime differs, with "
            "the reason; no runtime test asserts them."
        ),
        "break_strength": {
            "case_insensitive": bool(contract["break_strength"]["case_insensitive"]),
            "default_strength": str(contract["break_strength"]["default_strength"]),
            "default_ms": int(contract["break_strength"]["default_ms"]),
            "unknown_strength_fallback_ms": int(
                contract["break_strength"]["unknown_strength_fallback_ms"]
            ),
            "map": {
                k: int(v) for k, v in sorted(contract["break_strength"]["map"].items())
            },
        },
        "prosody_rate": {
            "default_rate": float(contract["prosody_rate"]["default_rate"]),
            "case_insensitive_named": bool(
                contract["prosody_rate"]["case_insensitive_named"]
            ),
            "named_map": {
                k: float(v)
                for k, v in sorted(contract["prosody_rate"]["named_map"].items())
            },
            "parsing": {
                "percent_formula": str(
                    contract["prosody_rate"]["parsing"]["percent_formula"]
                ),
                "percent_min_exclusive": float(
                    contract["prosody_rate"]["parsing"]["percent_min_exclusive"]
                ),
                "bare_float_min_exclusive": float(
                    contract["prosody_rate"]["parsing"]["bare_float_min_exclusive"]
                ),
                "fallback_rate": float(
                    contract["prosody_rate"]["parsing"]["fallback_rate"]
                ),
            },
        },
        "break_time": {
            "ms_suffix": str(contract["break_time"]["ms_suffix"]),
            "seconds_suffix": str(contract["break_time"]["seconds_suffix"]),
            "bare_number_assumes": str(contract["break_time"]["bare_number_assumes"]),
            "case_insensitive_suffix": bool(
                contract["break_time"]["case_insensitive_suffix"]
            ),
            "unparseable_fallback_ms": int(
                contract["break_time"]["unparseable_fallback_ms"]
            ),
        },
        "detection": {
            "regex": str(contract["detection"]["regex"]),
            "flags": str(contract["detection"]["flags"]),
            "matches_at": str(contract["detection"]["matches_at"]),
            "case_sensitive": bool(contract["detection"]["case_sensitive"]),
        },
        "fallback": {
            "strip_regex": str(contract["fallback"]["strip_regex"]),
            "strip_then_trim": bool(contract["fallback"]["strip_then_trim"]),
            "empty_strip_yields_original_text": bool(
                contract["fallback"]["empty_strip_yields_original_text"]
            ),
        },
        "size_limit": {
            "python_max_ssml_bytes": int(
                contract["size_limit"]["python_max_ssml_bytes"]
            ),
            "python_only": bool(contract["size_limit"]["python_only"]),
            "on_exceed": str(contract["size_limit"]["on_exceed"]),
        },
        "segment_defaults": {
            "text": str(contract["segment_defaults"]["text"]),
            "break_ms": int(contract["segment_defaults"]["break_ms"]),
            "rate": float(contract["segment_defaults"]["rate"]),
        },
        "walk_semantics": {
            "tail_inherits_parent_rate": bool(
                contract["walk_semantics"]["tail_inherits_parent_rate"]
            ),
            "merge_drops_empty_zero_break": bool(
                contract["walk_semantics"]["merge_drops_empty_zero_break"]
            ),
            "empty_result_replacement": str(
                contract["walk_semantics"]["empty_result_replacement"]
            ),
            "strip_xml_namespace_for_tag_match": bool(
                contract["walk_semantics"]["strip_xml_namespace_for_tag_match"]
            ),
        },
        "cases": cases,
        "divergent_cases": divergent_cases,
    }


def _serialize(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="CI mode: verify that the in-tree fixture is up-to-date with the toml",
    )
    args = parser.parse_args()

    fixture = build_fixture()
    serialized = _serialize(fixture)
    rel = FIXTURE_PATH.relative_to(REPO_ROOT)

    if args.check:
        if not FIXTURE_PATH.exists():
            print(
                f"ERROR: {rel} does not exist. "
                f"Run `python scripts/regenerate_ssml_fixture.py`.",
                file=sys.stderr,
            )
            return 1
        existing = FIXTURE_PATH.read_text(encoding="utf-8")
        if existing != serialized:
            print(
                f"ERROR: {rel} is out of sync with "
                f"{CONTRACT_PATH.relative_to(REPO_ROOT)}.",
                file=sys.stderr,
            )
            print(
                "Run `python scripts/regenerate_ssml_fixture.py` to regenerate.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {rel} is up-to-date.")
        return 0

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(serialized, encoding="utf-8")
    print(f"Wrote {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
