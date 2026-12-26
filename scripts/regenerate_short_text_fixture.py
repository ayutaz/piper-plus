#!/usr/bin/env python3
"""Regenerate the short-text contract JSON fixture used by per-runtime parity tests.

Source of truth: ``docs/spec/short-text-contract.toml`` (constants),
                 ``IS_SHORT_CASES`` below (Strategy C decision cases, #1092) and
                 ``STREAM_CASES`` below (Strategy C of a multi-sentence input,
                 #1421; sentences from the Python runtime's ``split_sentences``)
Output:          ``tests/fixtures/short_text/contract.json``

Each non-Python runtime (Rust, Go, C++, C#, WASM/JS) loads this JSON in its
test suite and asserts its own constants match. Using JSON avoids a toml
dependency in five different languages.

Usage:
    python scripts/regenerate_short_text_fixture.py            # regenerate
    python scripts/regenerate_short_text_fixture.py --check    # CI mode: drift check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/short-text-contract.toml"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/short_text/contract.json"


# Strategy C decision cases (#1092): text -> is it "short plain text"?
#
# Rule shared by every runtime with Strategy C (Python runtime, Rust, Go, C#):
#   * SSML when the text matches ``^\s*<speak[\s>]`` (case-sensitive; ``\s``
#     is Unicode whitespace, so U+3000 counts) -> never short.
#   * Otherwise short iff the count of non-whitespace Unicode code points is
#     <= ``short_text_chars`` (not UTF-16 units, not graphemes, no NFC).
# Empty and whitespace-only input is short (0 <= short_text_chars), with no
# special case, as in the canonical Python runtime (#1084 item 6). The
# padding is a no-op on empty audio, so this only fixes the decision.
# C++ and WASM/JS do not implement Strategy C (N/A in the contract); their
# tests check the SSML half of the rule against their SSML detection.
IS_SHORT_CASES: list[dict] = [
    {"name": "ascii_short", "text": "hello", "is_short": True},
    {"name": "kana_9", "text": "あいうえおかきくけ", "is_short": True},
    {"name": "kana_10_threshold", "text": "あいうえおかきくけこ", "is_short": True},
    {"name": "kana_11", "text": "あいうえおかきくけこさ", "is_short": False},
    {"name": "ascii_space_not_counted_10", "text": "hello world", "is_short": True},
    {"name": "ascii_space_not_counted_11", "text": "hello world!", "is_short": False},
    {"name": "surrounding_whitespace", "text": " \t hello \n ", "is_short": True},
    {"name": "empty", "text": "", "is_short": True},
    {"name": "whitespace_only", "text": " \t\n ", "is_short": True},
    {"name": "ideographic_space_only", "text": "\u3000\u3000", "is_short": True},
    {"name": "surrogate_pair_10", "text": "\U00020bb7" * 10, "is_short": True},
    {"name": "surrogate_pair_11", "text": "\U00020bb7" * 11, "is_short": False},
    {"name": "emoji_10", "text": "\U0001f600" * 10, "is_short": True},
    {"name": "emoji_11", "text": "\U0001f600" * 11, "is_short": False},
    {
        "name": "emoji_zwj_counts_code_points_10",
        "text": "\U0001f468\u200d\U0001f469\u200d\U0001f467" + "あいうえお",
        "is_short": True,
    },
    {
        "name": "emoji_zwj_counts_code_points_11",
        "text": "\U0001f468\u200d\U0001f469\u200d\U0001f467" + "あいうえおか",
        "is_short": False,
    },
    {"name": "combining_mark_10", "text": "か\u3099" * 5, "is_short": True},
    {"name": "combining_mark_11", "text": "か\u3099" * 5 + "あ", "is_short": False},
    {"name": "precomposed_10", "text": "が" * 10, "is_short": True},
    {
        "name": "ideographic_space_not_counted_10",
        "text": "あいうえお\u3000かきくけこ",
        "is_short": True,
    },
    {
        "name": "ideographic_space_not_counted_11",
        "text": "あいうえお\u3000かきくけこさ",
        "is_short": False,
    },
    {
        "name": "nbsp_not_counted",
        "text": "あいうえお\u00a0かきくけこ",
        "is_short": True,
    },
    {"name": "ssml_speak", "text": "<speak>hi", "is_short": False},
    {"name": "ssml_speak_closed", "text": "<speak>hi</speak>", "is_short": False},
    {"name": "ssml_speak_space_attr", "text": "<speak >hi", "is_short": False},
    {"name": "ssml_leading_space", "text": "  <speak>hi", "is_short": False},
    {"name": "ssml_leading_newline", "text": "\n<speak>hi", "is_short": False},
    {
        "name": "ssml_leading_ideographic_space",
        "text": "\u3000<speak>hi",
        "is_short": False,
    },
    {"name": "ssml_speak_tab", "text": "<speak\t>hi", "is_short": False},
    {"name": "ssml_speak_newline", "text": "<speak\n>hi", "is_short": False},
    {
        "name": "ssml_speak_ideographic_space",
        "text": "<speak\u3000>hi",
        "is_short": False,
    },
    {"name": "uppercase_speak_is_plain", "text": "<SPEAK>hi", "is_short": True},
    {"name": "mixed_case_speak_is_plain", "text": "<Speak>hi", "is_short": True},
    {"name": "bare_speak_is_plain", "text": "<speak", "is_short": True},
    {"name": "speaker_tag_is_plain", "text": "<speaker>", "is_short": True},
    {"name": "speak_not_at_start_is_plain", "text": "x<speak>hi", "is_short": True},
]


# Strategy C of a multi-sentence input (#1421). The decision is made once on
# the whole input text and applies to every sentence chunk of it, as the
# canonical PiperVoice.synthesize_stream_raw and PiperPlus.synthesize_stream
# do: a short sentence inside a longer input gets no padding, and the position
# of a sentence in the input does not change its chunk. Strategy A / B stay
# per sentence (they read the phoneme IDs of one inference).
#
# ``sentences`` comes from the Python runtime's split_sentences and
# ``sentence_is_short`` / ``strategy_c`` from the rule above, so nothing here
# is copied from a runtime's output. A runtime test streams ``text`` and
# checks that every chunk has the Strategy C padding iff ``strategy_c``.
STREAM_CASES: list[dict] = [
    {"name": "short_sentence_second", "text": "Hello world. How are you?"},
    {"name": "short_sentence_first", "text": "How are you? Hello world."},
    {"name": "short_sentence_alone", "text": "How are you?"},
    {"name": "long_sentence_alone", "text": "Hello world, how are you today?"},
    {"name": "short_input_two_sentences", "text": "Hi. Yes."},
    {"name": "short_input_threshold_10", "text": "Hello. Bye."},
    {"name": "long_input_threshold_11", "text": "Hello. Byes."},
    {"name": "short_input_surrounding_space", "text": "  Hi.  Yes.  "},
    {"name": "ja_short_sentence_second", "text": "今日はいい天気ですね。はい。"},
    {"name": "ja_short_input_two_sentences", "text": "こんにちは。はい。"},
]


_SSML_PREFIX = re.compile(r"^\s*<speak[\s>]")


def reference_is_short(text: str, short_text_chars: int) -> bool:
    """Reference Strategy C decision that every ``is_short_cases`` row must obey."""
    if _SSML_PREFIX.match(text):
        return False
    return sum(1 for c in text if not c.isspace()) <= short_text_chars


def _load_split_sentences():
    """``split_sentences`` of the Python runtime (the canonical splitter).

    Loaded from its file, not through the ``piper_plus`` package, so the
    generator needs none of the runtime's dependencies.
    """
    path = REPO_ROOT / "src/python_run/piper_plus/text_splitter.py"
    spec = importlib.util.spec_from_file_location("_piper_plus_text_splitter", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.split_sentences


def build_stream_cases(short_text_chars: int) -> list[dict]:
    names = [case["name"] for case in STREAM_CASES]
    if len(names) != len(set(names)):
        raise SystemExit("ERROR: STREAM_CASES has duplicate names")
    split_sentences = _load_split_sentences()
    cases = []
    for case in STREAM_CASES:
        sentences = split_sentences(case["text"])
        if len(sentences) == 0:
            raise SystemExit(f"ERROR: STREAM_CASES[{case['name']!r}] has no sentence")
        cases.append(
            {
                "name": case["name"],
                "text": case["text"],
                "sentences": sentences,
                "sentence_is_short": [
                    reference_is_short(s, short_text_chars) for s in sentences
                ],
                "strategy_c": reference_is_short(case["text"], short_text_chars),
            }
        )
    return cases


def build_fixture() -> dict:
    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    short_text_chars = contract["ssml_injection"]["short_text_chars"]
    scope = contract["ssml_injection"].get("decision_scope")
    if scope != "input":
        raise SystemExit(
            f"ERROR: [ssml_injection].decision_scope is {scope!r}; "
            "STREAM_CASES are built for 'input' (#1421)"
        )
    names = [case["name"] for case in IS_SHORT_CASES]
    if len(names) != len(set(names)):
        raise SystemExit("ERROR: IS_SHORT_CASES has duplicate names")
    for case in IS_SHORT_CASES:
        if reference_is_short(case["text"], short_text_chars) != case["is_short"]:
            raise SystemExit(
                f"ERROR: IS_SHORT_CASES[{case['name']!r}] contradicts the Strategy C rule"
            )

    # Project a flat, language-neutral subset of the toml.
    return {
        "schema_version": 1,
        "comment": (
            "Short-text contract fixture. Regenerate via "
            "`python scripts/regenerate_short_text_fixture.py`. "
            "Source: docs/spec/short-text-contract.toml. "
            "Each runtime asserts its own constants match these values."
        ),
        "padding": {
            "min_phoneme_ids": contract["padding"]["min_phoneme_ids"],
            "min_body_for_strategy_a": contract["padding"]["min_body_for_strategy_a"],
            "pause_token_id": contract["padding"]["pause_token_id"],
            "split": contract["padding"]["split"],
            "prosody_fill": contract["padding"]["prosody_fill"],
        },
        "trim": {
            "threshold_rms": contract["trim"]["threshold_rms"],
            "min_samples": contract["trim"]["min_samples"],
            "window_size": contract["trim"]["window_size"],
            "sample_rate": contract["trim"]["sample_rate"],
            "rms_window": contract["trim"]["rms_window"],
            "int16_divisor": contract["trim"]["int16_divisor"],
            "eos_max_frames": contract["trim"]["eos_max_frames"],
            "default_hop_size": contract["trim"]["default_hop_size"],
            "hop_size_cases": contract["trim"]["hop_size_cases"],
        },
        "scales": {
            "noise_scale_min_ratio": contract["scales"]["noise_scale_min_ratio"],
            "noise_w_min_ratio": contract["scales"]["noise_w_min_ratio"],
        },
        "ssml_injection": {
            "short_text_chars": contract["ssml_injection"]["short_text_chars"],
            "silence_pad_ms": contract["ssml_injection"]["silence_pad_ms"],
            "skip_if_ssml": contract["ssml_injection"]["skip_if_ssml"],
        },
        "is_short_cases": [dict(case) for case in IS_SHORT_CASES],
        "stream_cases": build_stream_cases(short_text_chars),
    }


def _serialize(fixture: dict) -> str:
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
                f"ERROR: {rel} does not exist. Run `python scripts/regenerate_short_text_fixture.py`.",
                file=sys.stderr,
            )
            return 1
        existing = FIXTURE_PATH.read_text(encoding="utf-8")
        if existing != serialized:
            print(
                f"ERROR: {rel} is out of sync with {CONTRACT_PATH.relative_to(REPO_ROOT)}.",
                file=sys.stderr,
            )
            print(
                "Run `python scripts/regenerate_short_text_fixture.py` to regenerate.",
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
