#!/usr/bin/env python3
"""Regenerate the shared language-segmentation fixture (Issue #1095).

Source of truth: ``piper_plus_g2p.multilingual._segment_text_multilingual``
(the Python g2p package). Every case below is fed to it and the result is
written to ``tests/fixtures/g2p/language_segmentation_cases.json``.

Each runtime's segmenter reads the fixture and must return the same list of
``(language, text)`` segments:

* Python g2p      ``_segment_text_multilingual``      (canonical)
* Python runtime  ``piper_plus.phonemize.multilingual._segment_text_multilingual``
* Rust            ``piper_plus_g2p::multilingual::segment_text`` and
                  ``MultilingualPhonemizer::segment_text_structured``
* C#              ``UnicodeLanguageDetector.SegmentText``
* Go              ``phonemize.SegmentText``
* C++             ``UnicodeLanguageDetector::segmentText``
* WASM            ``UnicodeLanguageDetector#segmentText`` (``@piper-plus/g2p``)

C++, WASM and the two Rust crates read byte-for-byte copies (see
``docs/spec/language-segmentation-mirrors.toml``); the others read this file.

``known_divergences`` lists the cases a runtime does not match yet, each with
the reason. A runtime test skips those cases but fails when a listed case
starts to match, so the entry is removed once the runtime is fixed.

Usage:
    python scripts/regenerate_language_segmentation_fixture.py          # write
    python scripts/regenerate_language_segmentation_fixture.py --check  # CI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/g2p/language_segmentation_cases.json"

sys.path.insert(0, str(REPO_ROOT / "src/python/g2p"))
from piper_plus_g2p.multilingual import (  # noqa: E402
    UnicodeLanguageDetector,
    _segment_text_multilingual,
)


SIX = ["ja", "en", "zh", "es", "fr", "pt"]
CJK_KO = ["ja", "en", "zh", "ko"]

# (id, languages, default_latin, text, note)
CASES: list[tuple[str, list[str], str, str, str]] = [
    # --- ja + en -----------------------------------------------------------
    (
        "ja_en_inline",
        SIX,
        "en",
        "今日はGoodな天気です。",
        "ja+en: kanji follow kana context",
    ),
    (
        "ja_en_spaces",
        SIX,
        "en",
        "こんにちは Hello world です",
        "spaces join the segment before them",
    ),
    (
        "ja_en_trailing_punct",
        SIX,
        "en",
        "こんにちは。Hello!",
        "。 stays with ja, ! with en",
    ),
    (
        "ja_en_newline_tab",
        SIX,
        "en",
        "こんにちは\nHello\tworld",
        "newline and tab are neutral",
    ),
    (
        "ja_quotes",
        SIX,
        "en",
        "「こんにちは」と言った Hello",
        "CJK brackets are neutral",
    ),
    # --- ja + zh (kanji-only spans) --------------------------------------
    (
        "kanji_with_kana_is_ja",
        SIX,
        "en",
        "東京は晴れ",
        "kana anywhere makes every kanji ja",
    ),
    (
        "kanji_far_from_kana_is_ja",
        SIX,
        "en",
        "中文和日本語。テスト",
        "kana later in the text still decides",
    ),
    (
        "kanji_only_is_zh",
        SIX,
        "en",
        "你好世界。",
        "no kana: kanji are zh when both ja and zh exist",
    ),
    (
        "kanji_only_ja_without_zh",
        ["ja", "en"],
        "en",
        "東京",
        "only ja available: kanji are ja",
    ),
    (
        "kana_without_ja_is_neutral",
        ["zh", "en"],
        "en",
        "東京です",
        "kana are neutral when ja is absent",
    ),
    (
        "kana_only_without_ja_falls_back",
        ["zh", "en"],
        "en",
        "テスト",
        "nothing detected: whole text in default_latin",
    ),
    (
        "kanji_ext_a_and_compat",
        SIX,
        "en",
        "㐀豈",
        "CJK Ext A U+3400 and Compatibility U+F900",
    ),
    (
        "kanji_ext_b_is_neutral",
        SIX,
        "en",
        "𠮷野家です",
        "U+20BB7 (outside the BMP) is neutral",
    ),
    # --- zh + en -----------------------------------------------------------
    ("zh_en_inline", SIX, "en", "我喜欢Python编程", "zh+en+zh"),
    (
        "zh_en_spaces",
        SIX,
        "en",
        "我用 iPhone 拍照。",
        "spaces join the segment before them",
    ),
    ("en_zh_cjk_comma", SIX, "en", "Hello、世界", "、 is neutral and stays with en"),
    ("zh_ideographic_space", SIX, "en", "日本　English", "U+3000 is neutral"),
    # --- digits / symbols / whitespace -----------------------------------
    (
        "leading_digits_join_first",
        SIX,
        "en",
        "2024年に",
        "leading neutrals join the first segment",
    ),
    (
        "digits_between",
        SIX,
        "en",
        "Hello 123 こんにちは",
        "digits join the segment before them",
    ),
    ("leading_spaces", SIX, "en", "  Hello", "leading spaces join the first segment"),
    ("leading_neutral_two_langs", SIX, "en", "123abcあいう", "digits before en"),
    (
        "fullwidth_latin_digits_symbol",
        SIX,
        "en",
        "ＡＢＣ１２３！テスト",
        "fullwidth Latin is default_latin, digits/！ neutral",
    ),
    ("fullwidth_latin_only", SIX, "en", "ｈｅｌｌｏ", "fullwidth Latin letters"),
    ("fullwidth_yen", SIX, "en", "価格は￥100です", "U+FFE5 is neutral"),
    (
        "multiplication_sign",
        SIX,
        "en",
        "2×3",
        "U+00D7 is not a letter: fallback to default_latin",
    ),
    (
        "neutral_only",
        SIX,
        "en",
        "123 !?",
        "nothing detected: whole text in default_latin",
    ),
    ("whitespace_only", SIX, "en", "   ", "whitespace only: no segments"),
    ("ideographic_space_only", SIX, "en", "\u3000", "U+3000 only: no segments"),
    ("empty", SIX, "en", "", "empty: no segments"),
    ("emoji_between", SIX, "en", "Hello 😀 世界", "emoji (outside the BMP) is neutral"),
    # --- Latin languages --------------------------------------------------
    (
        "latin_default_es",
        ["es", "en"],
        "es",
        "¿Dónde está?",
        "¿ is neutral, Latin goes to default_latin",
    ),
    (
        "latin_default_fr",
        ["fr", "en"],
        "fr",
        "Où est la gare ?",
        "Latin goes to default_latin",
    ),
    (
        "latin_default_pt",
        ["pt", "en"],
        "pt",
        "Não sei, obrigado.",
        "Latin goes to default_latin",
    ),
    (
        "latin_extended_beyond_latin1",
        SIX,
        "en",
        "Erdős",
        "U+0151 is neutral inside an en segment",
    ),
    (
        "latin_default_absent",
        ["ja", "zh"],
        "en",
        "テストabc",
        "default_latin not in languages: Latin is neutral",
    ),
    ("latin_ja_default_es", ["ja", "es"], "es", "これはcasaです", "ja + es"),
    (
        "sv_function_word",
        ["en", "sv"],
        "en",
        "Jag och du",
        "Swedish post-pass: function word",
    ),
    ("sv_strong_char", ["en", "sv"], "en", "Hello från", "Swedish post-pass: å"),
    ("sv_weak_char_stays_en", ["en", "sv"], "en", "schön", "ä/ö alone are not Swedish"),
    (
        "sv_after_ja",
        ["ja", "en", "sv"],
        "en",
        "これは och test",
        "Swedish post-pass after ja",
    ),
    # --- Hangul / halfwidth boundaries -----------------------------------
    ("hangul_en", CJK_KO, "en", "안녕 hello", "Hangul syllables are ko"),
    ("hangul_compat_jamo", CJK_KO, "en", "ㄱㄴ", "U+3131 Compatibility Jamo is ko"),
    (
        "hangul_without_ko_falls_back",
        ["ja", "en"],
        "en",
        "안녕",
        "Hangul is neutral without ko",
    ),
    ("bopomofo_neutral", CJK_KO, "en", "ㄅ你", "U+3105 Bopomofo is neutral"),
    ("halfwidth_katakana", SIX, "en", "ｶﾀｶﾅ", "U+FF76.. halfwidth katakana is ja"),
    (
        "katakana_phonetic_ext_is_kana_context",
        SIX,
        "en",
        "\u31f0漢",
        "U+31F0 Katakana Phonetic Extensions count as kana for the kanji decision",
    ),
    (
        "halfwidth_katakana_not_kana_context",
        SIX,
        "en",
        "ｶﾀｶﾅ漢字",
        "halfwidth katakana do not count as kana for the kanji decision",
    ),
    (
        "halfwidth_katakana_boundaries",
        SIX,
        "en",
        "\uff65\uff9f",
        "U+FF65 and U+FF9F are ja",
    ),
    ("halfwidth_ideographic_stop", SIX, "en", "ｶﾀ｡abc", "U+FF61 is neutral"),
    (
        "halfwidth_without_ja_is_neutral",
        ["zh", "en"],
        "en",
        "ｶﾀabc",
        "halfwidth katakana are neutral without ja",
    ),
    (
        "halfwidth_only_without_ja_falls_back",
        ["zh", "en"],
        "en",
        "ｶﾀ",
        "only halfwidth katakana without ja: nothing detected, default_latin",
    ),
    (
        "halfwidth_hangul",
        CJK_KO,
        "en",
        "\uffa1\uffa2",
        "U+FFA1.. halfwidth Hangul is ja, not ko",
    ),
    (
        "halfwidth_hangul_boundaries",
        CJK_KO,
        "en",
        "\uffa0\uffdc",
        "U+FFA0 and U+FFDC are ja",
    ),
    (
        "halfwidth_hangul_then_kanji",
        CJK_KO,
        "en",
        "\uffa1漢",
        "halfwidth Hangul is not kana context",
    ),
    ("fullwidth_cent_neutral", SIX, "en", "abc\uffe0", "U+FFE0 is neutral"),
]

# Cases a runtime does not match yet: {runtime: {case_id: reason}}.
# Runtime keys: python_runtime, rust, rust_core, csharp, go, cpp, wasm.
KNOWN_DIVERGENCES: dict[str, dict[str, str]] = {}


def build_fixture() -> dict:
    ids = [c[0] for c in CASES]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case id in CASES")
    cases = []
    for case_id, languages, default_latin, text, note in CASES:
        detector = UnicodeLanguageDetector(
            languages, default_latin_language=default_latin
        )
        segments = _segment_text_multilingual(text, detector)
        cases.append(
            {
                "id": case_id,
                "note": note,
                "languages": languages,
                "default_latin": default_latin,
                "text": text,
                "expected": [{"language": lang, "text": seg} for lang, seg in segments],
            }
        )
    for runtime, entries in KNOWN_DIVERGENCES.items():
        for case_id in entries:
            if case_id not in ids:
                raise SystemExit(
                    f"known_divergences[{runtime}] names unknown case {case_id}"
                )
    return {
        "schema_version": 1,
        "description": (
            "Language segmentation cases (Issue #1095). A detector built with "
            "'languages' and 'default_latin' splits 'text' into 'expected' "
            "(language, text) segments. Neutral characters (whitespace, digits, "
            "punctuation) join the segment before them; leading neutrals join the "
            "first segment. Generated from piper_plus_g2p.multilingual."
            "_segment_text_multilingual by "
            "scripts/regenerate_language_segmentation_fixture.py; do not edit."
        ),
        "known_divergences": KNOWN_DIVERGENCES,
        "cases": cases,
    }


def serialize(fixture: dict) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="fail if the fixture is stale"
    )
    args = parser.parse_args(argv)

    serialized = serialize(build_fixture())
    rel = FIXTURE_PATH.relative_to(REPO_ROOT)
    if args.check:
        if (
            not FIXTURE_PATH.exists()
            or FIXTURE_PATH.read_text(encoding="utf-8") != serialized
        ):
            print(
                f"ERROR: {rel} is stale. Run "
                "`python scripts/regenerate_language_segmentation_fixture.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {rel} is up-to-date.")
        return 0
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(serialized, encoding="utf-8", newline="\n")
    print(f"Wrote {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
