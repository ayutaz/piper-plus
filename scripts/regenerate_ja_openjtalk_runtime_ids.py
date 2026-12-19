#!/usr/bin/env python3
"""Regenerate the phoneme IDs the Python runtime writes for a Japanese model.

Source of truth: ``PiperVoice.phonemize`` -> ``PiperVoice.phonemes_to_ids``
(``src/python_run``) for a single-language ``openjtalk`` model, and the
prosody (A1/A2/A3) ``piper_train.preprocess`` writes for the same sentence
(``JapanesePhonemizer.phonemize_with_prosody`` with a row for BOS). The id map
is the ``ja`` config of ``tests/fixtures/preprocess/legacy_paths_golden.json``.

Output: ``tests/fixtures/g2p/ja_openjtalk_runtime_ids.json``.

The Go runtime built with the ``openjtalk`` tag reads the same text with
libopenjtalk and must write the same IDs and prosody
(``src/go/piperplus/openjtalk_runtime_ids_test.go``, run by the ``openjtalk``
job of ``go-ci.yml``). Before this fixture the Go test only compared a stub
G2P with golden tokens, so a difference in the C port of pyopenjtalk-plus
(accent rules) did not show.

Usage::

    python scripts/regenerate_ja_openjtalk_runtime_ids.py          # regenerate
    python scripts/regenerate_ja_openjtalk_runtime_ids.py --check  # drift gate
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests/fixtures/g2p/ja_openjtalk_runtime_ids.json"
GOLDEN = REPO_ROOT / "tests/fixtures/preprocess/legacy_paths_golden.json"

# (text, what it covers)
CASES: list[tuple[str, str]] = [
    ("こんにちは。", "statement"),
    ("本当ですか？", "question: the marker is the EOS"),
    ("今日はいい天気ですね、散歩に行きましょう。", "comma pause"),
    ("東京タワーへ行きました", "no final punctuation: $ is added"),
    ("そうなんですか…", "ellipsis"),
    ("ちょっと待って！", "exclamation"),
    ("ぱっと見、きっと大丈夫でしょう。", "geminates"),
    ("学校へ行きます。本当ですか？はい。", "three sentences"),
    ("「えっ」と言った。", "brackets"),
    ("AIとロボット", "Latin letters"),
    ("3度", "retreat_acc_nuc: nucleus on ン moves one mora back"),
    ("2026年12月18日、気温は-3度でした。", "numbers, minus sign"),
    ("ギットハブ", "modify_filler_accent: a noun after a filler starts a phrase"),
    ("ゴーゲンゴ入門", "modify_filler_accent: nucleus past the filler is dropped"),
    ("apiキー", "modify_filler_accent: Latin read as a filler"),
    (
        "こんにちは こんにちは",
        "an ASCII space is not a pause (MeCab 記号,空白 dropped)",
    ),
    ("数字は 1、 2、 3 です。", "spaces after commas and before a word"),
]


def build(voice, phonemize_with_prosody) -> list[dict]:
    """Rows of the fixture for ``voice`` (a PiperVoice with the golden config).

    The fixture pins the G2P, which the Go runtime must match. In a
    repository checkout PiperVoice also rewrites the text with
    ``data/dictionaries/user_custom_dict.json`` first (a layer the Go runtime
    does not have; ``tests/fixtures/dictionary/apply_cases.json`` covers it),
    so the default dictionary is left out while the rows are built.
    """
    from unittest import mock  # noqa: PLC0415

    from piper_plus.phonemize import japanese  # noqa: PLC0415

    with mock.patch.object(japanese, "get_default_dictionary", lambda: None):
        return _build(voice, phonemize_with_prosody)


def _build(voice, phonemize_with_prosody) -> list[dict]:
    rows = []
    for text, note in CASES:
        texts = voice._split_sentences(text)
        sentences = voice.phonemize(text)
        if len(texts) != len(sentences):
            raise SystemExit(
                f"{text!r}: {len(texts)} texts, {len(sentences)} sentences"
            )
        out = []
        for sentence_text, phonemes in zip(texts, sentences, strict=True):
            ids = voice.phonemes_to_ids(phonemes)
            _, prosody = phonemize_with_prosody(sentence_text)
            rows_prosody = [None, *prosody]
            if len(rows_prosody) == len(ids) - 1:
                rows_prosody.append(None)  # the "$" phonemes_to_ids adds
            if len(rows_prosody) != len(ids):
                raise SystemExit(
                    f"{sentence_text!r}: {len(ids)} ids, {len(rows_prosody)} prosody rows"
                )
            out.append(
                {
                    "text": sentence_text,
                    "phonemes": list(phonemes),
                    "phoneme_ids": ids,
                    "prosody": [
                        [p.a1, p.a2, p.a3] if p is not None else [0, 0, 0]
                        for p in rows_prosody
                    ],
                }
            )
        rows.append({"text": text, "note": note, "sentences": out})
    return rows


def render() -> str:
    for path in ("src/python_run", "src/python/g2p"):
        sys.path.insert(0, str(REPO_ROOT / path))
    from piper_plus.config import PiperConfig  # noqa: PLC0415
    from piper_plus.voice import PiperVoice  # noqa: PLC0415
    from piper_plus_g2p.japanese import JapanesePhonemizer  # noqa: PLC0415

    config = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]["ja"]["config"]
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    fixture = {
        "_note": (
            "Generated by scripts/regenerate_ja_openjtalk_runtime_ids.py from "
            "PiperVoice.phonemize/phonemes_to_ids (src/python_run) with the ja "
            "config of tests/fixtures/preprocess/legacy_paths_golden.json "
            "and no custom dictionary; "
            "prosody as piper_train.preprocess writes it (a [0, 0, 0] row for "
            "BOS and an added $)."
        ),
        "config": "tests/fixtures/preprocess/legacy_paths_golden.json#cases.ja.config",
        "cases": build(voice, JapanesePhonemizer().phonemize_with_prosody),
    }
    # One line per sentence field, so a diff shows the sentence that changed.
    placeholders: dict[str, str] = {}
    for case in fixture["cases"]:
        for sentence in case["sentences"]:
            for key, value in sentence.items():
                mark = f"@@{len(placeholders)}@@"
                # PUA phonemes stay escaped; the text stays readable.
                placeholders[json.dumps(mark)] = json.dumps(
                    value, ensure_ascii=key == "phonemes"
                )
                sentence[key] = mark
    text = json.dumps(fixture, ensure_ascii=False, indent=1)
    return re.sub(r'"@@\d+@@"', lambda m: placeholders[m.group(0)], text) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail when the fixture drifted"
    )
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if FIXTURE.read_text(encoding="utf-8") != text:
            print(
                f"{FIXTURE.relative_to(REPO_ROOT)} is out of date; run "
                "python scripts/regenerate_ja_openjtalk_runtime_ids.py",
                file=sys.stderr,
            )
            return 1
        return 0
    FIXTURE.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
