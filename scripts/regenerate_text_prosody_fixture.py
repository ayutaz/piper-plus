#!/usr/bin/env python3
"""Regenerate ``tests/fixtures/g2p/text_prosody_cases.json``.

The fixture holds, for short sentences in every G2P language, the phoneme
IDs and the ``prosody_features`` rows (A1/A2/A3 per ID) a multilingual model
reads when it synthesizes the sentence from text. The C++, Rust and Go
runtimes compare the rows their G2P builds with it; the Python runtime
(``PiperVoice``) is compared with it in ``src/python_run/tests``.

Source of truth: the training side.

* ``piper_plus_g2p.MultilingualPhonemizer.phonemize_with_prosody`` gives the
  phonemes and A1/A2/A3 of each phoneme, with the Latin-script default
  language the runtimes pick from the requested language (the language
  itself when it is es / fr / pt / sv, English otherwise).
* The rows are laid out on the IDs as
  ``piper_train.tools.prepare_multilingual_dataset`` wrote the 6-language
  training data: each phoneme (PUA-mapped) gives its row to every one of its
  IDs; a phoneme missing from the map is dropped with its row; then
  ``BOS, PAD, (id, PAD)..., EOS``, where BOS, every PAD and EOS get
  ``[0, 0, 0]`` and a pause that is itself PAD gets no extra PAD.
* Japanese: the sentence-end marker is the EOS (``?`` is the only question
  marker in the map; ``?!`` ``?.`` ``?~`` end with ``$``), as
  ``PiperVoice.phonemes_to_ids`` does. In the other languages ``?`` is a
  phoneme.

Korean needs ``g2pk2`` and ``python-mecab-ko`` (the ``ko`` extra, Python 3.12
or older on Linux / macOS)::

    cd src/python/g2p && uv sync --locked --extra all --python 3.12
    uv run --project src/python/g2p --no-sync python \
        scripts/regenerate_text_prosody_fixture.py           # write
    uv run --project src/python/g2p --no-sync python \
        scripts/regenerate_text_prosody_fixture.py --check   # compare

NLTK data: ``scripts/fetch_nltk_data.py`` (the pinned data of the golden
job).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "text_prosody_cases.json"

sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "g2p"))

LATIN_LANGUAGES = {"en", "es", "fr", "pt", "sv"}
JAPANESE_EOS = {"$", "?", "?!", "?.", "?~"}

SIX = ["ja", "en", "zh", "es", "fr", "pt"]
EIGHT = ["ja", "en", "zh", "es", "fr", "pt", "ko", "sv"]

# (config, language, text, note). One sentence each; the texts of ko / sv /
# the ZH-EN loanwords are inputs of phoneme_test_cases_golden.json, whose
# phonemes every runtime already matches.
CASES: list[tuple[str, str, str, str]] = [
    ("multilingual6", "ja", "こんにちは。", "accent phrase, N variant"),
    ("multilingual6", "ja", "本当ですか？", "question: the marker is the EOS"),
    (
        "multilingual6",
        "ja",
        "今日はいい天気ですね、散歩に行きましょう。",
        "pause between accent phrases",
    ),
    ("multilingual6", "en", "This is a pen.", "stress (a2) and word length (a3)"),
    ("multilingual6", "en", "Hello, how are you doing today.", "comma"),
    ("multilingual6", "zh", "你好，今天天气很好。", "tone (a1) and syllables"),
    ("multilingual6", "zh", "我喜欢 Python", "ZH-EN loanword"),
    ("multilingual6", "zh", "我用 GPS 导航", "ZH-EN acronym"),
    ("multilingual6", "zh", "ChatGPT 很厉害", "ZH-EN loanword before Chinese"),
    (
        "multilingual6",
        "zh",
        "他是 CEO",
        "ZH-EN acronym: yi1 before ou1 stays tone 1 (no tone sandhi)",
    ),
    ("multilingual6", "es", "Hola, buenos días.", "Spanish rules"),
    ("multilingual6", "fr", "Les enfants jouent dans le jardin.", "French rules"),
    ("multilingual6", "pt", "Obrigado pela ajuda.", "Portuguese rules"),
    (
        "multilingual6",
        "pt",
        "Meu pai mais muito partiu.",
        "Portuguese falling diphthongs: a2 on the first vowel, not the i/u glide",
    ),
    (
        "multilingual6",
        "pt",
        "O órgão do herói caiu no país.",
        "Portuguese: acute over a later tilde, i/u in hiatus keep the stress",
    ),
    ("multilingual8", "ko", "안녕히 가세요", "syllables per word (a3)"),
    ("multilingual8", "ko", "이름이 뭐예요?", "punctuation has no prosody"),
    ("multilingual8", "sv", "Hej, hur mår du?", "Swedish rules, ? is a phoneme"),
    ("multilingual8", "sv", "God morgon Sverige.", "Swedish stress"),
    ("multi_id", "es", "Hola, buenos días.", "a phoneme with two IDs"),
]


def _configs() -> dict[str, dict]:
    """The maps the cases are encoded with.

    ``multilingual6``: the map of the 6-language training data (the test
    model ``test/models/multilingual-test-medium.onnx.json``, 173 symbols).
    ``multilingual8``: that map and, after it, the symbols of the 8-language
    map of ``piper_plus_g2p`` it lacks (Korean, Swedish, ...). ``multi_id``:
    ``multilingual6`` with two IDs for ``a``.
    """
    from piper_plus_g2p.encode.id_maps import get_phoneme_id_map

    model = json.loads(
        (
            REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
        ).read_text(encoding="utf-8")
    )
    id_map = {k: list(v) for k, v in model["phoneme_id_map"].items()}
    wide = {k: list(v) for k, v in id_map.items()}
    next_id = 1 + max(i for v in id_map.values() for i in v)
    for symbol in get_phoneme_id_map("multilingual"):
        if symbol not in wide:
            wide[symbol] = [next_id]
            next_id += 1
    multi = {k: list(v) for k, v in id_map.items()}
    # "a" gets the ID of "a" and the ID of "ː": a row on each.
    multi["a"] = [id_map["a"][0], id_map["ː"][0]]
    return {
        "multilingual6": _config(SIX, id_map),
        "multilingual8": _config(EIGHT, wide),
        "multi_id": _config(SIX, multi),
    }


def _config(languages: list[str], id_map: dict[str, list[int]]) -> dict:
    """A model config the runtimes load as they load a model's ``.onnx.json``."""
    return {
        "audio": {"sample_rate": 22050},
        "num_symbols": 1 + max(i for v in id_map.values() for i in v),
        "num_speakers": 1,
        "num_languages": len(languages),
        "phoneme_type": "multilingual",
        "language_id_map": {code: i for i, code in enumerate(languages)},
        "phoneme_id_map": id_map,
    }


def _case(config: dict, language: str, text: str) -> dict:
    from piper_plus_g2p.encode.encoder import PiperEncoder
    from piper_plus_g2p.encode.pua import map_token
    from piper_plus_g2p.multilingual import MultilingualPhonemizer

    id_map = config["phoneme_id_map"]
    languages = list(config["language_id_map"])
    latin = language if language in LATIN_LANGUAGES else "en"
    tokens, prosody = MultilingualPhonemizer(
        languages, default_latin_language=latin
    ).phonemize_with_prosody(text)

    eos_tokens = JAPANESE_EOS if language == "ja" else {"$"}
    phonemes: list[str] = []
    phoneme_prosody: list[list[int] | None] = []
    ids: list[int] = []
    rows: list = []
    last_eos = "$"
    for token, row in zip(tokens, prosody, strict=True):
        if token in eos_tokens:
            last_eos = token
            continue
        mapped = map_token(token)
        phonemes.append(mapped)
        phoneme_prosody.append(None if row is None else [row.a1, row.a2, row.a3])
        for ch in mapped:
            if ch not in id_map:
                raise SystemExit(f"{text!r}: {ch!r} is not in the id map")
            ids.extend(id_map[ch])
            rows.extend([row] * len(id_map[ch]))
    ids, rows = PiperEncoder(id_map)._post_process(ids, rows, last_eos)
    features = [[0, 0, 0] if r is None else [r.a1, r.a2, r.a3] for r in rows]
    if not any(f != [0, 0, 0] for f in features):
        raise SystemExit(f"{text!r}: the training side gives no prosody")
    return {
        "phonemes": phonemes,
        "phoneme_prosody": phoneme_prosody,
        "phoneme_ids": ids,
        "prosody_features": features,
    }


def build() -> dict:
    configs = _configs()
    cases = []
    for name, language, text, note in CASES:
        case = {"config": name, "language": language, "text": text, "note": note}
        case.update(_case(configs[name], language, text))
        cases.append(case)
    return {
        "schema_version": 1,
        "description": (
            "Phoneme IDs and prosody_features rows (A1/A2/A3 per ID) of a "
            "multilingual model synthesizing each text, from the training side "
            "(MultilingualPhonemizer.phonemize_with_prosody, laid out as "
            "prepare_multilingual_dataset wrote the training data). Generated by "
            "scripts/regenerate_text_prosody_fixture.py; do not edit by hand."
        ),
        "rules": [
            (
                "language: the requested language. The Latin-script default of the "
                "multilingual phonemizer is that language when it is es/fr/pt/sv, en "
                "otherwise."
            ),
            (
                "The phonemizer segments text into the languages of the config's "
                "language_id_map."
            ),
            (
                "phonemes / phoneme_prosody: the PUA-mapped phonemes of the G2P and "
                "their A1/A2/A3 (null: none), without BOS and EOS. For diagnostics."
            ),
            (
                "phoneme_ids: BOS, PAD, (id, PAD)..., EOS; a pause whose ID is PAD gets "
                "no extra PAD. A phoneme with several IDs gives its row to each ID."
            ),
            (
                "prosody_features: one [a1, a2, a3] row per phoneme ID; BOS, PAD, EOS "
                "and phonemes without prosody get [0, 0, 0]."
            ),
            (
                "ja: the sentence-end marker is the EOS (? only; ?! ?. ?~ end with $). "
                "Other languages: ? is a phoneme."
            ),
        ],
        "configs": configs,
        "cases": cases,
    }


def _dump(data: dict) -> str:
    """Configs one map entry per line, each case field on one line."""

    def one(value) -> str:
        # PUA symbols as \uXXXX: they have no glyph.
        text = json.dumps(value, ensure_ascii=False)
        return "".join(
            f"\\u{ord(ch):04x}" if 0xE000 <= ord(ch) <= 0xF8FF else ch for ch in text
        )

    lines = ["{"]
    for key in ("schema_version", "description", "rules"):
        lines.append(f"  {one(key)}: {one(data[key])},")
    lines.append('  "configs": {')
    config_items = list(data["configs"].items())
    for n, (name, config) in enumerate(config_items):
        lines.append(f"    {one(name)}: {{")
        for key, value in config.items():
            if key != "phoneme_id_map":
                lines.append(f"      {one(key)}: {one(value)},")
        lines.append('      "phoneme_id_map": {')
        entries = list(config["phoneme_id_map"].items())
        for i, (symbol, ids) in enumerate(entries):
            comma = "," if i < len(entries) - 1 else ""
            lines.append(f"        {one(symbol)}: {one(ids)}{comma}")
        lines.append("      }")
        lines.append("    }" + ("," if n < len(config_items) - 1 else ""))
    lines.append("  },")
    lines.append('  "cases": [')
    for n, case in enumerate(data["cases"]):
        lines.append("    {")
        fields = list(case.items())
        for i, (key, value) in enumerate(fields):
            comma = "," if i < len(fields) - 1 else ""
            lines.append(f"      {one(key)}: {one(value)}{comma}")
        lines.append("    }" + ("," if n < len(data["cases"]) - 1 else ""))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail when the fixture differs"
    )
    args = parser.parse_args()
    rendered = _dump(build())
    json.loads(rendered)
    if args.check:
        current = FIXTURE.read_text(encoding="utf-8")
        if json.loads(current) != json.loads(rendered):
            print(
                f"{FIXTURE.relative_to(REPO_ROOT)} is out of date: run "
                "scripts/regenerate_text_prosody_fixture.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {FIXTURE.relative_to(REPO_ROOT)} is up to date")
        return 0
    FIXTURE.write_text(rendered, encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
