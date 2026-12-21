#!/usr/bin/env python3
"""Regenerate the custom-dictionary apply fixture shared by the runtime tests.

Source of truth: ``src/python/g2p/piper_plus_g2p/custom_dict.py``
Output:          ``tests/fixtures/dictionary/apply_cases.json``

Every runtime with a pronunciation dictionary (Python g2p, Python runtime, Rust,
Go, C#, C++)
loads the dictionaries of each case from this fixture, applies them to the
inputs, and compares the text with ``expected``. The expected text is what the
Python ``CustomDictionary`` produces, so the rules below are the contract
(Issue #1085):

* A key that contains a non-ASCII character anywhere (``APIキー``, ``東京都``)
  is replaced wherever it occurs; no word boundary is checked.
* An ASCII-only key (``AI``, ``C++``, ``.NET``) is replaced only when the
  character before and the character after it are not ASCII letters or digits
  (``[A-Za-z0-9]``). Japanese, punctuation, ``_`` and the ends of the text are
  all boundaries, so ``AIです`` and ``C++ is fast`` are replaced, ``RAID`` and
  ``C++17`` are not.
* A key with both upper- and lower-case letters (``GitHub``) matches only that
  spelling; any other key matches in any case.
* Case-sensitive keys are applied first, then case-insensitive keys; within
  each group the longer key (counted in code points, not bytes) goes first.
* A later entry replaces an earlier one with the same key only when its
  priority is higher. ``priority`` defaults to 5 (v1.0 strings, v2.0 objects
  without it, TSV lines). v2.0 keys that start with ``//`` are comments.

TSV dictionaries (``key<TAB>reading``, ``#`` comments) are read only by C#;
the expected text for them is computed by adding each line to the Python
dictionary with priority 5.

Each case is also checked with the entries of each file in reverse order; a
case whose result depends on the key order is rejected, because Go, Rust and
C++ do not keep the JSON key order.

``--check`` also fails when a test in ``CONSUMER_TESTS`` is missing or no
longer reads the fixture.

Usage:
    uv run python scripts/regenerate_custom_dict_fixture.py          # write
    uv run python scripts/regenerate_custom_dict_fixture.py --check  # verify
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "tests" / "fixtures" / "dictionary" / "apply_cases.json"
CANONICAL = REPO_ROOT / "src" / "python" / "g2p" / "piper_plus_g2p" / "custom_dict.py"

# The runtime tests that read the fixture.
CONSUMER_TESTS = [
    "src/python/g2p/tests/test_custom_dict_contract.py",
    "src/python_run/tests/test_custom_dictionary_runtime.py",
    "src/rust/piper-plus-g2p/tests/custom_dict_contract.rs",
    "src/go/phonemize/custom_dict_contract_test.go",
    "src/csharp/PiperPlus.Core.Tests/CustomDictionaryContractTests.cs",
    "src/cpp/tests/test_custom_dictionary_contract.cpp",
]

# Which runtimes read which dictionary format.
FORMAT_SUPPORT = {
    "json": ["python", "rust", "go", "csharp", "cpp"],
    "tsv": ["csharp"],
}


def _v1(entries: dict[str, str]) -> dict[str, Any]:
    return {"format": "json", "content": {"version": "1.0", "entries": entries}}


def _v2(entries: dict[str, Any]) -> dict[str, Any]:
    return {"format": "json", "content": {"version": "2.0", "entries": entries}}


def _tsv(lines: list[str]) -> dict[str, Any]:
    return {"format": "tsv", "lines": lines}


# (id, description, dictionaries, inputs)
CASES: list[tuple[str, str, list[dict[str, Any]], list[str]]] = [
    (
        "ascii_key_next_to_japanese",
        "An ASCII key is replaced when Japanese text is right before or after it.",
        [_v1({"AI": "エーアイ"})],
        [
            "AIです",
            "新しいAIモデル",
            "これはAI",
            "「AI」",
            "AIとAI",
            "AI、AI。",
            "AI.",
        ],
    ),
    (
        "ascii_key_inside_ascii_word",
        "An ASCII key next to an ASCII letter or digit is left alone; other "
        "characters, including '_' and '-', are boundaries.",
        [_v1({"AI": "エーアイ"})],
        [
            "RAID",
            "MAIL",
            "OpenAI",
            "AI2",
            "2AI",
            "AIs",
            "AI_model",
            "AI-chip",
            "(AI)",
            "use AI now",
        ],
    ),
    (
        "symbol_edged_keys",
        "Keys that start or end with a symbol use the same letter-or-digit "
        "boundary as other ASCII keys.",
        [
            _v1(
                {
                    "C++": "シープラスプラス",
                    "C#": "シーシャープ",
                    ".NET": "ドットネット",
                }
            )
        ],
        [
            "C++ is fast",
            "C++で書く",
            "C#とC++",
            "c++ and c#",
            "C++17",
            "ASP.NET",
            "I use .NET",
            "これは.NETです",
        ],
    ),
    (
        "mixed_ascii_japanese_key",
        "A key with any non-ASCII character is replaced wherever it occurs, "
        "even next to ASCII letters.",
        [_v1({"APIキー": "エーピーアイキー", "ドットNET": "ドットネット"})],
        [
            "新APIキーです",
            "APIキーを使う",
            "myAPIキー",
            "apiキー",
            "ドットNETs",
        ],
    ),
    (
        "longest_key_first",
        "Longer keys are applied before shorter keys.",
        [
            _v1(
                {
                    "API": "エーピーアイ",
                    "APIキー": "エーピーアイキー",
                    "京都": "キョウト",
                    "東京都": "トウキョウト",
                }
            )
        ],
        ["APIキーとAPI", "東京都と京都"],
    ),
    (
        "length_counts_code_points",
        "Key length is counted in code points: 'タAPI' (4) goes before "
        "'データ' (3) although it has fewer UTF-8 bytes.",
        [_v1({"データ": "でーた", "タAPI": "たえーぴーあい"})],
        ["データAPI", "データです"],
    ),
    (
        "case_sensitivity",
        "A mixed-case key matches only its own spelling; an all-upper or "
        "all-lower key matches any case.",
        [_v1({"GitHub": "ギットハブ", "API": "エーピーアイ"})],
        ["GitHubとgithubとGITHUB", "APIとapiとApi"],
    ),
    (
        "case_sensitive_keys_first",
        "Case-sensitive keys are applied before case-insensitive keys, even "
        "when a case-insensitive key is longer.",
        [_v1({"Go言語": "ゴーゲンゴ", "GO言語入門": "ゴーゲンゴニュウモン"})],
        ["Go言語入門", "go言語入門", "GO言語入門"],
    ),
    (
        "priority_within_file",
        "Within one file the entry with the higher priority wins.",
        [
            _v2(
                {
                    "API": {"pronunciation": "エーピーアイ低", "priority": 3},
                    "api": {"pronunciation": "エーピーアイ", "priority": 7},
                }
            )
        ],
        ["APIです"],
    ),
    (
        "equal_priority_first_file_wins",
        "With the same priority, the entry loaded first is kept.",
        [_v1({"API": "エーピーアイ"}), _v1({"api": "アピ"})],
        ["APIです"],
    ),
    (
        "higher_priority_later_file_wins",
        "A later file replaces an entry when its priority is higher.",
        [
            _v1({"API": "アピ"}),
            _v2({"API": {"pronunciation": "エーピーアイ", "priority": 8}}),
        ],
        ["APIです"],
    ),
    (
        "v2_priority_defaults_to_5",
        "A v2.0 object without 'priority' has priority 5: it keeps its place "
        "against a later v1.0 entry (5) and replaces an earlier priority 4.",
        [
            _v2(
                {
                    "GPU": {"pronunciation": "ジーピーユー"},
                    "TPU": {"pronunciation": "テプ", "priority": 4},
                }
            ),
            _v1({"gpu": "グプ"}),
            _v2({"TPU": {"pronunciation": "ティーピーユー"}}),
        ],
        ["GPUとTPU"],
    ),
    (
        "v2_comments_and_strings",
        "v2.0 keys starting with '//' are comments; v2.0 accepts plain string values.",
        [
            _v2(
                {
                    "// note": "ノート",
                    "CPU": "シーピーユー",
                    "GPU": {"pronunciation": "ジーピーユー", "priority": 6},
                }
            )
        ],
        ["CPU // note GPU"],
    ),
    (
        "sentence_with_several_keys",
        "Several kinds of keys in one Japanese sentence.",
        [
            _v2(
                {
                    "AI": {"pronunciation": "エーアイ", "priority": 9},
                    "API": {"pronunciation": "エーピーアイ", "priority": 9},
                    "GitHub": {"pronunciation": "ギットハブ", "priority": 9},
                    "C++": {"pronunciation": "シープラスプラス", "priority": 9},
                }
            )
        ],
        ["GitHubのAPIでAIとC++を使う", "AIはRAIDとMAILを読む"],
    ),
    (
        "tsv_format",
        "TSV lines are 'key<TAB>reading' with priority 5; empty lines and "
        "lines starting with '#' are skipped.",
        [
            _tsv(
                [
                    "# technical terms",
                    "",
                    "AI\tエーアイ",
                    "C++\tシープラスプラス",
                    "APIキー\tエーピーアイキー",
                    "api\tアピ",
                ]
            )
        ],
        ["AIです", "C++ is fast", "新APIキーとAPI"],
    ),
]


def _load_canonical_class() -> type:
    """Load ``CustomDictionary`` from the single file, without importing the
    whole ``piper_plus_g2p`` package (whose runtime deps CI may not have)."""
    name = "_piper_plus_g2p_custom_dict"
    spec = importlib.util.spec_from_file_location(name, CANONICAL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {CANONICAL}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module.CustomDictionary


def _tsv_entries(lines: list[str]) -> list[tuple[str, str]]:
    """Parse TSV lines the way the C# loader does."""
    entries = []
    for line in lines:
        if not line.strip() or line.startswith("#") or "\t" not in line:
            continue
        key, value = line.split("\t", 1)
        if key:
            entries.append((key, value))
    return entries


def _reversed_entries(dictionary: dict[str, Any]) -> dict[str, Any]:
    if dictionary["format"] == "tsv":
        return {**dictionary, "lines": list(reversed(dictionary["lines"]))}
    content = dictionary["content"]
    entries = dict(reversed(list(content["entries"].items())))
    return {**dictionary, "content": {**content, "entries": entries}}


def apply_case(
    cls: type, dictionaries: list[dict[str, Any]], texts: list[str]
) -> list[str]:
    """Load ``dictionaries`` in order into a Python dictionary and apply it."""
    d = cls(load_defaults=False)
    with tempfile.TemporaryDirectory() as tmp_name:
        # resolve(): macOS /var is a symlink, which the loader warns about.
        tmp = Path(tmp_name).resolve()
        for i, dictionary in enumerate(dictionaries):
            if dictionary["format"] == "tsv":
                for key, value in _tsv_entries(dictionary["lines"]):
                    d.add_word(key, value, 5)
                continue
            path = tmp / f"dict{i}.json"
            path.write_text(
                json.dumps(dictionary["content"], ensure_ascii=False),
                encoding="utf-8",
            )
            d.load_dictionary(str(path))
    return [d.apply_to_text(t) for t in texts]


def build() -> dict[str, Any]:
    cls = _load_canonical_class()
    ids = [case[0] for case in CASES]
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")

    cases = []
    for case_id, description, dictionaries, texts in CASES:
        expected = apply_case(cls, dictionaries, texts)
        flipped = apply_case(cls, [_reversed_entries(d) for d in dictionaries], texts)
        if flipped != expected:
            raise ValueError(
                f"case {case_id!r} depends on the order of the keys in a file "
                f"({expected} vs {flipped}); Go, Rust and C++ do not keep it"
            )
        cases.append(
            {
                "id": case_id,
                "description": description,
                "dictionaries": dictionaries,
                "inputs": [
                    {"text": t, "expected": e}
                    for t, e in zip(texts, expected, strict=True)
                ],
            }
        )

    return {
        "schema_version": 1,
        "comment": (
            "Custom-dictionary apply fixture (Issue #1085). Regenerate via "
            "`uv run python scripts/regenerate_custom_dict_fixture.py`. "
            "Expected text comes from the Python CustomDictionary "
            "(src/python/g2p/piper_plus_g2p/custom_dict.py, load_defaults=False). "
            "For each case a runtime writes every dictionary to a file "
            "(format json: the 'content' object; format tsv: 'lines' joined "
            "with newlines), loads the files in order into an empty "
            "dictionary, and applies it to each input. A runtime skips a case "
            "that uses a format it does not read (format_support)."
        ),
        "canonical": CANONICAL.relative_to(REPO_ROOT).as_posix(),
        "format_support": FORMAT_SUPPORT,
        "cases": cases,
    }


def consumer_problems(tests: list[str], root: Path = REPO_ROOT) -> list[str]:
    """Problems with the tests that compare a runtime with the fixture."""
    if not tests:
        return ["no test reads the fixture"]
    problems = []
    for rel in tests:
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: listed in CONSUMER_TESTS but does not exist")
        elif OUTPUT.name not in path.read_text(encoding="utf-8"):
            problems.append(f"{rel}: no longer reads {OUTPUT.name}")
    return problems


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="fail if the fixture is out of date"
    )
    args = parser.parse_args(argv)

    text = render(build())
    rel = OUTPUT.relative_to(REPO_ROOT).as_posix()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        if current != text:
            print(f"{rel} is out of date; run without --check")
            return 1
        problems = consumer_problems(CONSUMER_TESTS)
        if problems:
            print("\n".join(problems))
            return 1
        print(f"OK: {rel} is up to date")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
