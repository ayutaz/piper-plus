"""The runtime ``CustomDictionary`` reads the shared dictionary formats.

``piper_plus.phonemize.japanese.CustomDictionary`` rewrites Japanese text
before G2P for OpenJTalk models, and ``get_default_dictionary()`` loads
``data/dictionaries/user_custom_dict.json`` (JSON v2.0) for it. Both have to
read the formats in docs/features/custom-dictionary.md and apply them with the
rules every other runtime follows, so this test reads the same fixture as the
Rust, Go, C#, C++ and ``piper_plus_g2p`` tests
(``tests/fixtures/dictionary/apply_cases.json``, built by
``scripts/regenerate_custom_dict_fixture.py``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.phonemize import japanese  # noqa: E402
from piper_plus.phonemize.japanese import (  # noqa: E402
    CustomDictionary,
    get_default_dictionary,
)


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "dictionary" / "apply_cases.json"
_USER_DICT = _REPO_ROOT / "data" / "dictionaries" / "user_custom_dict.json"
_DOC = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_CASES = [
    case
    for case in _DOC["cases"]
    if all(
        "python" in _DOC["format_support"][d["format"]] for d in case["dictionaries"]
    )
]


def _write(path: Path, content: dict) -> Path:
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return path


def test_fixture_has_python_cases() -> None:
    assert _CASES, "no case in apply_cases.json uses a format Python reads"


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_apply_matches_fixture(case: dict, tmp_path: Path) -> None:
    paths = [
        str(_write(tmp_path / f"dict{i}.json", dictionary["content"]))
        for i, dictionary in enumerate(case["dictionaries"])
    ]

    one_by_one = CustomDictionary()
    for path in paths:
        one_by_one.load_dictionary(path)
    together = CustomDictionary(paths)

    for item in case["inputs"]:
        assert one_by_one.apply(item["text"]) == item["expected"], (
            f"{case['id']}: {item['text']!r}"
        )
        assert together.apply_to_text(item["text"]) == item["expected"], (
            f"{case['id']}: {item['text']!r}"
        )


def test_legacy_replacements_are_still_read(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "legacy.json",
        {"replacements": {"AI": "エーアイ", "WiFi": "ワイファイ"}},
    )
    dictionary = CustomDictionary(str(path))

    assert len(dictionary.replacements) == 2
    assert dictionary.apply("AIとWiFiの設定") == "エーアイとワイファイの設定"
    # Same matching rules as the other formats: an ASCII key inside an ASCII
    # word is left alone.
    assert dictionary.apply("RAID") == "RAID"


def test_load_dictionary_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CustomDictionary().load_dictionary(str(tmp_path / "missing.json"))


def test_constructor_keeps_going_without_the_file(tmp_path: Path) -> None:
    dictionary = CustomDictionary(str(tmp_path / "missing.json"))
    assert dictionary.apply("AIです") == "AIです"


# ---------------------------------------------------------------------------
# The default dictionary (data/dictionaries/user_custom_dict.json)
# ---------------------------------------------------------------------------


def _user_entries() -> dict[str, str]:
    entries = json.loads(_USER_DICT.read_text(encoding="utf-8"))["entries"]
    return {
        key: value["pronunciation"] if isinstance(value, dict) else value
        for key, value in entries.items()
        if not key.startswith("//")
    }


@pytest.mark.skipif(not _USER_DICT.is_file(), reason="repository data/ not present")
def test_default_dictionary_loads_every_user_entry() -> None:
    dictionary = get_default_dictionary()

    assert dictionary is not None
    assert len(dictionary.replacements) == len(_user_entries()) > 0


@pytest.mark.skipif(not _USER_DICT.is_file(), reason="repository data/ not present")
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("音声合成の成功", "おんせいごうせいのせいこう"),
        ("MyCompanyの田中", "マイカンパニーのタナカ"),
    ],
)
def test_default_dictionary_replaces_text(text: str, expected: str) -> None:
    entries = _user_entries()
    # The expectation is written against the shipped template; fail loudly
    # if the template changes under it.
    assert entries["音声合成"] == "おんせいごうせい"
    assert entries["MyCompany"] == "マイカンパニー"

    assert get_default_dictionary().apply(text) == expected


@pytest.mark.skipif(not _USER_DICT.is_file(), reason="repository data/ not present")
def test_phonemize_japanese_uses_the_default_dictionary(monkeypatch) -> None:
    """The rewritten text, not the input, reaches OpenJTalk."""
    seen: list[str] = []
    real = japanese._phonemize_sentence_cached

    def _record(text: str, prosody: bool):
        seen.append(text)
        return real(text, prosody)

    monkeypatch.setattr(japanese, "_phonemize_sentence_cached", _record)
    japanese.phonemize_japanese("MyCompany", custom_dict=get_default_dictionary())

    assert seen and all("マイカンパニー" in text for text in seen), seen
