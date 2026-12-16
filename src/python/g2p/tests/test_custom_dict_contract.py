"""Custom-dictionary apply contract (Issue #1085).

Reads ``tests/fixtures/dictionary/apply_cases.json``, which
``scripts/regenerate_custom_dict_fixture.py`` builds from this package's
``CustomDictionary``. The Rust, Go, C# and C++ dictionaries read the same
fixture; this test keeps the canonical Python side in step with it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.custom_dict import CustomDictionary

_REPO_ROOT = Path(__file__).resolve().parents[4]
_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "dictionary" / "apply_cases.json"
_DOC = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_CASES = [
    case
    for case in _DOC["cases"]
    if all(
        "python" in _DOC["format_support"][d["format"]] for d in case["dictionaries"]
    )
]


def test_fixture_has_python_cases() -> None:
    assert _CASES, "no case in apply_cases.json uses a format Python reads"


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_apply_matches_fixture(case: dict, tmp_path: Path) -> None:
    d = CustomDictionary(load_defaults=False)
    for i, dictionary in enumerate(case["dictionaries"]):
        path = tmp_path.resolve() / f"dict{i}.json"
        path.write_text(
            json.dumps(dictionary["content"], ensure_ascii=False), encoding="utf-8"
        )
        d.load_dictionary(str(path))
    for item in case["inputs"]:
        assert d.apply_to_text(item["text"]) == item["expected"], (
            f"{case['id']}: {item['text']!r}"
        )
