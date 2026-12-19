"""Portuguese BR / EU dialect parity (``docs/spec/pt-dialect-contract.toml``).

Reads ``tests/fixtures/g2p/pt_dialect_parity.json``, the tokens this package
(the canonical implementation) gives for each word under BR and EU. Every
runtime has the same test (the contract's ``[parity_tests]``). Here the words
also go through the registry with each code of the contract's
``[language_codes]``, so an alias that picks the wrong dialect fails too.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from piper_plus_g2p.portuguese import Dialect, PortuguesePhonemizer
from piper_plus_g2p.registry import get_phonemizer

_REPO_ROOT = Path(__file__).resolve().parents[4]
_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "g2p" / "pt_dialect_parity.json"
_CONTRACT = _REPO_ROOT / "docs" / "spec" / "pt-dialect-contract.toml"

_FIXTURE_KEY = {"pt-BR": "br", "pt-PT": "eu"}


def _examples() -> list[tuple[str, str, list[str], list[str]]]:
    data = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return [
        (case["phenomenon"], ex["word"], ex["br"], ex["eu"])
        for case in data["test_cases"]
        for ex in case["examples"]
    ]


def _language_codes() -> dict[str, str]:
    return tomllib.loads(_CONTRACT.read_text(encoding="utf-8"))["language_codes"]


def test_fixture_is_not_empty() -> None:
    assert _examples()


@pytest.mark.parametrize(
    ("phenomenon", "word", "br", "eu"),
    [pytest.param(*e, id=f"{e[0]}::{e[1]}") for e in _examples()],
)
def test_dialects_match_fixture(
    phenomenon: str, word: str, br: list[str], eu: list[str]
) -> None:
    assert PortuguesePhonemizer(dialect=Dialect.BR).phonemize(word) == br, phenomenon
    assert PortuguesePhonemizer(dialect=Dialect.EU).phonemize(word) == eu, phenomenon
    tokens, prosody = PortuguesePhonemizer(dialect=Dialect.EU).phonemize_with_prosody(
        word
    )
    assert tokens == eu and len(prosody) == len(eu), phenomenon


@pytest.mark.parametrize(("code", "dialect"), sorted(_language_codes().items()))
def test_contract_language_codes_read_the_fixture_dialect(
    code: str, dialect: str
) -> None:
    phonemizer = get_phonemizer(code)
    key = _FIXTURE_KEY[dialect]
    for _, word, br, eu in _examples():
        assert phonemizer.phonemize(word) == {"br": br, "eu": eu}[key], (code, word)
