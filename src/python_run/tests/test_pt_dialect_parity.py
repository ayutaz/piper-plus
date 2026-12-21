"""Portuguese BR vs EU dialect parity test (Python canonical + runtime).

Drives the per-phenomenon BR/EU post-processing in
`piper_plus_g2p.portuguese.PortuguesePhonemizer` (canonical) and in
`piper_plus.phonemize.portuguese` (the runtime mirror, which works on
PUA-mapped tokens) from a runtime-neutral JSON fixture
(`tests/fixtures/g2p/pt_dialect_parity.json`). The same fixture is
intended for reuse by Rust/Go/C#/C++/WASM ports (the path is stable so
they can pin it directly).

The fixture is checked against `docs/spec/pt-dialect-contract.toml`: its
phenomena are the contract's `[[implementation.differences]]`, its
`canonical_runtime` is the contract's `[implementation].canonical`, every
`[language_codes]` entry resolves to the contracted dialect, and the
EU-only `[implementation.phoneme_inventory].new_phonemes` show up in EU
output only.

Why a per-phenomenon fixture? `docs/spec/pt-dialect-contract.toml`
enumerates 5 canonical phonological differences; a single-list "input ->
expected tokens" fixture would let a regression in one phenomenon pass
silently as long as another phenomenon's words still matched. Grouping
by phenomenon means a runtime can skip / xfail a single block while the
remaining 4 continue to gate.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/g2p/pt_dialect_parity.json"
CONTRACT_PATH = REPO_ROOT / "docs/spec/pt-dialect-contract.toml"

# The one phenomenon whose BR and EU output agree today (see its
# spec_mechanism in the fixture): BR never produces the `h` allophone.
_NO_OBSERVABLE_DIFF_PHENOMENON = "Strong /r/ and word-final r"


def _load_fixture() -> dict:
    if not FIXTURE_PATH.exists():
        pytest.skip(f"fixture missing: {FIXTURE_PATH}")
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _phonemize(phonemizer, word: str) -> list[str]:
    """Normalize PhonemizeResult / list-of-tokens return shapes."""
    result = phonemizer.phonemize(word)
    if hasattr(result, "tokens"):
        return list(result.tokens)
    if isinstance(result, list):
        return list(result)
    raise TypeError(f"unexpected phonemize() return type: {type(result).__name__}")


def _load_contract() -> dict:
    return tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fixture() -> dict:
    return _load_fixture()


@pytest.fixture(scope="module")
def contract() -> dict:
    return _load_contract()


def _examples(fixture: dict):
    for case in fixture["test_cases"]:
        yield from case["examples"]


@pytest.fixture(scope="module")
def phonemizers():
    try:
        from piper_plus_g2p.portuguese import Dialect, PortuguesePhonemizer
    except ImportError as exc:
        pytest.skip(f"piper_plus_g2p not importable: {exc}")
    return {
        "br": PortuguesePhonemizer(dialect=Dialect.BR),
        "eu": PortuguesePhonemizer(dialect=Dialect.EU),
    }


def test_fixture_phenomena_match_contract(fixture, contract):
    """The fixture covers exactly the contract's [[implementation.differences]]."""
    expected = {d["phenomenon"] for d in contract["implementation"]["differences"]}
    actual = {tc["phenomenon"] for tc in fixture["test_cases"]}
    assert expected, f"{CONTRACT_PATH.name} declares no [[implementation.differences]]"
    assert actual == expected, (
        f"phenomenon coverage drift: missing={sorted(expected - actual)}, "
        f"extra={sorted(actual - expected)} — keep "
        f"{FIXTURE_PATH.relative_to(REPO_ROOT).as_posix()} in sync with "
        f"{CONTRACT_PATH.relative_to(REPO_ROOT).as_posix()}"
    )
    assert _NO_OBSERVABLE_DIFF_PHENOMENON in expected


def test_fixture_points_at_contract(fixture, contract):
    """spec_source / canonical_runtime name the contract and its canonical file."""
    assert fixture["spec_source"] == CONTRACT_PATH.relative_to(REPO_ROOT).as_posix()
    canonical = contract["implementation"]["canonical"]
    assert fixture["canonical_runtime"] == canonical
    assert contract["runtimes"]["python_canonical"] == canonical


def test_contract_language_codes_resolve_to_dialect(contract):
    """Every [language_codes] entry resolves to the contracted dialect."""
    try:
        from piper_plus_g2p.portuguese import Dialect
        from piper_plus_g2p.registry import get_phonemizer
    except ImportError as exc:
        pytest.skip(f"piper_plus_g2p not importable: {exc}")
    dialect_of = {"pt-BR": Dialect.BR, "pt-PT": Dialect.EU}
    codes = contract["language_codes"]
    assert set(codes.values()) == set(dialect_of), codes
    for code, target in codes.items():
        assert get_phonemizer(code).dialect == dialect_of[target], (
            f"language code {code!r} must select {target} "
            f"({CONTRACT_PATH.name} [language_codes])"
        )


def test_eu_only_phonemes_appear_in_eu_output_only(fixture, contract):
    """[implementation.phoneme_inventory].new_phonemes are EU-only symbols."""
    new_phonemes = set(contract["implementation"]["phoneme_inventory"]["new_phonemes"])
    assert new_phonemes
    br_tokens = {t for ex in _examples(fixture) for t in ex["br"]}
    eu_tokens = {t for ex in _examples(fixture) for t in ex["eu"]}
    assert not new_phonemes & br_tokens, sorted(new_phonemes & br_tokens)
    assert new_phonemes <= eu_tokens, sorted(new_phonemes - eu_tokens)


def test_fixture_examples_are_well_formed(fixture):
    """Each example must declare word + br + eu (non-empty lists of strings)."""
    for case in fixture["test_cases"]:
        for ex in case["examples"]:
            assert "word" in ex and isinstance(ex["word"], str) and ex["word"]
            for dialect in ("br", "eu"):
                assert dialect in ex, f"example missing {dialect!r}: {ex}"
                tokens = ex[dialect]
                assert isinstance(tokens, list) and tokens, (
                    f"example {ex['word']!r}.{dialect} must be a non-empty list"
                )
                assert all(isinstance(t, str) for t in tokens), (
                    f"example {ex['word']!r}.{dialect} must be list[str]"
                )


@pytest.mark.parametrize(
    "phenomenon,word,expected",
    [
        # Flattened (phenomenon, word, expected-br-tokens) triples for BR
        # so pytest reports a clear nodeid per failing word.
        pytest.param(
            case["phenomenon"],
            ex["word"],
            ex["br"],
            id=f"BR::{case['phenomenon']}::{ex['word']}",
        )
        for case in _load_fixture()["test_cases"]
        for ex in case["examples"]
    ],
)
def test_pt_br_dialect_matches_fixture(phonemizers, phenomenon, word, expected):
    """BR phonemizer must produce the fixture-pinned tokens for each word."""
    actual = _phonemize(phonemizers["br"], word)
    assert actual == expected, (
        f"BR drift on {phenomenon!r}/{word!r}: got {actual}, want {expected}"
    )


@pytest.mark.parametrize(
    "phenomenon,word,expected",
    [
        pytest.param(
            case["phenomenon"],
            ex["word"],
            ex["eu"],
            id=f"EU::{case['phenomenon']}::{ex['word']}",
        )
        for case in _load_fixture()["test_cases"]
        for ex in case["examples"]
    ],
)
def test_pt_eu_dialect_matches_fixture(phonemizers, phenomenon, word, expected):
    """EU phonemizer must produce the fixture-pinned tokens for each word."""
    actual = _phonemize(phonemizers["eu"], word)
    assert actual == expected, (
        f"EU drift on {phenomenon!r}/{word!r}: got {actual}, want {expected}"
    )


def test_br_eu_differ_on_documented_phenomena(fixture, phonemizers):
    """Sanity-check: every phenomenon EXCEPT 'Strong /r/ ...' must show at
    least one example where BR != EU. The /r/ phenomenon is currently
    BR=EU because the BR implementation does not produce 'h' allophones
    — this is documented in the fixture's spec_mechanism field.
    """
    for case in fixture["test_cases"]:
        phenomenon = case["phenomenon"]
        diffs = [
            ex
            for ex in case["examples"]
            if _phonemize(phonemizers["br"], ex["word"])
            != _phonemize(phonemizers["eu"], ex["word"])
        ]
        if phenomenon == _NO_OBSERVABLE_DIFF_PHENOMENON:
            # No observable difference today — documented in spec_mechanism.
            continue
        assert diffs, (
            f"phenomenon {phenomenon!r} produced zero BR/EU diffs across "
            f"{len(case['examples'])} examples — either the implementation "
            "regressed or the fixture words no longer trigger the rule"
        )


# ---------------------------------------------------------------------------
# Runtime mirror (`piper_plus.phonemize.portuguese`)
# ---------------------------------------------------------------------------
# The runtime holds BR's tʃ / dʒ as one PUA codepoint each before the EU
# pass runs, so a rule that asks "is the next token a consonant?" must
# count those codepoints as consonants (estilo, festival, altitude,
# soltinho). Its output is the canonical tokens after `map_sequence`.


def _runtime_params(dialect: str):
    return [
        pytest.param(
            case["phenomenon"],
            ex["word"],
            ex[dialect],
            id=f"runtime-{dialect.upper()}::{case['phenomenon']}::{ex['word']}",
        )
        for case in _load_fixture()["test_cases"]
        for ex in case["examples"]
    ]


@pytest.fixture(scope="module")
def runtime_portuguese():
    from piper_plus.phonemize import portuguese
    from piper_plus.phonemize.token_mapper import map_sequence

    return portuguese, map_sequence


@pytest.mark.parametrize("phenomenon,word,expected", _runtime_params("br"))
def test_runtime_pt_br_matches_fixture(runtime_portuguese, phenomenon, word, expected):
    portuguese, map_sequence = runtime_portuguese
    want = map_sequence(["^", *expected, "$"])
    assert portuguese.phonemize_portuguese(word) == want, (
        f"runtime BR drift on {phenomenon!r}/{word!r}"
    )
    tokens, _ = portuguese.phonemize_portuguese_with_prosody(word)
    assert tokens == want


@pytest.mark.parametrize("phenomenon,word,expected", _runtime_params("eu"))
def test_runtime_pt_eu_matches_fixture(runtime_portuguese, phenomenon, word, expected):
    portuguese, map_sequence = runtime_portuguese
    want = map_sequence(["^", *expected, "$"])
    assert portuguese.phonemize_european_portuguese(word) == want, (
        f"runtime EU drift on {phenomenon!r}/{word!r}"
    )
    tokens, _ = portuguese.phonemize_european_portuguese_with_prosody(word)
    assert tokens == want


_FIXTURE_KEY = {"pt-BR": "br", "pt-PT": "eu"}


@pytest.mark.parametrize("with_prosody", [False, True])
@pytest.mark.parametrize(
    ("code", "dialect"), sorted(_load_contract()["language_codes"].items())
)
def test_runtime_multilingual_accepts_contract_language_codes(
    fixture, code, dialect, with_prosody
):
    """Every [language_codes] code reads Portuguese with its contracted dialect.

    `MultilingualPhonemizer` takes the codes the contract lists, as the
    training-side registry does: `pt` / `pt-BR` / `pt-br` are BR and
    `pt-PT` / `pt-pt` are EU.
    """
    from piper_plus.phonemize.multilingual import MultilingualPhonemizer
    from piper_plus.phonemize.token_mapper import map_sequence

    mp = MultilingualPhonemizer(
        languages=[code], default_latin_language=code, with_prosody=with_prosody
    )
    key = _FIXTURE_KEY[dialect]
    for ex in _examples(fixture):
        result = mp.phonemize(ex["word"])
        assert list(result) == map_sequence(ex[key]), (code, ex["word"])
        if with_prosody:
            assert len(result.prosody) == len(result), (code, ex["word"])
