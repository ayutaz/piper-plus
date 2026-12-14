"""MecariJapanesePhonemizer: Mecari output through piper's label-driven core."""

import shutil

import pytest
from piper_plus_g2p import get_phonemizer, register_language
from piper_plus_g2p.japanese import JapanesePhonemizer

from mecari_frontend.phonemizer import MecariJapanesePhonemizer, use_mecari_for_ja

from .conftest import MECARI_EVAL

_SYMBOLS = {"_", "#", "[", "]", "?", "?!", "?.", "?~"}


def _part(pron, phrase_start=False, accent_type=0, has_accent=True):
    return {
        "pron": pron,
        "has_accent": has_accent,
        "phrase_start": phrase_start,
        "accent_type": accent_type,
    }


class FakeBackend:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def analyze(self, text):
        self.calls.append(text)
        return self.records[text]


QUESTION = {
    "tokens": [
        {"surface": "本当", "is_semiotic": False, "parts": [_part("ほんとー", True)]},
        {"surface": "ですか", "is_semiotic": False, "parts": [_part("ですか")]},
        {
            "surface": "？",
            "is_semiotic": False,
            "parts": [_part("sil", has_accent=False)],
        },
    ]
}


def test_question_marker():
    ph = MecariJapanesePhonemizer(FakeBackend({"本当ですか？": QUESTION}))
    tokens, prosody = ph.phonemize_with_prosody("本当ですか？")
    assert tokens[-1] == "?"
    assert "_" not in tokens
    assert len(tokens) == len(prosody)


@pytest.mark.parametrize("text", ["", "。", "…"])
def test_empty_and_symbols(text):
    empty = {"tokens": []}
    ph = MecariJapanesePhonemizer(FakeBackend({"。": empty, "…": empty}))
    assert ph.phonemize_with_prosody(text) == ([], [])


def test_language_code_and_phonemize():
    ph = MecariJapanesePhonemizer(FakeBackend({"本当ですか？": QUESTION}))
    assert ph.language_code == "ja"
    assert ph.phonemize("本当ですか？")[-1] == "?"


def test_registry_override():
    fake = FakeBackend({})
    try:
        ph = use_mecari_for_ja(fake, devoice="rules")
        assert get_phonemizer("ja") is ph
        assert ph.devoice == "rules"
    finally:
        register_language("ja", JapanesePhonemizer())


def _real_backend():
    from mecari_frontend.backend import MecariWasmBackend

    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    if not (MECARI_EVAL / "assets" / "wasm").exists():
        pytest.skip("mecari-eval WASM assets are missing")
    return MecariWasmBackend()


def _fold(tokens):
    return [t.lower() if len(t) == 1 else t for t in tokens if t not in _SYMBOLS]


@pytest.mark.integration
def test_numbers_and_latin():
    with _real_backend() as backend:
        tokens, prosody = MecariJapanesePhonemizer(backend).phonemize_with_prosody(
            "2026年12月に3.5kgのiPhoneを買った"
        )
    assert tokens
    assert len(tokens) == len(prosody)


@pytest.mark.integration
def test_compare_with_ojt_phonemes():
    text = "水をマレーシアから買わなくてはならないのです。"
    with _real_backend() as backend:
        mecari = MecariJapanesePhonemizer(backend).phonemize(text)
    ojt = JapanesePhonemizer().phonemize(text)
    assert _fold(mecari) == _fold(ojt)
