"""The multilingual preprocess path writes each phoneme's prosody on its IDs.

``piper_train.preprocess`` (``_phonemize_batch_multilingual_impl``, the
``--language ja-en-...`` and ``multilingual`` / ``bilingual`` paths) encodes
the G2P tokens with ``PiperEncoder.encode_with_prosody``. The 6-language
``phoneme_id_map`` has no ``,`` or space: English text inside Japanese
(``AI、すごい。``) gives a ``,`` token that is dropped. The prosody used to be
laid on the IDs one entry per ID, so every Japanese phoneme after it got the
A1/A2/A3 of the phoneme before it, in an utterance whose language id is
Japanese (the language whose prosody reaches the model by default).
"""

from __future__ import annotations

import argparse
import queue as queue_mod
from pathlib import Path

import pytest


pytest.importorskip("torch", reason="torch required to import preprocess")

from piper_plus_g2p.base import ProsodyInfo  # noqa: E402
from piper_plus_g2p.encode.id_maps import get_phoneme_id_map  # noqa: E402
from piper_plus_g2p.encode.pua import map_token  # noqa: E402
from piper_train import preprocess  # noqa: E402


ID_MAP = get_phoneme_id_map("multilingual")


class _Queue:
    def __init__(self, items):
        self._items = list(items)

    def get(self):
        return self._items.pop(0)

    def task_done(self):
        pass


class _Fixed:
    """A phonemizer that returns the same tokens and prosody for any text."""

    def __init__(self, tokens, prosody):
        self._tokens = tokens
        self._prosody = prosody

    def phonemize_with_prosody(self, text):
        return list(self._tokens), list(self._prosody)


def _run(phonemizer, text: str, lang_parts=None):
    args = argparse.Namespace(
        debug=True,
        text_casing="ignore",
        energy_vad=True,
        phoneme_id_map=ID_MAP,
        timeout_seconds=0,
        skip_audio=True,
    )
    if lang_parts:
        args.lang_parts = lang_parts
    utt = preprocess.Utterance(text=text, audio_path=Path("utt00.wav"))
    out = queue_mod.Queue()
    preprocess._phonemize_batch_multilingual_impl(
        args, _Queue([[utt], None]), out, phonemizer, "test"
    )
    result = out.get_nowait()
    assert isinstance(result, preprocess.Utterance), result
    return result


def _phoneme_rows(utt):
    structural = {ID_MAP[s][0] for s in ("_", "^", "$", "?")}
    return [
        (i, p)
        for i, p in zip(utt.phoneme_ids, utt.prosody_features, strict=True)
        if i not in structural
    ]


def _d(n: int) -> dict:
    return {"a1": n, "a2": n, "a3": n}


@pytest.mark.unit
def test_dropped_comma_and_space_do_not_shift_the_prosody():
    tokens = ["k", ",", " ", "a", "ch", "i", "?"]
    prosody = [ProsodyInfo(n, n, n) for n in range(1, 7)] + [None]
    utt = _run(_Fixed(tokens, prosody), "x")

    assert "," not in ID_MAP and " " not in ID_MAP
    assert _phoneme_rows(utt) == [
        (ID_MAP["k"][0], _d(1)),
        (ID_MAP["a"][0], _d(4)),
        (ID_MAP[map_token("ch")][0], _d(5)),
        (ID_MAP["i"][0], _d(6)),
    ]
    assert utt.phoneme_ids[-1] == ID_MAP["?"][0]
    assert len(utt.phoneme_ids) == len(utt.prosody_features)


@pytest.mark.unit
def test_japanese_after_english_comma_keeps_its_prosody():
    """``AI、すごい。``: the language id is ja and すごい keeps its accent."""
    pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for ja G2P")
    from piper_plus_g2p.multilingual import MultilingualPhonemizer  # noqa: PLC0415

    languages = ["ja", "en", "zh", "es", "fr", "pt"]
    phonemizer = MultilingualPhonemizer(languages)
    text = "AI、すごい。"
    tokens, prosody = phonemizer.phonemize_with_prosody(text)
    assert "," in tokens  # the 、 after AI is an English comma, dropped

    # Each kept token's prosody, in order: the rows expected on its ID.
    expected = [
        (ID_MAP[map_token(t)][0], None if p is None else _d_from(p))
        for t, p in zip(tokens, prosody, strict=True)
        if t not in {"$", "?", "?!", "?.", "?~"} and map_token(t) in ID_MAP
    ]
    utt = _run(phonemizer, text, lang_parts=languages)

    assert utt.language_id == 0
    assert _phoneme_rows(utt) == expected


def _d_from(p: ProsodyInfo) -> dict:
    return {"a1": p.a1, "a2": p.a2, "a3": p.a3}
