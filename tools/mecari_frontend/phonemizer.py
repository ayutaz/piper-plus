"""Japanese phonemizer that uses Mecari instead of OpenJTalk.

Mecari's output is rendered as OpenJTalk-style labels and fed through
``piper_plus_g2p.japanese.labels_to_tokens``, so symbol insertion and the
A1/A2/A3 features follow exactly the same code path as the OpenJTalk frontend.
"""

from __future__ import annotations

from typing import Literal, Protocol

from piper_plus_g2p import register_language
from piper_plus_g2p.base import Phonemizer, ProsodyInfo
from piper_plus_g2p.japanese import _get_question_type, labels_to_tokens

from .labels import mecari_record_to_labels


Devoice = Literal["none", "rules"]


class MecariBackend(Protocol):
    def analyze(self, text: str) -> dict: ...


class MecariJapanesePhonemizer(Phonemizer):
    """Drop-in replacement for ``JapanesePhonemizer`` backed by Mecari."""

    def __init__(self, backend: MecariBackend, devoice: Devoice = "none"):
        self.backend = backend
        self.devoice = devoice

    @property
    def language_code(self) -> str:
        return "ja"

    def phonemize_with_prosody(
        self, text: str
    ) -> tuple[list[str], list[ProsodyInfo | None]]:
        text = self._sanitize_input(text)
        if not text.strip():
            return [], []
        record = self.backend.analyze(text)
        labels = mecari_record_to_labels(record, self.devoice)
        tokens, prosody = labels_to_tokens(labels, _get_question_type(text))
        if not any(p is not None for p in prosody):
            return [], []
        return tokens, prosody


def use_mecari_for_ja(
    backend: MecariBackend, devoice: Devoice = "none"
) -> MecariJapanesePhonemizer:
    """Register a Mecari phonemizer as ``"ja"`` in the default registry."""
    phonemizer = MecariJapanesePhonemizer(backend, devoice)
    register_language("ja", phonemizer)
    return phonemizer
