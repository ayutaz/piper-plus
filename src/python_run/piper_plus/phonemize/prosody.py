"""Phonemes that carry the A1/A2/A3 prosody of the G2P.

A model trained with ``--prosody-dim`` reads one ``[a1, a2, a3]`` row per
phoneme id (ONNX input ``prosody_features``). The training data holds the
rows ``piper_plus_g2p`` ``phonemize_with_prosody`` gives each phoneme; the
runtime G2P returns the same rows next to its phonemes, and
``PiperVoice`` puts them on the ids of each phoneme.
"""

from __future__ import annotations

from collections.abc import Iterable


# One row per phoneme: (a1, a2, a3), or None where the G2P has no value
# (BOS, EOS, pauses, pitch marks); the model then reads zeros.
ProsodyRow = tuple[int, int, int] | None


class ProsodyPhonemes(list):
    """A ``list[str]`` of phonemes and their prosody rows.

    ``prosody`` has one :data:`ProsodyRow` per phoneme, or is ``None`` when
    the phonemes have no prosody (the model then reads zeros, as before).
    Equality is that of the phonemes, so a plain ``list`` with the same
    phonemes compares equal. Slicing or copying gives a plain ``list``
    without ``prosody``.
    """

    __slots__ = ("prosody",)

    def __init__(
        self,
        phonemes: Iterable[str] = (),
        prosody: Iterable[ProsodyRow] | None = None,
    ) -> None:
        super().__init__(phonemes)
        self.prosody = None if prosody is None else list(prosody)
        if self.prosody is not None and len(self.prosody) != len(self):
            raise ValueError(
                f"{len(self.prosody)} prosody rows for {len(self)} phonemes"
            )

    # ``prosody`` describes how the phonemes are said, not which phonemes
    # they are, so it does not take part in equality: the phonemes alone
    # decide, also against a plain list, as before prosody was carried.
    # Defining ``__eq__`` leaves ``__hash__`` as None, as for ``list``.
    def __eq__(self, other: object) -> bool:
        return list.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return list.__ne__(self, other)

    __hash__ = None  # type: ignore[assignment]


def prosody_of(phonemes: Iterable[str]) -> list[ProsodyRow] | None:
    """The prosody rows of ``phonemes``, or None when it carries none."""
    return getattr(phonemes, "prosody", None)
