"""``PiperEncoder.encode_with_prosody`` puts each token's prosody on its IDs.

A token can give no ID (a symbol missing from ``phoneme_id_map`` is
dropped, as ``,`` and `` `` are in the 6-language map) or more than one (an
id map value with several IDs, or a token that stays several characters
after the PUA mapping). The prosody list used to be laid on the IDs one
entry per ID, cut or padded to their number, so after a dropped token every
later phoneme got the prosody of the token before it.

Each ID must carry the prosody of the token it came from, and the prosody
of a dropped token is dropped with it: the alignment of
``piper_train.tools.prepare_multilingual_dataset`` and of the Python
runtime (``PiperVoice``).
"""

from __future__ import annotations

import warnings

import pytest

from piper_plus_g2p.base import ProsodyInfo
from piper_plus_g2p.encode import PiperEncoder
from piper_plus_g2p.encode.pua import map_token

CH = map_token("ch")  # a PUA symbol: one character, one key of the map

ID_MAP: dict[str, list[int]] = {
    "_": [0],
    "^": [1],
    "$": [2],
    "?": [3],
    "a": [10],
    "k": [11],
    "x": [12, 13],  # one symbol, two IDs
    CH: [14],
    "z": [15],
}


def _p(n: int) -> ProsodyInfo:
    return ProsodyInfo(a1=n, a2=n, a3=n)


def _phoneme_rows(ids, prosody):
    """(id, prosody) of the phoneme IDs, without BOS / PAD / EOS."""
    structural = {0, 1, 2, 3}
    return [(i, p) for i, p in zip(ids, prosody, strict=True) if i not in structural]


def _encode(tokens, prosody, eos="$"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "zz" has no PUA mapping
        return PiperEncoder(ID_MAP).encode_with_prosody(tokens, prosody, eos)


def test_dropped_token_takes_its_prosody_with_it():
    """``,`` and `` `` are not in the map: ``a`` keeps the prosody of ``a``."""
    ids, prosody = _encode(["k", ",", " ", "a"], [_p(1), _p(2), _p(3), _p(4)])
    assert _phoneme_rows(ids, prosody) == [(11, _p(1)), (10, _p(4))]


def test_token_with_several_ids_puts_its_prosody_on_each():
    ids, prosody = _encode(["x", "a"], [_p(1), _p(2)])
    assert _phoneme_rows(ids, prosody) == [(12, _p(1)), (13, _p(1)), (10, _p(2))]


def test_unmapped_multi_character_token_puts_its_prosody_on_each_id():
    """``zz`` has no PUA symbol and is looked up one character at a time."""
    ids, prosody = _encode(["zz", "a"], [_p(1), _p(2)])
    assert _phoneme_rows(ids, prosody) == [(15, _p(1)), (15, _p(1)), (10, _p(2))]


def test_pua_token_keeps_its_prosody():
    ids, prosody = _encode(["ch", ",", "a"], [_p(1), _p(2), _p(3)])
    assert _phoneme_rows(ids, prosody) == [(14, _p(1)), (10, _p(3))]


def test_full_layout_with_dropped_and_multi_id_tokens():
    """BOS, PAD, (id, PAD)..., EOS with the prosody of each ID's token."""
    ids, prosody = _encode(
        ["k", ",", "x", " ", "a"], [_p(1), _p(2), _p(3), _p(4), _p(5)], eos="?"
    )
    assert ids == [1, 0, 11, 0, 12, 0, 13, 0, 10, 0, 3]
    assert prosody == [
        None,
        None,
        _p(1),
        None,
        _p(3),
        None,
        _p(3),
        None,
        _p(5),
        None,
        None,
    ]


def test_none_prosody_of_a_token_stays_on_its_ids():
    ids, prosody = _encode([",", "x", "a"], [_p(1), None, _p(2)])
    assert _phoneme_rows(ids, prosody) == [(12, None), (13, None), (10, _p(2))]


@pytest.mark.parametrize("prosody_len", [1, 3])
def test_prosody_list_of_another_length_is_an_error(prosody_len):
    """One prosody entry per token: another length cannot be aligned."""
    with pytest.raises(ValueError, match="prosody"):
        _encode(["k", "a"], [_p(1)] * prosody_len)
