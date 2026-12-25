"""``PiperEncoder`` writes the phoneme IDs the training side writes (Issue #1066).

``tests/fixtures/g2p/encode_training_layout.json`` holds phoneme tokens and the
IDs ``_post_process_ids`` (``src/python/piper_train/tools/
prepare_multilingual_dataset.py``) wrote for them with the 6-language
phoneme_id_map: ``BOS, PAD, (id, PAD)..., EOS``, no extra PAD after an id that
is itself PAD (the pause ``_``), and a token missing from the map dropped with
no PAD. ``scripts/regenerate_encode_training_layout.py`` generates it; the
other runtimes' tests compare their encoders with the same fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.base import ProsodyInfo
from piper_plus_g2p.encode import PiperEncoder

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "encode_training_layout.json"
DOC = json.loads(FIXTURE.read_text(encoding="utf-8"))
ID_MAP: dict[str, list[int]] = json.loads(
    (REPO_ROOT / DOC["phoneme_id_map"]).read_text(encoding="utf-8")
)["phoneme_id_map"]


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda case: case["name"])
def test_encode_writes_the_training_ids(case):
    encoder = PiperEncoder(ID_MAP)
    ids = encoder.encode(case["tokens"], eos_token=case["eos"])
    assert ids == case["expected_ids"]


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda case: case["name"])
def test_encode_with_prosody_writes_the_same_ids(case):
    encoder = PiperEncoder(ID_MAP)
    prosody = [ProsodyInfo(a1=i + 1, a2=1, a3=1) for i in range(len(case["tokens"]))]
    ids, features = encoder.encode_with_prosody(
        case["tokens"], prosody, eos_token=case["eos"]
    )
    assert ids == case["expected_ids"]
    assert len(features) == len(ids)
