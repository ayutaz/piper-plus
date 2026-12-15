"""The encode-layout fixture holds the IDs the training side writes (Issue #1069).

``tests/fixtures/g2p/encode_training_layout.json`` gives phoneme tokens and the
IDs expected for them. The npm encoder (``src/wasm/g2p/src/encode.js``) and the
Rust ``PiperEncoder`` (``src/rust/piper-plus-g2p/src/encode.rs``) are tested
against it; this test ties each ``expected_ids`` to ``_post_process_ids`` in
``piper_train/tools/prepare_multilingual_dataset.py``, which wrote the
6-language datasets: ``BOS, PAD, (id, PAD)..., EOS``, no extra PAD after an id
that is itself PAD, and a token missing from the map dropped with no PAD.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.encode.pua import map_token
from piper_train.tools.prepare_multilingual_dataset import _post_process_ids


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "encode_training_layout.json"
DOC = json.loads(FIXTURE.read_text(encoding="utf-8"))
ID_MAP: dict[str, list[int]] = json.loads(
    (REPO_ROOT / DOC["phoneme_id_map"]).read_text(encoding="utf-8")
)["phoneme_id_map"]


def _training_ids(tokens: list[str], eos: str) -> list[int]:
    """IDs as ``_phonemize_single`` + ``_post_process_ids`` write them."""
    ids: list[int] = []
    for token in tokens:
        mapped = map_token(token)
        if mapped in ID_MAP:
            ids.extend(ID_MAP[mapped])
    out, _ = _post_process_ids(ids, [None] * len(ids), ID_MAP)
    if eos != "$":
        # piper_train.preprocess ends a Japanese question with its "?".
        out = out[: -len(ID_MAP["$"])] + ID_MAP[eos]
    return out


@pytest.mark.unit
@pytest.mark.parametrize("case", DOC["cases"], ids=lambda case: case["name"])
def test_fixture_matches_training_layout(case):
    assert case["expected_ids"] == _training_ids(case["tokens"], case["eos"])


@pytest.mark.unit
def test_fixture_covers_six_languages_and_edge_cases():
    languages = {case["language"] for case in DOC["cases"]}
    assert {"ja", "zh", "en", "es", "fr", "pt"} <= languages
    names = {case["name"] for case in DOC["cases"]}
    # A pause (its id is PAD) and a dropped symbol are where layouts differ.
    assert {"ja-pause", "unknown-symbol-dropped", "empty"} <= names
