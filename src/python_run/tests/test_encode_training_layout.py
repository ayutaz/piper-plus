"""``PiperVoice.phonemes_to_ids`` writes the IDs the training side writes (Issue #1066).

``tests/fixtures/g2p/encode_training_layout.json`` holds phoneme tokens and the
IDs ``_post_process_ids`` (``src/python/piper_train/tools/
prepare_multilingual_dataset.py``) wrote for them with the 6-language
phoneme_id_map: ``BOS, PAD, (id, PAD)..., EOS``, no extra PAD after an id that
is itself PAD (the pause ``_``), and a token missing from the map dropped with
no PAD. A Japanese question ends with the ``?`` EOS, which the runtime reads
from ``SentencePhonemes.eos``. ``scripts/regenerate_encode_training_layout.py``
generates the fixture; the other runtimes' tests compare with it too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.phonemize.multilingual import SentencePhonemes  # noqa: E402
from piper_plus.phonemize.token_mapper import map_sequence  # noqa: E402
from piper_plus.voice import PiperVoice  # noqa: E402


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "encode_training_layout.json"
DOC = json.loads(FIXTURE.read_text(encoding="utf-8"))
CONFIG = json.loads((REPO_ROOT / DOC["phoneme_id_map"]).read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda case: case["name"])
def test_phonemes_to_ids_writes_the_training_ids(case):
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(CONFIG))  # type: ignore[arg-type]
    assert voice.config.phoneme_type == PhonemeType.MULTILINGUAL
    # MultilingualPhonemizer hands PiperVoice the PUA-mapped tokens and the
    # Japanese EOS of the sentence.
    phonemes = SentencePhonemes(map_sequence(case["tokens"]), eos=case["eos"])
    assert voice.phonemes_to_ids(phonemes) == case["expected_ids"]
