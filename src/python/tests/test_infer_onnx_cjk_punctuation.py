"""``infer_onnx`` with one Latin language reads CJK punctuation as ASCII.

``text_to_phoneme_ids_and_prosody`` is shared by the ``infer_onnx`` CLI
(``--language en``), the docker WebUI and the docker inference server. For
one Latin-script language it builds that language's own G2P
(``get_phonemizer("en")``), not ``MultilingualPhonemizer``, so the rewrite of
``docs/spec/cjk-punctuation-contract.toml`` [latin_segments] was skipped:
"Hello，world" lost its comma and was read as one word, while the Python
runtime, which always goes through ``MultilingualPhonemizer``, read it as
"Hello,world". The expected text comes from the contract's fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_train.infer_onnx import text_to_phoneme_ids_and_prosody


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "cjk_punctuation_cases.json"


def _cases() -> list[tuple[str, str, str]]:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    latin = {row["char"]: row["latin"] for row in fixture["neutral"]}
    return [
        (language, f"Hello{char}world", f"Hello{latin[char]}world")
        for language in fixture["latin_languages"]
        for char in ("，", "！", "？", "、", "。", "３", "　")
    ]


@pytest.mark.parametrize(("language", "text", "ascii_text"), _cases())
def test_one_latin_language_reads_cjk_punctuation_as_ascii(
    language: str, text: str, ascii_text: str
) -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def ids(value: str) -> list[int]:
        return text_to_phoneme_ids_and_prosody(
            value,
            config["phoneme_id_map"],
            language=language,
            language_id_map=config["language_id_map"],
            phoneme_type=config["phoneme_type"],
        )[0]

    assert ids(text) == ids(ascii_text)
