"""``[[ phonemes ]]`` inline phoneme notation in the Python runtime (Issue #1087).

The rules are the C# ones (``InlinePhonemeParser``, ``RawPhonemeParser`` and
``InlinePhonemeAssembler``), written down with cases in the shared fixture
``tests/fixtures/phoneme_input/inline_cases.json``:

* ``parse_cases``: input -> text / phoneme segments
  (:func:`piper_plus.inline_phonemes.parse_inline_phonemes`).
* ``token_cases``: a phoneme string -> IDs, no framing
  (:func:`piper_plus.inline_phonemes.inline_phonemes_to_ids`).
* ``assembly_cases``: one utterance through ``PiperVoice`` with the stub G2P
  of ``text_phonemes``, checked as ``phonemes_to_ids(phonemize(...))``.
* ``raw_cases``: a ``--raw-phonemes`` line of the C++ / C# CLIs, checked here
  as the input ``[[ line ]]``.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PiperConfig  # noqa: E402
from piper_plus.phonemize.multilingual import SentencePhonemes  # noqa: E402
from piper_plus.text_splitter import split_sentences  # noqa: E402
from piper_plus.voice import PiperVoice  # noqa: E402


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/phoneme_input/inline_cases.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

# The layout name of the fixture -> the config's phoneme_type.
PHONEME_TYPES = {"openjtalk": "openjtalk", "multilingual": "multilingual"}


def _inline():
    # Imported here so that a missing module fails each test, not collection.
    from piper_plus import inline_phonemes

    return inline_phonemes


def _config(layout: str) -> PiperConfig:
    map_name = FIXTURE["layouts"][layout]["map"]
    return PiperConfig.from_dict(
        {
            "audio": {"sample_rate": 22050},
            "num_symbols": 256,
            "num_speakers": 1,
            "phoneme_type": PHONEME_TYPES[layout],
            "phoneme_id_map": FIXTURE["phoneme_id_maps"][map_name],
        }
    )


def _stub_g2p(layout: str):
    """The fixture's stub G2P, returning what the layout's real G2P returns.

    openjtalk: the Japanese G2P's ``["^", ..., EOS]``. multilingual: the
    ``SentencePhonemes`` of ``MultilingualPhonemizer`` (no BOS/EOS, the EOS
    in ``eos``).
    """
    table = FIXTURE["text_phonemes"][layout]

    def phonemize_text(sentence: str, language_hint: str | None = None):
        entry = table[sentence.strip()]
        if layout == "openjtalk":
            return ["^", *entry["tokens"], entry["eos"]]
        return SentencePhonemes(entry["tokens"], eos=entry["eos"])

    return phonemize_text


def _voice(layout: str, session=None) -> PiperVoice:
    voice = PiperVoice(session=session, config=_config(layout))  # type: ignore[arg-type]
    stub = _stub_g2p(layout)
    voice._text_phonemize_one_factory = lambda language_id=None: stub  # type: ignore[method-assign]
    return voice


def _segments(segments) -> list[dict]:
    return [{"phonemes": s.is_phonemes, "text": s.text} for s in segments]


# ---------------------------------------------------------------------------
# Fixture: parse_cases / token_cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", FIXTURE["parse_cases"], ids=[c["name"] for c in FIXTURE["parse_cases"]]
)
def test_parse_case(case):
    segments = _inline().parse_inline_phonemes(case["input"])
    assert _segments(segments) == case["segments"]


@pytest.mark.parametrize(
    "case", FIXTURE["token_cases"], ids=[c["name"] for c in FIXTURE["token_cases"]]
)
def test_token_case(case):
    id_map = FIXTURE["phoneme_id_maps"][case["map"]]
    assert _inline().inline_phonemes_to_ids(case["phonemes"], id_map) == case["ids"]


def test_unknown_symbols_are_logged(caplog):
    id_map = FIXTURE["phoneme_id_maps"]["ja"]
    with caplog.at_level("WARNING", logger="piper_plus.inline_phonemes"):
        _inline().inline_phonemes_to_ids("x kya", id_map)
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "'x'" in messages
    assert "'y'" in messages


def test_has_inline_phonemes():
    inline = _inline()
    assert inline.has_inline_phonemes("A [[ t ]]")
    assert inline.has_inline_phonemes("[[ ]]")
    assert not inline.has_inline_phonemes("a [[ b c")
    assert not inline.has_inline_phonemes("plain text")


# ---------------------------------------------------------------------------
# Fixture: assembly_cases through PiperVoice
# ---------------------------------------------------------------------------

ASSEMBLY_IDS = [c["name"] for c in FIXTURE["assembly_cases"]]


@pytest.mark.parametrize("case", FIXTURE["assembly_cases"], ids=ASSEMBLY_IDS)
def test_assembly_case_one_utterance(case):
    """The fixture's one utterance, through the per-sentence phonemizer."""
    voice = _voice(case["layout"])
    phonemes = voice._phonemize_one_factory()(case["input"])
    assert voice.phonemes_to_ids(phonemes) == case["ids"]


@pytest.mark.parametrize(
    "case", FIXTURE["raw_cases"], ids=[c["name"] for c in FIXTURE["raw_cases"]]
)
def test_raw_case_is_brackets_alone(case):
    """A ``--raw-phonemes`` line of the C++ / C# CLIs reads like ``[[ line ]]``.

    The Python runtime has no ``--raw-phonemes``; ``PiperVoice`` is the
    reference the fixture's ``raw_cases`` follow (``rules.raw``), including a
    multilingual line's own ``^`` / ``$`` and a line with no known token.
    """
    voice = _voice(case["layout"])
    sentences = voice.phonemize("[[ " + case["phonemes"] + " ]]")
    assert len(sentences) == 1
    assert voice.phonemes_to_ids(sentences[0]) == case["ids"]


@pytest.mark.parametrize(
    "case",
    FIXTURE["raw_blank_lines"],
    ids=[c["name"] for c in FIXTURE["raw_blank_lines"]],
)
def test_raw_blank_line_is_skipped_like_a_blank_cli_line(case):
    """``rules.raw``: a blank line is no utterance. The Python CLI reads each
    stdin line with ``line.strip()`` and skips it when nothing is left, and
    ``PiperVoice.phonemize`` gives no sentence for it."""
    assert case["line"].strip() == ""
    assert _voice("multilingual").phonemize(case["line"]) == []


@pytest.mark.parametrize(
    "case",
    FIXTURE["raw_non_blank_lines"],
    ids=[c["name"] for c in FIXTURE["raw_non_blank_lines"]],
)
def test_raw_non_blank_line_is_an_utterance(case):
    assert case["line"].strip() != ""


# These inputs hold a sentence end outside [[ ]] before more text, so
# phonemize() reads them as two sentences (see the test after the next).
SPLIT_BY_THE_SPLITTER = {
    "openjtalk_text_question_before_phonemes",
    "multilingual_phonemes_last_end_with_plain_eos",
}


@pytest.mark.parametrize(
    "case",
    [c for c in FIXTURE["assembly_cases"] if c["name"] not in SPLIT_BY_THE_SPLITTER],
    ids=[n for n in ASSEMBLY_IDS if n not in SPLIT_BY_THE_SPLITTER],
)
def test_assembly_case_through_phonemize(case):
    voice = _voice(case["layout"])
    sentences = voice.phonemize(case["input"])
    assert len(sentences) == 1
    assert voice.phonemes_to_ids(sentences[0]) == case["ids"]


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ("openjtalk", [[1, 12, 7, 3], [1, 11, 2]]),
        ("multilingual", [[1, 0, 13, 0, 10, 0, 3], [1, 0, 12, 0, 2]]),
    ],
)
def test_question_before_phonemes_is_two_sentences(layout, expected):
    """``ka? [[ o ]]``: the ``?`` outside the brackets still ends a sentence."""
    voice = _voice(layout)
    sentences = voice.phonemize("ka? [[ o ]]")
    assert [voice.phonemes_to_ids(s) for s in sentences] == expected


# ---------------------------------------------------------------------------
# Issue #1087 reproduction (real G2P)
# ---------------------------------------------------------------------------


def test_issue_1087_brackets_are_not_read_as_text():
    """``A [[ t ɛ s t ]]`` read ``[[``, ``]]`` and the IPA as English text."""
    config = _config("multilingual")
    voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
    sentences = voice.phonemize("A [[ t ɛ s t ]]")
    assert len(sentences) == 1
    phonemes = list(sentences[0])
    assert "[" not in phonemes
    assert "]" not in phonemes
    assert phonemes[-4:] == ["t", "ɛ", "s", "t"]
    ids = voice.phonemes_to_ids(sentences[0])
    assert ids[-9:] == [14, 0, 16, 0, 15, 0, 14, 0, 2]


def test_openjtalk_phonemes_only_needs_no_g2p():
    config = _config("openjtalk")
    voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
    sentences = voice.phonemize("[[ k o N n i ch i w a ]]")
    assert len(sentences) == 1
    assert voice.phonemes_to_ids(sentences[0]) == [
        1,
        12,
        11,
        13,
        15,
        8,
        23,
        8,
        14,
        7,
        2,
    ]


def test_openjtalk_japanese_text_with_phonemes():
    pytest.importorskip("pyopenjtalk")
    config = _config("openjtalk")
    voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
    (text_only,) = voice.phonemize("かかか")
    sentences = voice.phonemize("かかか [[ o i ]]")
    assert len(sentences) == 1
    # "[" / "]" here are the Japanese G2P's prosody marks, not the brackets:
    # the text's phonemes up to its EOS, then the block's, then "$".
    assert text_only[-1] == "$"
    assert list(sentences[0]) == [*text_only[:-1], "o", "i", "$"]


# ---------------------------------------------------------------------------
# Input without [[ ]] is untouched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["openjtalk", "multilingual"])
@pytest.mark.parametrize("text", ["ka", "ka?", "a [[ b c", "[[ a ] b ]]"])
def test_text_without_inline_phonemes_goes_to_the_g2p_as_is(layout, text):
    calls: list[str] = []
    sentinel = ["sentinel"]

    def recording(sentence: str, language_hint: str | None = None):
        calls.append(sentence)
        return sentinel

    voice = PiperVoice(session=None, config=_config(layout))  # type: ignore[arg-type]
    voice._text_phonemize_one_factory = lambda language_id=None: recording  # type: ignore[method-assign]
    assert voice._phonemize_one_factory()(text) is sentinel
    assert calls == [text]


# ---------------------------------------------------------------------------
# The sentence splitter cutting inside [[ ]]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[[ o ?! ]]", ["[[ o ?! ]]"]),
        ("[[ o ? ]] ka", ["[[ o ? ]] ka"]),
        ("x [[ a ?. b ]]", ["x [[ a ?. b ]]"]),
        ("[[ o ?~ ]]", ["[[ o ?~ ]]"]),
        ("A. [[ t . a ]] b. c", ["A.", "[[ t . a ]] b.", "c"]),
        ("[[ a . b . c ]]", ["[[ a . b . c ]]"]),
        # Unchanged: no boundary inside [[ ]].
        ("ka? [[ o ]]", ["ka?", "[[ o ]]"]),
        ("Hello. World!", ["Hello.", "World!"]),
        # An unclosed [[ is text, so its boundaries stay.
        ("a [[ b. c", ["a [[ b.", "c"]),
    ],
)
def test_split_sentences_keeps_inline_phonemes_whole(text, expected):
    """The splitter itself never cuts a block (Issue #1016)."""
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ("openjtalk", [1, 11, 24]),
        # The multilingual map lacks the ?! PUA symbol: "?" "!" is read, "!"
        # is not in the map, and "?" is a phoneme before the plain EOS.
        ("multilingual", [1, 0, 12, 0, 3, 0, 2]),
    ],
)
def test_phonemize_keeps_a_split_bracket_in_one_sentence(layout, expected):
    """``[[ o ?! ]]`` was split into ``[[ o ?``, ``!`` and ``]]``."""
    voice = _voice(layout)
    sentences = voice.phonemize("[[ o ?! ]]")
    assert [voice.phonemes_to_ids(s) for s in sentences] == [expected]


def _mock_session():
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        mock = MagicMock()
        mock.name = name
        inputs.append(mock)
    session.get_inputs.return_value = inputs
    output = MagicMock()
    output.name = "output"
    session.get_outputs.return_value = [output]
    session.run.return_value = [np.zeros((1, 1, 22050), dtype=np.float32)]
    return session


def test_stream_keeps_a_split_bracket_in_one_chunk():
    session = _mock_session()
    voice = _voice("openjtalk", session=session)
    chunks = list(voice.synthesize_stream_raw("[[ o ?! ]]"))
    assert len(chunks) == 1
    assert session.run.call_count == 1
    feed = session.run.call_args[0][1]
    ids = feed["input"][0].tolist()
    assert ids[0] == 1
    assert ids[-1] == 24
    assert 11 in ids


class TestInlineBlockScanCost:
    """``[[`` blocks are found in linear time (CodeQL py/polynomial-redos)."""

    _OLD_PATTERN = re.compile(r"\[\[\s*([^\]]*?)\s*\]\]")

    @pytest.mark.parametrize(
        "text",
        [
            "[[" + " " * 200_000,
            "[[" * 100_000,
            "[[" + " " * 100_000 + "]",
            ("[[ a ]" * 50_000),
        ],
    )
    def test_unclosed_blocks_are_scanned_quickly(self, text: str) -> None:
        start = time.perf_counter()
        inline = _inline()
        segments = inline.parse_inline_phonemes(text)
        inline.has_inline_phonemes(text)
        split_sentences(text)
        assert time.perf_counter() - start < 1.0
        assert segments == [inline.InlineSegment(False, text)]

    def test_matches_the_regex_it_replaced(self) -> None:
        inline = _inline()
        rng = random.Random(1087)
        alphabet = ["[", "]", " ", "\t", "　", "a", "k", "pau", "\n"]
        for _ in range(5000):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
            expected = []
            last = 0
            for match in self._OLD_PATTERN.finditer(text):
                if match.start() > last:
                    expected.append(
                        inline.InlineSegment(False, text[last : match.start()])
                    )
                expected.append(inline.InlineSegment(True, match.group(1).strip()))
                last = match.end()
            if last < len(text):
                expected.append(inline.InlineSegment(False, text[last:]))
            assert inline.parse_inline_phonemes(text) == expected, repr(text)
            assert inline.has_inline_phonemes(text) == (
                self._OLD_PATTERN.search(text) is not None
            ), repr(text)
