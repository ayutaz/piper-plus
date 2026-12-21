"""``PiperVoice.phonemes_to_ids`` writes the IDs the model was trained on.

Issue #1068. The layout is the one the training-side preprocessing writes to
``dataset.jsonl``; the runtime must not invent its own.

* multilingual / bilingual: ``_post_process_ids`` in
  ``src/python/piper_train/tools/prepare_multilingual_dataset.py`` (and
  ``PiperEncoder._post_process`` in ``piper_plus_g2p``):
  ``BOS, PAD, (id, PAD)..., EOS`` where an id that is itself PAD (the pause
  ``_``) gets no extra PAD. A Japanese question ending in ``?`` ends with
  ``?`` as the EOS, as in ``piper_train.preprocess`` (the 6-language
  Japanese data was made on that path); in other languages ``?`` is a
  phoneme followed by PAD and ``$``.
* openjtalk: ``piper_train.preprocess``: ``^`` + tokens, no PAD; a
  statement ends with ``$`` as before #300.

The training-side functions are not installed in the runtime test job, so
the sequences here are written out; ``src/python/tests/
test_runtime_phoneme_ids_parity.py`` feeds the same phonemes to the
training-side functions and the runtime and compares the IDs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PiperConfig  # noqa: E402
from piper_plus.phonemize.multilingual import SentencePhonemes  # noqa: E402
from piper_plus.phonemize.prosody import ProsodyPhonemes  # noqa: E402
from piper_plus.voice import PiperVoice  # noqa: E402


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
MULTILINGUAL_CONFIG = (
    REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
)

PAD, BOS, EOS, QUESTION = 0, 1, 2, 3
A, B, C = 10, 11, 12

ID_MAP = {
    "_": [PAD],
    "^": [BOS],
    "$": [EOS],
    "?": [QUESTION],
    "a": [A],
    "b": [B],
    "c": [C],
}


def _voice(phoneme_type: str, id_map: dict | None = None) -> PiperVoice:
    config = PiperConfig.from_dict(
        {
            "audio": {"sample_rate": 22050},
            "num_symbols": 256,
            "num_speakers": 1,
            "phoneme_type": phoneme_type,
            "phoneme_id_map": id_map or ID_MAP,
        }
    )
    return PiperVoice(session=None, config=config)  # type: ignore[arg-type]


@pytest.mark.parametrize("phoneme_type", ["multilingual", "bilingual"])
@pytest.mark.parametrize(
    ("phonemes", "expected"),
    [
        # PAD right after BOS, then one PAD after every phoneme.
        (["a", "b"], [BOS, PAD, A, PAD, B, PAD, EOS]),
        # A pause is the PAD id itself: no second PAD after it.
        (["a", "_", "b"], [BOS, PAD, A, PAD, PAD, B, PAD, EOS]),
        (["a", "_", "_", "b"], [BOS, PAD, A, PAD, PAD, PAD, B, PAD, EOS]),
        # A question mark stays a phoneme; EOS is still "$".
        (["a", "?"], [BOS, PAD, A, PAD, QUESTION, PAD, EOS]),
        # Unknown phonemes are dropped (with a warning), as before.
        (["a", "zz", "b"], [BOS, PAD, A, PAD, B, PAD, EOS]),
        ([], [BOS, PAD, EOS]),
    ],
)
def test_interspersed_layout(phoneme_type, phonemes, expected):
    assert _voice(phoneme_type).phonemes_to_ids(phonemes) == expected


@pytest.mark.parametrize("phoneme_type", ["multilingual", "bilingual"])
def test_bos_and_eos_in_the_input_are_not_added_twice(phoneme_type):
    """The Japanese phonemizer returns ``^ ... $``; the wrapper is added once."""
    voice = _voice(phoneme_type)
    assert voice.phonemes_to_ids(["^", "a", "b", "$"]) == [
        BOS,
        PAD,
        A,
        PAD,
        B,
        PAD,
        EOS,
    ]


def test_multi_id_phoneme_gets_one_pad_per_id():
    """``_post_process_ids`` pads after every ID, not after every phoneme."""
    id_map = dict(ID_MAP, x=[A, B])
    assert _voice("multilingual", id_map).phonemes_to_ids(["x"]) == [
        BOS,
        PAD,
        A,
        PAD,
        B,
        PAD,
        EOS,
    ]


def test_english_text_on_the_released_multilingual_config():
    """The 6-language test model: the IDs the Rust CLI also writes (#1066)."""
    pytest.importorskip("nltk")
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    sentences = voice.phonemize(
        "Hello world.", language_id=config["language_id_map"]["en"]
    )
    ids = voice.phonemes_to_ids([p for s in sentences for p in s])
    assert ids == [
        1, 0, 54, 0, 68, 0, 77, 0, 87, 0, 14, 0, 74, 0, 89, 0, 63, 0, 87, 0,
        72, 0, 75, 0, 77, 0, 40, 0, 91, 0, 2,
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# openjtalk: ``^`` + tokens, no PAD (``piper_train.preprocess``)
# ---------------------------------------------------------------------------

EMPHATIC = 4  # "?!" (PUA U+E016)
OPENJTALK_ID_MAP = dict(ID_MAP, **{"": [EMPHATIC]})


@pytest.mark.parametrize(
    ("phonemes", "expected"),
    [
        # What phonemize_japanese returns: one BOS, one EOS, no PAD.
        (["^", "a", "b", "$"], [BOS, A, B, EOS]),
        # A question marker is the EOS (training keeps it as the last ID).
        (["^", "a", "?"], [BOS, A, QUESTION]),
        (["^", "a", ""], [BOS, A, EMPHATIC]),
        # A pause stays as it is.
        (["^", "a", "_", "b", "$"], [BOS, A, PAD, B, EOS]),
        # Without the wrapper the runtime adds it.
        (["a", "b"], [BOS, A, B, EOS]),
        ([], [BOS, EOS]),
    ],
)
def test_openjtalk_layout(phonemes, expected):
    voice = _voice("openjtalk", OPENJTALK_ID_MAP)
    assert voice.phonemes_to_ids(phonemes) == expected


# ---------------------------------------------------------------------------
# multilingual: the EOS of a Japanese question (``piper_train.preprocess``)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phoneme_type", ["multilingual", "bilingual"])
@pytest.mark.parametrize(
    ("eos", "expected"),
    [
        ("$", [BOS, PAD, A, PAD, EOS]),
        # A Japanese "?" is the EOS: no PAD and no "$" after it.
        ("?", [BOS, PAD, A, PAD, QUESTION]),
        # preprocess looks up the raw "?!" / "?." / "?~", which are not keys
        # of the id map (they are PUA there), and ends with "$".
        ("\ue016", [BOS, PAD, A, PAD, EOS]),
        ("\ue017", [BOS, PAD, A, PAD, EOS]),
        ("\ue018", [BOS, PAD, A, PAD, EOS]),
    ],
)
def test_japanese_eos_of_a_sentence(phoneme_type, eos, expected):
    voice = _voice(phoneme_type, OPENJTALK_ID_MAP)
    assert voice.phonemes_to_ids(SentencePhonemes(["a"], eos=eos)) == expected


def test_sentence_phonemes_equality_includes_eos():
    """Two sentences with the same phonemes but another EOS give other IDs,
    so they are not equal; a plain list compares by its phonemes only."""
    question = SentencePhonemes(["a"], eos="?")

    assert question == SentencePhonemes(["a"], eos="?")
    assert not question != SentencePhonemes(["a"], eos="?")
    assert question != SentencePhonemes(["a"], eos="$")
    assert not question == SentencePhonemes(["a"], eos="$")
    assert question != SentencePhonemes(["b"], eos="?")

    assert question == ["a"]
    assert question == ["a"]
    assert not question != ["a"]
    assert question != ["b"]
    assert question != ("a",)

    # Equal to a list but mutable like one: not hashable.
    with pytest.raises(TypeError):
        hash(question)


def test_prosody_phonemes_equality_ignores_prosody():
    """Prosody rows do not change which phonemes a sentence has, so they
    do not take part in equality; a plain list compares by its phonemes."""
    rising = ProsodyPhonemes(["a", "i"], [(0, 1, 2), (1, 2, 2)])

    assert rising == ProsodyPhonemes(["a", "i"], [(-1, 1, 2), (0, 2, 2)])
    assert not rising != ProsodyPhonemes(["a", "i"], [(-1, 1, 2), (0, 2, 2)])
    assert rising == ProsodyPhonemes(["a", "i"])
    assert rising != ProsodyPhonemes(["a", "u"], [(0, 1, 2), (1, 2, 2)])
    assert not rising == ProsodyPhonemes(["a", "u"])

    assert rising == ["a", "i"]
    assert rising == ["a", "i"]
    assert not rising != ["a", "i"]
    assert rising != ["a"]
    assert rising != ("a", "i")

    with pytest.raises(TypeError):
        hash(rising)


def test_japanese_question_on_the_released_multilingual_config():
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]

    (question,) = voice.phonemize("元気ですか？", language_id=ja)
    assert isinstance(question, SentencePhonemes)
    assert question.eos == "?"
    assert "?" not in question
    assert voice.phonemes_to_ids(question)[-3:] == [10, PAD, QUESTION]

    (statement,) = voice.phonemize("元気です。", language_id=ja)
    assert statement.eos == "$"
    assert voice.phonemes_to_ids(statement)[-2:] == [PAD, EOS]

    # A plain list copy has no eos: it ends with "$".
    assert voice.phonemes_to_ids(list(question))[-2:] == [PAD, EOS]


@pytest.mark.parametrize(
    ("text", "eos"),
    [
        ("元気ですか？！", "\ue016"),
        ("元気ですか?.", "\ue017"),
        ("元気ですか?~", "\ue018"),
    ],
)
def test_japanese_compound_question_markers_are_one_sentence(text, eos):
    """The public text entry point keeps compound Japanese question markers."""
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]

    (phonemes,) = voice.phonemize(text, language_id=ja)
    assert isinstance(phonemes, SentencePhonemes)
    assert phonemes.eos == eos
    assert voice.phonemes_to_ids(phonemes)[-2:] == [PAD, EOS]


@pytest.mark.parametrize("text", ["元気ですか？ ！", "元気ですか。 English?!"])
def test_compound_markers_require_adjacent_japanese_text(text):
    """Whitespace and an English sentence keep the shared boundaries.

    The splitter keeps "English?!" whole since Issue #1079 (a run of
    terminators is one boundary), so both texts are two sentences.
    """
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]

    sentences = voice.phonemize(text, language_id=config["language_id_map"]["ja"])

    assert len(sentences) == 2


@pytest.mark.parametrize(
    ("text", "eos"),
    [
        ("元気ですか?!次です。", "\ue016"),
        ("元気ですか？！次です。", "\ue016"),
        ("元気ですか！？次です。", "\ue016"),
        ("元気ですか?.次です。", "\ue017"),
        ("元気ですか？。次です。", "\ue017"),
        ("元気ですか。？次です。", "\ue017"),
        ("元気ですか～？次です。", "\ue018"),
        ("元気ですか?~次です。", "\ue018"),
        ("元気ですか？～次です。", "\ue018"),
    ],
)
def test_every_compound_question_marker_ends_its_sentence(text, eos):
    """Each compound marker is the EOS of its sentence, and the text after
    it is the next sentence, whether the splitter or the merge keeps it."""
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]

    sentences = voice.phonemize(text, language_id=config["language_id_map"]["ja"])

    assert [s.eos for s in sentences] == [eos, "$"]


@pytest.mark.parametrize(
    "text",
    [
        "元気ですか?!次です。",
        "元気ですか?.次です。",
        "元気ですか？！次です。",
        "元気ですか！？次です。",
        "元気ですか？。次です。",
        "元気ですか。？次です。",
        "元気ですか～？次です。",
        "元気ですか？！」次です。",
        "本当?!本当？！",
    ],
)
def test_splitter_already_keeps_terminator_pairs(text):
    """A run of terminators is one boundary (Issue #1079), so the splitter
    keeps "?!", "？。" and the like whole and the merge has nothing to do.
    Only a marker whose second character is not a terminator ("?~",
    "？～") is still split, and the merge joins it."""
    from piper_plus.voice import _merge_japanese_compound_markers

    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]
    sentences = voice._split_sentences(text)

    merged = _merge_japanese_compound_markers(voice.config, text, sentences, ja)

    assert merged == sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("元気ですか?~次です。", ["元気ですか?~", "次です。"]),
        ("元気ですか？～次です。", ["元気ですか？～", "次です。"]),
    ],
)
def test_merge_joins_a_tilde_after_the_question_mark(text, expected):
    from piper_plus.voice import _merge_japanese_compound_markers

    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]
    sentences = voice._split_sentences(text)
    assert len(sentences) == 2

    merged = _merge_japanese_compound_markers(voice.config, text, sentences, ja)

    assert merged == expected


def test_compound_marker_does_not_consume_following_sentence():
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]

    sentences = voice.phonemize("元気ですか?~次です。", language_id=ja)

    assert len(sentences) == 2
    assert sentences[0].eos == "\ue018"
    assert sentences[1].eos == "$"


def test_english_question_keeps_its_question_mark_as_a_phoneme():
    pytest.importorskip("nltk")
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    (phonemes,) = voice.phonemize(
        "Is it raining?", language_id=config["language_id_map"]["en"]
    )
    assert phonemes.eos == "$"
    assert voice.phonemes_to_ids(phonemes)[-3:] == [QUESTION, PAD, EOS]
