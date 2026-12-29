"""Phoneme aliases in the Python runtime (docs/spec/phoneme-alias-contract.toml).

A model trained with phoneme aliases has extra ``phoneme_id_map`` keys that
point at the ids of existing keys, and ``phoneme_id_aliases`` (alias key ->
canonical key). The expected ids and names come from
``tests/fixtures/phoneme_aliases/cases.json``, generated from the training
side; nothing here is copied from the runtime's own output.

Every case goes through ``PiperVoice.load`` with a config written next to the
test model: the fixture's ``phoneme_id_map`` and ``phoneme_id_aliases`` on the
config of ``test/models/multilingual-test-medium.onnx`` (173 symbols, as the
fixture's map).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from piper_plus.input_checks import load_config_json
from piper_plus.timing import SPECIAL_PHONEME_IDS, build_phoneme_id_reverse_map
from piper_plus.voice import PiperVoice


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FIXTURE = _REPO_ROOT / "tests/fixtures/phoneme_aliases/cases.json"
_MODEL = _REPO_ROOT / "test/models/multilingual-test-medium.onnx"
_MODEL_CONFIG = _REPO_ROOT / "test/models/multilingual-test-medium.onnx.json"

_ERROR_PREFIX = "piper-plus: config: phoneme_id_aliases:"

pytestmark = pytest.mark.skipif(
    not _MODEL.is_file(), reason="test/models/multilingual-test-medium.onnx missing"
)


def _fixture() -> dict:
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


FIXTURE = _fixture()


def _alias_config() -> dict:
    config = json.loads(_MODEL_CONFIG.read_text(encoding="utf-8"))
    config["phoneme_id_map"] = copy.deepcopy(FIXTURE["phoneme_id_map"])
    config["phoneme_id_aliases"] = dict(FIXTURE["phoneme_id_aliases"])
    config["num_symbols"] = FIXTURE["num_symbols"]
    return config


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "alias-config.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def voice(tmp_path_factory) -> PiperVoice:
    path = _write_config(tmp_path_factory.mktemp("alias"), _alias_config())
    return PiperVoice.load(_MODEL, config_path=path)


# ---------------------------------------------------------------------------
# [encoding]: tokens -> ids, and text -> ids through the G2P
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", FIXTURE["token_cases"], ids=[c["name"] for c in FIXTURE["token_cases"]]
)
def test_token_case_ids(voice: PiperVoice, case: dict) -> None:
    assert voice.phonemes_to_ids(list(case["tokens"])) == case["phoneme_ids"]


@pytest.mark.parametrize(
    "case", FIXTURE["text_cases"], ids=[c["language"] for c in FIXTURE["text_cases"]]
)
def test_text_case_ids(voice: PiperVoice, case: dict) -> None:
    sentences = voice.phonemize(case["text"], language=case["language"])
    ids = [voice.phonemes_to_ids(s) for s in sentences]
    assert ids == [case["phoneme_ids"]]


# ---------------------------------------------------------------------------
# [reverse_map]: an id shows its canonical key, not an alias key
# ---------------------------------------------------------------------------


def test_reverse_map_skips_alias_keys() -> None:
    reverse = build_phoneme_id_reverse_map(
        FIXTURE["phoneme_id_map"],
        phoneme_id_aliases=FIXTURE["phoneme_id_aliases"],
    )
    got = {str(pid): reverse[int(pid)] for pid in FIXTURE["reverse_map_collisions"]}
    assert got == FIXTURE["reverse_map_collisions"]


_TIMING_CASES = [
    c for c in FIXTURE["text_cases"] if c["language"] in ("en", "pt", "es", "fr")
]


@pytest.mark.parametrize(
    "case", _TIMING_CASES, ids=[c["language"] for c in _TIMING_CASES]
)
def test_synthesize_with_timing_names_canonical_keys(
    voice: PiperVoice, case: dict
) -> None:
    _wav, timing = voice.synthesize_with_timing(case["text"], language=case["language"])
    assert timing is not None
    names = [p.phoneme for p in timing.phonemes]
    aliases = FIXTURE["phoneme_id_aliases"]
    assert not set(names) & set(aliases), names

    # The entries are the ids of the sentences that are not BOS / PAD / EOS,
    # in order; each id the fixture lists shows the fixture's name.
    ids = [
        pid
        for sentence in voice.phonemize(case["text"], language=case["language"])
        for pid in voice.phonemes_to_ids(sentence)
        if pid not in SPECIAL_PHONEME_IDS
    ]
    assert len(ids) == len(names)
    collisions = FIXTURE["reverse_map_collisions"]
    expected = [collisions.get(str(pid), name) for pid, name in zip(ids, names)]
    assert names == expected
    # The case reaches at least one id whose name an alias key would take.
    assert any(str(pid) in collisions for pid in ids)


# ---------------------------------------------------------------------------
# [config]: invalid phoneme_id_aliases fail the load
# ---------------------------------------------------------------------------


def _not_string_to_string(config: dict) -> None:
    config["phoneme_id_aliases"] = {" ": 7}


def _not_an_object(config: dict) -> None:
    config["phoneme_id_aliases"] = [[" ", "#"]]


def _alias_key_missing(config: dict) -> None:
    config["phoneme_id_aliases"]["@"] = "_"


def _canonical_key_missing(config: dict) -> None:
    del config["phoneme_id_map"]["#"]


def _other_ids(config: dict) -> None:
    config["phoneme_id_map"][" "] = [8]


@pytest.mark.parametrize(
    "corrupt",
    [
        _not_string_to_string,
        _not_an_object,
        _alias_key_missing,
        _canonical_key_missing,
        _other_ids,
    ],
)
def test_invalid_aliases_fail_the_load(tmp_path: Path, corrupt) -> None:
    config = _alias_config()
    corrupt(config)
    path = _write_config(tmp_path, config)
    with pytest.raises(ValueError) as e:
        PiperVoice.load(_MODEL, config_path=path)
    assert str(e.value).startswith(_ERROR_PREFIX), str(e.value)


def _alias_of_itself(config: dict) -> None:
    # A key no other alias points at, so its own entry is the one refused.
    config["phoneme_id_map"]["@"] = list(config["phoneme_id_map"]["#"])
    config["phoneme_id_aliases"]["@"] = "@"


def _alias_chain(config: dict) -> None:
    # "@" -> " " -> "#": the canonical key of "@" is itself an alias.
    config["phoneme_id_map"]["@"] = list(config["phoneme_id_map"][" "])
    config["phoneme_id_aliases"]["@"] = " "


@pytest.mark.parametrize(
    ("corrupt", "detail"),
    [
        (_alias_of_itself, 'canonical key "@" of "@" is itself an alias'),
        (_alias_chain, 'canonical key " " of "@" is itself an alias'),
    ],
    ids=["alias of itself", "alias chain"],
)
def test_canonical_key_that_is_an_alias_fails_the_load(
    tmp_path: Path, corrupt, detail: str
) -> None:
    # [config]: the reverse map skips alias keys, so a canonical key that is
    # itself an alias would leave its id without a name.
    config = _alias_config()
    corrupt(config)
    path = _write_config(tmp_path, config)
    expected = f"{_ERROR_PREFIX} {detail} [{path}]"
    with pytest.raises(ValueError) as e:
        PiperVoice.load(_MODEL, config_path=path)
    assert str(e.value) == expected
    with pytest.raises(ValueError) as e:
        load_config_json(path)
    assert str(e.value) == expected


def test_config_without_aliases_loads(tmp_path: Path) -> None:
    config = _alias_config()
    del config["phoneme_id_aliases"]
    voice = PiperVoice.load(_MODEL, config_path=_write_config(tmp_path, config))
    assert voice.config.phoneme_id_aliases == {}
