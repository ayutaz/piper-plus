"""SSML synthesis contract: PiperVoice's SSML path (#1080).

Reads ``synthesis_cases`` from ``tests/fixtures/ssml/contract.json`` (the
``[synthesis]`` section of ``docs/spec/ssml-contract.toml``). The Python
runtime's ``PiperVoice._synthesize_ssml_segments`` is the reference the other
runtimes follow:

* a segment with text is synthesized with ``length_scale * segment rate`` and
  no per-segment short-text padding;
* a ``<break>`` adds ``round_half_even(sample_rate * break_ms / 1000)`` zero
  samples;
* when there is any output, ``round_half_even(sentence_silence * sample_rate)``
  zero samples are added once at the end.

Each case goes through the public entry point ``synthesize_stream_raw`` with a
fake model: the phonemizer passes the segment text through, and
``synthesize_ids_to_raw`` records ``(text, length_scale)`` and returns a
one-sample marker. The recorded speech steps must equal the fixture's, and
the output bytes must equal the fixture's steps laid out in order (a marker
per speech step, ``samples * 2`` zero bytes per silence step). Consecutive
silences are only checked as their sum, because the output is one chunk.
Both the canonical parser (``piper_plus_g2p``) and the runtime's bundled
fallback parser are used.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from piper_plus.config import PhonemeType, PiperConfig
from piper_plus.phonemize import ssml as runtime_ssml
from piper_plus.voice import PiperVoice


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "ssml" / "contract.json"
RUNTIME_SSML_PATH = (
    REPO_ROOT / "src" / "python_run" / "piper_plus" / "phonemize" / "ssml.py"
)
MARKER = b"\x01\x00"  # one int16 sample of value 1
RATE_TOLERANCE = 1e-9
_MISSING = object()


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


SYNTHESIS_CASES = _fixture()["synthesis_cases"]
CASE_IDS = [case["id"] for case in SYNTHESIS_CASES]
# Plain text: int(sentence_silence * sample_rate) samples after each sentence
# (binary64 product, truncated), unlike the SSML path's round-half-even.
PLAIN_SILENCE_CASES = _fixture()["plain_sentence_silence_cases"]
PLAIN_IDS = [case["id"] for case in PLAIN_SILENCE_CASES]


@pytest.fixture(scope="module")
def fallback_process_ssml():
    """``process_ssml`` of the runtime module loaded without ``piper_plus_g2p``."""
    blocked = {"piper_plus_g2p": None, "piper_plus_g2p.ssml": None}
    saved = {name: sys.modules.get(name, _MISSING) for name in blocked}
    mod_name = "_piper_plus_runtime_ssml_fallback_synthesis"
    try:
        sys.modules.update(blocked)
        spec = importlib.util.spec_from_file_location(mod_name, RUNTIME_SSML_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():
            if value is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    assert module.SSMLParser.__module__ == mod_name
    yield module.process_ssml
    sys.modules.pop(mod_name, None)


def _make_voice(sample_rate: int) -> tuple[PiperVoice, list[tuple[str, float]]]:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=sample_rate,
        length_scale=1.0,
        noise_scale=0.4,
        noise_w=0.5,
        phoneme_id_map={"_": [0], "^": [1], "$": [2]},
        phoneme_type=PhonemeType.MULTILINGUAL,
    )
    voice = PiperVoice(session=MagicMock(), config=config)
    calls: list[tuple[str, float]] = []

    # The phonemizer passes the segment text through to the "ids", and the
    # model records it with the length_scale it was given.
    voice._phonemize_one_factory = lambda _language_id: lambda text, **_kwargs: [text]
    voice._phonemes_to_ids_and_prosody = lambda phonemes: (phonemes, None)

    def fake_synthesize_ids_to_raw(phoneme_ids, **kwargs):
        calls.append((phoneme_ids[0], kwargs["length_scale"]))
        return MARKER

    voice.synthesize_ids_to_raw = fake_synthesize_ids_to_raw
    return voice, calls


def _expected_bytes(expected: list[dict]) -> bytes:
    return b"".join(
        MARKER if "speech" in step else bytes(step["silence"] * 2) for step in expected
    )


def _assert_case(case: dict, length_scale: float = 1.0) -> None:
    voice, calls = _make_voice(case["sample_rate"])

    chunks = list(
        voice.synthesize_stream_raw(
            case["ssml"],
            length_scale=length_scale,
            sentence_silence=case["sentence_silence"],
        )
    )

    want_speech = [
        (step["speech"], step["rate"] * length_scale)
        for step in case["expected"]
        if "speech" in step
    ]
    assert [text for text, _ in calls] == [text for text, _ in want_speech], case["id"]
    for (_, got_scale), (_, want_scale) in zip(calls, want_speech, strict=True):
        assert abs(got_scale - want_scale) <= RATE_TOLERANCE, (case["id"], calls)
    # SSML is rendered as one chunk.
    assert len(chunks) <= 1, case["id"]
    assert b"".join(chunks) == _expected_bytes(case["expected"]), case["id"]


def test_fixture_has_synthesis_cases():
    assert len(SYNTHESIS_CASES) >= 10
    synthesis = _fixture()["synthesis"]
    assert synthesis["sentence_silence_added_by"] == "library"
    assert synthesis["short_text_padding_per_segment"] is False


@pytest.mark.parametrize("case", SYNTHESIS_CASES, ids=CASE_IDS)
def test_ssml_synthesis_with_canonical_parser(case):
    assert runtime_ssml.SSMLParser.__module__ == "piper_plus_g2p.ssml"
    _assert_case(case)


@pytest.mark.parametrize("case", SYNTHESIS_CASES, ids=CASE_IDS)
def test_ssml_synthesis_with_fallback_parser(case, fallback_process_ssml, monkeypatch):
    # _synthesize_ssml_segments imports process_ssml from the runtime module
    # at call time, so the fallback's process_ssml is put there.
    monkeypatch.setattr(runtime_ssml, "process_ssml", fallback_process_ssml)
    _assert_case(case)


@pytest.mark.parametrize("case", SYNTHESIS_CASES, ids=CASE_IDS)
def test_ssml_synthesis_multiplies_caller_length_scale(case):
    # "caller length_scale x segment rate": the steps scale with the caller's
    # length_scale; the silences do not.
    _assert_case(case, length_scale=2.0)


@pytest.mark.parametrize("case", PLAIN_SILENCE_CASES, ids=PLAIN_IDS)
def test_plain_sentence_silence_in_synthesize_stream_raw(case, monkeypatch):
    # Serial and thread-pool paths add the same silence; one sentence here.
    monkeypatch.setenv("PIPER_PLUS_G2P_PARALLELISM", "1")
    voice, calls = _make_voice(case["sample_rate"])

    chunks = list(
        voice.synthesize_stream_raw(
            case["text"], sentence_silence=case["sentence_silence"]
        )
    )

    assert [text for text, _ in calls] == [case["text"]], case["id"]
    assert chunks == [MARKER + bytes(case["silence_samples"] * 2)], case["id"]


@pytest.mark.parametrize("case", PLAIN_SILENCE_CASES, ids=PLAIN_IDS)
def test_plain_sentence_silence_in_synthesize_with_timing(case):
    import io
    import wave

    voice, _calls = _make_voice(case["sample_rate"])
    voice._synthesize_ids_core = lambda ids, **_kwargs: (MARKER, None, ids)

    wav_bytes, _timing = voice.synthesize_with_timing(
        case["text"], sentence_silence=case["sentence_silence"]
    )

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    assert frames == MARKER + bytes(case["silence_samples"] * 2), case["id"]


def test_leading_info_separator_is_one_ssml_unit_at_the_entry_point():
    # envelope_cases["leading_info_separator"] is not an envelope for the
    # helper alone, but synthesize_stream_raw strips control characters first
    # (docs/spec/input-sanitize-contract.toml), so the U+001C is gone and the
    # document is rendered by the SSML path as one unit.
    case = next(
        c for c in _fixture()["envelope_cases"] if c["id"] == "leading_info_separator"
    )
    assert case["whole_unit"] is False
    voice, calls = _make_voice(22050)

    chunks = list(voice.synthesize_stream_raw(case["text"], sentence_silence=0.0))

    assert [text for text, _ in calls] == ["A. B."]
    assert chunks == [MARKER]
