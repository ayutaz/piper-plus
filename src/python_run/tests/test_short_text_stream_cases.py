"""Strategy C of a multi-sentence input is decided on the whole input (#1421).

The canonical Python runtime decides whether a plain-text input is short
(``is_short_text``) once, on the whole input, and wraps every sentence chunk
of that input with the ``silence_pad_ms`` padding when it is. A short
sentence inside a longer input gets no padding, and moving a sentence to
another position in the input does not change its chunk. Strategy A / B stay
per sentence (they read the phoneme IDs of one inference).

The cases are the shared ``tests/fixtures/short_text/contract.json``
``stream_cases`` (``scripts/regenerate_short_text_fixture.py``), which Rust,
Go, C#, C++ and WASM/JS read too. Each test drives a production entry point:

* :meth:`PiperVoice.synthesize_stream_raw` (also the non-streaming
  ``--output-raw`` CLI path, which streams it line by line),
* :meth:`PiperVoice.synthesize` (WAV output),
* the CLI's ``--streaming`` (:meth:`PiperPlus.synthesize_stream`),

with inference replaced by a fixed-length fake, so a chunk is
``pad + audio + pad`` exactly when the case says ``strategy_c``.
"""

from __future__ import annotations

import io
import json
import os
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

import piper_plus.__main__ as cli  # noqa: E402
from piper_plus import PiperVoice  # noqa: E402
from piper_plus.api.api import PiperPlus  # noqa: E402
from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.voice import SILENCE_PAD_MS  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "short_text" / "contract.json"
STREAM_CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["stream_cases"]
SAMPLE_RATE = 22050
PAD = int(SAMPLE_RATE * SILENCE_PAD_MS / 1000)  # samples on each side
FRAMES = 40  # samples the fake inference returns per sentence
WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP"

_IDS = [c["name"] for c in STREAM_CASES]


def _expected_chunk(strategy_c: bool) -> np.ndarray:
    pad = np.zeros(PAD if strategy_c else 0, dtype=np.int16)
    audio = np.full(FRAMES, 1000, dtype=np.int16)
    return np.concatenate([pad, audio, pad])


@pytest.fixture(autouse=True)
def _restore_warmup_env():
    before = os.environ.get(WARMUP_ENV)
    yield
    if before is None:
        os.environ.pop(WARMUP_ENV, None)
    else:
        os.environ[WARMUP_ENV] = before


# ---------------------------------------------------------------------------
# PiperVoice (synthesize_stream_raw / synthesize / non-streaming CLI)
# ---------------------------------------------------------------------------


class _VoiceRecorder:
    """A PiperVoice whose G2P and inference are fakes that record each sentence."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = PiperConfig(
            num_symbols=256,
            num_speakers=1,
            sample_rate=SAMPLE_RATE,
            length_scale=1.0,
            noise_scale=0.667,
            noise_w=0.8,
            phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [8]},
            phoneme_type=PhonemeType.MULTILINGUAL,
            num_languages=2,
            language_id_map={"ja": 0, "en": 1},
        )
        self.voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
        self.sentences: list[str] = []
        self.ids: list[list[int]] = []

        def _factory(language_id=None):
            def _one(sentence: str) -> list[str]:
                self.sentences.append(sentence)
                return ["a"]

            return _one

        def _to_ids(phonemes):
            return [1, 8, 2], None

        def _raw(phoneme_ids, **kwargs) -> bytes:
            self.ids.append(list(phoneme_ids))
            return np.full(FRAMES, 1000, dtype="<i2").tobytes()

        monkeypatch.setattr(self.voice, "_phonemize_one_factory", _factory)
        monkeypatch.setattr(self.voice, "_phonemes_to_ids_and_prosody", _to_ids)
        monkeypatch.setattr(self.voice, "synthesize_ids_to_raw", _raw)
        monkeypatch.setattr(
            PiperVoice, "load", staticmethod(lambda *a, **k: self.voice)
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", STREAM_CASES, ids=_IDS)
def test_stream_raw_pads_every_chunk_iff_the_input_is_short(monkeypatch, case):
    rec = _VoiceRecorder(monkeypatch)

    chunks = list(rec.voice.synthesize_stream_raw(case["text"], sentence_silence=0.0))

    assert rec.sentences == case["sentences"]
    assert len(chunks) == len(case["sentences"])
    expected = _expected_chunk(case["strategy_c"])
    for i, chunk in enumerate(chunks):
        got = np.frombuffer(chunk, dtype="<i2")
        assert np.array_equal(got, expected), (
            f"{case['name']}: chunk {i} ({case['sentences'][i]!r}) "
            f"has {len(got)} samples, want {len(expected)} "
            f"(strategy_c={case['strategy_c']})"
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", STREAM_CASES, ids=_IDS)
def test_chunk_of_a_sentence_does_not_depend_on_its_position(monkeypatch, case):
    # Each sentence streamed on its own gets its own decision
    # (sentence_is_short). Inside the case it gets the decision of the whole
    # input; the inference itself (phoneme IDs, so Strategy A / B) is the same.
    rec = _VoiceRecorder(monkeypatch)
    in_case = list(rec.voice.synthesize_stream_raw(case["text"], sentence_silence=0.0))
    ids_in_case = list(rec.ids)

    for i, sentence in enumerate(case["sentences"]):
        rec.ids.clear()
        alone = list(rec.voice.synthesize_stream_raw(sentence, sentence_silence=0.0))
        assert len(alone) == 1
        assert rec.ids == [ids_in_case[i]]
        pad_bytes = 2 * PAD * 2  # both sides, int16
        alone_audio = len(alone[0]) - pad_bytes * case["sentence_is_short"][i]
        case_audio = len(in_case[i]) - pad_bytes * case["strategy_c"]
        assert alone_audio == case_audio == FRAMES * 2, (case["name"], sentence)


@pytest.mark.unit
@pytest.mark.parametrize("case", STREAM_CASES, ids=_IDS)
def test_synthesize_wav_pads_every_sentence_iff_the_input_is_short(monkeypatch, case):
    rec = _VoiceRecorder(monkeypatch)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        rec.voice.synthesize(case["text"], wav_file, sentence_silence=0.0)
    buf.seek(0)
    with wave.open(buf, "rb") as wav_file:
        frames = wav_file.getnframes()

    per_chunk = len(_expected_chunk(case["strategy_c"]))
    assert frames == per_chunk * len(case["sentences"]), case["name"]


@pytest.mark.unit
@pytest.mark.parametrize("case", STREAM_CASES, ids=_IDS)
def test_cli_output_raw_pads_every_sentence_iff_the_input_is_short(
    monkeypatch, tmp_path, case
):
    rec = _VoiceRecorder(monkeypatch)
    model = tmp_path / "model.onnx"
    model.touch()
    out = io.BytesIO()

    class _Stdout:
        buffer = out

    monkeypatch.setattr(sys, "stdout", _Stdout())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper-plus",
            "-m",
            str(model),
            "--output-raw",
            "--sentence-silence",
            "0",
            case["text"],
        ],
    )
    cli.main()

    got = np.frombuffer(out.getvalue(), dtype="<i2")
    expected = np.concatenate(
        [_expected_chunk(case["strategy_c"])] * len(case["sentences"])
    )
    assert rec.sentences == case["sentences"]
    assert np.array_equal(got, expected), (case["name"], len(got), len(expected))


# ---------------------------------------------------------------------------
# CLI --streaming (PiperPlus.synthesize_stream)
# ---------------------------------------------------------------------------


@pytest.fixture
def streaming_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"fake-onnx-model")
    config = tmp_path / "model.onnx.json"
    config.write_text(
        json.dumps(
            {
                "audio": {"sample_rate": SAMPLE_RATE},
                "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [8]},
                "language_id_map": {"ja": 0, "en": 1},
            }
        ),
        encoding="utf-8",
    )
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales", "lid"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.run.return_value = [np.full((1, 1, FRAMES), 0.5, dtype=np.float32)]
    monkeypatch.setattr(
        "piper_plus.api.api.create_ort_session", lambda *a, **k: session
    )
    monkeypatch.setattr("piper_plus.api.api.warmup_session", lambda *a, **k: None)
    sentences: list[str] = []

    def _phonemize(self, text, *, language=None):
        sentences.append(text)
        return [1, 8, 2], [None] * 3, None

    monkeypatch.setattr(PiperPlus, "_phonemize", _phonemize)
    monkeypatch.setattr(
        PiperVoice,
        "load",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("no voice"))),
    )
    return onnx, config, sentences


@pytest.mark.unit
@pytest.mark.parametrize("case", STREAM_CASES, ids=_IDS)
def test_cli_streaming_pads_every_chunk_iff_the_input_is_short(
    monkeypatch, streaming_model, case
):
    onnx, config, sentences = streaming_model
    writes: list[bytes] = []

    class _Stdout:
        class buffer:  # noqa: N801 - mimics sys.stdout.buffer
            @staticmethod
            def write(data):
                writes.append(bytes(data))
                return len(data)

            @staticmethod
            def flush():
                pass

    monkeypatch.setattr(sys, "stdout", _Stdout())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper-plus",
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--sentence-silence",
            "0",
            case["text"],
        ],
    )
    cli.main()

    assert sentences == case["sentences"]
    assert len(writes) == len(case["sentences"])
    pad = PAD if case["strategy_c"] else 0
    for i, chunk in enumerate(writes):
        samples = np.frombuffer(chunk, dtype="<i2")
        assert len(samples) == FRAMES + 2 * pad, (case["name"], i)
        assert np.all(samples[:pad] == 0)
        assert np.all(samples[pad : pad + FRAMES] != 0)
        assert np.all(samples[pad + FRAMES :] == 0)


@pytest.mark.unit
def test_stream_cases_cover_both_positions_of_a_short_sentence():
    names = {c["name"] for c in STREAM_CASES}
    assert {
        "short_sentence_first",
        "short_sentence_second",
        "short_sentence_alone",
    } <= names
    by_name = {c["name"]: c for c in STREAM_CASES}
    assert by_name["short_sentence_alone"]["strategy_c"] is True
    assert by_name["short_sentence_first"]["strategy_c"] is False
    assert by_name["short_sentence_second"]["strategy_c"] is False
