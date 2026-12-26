"""``piper-plus --streaming``: one sentence at a time to stdout (Issue #1089).

The Python runtime CLI's ``--streaming`` synthesizes the input with
:meth:`piper_plus.api.api.PiperPlus.synthesize_stream` and writes each
sentence's int16 PCM (little-endian, mono, no WAV header) to stdout before
the next sentence is synthesized, as the Rust / Go / C# / C++ CLIs do.

``main()`` runs in-process with a fake ONNX session that counts its runs,
so a CLI that synthesized the whole input first (#1017), or every sentence
before writing any, fails on the counts. The sentences come from the shared
``tests/fixtures/text_splitter/contract.json`` ``split_cases``.
"""

from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

import piper_plus.__main__ as cli  # noqa: E402
from piper_plus import PiperVoice  # noqa: E402
from piper_plus.api.api import PiperPlus  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_FIXTURE = REPO_ROOT / "tests/fixtures/text_splitter/contract.json"
SAMPLE_RATE = 16000
FRAMES = 40  # samples the fake model returns per run
WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP"


def _split_cases() -> list[dict]:
    return json.loads(SPLIT_FIXTURE.read_text(encoding="utf-8"))["split_cases"]


class _Stdout:
    """``sys.stdout`` whose ``buffer`` records each write and flush."""

    def __init__(self, session: MagicMock) -> None:
        self.buffer = self
        self.writes: list[bytes] = []
        self.runs_at_write: list[int] = []
        self.flushes = 0
        self._session = session

    def write(self, data: bytes) -> int:
        self.writes.append(bytes(data))
        self.runs_at_write.append(self._session.run.call_count)
        return len(data)

    def flush(self) -> None:
        self.flushes += 1


def _fake_session() -> MagicMock:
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
    return session


@pytest.fixture(autouse=True)
def _restore_warmup_env():
    before = os.environ.get(WARMUP_ENV)
    yield
    if before is None:
        os.environ.pop(WARMUP_ENV, None)
    else:
        os.environ[WARMUP_ENV] = before


@pytest.fixture
def model(tmp_path: Path) -> tuple[Path, Path]:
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
    return onnx, config


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    session = _fake_session()
    monkeypatch.setattr(
        "piper_plus.api.api.create_ort_session", lambda *a, **k: session
    )
    monkeypatch.setattr("piper_plus.api.api.warmup_session", lambda *a, **k: None)
    # G2P is not under test; every sentence is the same three ids.
    monkeypatch.setattr(
        PiperPlus,
        "_phonemize",
        lambda self, text, *, language=None: ([1, 8, 2], [None] * 3, None),
    )

    def _no_voice(*_a, **_k):
        raise AssertionError("--streaming must not load a second model")

    monkeypatch.setattr(PiperVoice, "load", staticmethod(_no_voice))
    return session


def _run(monkeypatch, session, argv: list[str]) -> _Stdout:
    stdout = _Stdout(session)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "argv", ["piper-plus", *argv])
    cli.main()
    return stdout


@pytest.mark.parametrize("case", _split_cases(), ids=lambda case: case["input"])
def test_streaming_writes_each_sentence_before_synthesizing_the_next(
    monkeypatch, model, session, case
):
    onnx, config = model

    stdout = _run(
        monkeypatch,
        session,
        ["-m", str(onnx), "-c", str(config), "--streaming", case["input"]],
    )

    expected = len(case["expected"])
    assert session.run.call_count == expected, case["input"]
    assert len(stdout.writes) == expected, case["input"]
    # The n-th sentence is on stdout after n inferences, not after all of them.
    assert stdout.runs_at_write == list(range(1, expected + 1)), case["input"]
    assert stdout.flushes >= expected


def test_streaming_writes_raw_int16_pcm_with_sentence_silence(
    monkeypatch, model, session
):
    onnx, config = model

    stdout = _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--sentence-silence",
            "0.5",
            "It costs 3.14 dollars. Thanks.",
        ],
    )

    silence = int(0.5 * SAMPLE_RATE)
    for chunk in stdout.writes:
        assert not chunk.startswith(b"RIFF")
        samples = np.frombuffer(chunk, dtype="<i2")
        assert len(samples) == FRAMES + silence
        assert np.all(samples[:FRAMES] != 0)
        assert np.all(samples[FRAMES:] == 0)


def test_streaming_passes_the_language_code_of_a_numeric_language(
    monkeypatch, model, session
):
    onnx, config = model
    seen: list[dict] = []
    real = PiperPlus.synthesize_stream

    def _spy(self, text, **kwargs):
        seen.append(kwargs)
        return real(self, text, **kwargs)

    monkeypatch.setattr(PiperPlus, "synthesize_stream", _spy)

    _run(
        monkeypatch,
        session,
        ["-m", str(onnx), "-c", str(config), "--streaming", "-l", "1", "Hi."],
    )

    assert seen == [{"speaker_id": 0, "language": "en", "speaker_embedding": None}]


def test_streaming_reads_stdin_line_by_line(monkeypatch, model, session):
    onnx, config = model
    monkeypatch.setattr(sys, "stdin", ["Hello. World!\n", "\n", "Thanks.\n"])

    stdout = _run(
        monkeypatch, session, ["-m", str(onnx), "-c", str(config), "--streaming"]
    )

    assert session.run.call_count == 3
    assert stdout.runs_at_write == [1, 2, 3]


@pytest.mark.parametrize(
    "extra",
    [
        ["--output-timing", "t.json"],
        ["--output-file", "out.wav"],
        ["--output-dir", "out"],
        ["--auto-play"],
    ],
    ids=lambda extra: extra[0],
)
def test_streaming_rejects_options_it_cannot_honour(
    monkeypatch, model, session, capsys, extra
):
    onnx, config = model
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
            *extra,
            "Hi.",
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 2
    # The message names the refused flag: "--streaming cannot be combined
    # with --output-file" (the same words in every runtime CLI).
    assert f"--streaming cannot be combined with {extra[0]}" in (
        capsys.readouterr().err
    )
    assert session.run.call_count == 0


def test_output_raw_still_uses_piper_voice(monkeypatch, model):
    """``--output-raw`` keeps its PiperVoice path; only --streaming changed."""
    onnx, config = model
    voice = MagicMock()
    voice.synthesize_stream_raw.return_value = iter([b"\x01\x00"])
    monkeypatch.setattr(PiperVoice, "load", staticmethod(lambda *a, **k: voice))
    with patch.object(PiperPlus, "__init__", side_effect=AssertionError):
        stdout = _run(
            monkeypatch,
            MagicMock(),
            ["-m", str(onnx), "-c", str(config), "--output-raw", "Hi."],
        )

    assert stdout.writes == [b"\x01\x00"]
    voice.synthesize_stream_raw.assert_called_once()


def test_help_describes_streaming(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["piper-plus", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--streaming" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Issue #1089 stage 2: the rules every runtime CLI's --streaming follows.
# ---------------------------------------------------------------------------


def test_streaming_takes_precedence_over_output_raw(monkeypatch, model, session):
    """``--output-raw --streaming`` streams sentence by sentence."""
    onnx, config = model

    stdout = _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--output-raw",
            "--streaming",
            "Hello. World!",
        ],
    )

    assert session.run.call_count == 2
    assert stdout.runs_at_write == [1, 2]


def test_streaming_applies_the_volume(monkeypatch, model, session):
    onnx, config = model
    argv = ["-m", str(onnx), "-c", str(config), "--sentence-silence", "0"]

    loud = _run(monkeypatch, session, [*argv, "--streaming", "Hello."])
    quiet = _run(
        monkeypatch, session, [*argv, "--streaming", "--volume", "0.5", "Hello."]
    )

    loud_pcm = np.frombuffer(loud.writes[0], dtype="<i2").astype(np.int32)
    quiet_pcm = np.frombuffer(quiet.writes[0], dtype="<i2").astype(np.int32)
    assert np.any(loud_pcm != 0)
    assert np.array_equal(quiet_pcm, (loud_pcm * 0.5).astype(np.int16))


def test_streaming_applies_the_custom_dictionary(monkeypatch, tmp_path, model, session):
    onnx, config = model
    dictionary = tmp_path / "dict.json"
    dictionary.write_text(
        json.dumps({"version": "2.0", "entries": {"GPU": "ジーピーユー"}}),
        encoding="utf-8",
    )
    seen: list[str] = []
    real = PiperPlus.synthesize_stream

    def _spy(self, text, **kwargs):
        seen.append(text)
        return real(self, text, **kwargs)

    monkeypatch.setattr(PiperPlus, "synthesize_stream", _spy)

    _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--custom-dict",
            str(dictionary),
            "GPUを使う。",
        ],
    )

    assert seen == ["ジーピーユーを使う。"]


@pytest.mark.parametrize("text", ["   ", "\t \u3000"], ids=repr)
def test_streaming_whitespace_only_text_writes_nothing(
    monkeypatch, model, session, text
):
    onnx, config = model

    stdout = _run(
        monkeypatch, session, ["-m", str(onnx), "-c", str(config), "--streaming", text]
    )

    assert stdout.writes == []
    assert session.run.call_count == 0


def test_streaming_whitespace_only_stdin_lines_write_nothing(
    monkeypatch, model, session
):
    onnx, config = model
    monkeypatch.setattr(sys, "stdin", ["   \n", "\t\n", "\n"])

    stdout = _run(
        monkeypatch, session, ["-m", str(onnx), "-c", str(config), "--streaming"]
    )

    assert stdout.writes == []
    assert session.run.call_count == 0


def test_streaming_reads_input_files_by_sentence(monkeypatch, tmp_path, model, session):
    onnx, config = model
    text_file = tmp_path / "in.txt"
    text_file.write_text("Hello. World!\nThanks.\n", encoding="utf-8")

    stdout = _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--input-file",
            str(text_file),
        ],
    )

    assert session.run.call_count == 3
    assert stdout.runs_at_write == [1, 2, 3]


# --- --speaker-embedding ----------------------------------------------------


def test_streaming_feeds_the_speaker_embedding_to_every_sentence(
    monkeypatch, tmp_path, model, session
):
    onnx, config = model
    names = ["input", "input_lengths", "scales", "lid"]
    names += ["speaker_embedding", "speaker_embedding_mask"]
    inputs = []
    for name in names:
        inp = MagicMock()
        inp.name = name
        inp.shape = [1, 192] if name == "speaker_embedding" else [1]
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    embedding = np.linspace(-1.0, 1.0, 192, dtype=np.float32)
    embedding_file = tmp_path / "speaker.npy"
    np.save(embedding_file, embedding)

    stdout = _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--speaker-embedding",
            str(embedding_file),
            "Hello. World!",
        ],
    )

    assert stdout.runs_at_write == [1, 2]
    for call in session.run.call_args_list:
        feed = call.args[1]
        assert np.array_equal(feed["speaker_embedding"], embedding.reshape(1, -1))
        assert feed["speaker_embedding_mask"].tolist() == [[1]]


# --- PiperVoice paths: SSML and --json-input phoneme_ids --------------------
#
# A ``<speak>`` input and a JSONL phoneme_ids line are read exactly as the
# non-streaming CLI reads them (PiperVoice), so the same IDs reach the model
# and the same audio comes out; --streaming only changes where it goes.


class _RecordingSession:
    """ONNX session whose audio depends on the fed IDs; records every feed."""

    def __init__(self) -> None:
        self.feeds: list[dict] = []
        names = ["input", "input_lengths", "scales", "sid", "lid"]
        names.append("prosody_features")
        self._inputs = []
        for name in names:
            inp = MagicMock()
            inp.name = name
            inp.shape = [1]
            self._inputs.append(inp)
        out = MagicMock()
        out.name = "output"
        self._outputs = [out]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _names, feed):
        self.feeds.append({k: np.array(v) for k, v in feed.items()})
        ids = feed["input"][0].astype(np.float32)
        audio = np.repeat((ids + 1.0) / 64.0, 8) * np.linspace(0.2, 1.0, len(ids) * 8)
        return [audio.reshape(1, 1, -1).astype(np.float32)]


@pytest.fixture
def voice_model(tmp_path: Path) -> tuple[Path, Path]:
    """A config PiperVoice.load accepts (2 speakers, so ``sid`` is fed)."""
    onnx = tmp_path / "voice.onnx"
    onnx.write_bytes(b"fake-onnx-model")
    config = tmp_path / "voice.onnx.json"
    config.write_text(
        json.dumps(
            {
                "num_symbols": 12,
                "num_speakers": 2,
                "audio": {"sample_rate": SAMPLE_RATE},
                "phoneme_type": "multilingual",
                "phoneme_id_map": {
                    "_": [0],
                    "^": [1],
                    "$": [2],
                    "a": [8],
                    "i": [9],
                },
                "language_id_map": {"ja": 0, "en": 1},
            }
        ),
        encoding="utf-8",
    )
    return onnx, config


@pytest.fixture
def shared_session(monkeypatch: pytest.MonkeyPatch) -> _RecordingSession:
    """One fake session behind both PiperPlus and PiperVoice.load."""
    session = _RecordingSession()
    monkeypatch.setattr(
        "piper_plus.api.api.create_ort_session", lambda *a, **k: session
    )
    monkeypatch.setattr("piper_plus.api.api.warmup_session", lambda *a, **k: None)
    monkeypatch.setattr("piper_plus.voice._HAS_SHARED_ORT_UTILS", False)
    monkeypatch.setattr(
        "piper_plus.voice._load_session_inline", lambda *a, **k: session
    )
    monkeypatch.setattr("piper_plus.voice._warmup_session", lambda *a, **k: None)
    # G2P is not under test: every text segment reads "a i a".
    monkeypatch.setattr(
        PiperVoice,
        "_phonemize_one_factory",
        lambda self, language_id=None: (
            lambda text, language_hint=None: [
                "^",
                "a",
                "i",
                "a",
                "$",
            ]
        ),
    )
    return session


def _assert_same_feeds(left: list[dict], right: list[dict]) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert sorted(a) == sorted(b)
        for key in a:
            assert np.array_equal(a[key], b[key]), key


def test_streaming_ssml_is_one_chunk_on_the_non_streaming_path(
    monkeypatch, voice_model, shared_session
):
    onnx, config = voice_model
    ssml = '<speak>One. Two.<break time="250ms"/>Three.</speak>'
    argv = ["-m", str(onnx), "-c", str(config), "--sentence-silence", "0.1"]

    reference = _run(monkeypatch, MagicMock(), [*argv, "--output-raw", ssml])
    reference_feeds = list(shared_session.feeds)
    shared_session.feeds.clear()
    streamed = _run(monkeypatch, MagicMock(), [*argv, "--streaming", ssml])

    # One chunk for the whole <speak> envelope, not one per sentence.
    assert len(streamed.writes) == 1
    assert streamed.writes == [b"".join(reference.writes)]
    _assert_same_feeds(shared_session.feeds, reference_feeds)
    # The break is in the chunk: the SSML was parsed, not read as text.
    pcm = np.frombuffer(streamed.writes[0], dtype="<i2")
    assert len(pcm) >= int(0.25 * SAMPLE_RATE) + int(0.1 * SAMPLE_RATE)


JSONL_LINE = {
    "phoneme_ids": [1, 0, 8, 0, 9, 0, 8, 0, 2],
    "speaker_id": 1,
    "language_id": 1,
    "prosody_features": [
        None,
        None,
        {"a1": -2, "a2": 1, "a3": 5},
        None,
        [1, 2, 3],
        None,
        [0, 3, 3],
        None,
        None,
    ],
}


def test_streaming_jsonl_phoneme_ids_line_matches_the_jsonl_path(
    monkeypatch, tmp_path, voice_model, shared_session
):
    onnx, config = voice_model
    argv = ["-m", str(onnx), "-c", str(config), "--json-input"]
    reference_wav = tmp_path / "reference.wav"
    monkeypatch.setattr(
        sys,
        "stdin",
        [json.dumps({**JSONL_LINE, "output_file": str(reference_wav)}) + "\n"],
    )
    _run(monkeypatch, MagicMock(), argv)
    reference_feeds = list(shared_session.feeds)
    shared_session.feeds.clear()
    with wave.open(str(reference_wav), "rb") as wav:
        reference_pcm = wav.readframes(wav.getnframes())

    monkeypatch.setattr(sys, "stdin", [json.dumps(JSONL_LINE) + "\n"])
    streamed = _run(
        monkeypatch,
        MagicMock(),
        [*argv, "--streaming", "--sentence-silence", "0.25"],
    )

    # One line, one chunk: the same IDs, prosody, sid and lid reach the
    # model, and the chunk is the JSONL path's audio plus the silence.
    _assert_same_feeds(shared_session.feeds, reference_feeds)
    assert streamed.writes == [reference_pcm + bytes(int(0.25 * SAMPLE_RATE) * 2)]


def test_streaming_jsonl_streams_text_lines_by_sentence_and_ids_whole(
    monkeypatch, model, session
):
    onnx, config = model
    monkeypatch.setattr(
        sys,
        "stdin",
        [
            json.dumps({"text": "Hello. World!"}) + "\n",
            "\n",
            json.dumps({"phoneme_ids": [1, 8, 8, 8, 8, 2]}) + "\n",
            json.dumps({"text": "   "}) + "\n",
            json.dumps({"text": "Thanks."}) + "\n",
        ],
    )

    stdout = _run(
        monkeypatch,
        session,
        [
            "-m",
            str(onnx),
            "-c",
            str(config),
            "--streaming",
            "--json-input",
            "--sentence-silence",
            "0.5",
        ],
    )

    # 2 sentences + 1 phoneme_ids line + 0 (blank text) + 1 sentence.
    assert session.run.call_count == 4
    assert stdout.runs_at_write == [1, 2, 3, 4]
    silence = bytes(int(0.5 * SAMPLE_RATE) * 2)
    assert all(chunk.endswith(silence) for chunk in stdout.writes)


def test_streaming_jsonl_text_line_uses_its_language_and_speaker(
    monkeypatch, model, session
):
    onnx, config = model
    seen: list[dict] = []
    real = PiperPlus.synthesize_stream

    def _spy(self, text, **kwargs):
        seen.append(kwargs)
        return real(self, text, **kwargs)

    monkeypatch.setattr(PiperPlus, "synthesize_stream", _spy)
    monkeypatch.setattr(
        sys,
        "stdin",
        [json.dumps({"text": "Hi.", "language_id": 1, "speaker_id": 3}) + "\n"],
    )

    _run(
        monkeypatch,
        session,
        ["-m", str(onnx), "-c", str(config), "--streaming", "--json-input"],
    )

    assert seen == [{"speaker_id": 3, "language": "en", "speaker_embedding": None}]


def test_streaming_reads_language_codes_as_the_non_streaming_path(
    monkeypatch, model, session
):
    """A line's ``language`` code and ``--language ""`` follow the --language
    rules (Issue #1019 rules 5 and 8), as the non-streaming path reads them."""
    onnx, config = model
    seen: list[dict] = []
    real = PiperPlus.synthesize_stream

    def _spy(self, text, **kwargs):
        seen.append(kwargs)
        return real(self, text, **kwargs)

    monkeypatch.setattr(PiperPlus, "synthesize_stream", _spy)
    monkeypatch.setattr(
        sys,
        "stdin",
        [
            json.dumps({"text": "Hi.", "language": "en"}) + "\n",
            json.dumps({"text": "Hi.", "language": ""}) + "\n",
        ],
    )

    _run(
        monkeypatch,
        session,
        ["-m", str(onnx), "-c", str(config), "--streaming", "--json-input", "-l", ""],
    )

    assert seen == [
        {"speaker_id": 0, "language": "en", "speaker_embedding": None},
        {"speaker_id": 0, "language": None, "speaker_embedding": None},
    ]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ({"text": "Hi.", "output_file": "x.wav"}, "output_file"),
        ({"speaker_id": 0}, "phoneme_ids"),
        ({"text": "Hi.", "language_id": 7}, "language_id"),
        ({"text": "Hi.", "language": "pt-PT"}, "'pt-PT'"),
        ({"phoneme_ids": [1, 8, 2], "language_id": 7}, "language_id"),
    ],
    ids=[
        "output_file",
        "no-input",
        "unknown-language",
        "unknown-language-code",
        "unknown-language-phoneme-ids",
    ],
)
def test_streaming_jsonl_rejects_a_line_it_cannot_stream(
    monkeypatch, model, session, capsys, line, message
):
    onnx, config = model
    monkeypatch.setattr(sys, "stdin", [json.dumps(line) + "\n"])

    with pytest.raises(SystemExit) as excinfo:
        _run(
            monkeypatch,
            session,
            ["-m", str(onnx), "-c", str(config), "--streaming", "--json-input"],
        )

    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert message in err
    assert "--json-input line 1" in err
    assert session.run.call_count == 0


# --- --speaker-embedding on the non-streaming --json-input path -----------
#
# A JSONL line without ``speaker_embedding`` takes the CLI's
# ``--speaker-embedding``, as the --streaming JSONL reading does; a line's
# own value wins.


def _embedding_file(tmp_path: Path, name: str, first: float) -> tuple[Path, np.ndarray]:
    embedding = np.linspace(first, 1.0, 192, dtype=np.float32)
    path = tmp_path / name
    np.save(path, embedding)
    return path, embedding


def _json_input_embeddings(
    monkeypatch, tmp_path, voice_model, line: dict, extra: list[str]
) -> list:
    """Run the non-streaming --json-input on *line*; return the embeddings."""
    onnx, config = voice_model
    seen: list = []
    real = PiperVoice.synthesize_ids_to_raw

    def _spy(self, phoneme_ids, **kwargs):
        seen.append(kwargs.get("speaker_embedding"))
        return real(self, phoneme_ids, **kwargs)

    monkeypatch.setattr(PiperVoice, "synthesize_ids_to_raw", _spy)
    out = tmp_path / "line.wav"
    monkeypatch.setattr(
        sys, "stdin", [json.dumps({**line, "output_file": str(out)}) + "\n"]
    )
    _run(
        monkeypatch,
        MagicMock(),
        ["-m", str(onnx), "-c", str(config), "--json-input", *extra],
    )
    assert out.exists()
    return seen


def test_json_input_uses_the_cli_speaker_embedding_for_a_line_without_one(
    monkeypatch, tmp_path, voice_model, shared_session
):
    path, embedding = _embedding_file(tmp_path, "cli.npy", -1.0)

    seen = _json_input_embeddings(
        monkeypatch,
        tmp_path,
        voice_model,
        {"phoneme_ids": JSONL_LINE["phoneme_ids"]},
        ["--speaker-embedding", str(path)],
    )

    (fed,) = seen
    assert fed is not None
    assert np.array_equal(np.asarray(fed, dtype=np.float32), embedding)


def test_json_input_line_speaker_embedding_wins_over_the_cli_value(
    monkeypatch, tmp_path, voice_model, shared_session
):
    path, _cli = _embedding_file(tmp_path, "cli.npy", -1.0)
    line_embedding = [0.25] * 192

    seen = _json_input_embeddings(
        monkeypatch,
        tmp_path,
        voice_model,
        {
            "phoneme_ids": JSONL_LINE["phoneme_ids"],
            "speaker_embedding": line_embedding,
        },
        ["--speaker-embedding", str(path)],
    )

    (fed,) = seen
    assert np.array_equal(fed, np.asarray(line_embedding, dtype=np.float32))


def test_json_input_without_any_speaker_embedding_feeds_none(
    monkeypatch, tmp_path, voice_model, shared_session
):
    seen = _json_input_embeddings(
        monkeypatch,
        tmp_path,
        voice_model,
        {"phoneme_ids": JSONL_LINE["phoneme_ids"]},
        [],
    )

    assert seen == [None]


def test_streaming_uses_only_the_public_piper_plus_api():
    """The CLI reads PiperPlus through its public methods, not ``_voice``."""
    import inspect

    assert "._voice" not in inspect.getsource(cli)
