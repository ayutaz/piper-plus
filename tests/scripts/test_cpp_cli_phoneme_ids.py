"""Integration tests for the C++ piper CLI `--json-input` phoneme_ids path.

PR #511 Phase 2 で `src/cpp/main.cpp:processLine` に追加した JSONL
phoneme_ids 抽出経路 (and the new `piper::phonemeIdsToWavFile` helper) を、
build 済みの C++ CLI バイナリを subprocess で起動して end-to-end
検証する。 C++ gtest 側 (test_streaming_raw_phonemes.cpp) が API レベル
の単体テストを担当する一方、 本ファイルは CLI レイヤー (3 つの outputType
分岐 / text vs phoneme_ids 排他 / error path) を spawn-based で pin する。

The CLI is ``$PIPER_PLUS_CPP_CLI`` when set, otherwise ``build/piper-plus``
(the CMake target ``piper`` has OUTPUT_NAME ``piper-plus``; CI builds it
there) or ``build/piper``. Without a CLI or the test model the tests are
skipped, unless ``PIPER_PLUS_REQUIRE_CPP_CLI=1``: the C++ CI job
(``_build-test-cpp.yml``) sets it, so a missing binary fails there instead of
passing as skipped.

Besides the JSONL ``phoneme_ids`` path, the IDs the CLI hands the model for
``[[ ]]`` and ``--raw-phonemes`` input are checked against the Python runtime
(``PiperVoice.phonemes_to_ids``; ``tests/fixtures/phoneme_input/inline_cases.json``
rules.assembly / rules.raw), and ``--output-raw`` against the same
``phoneme_ids`` written to a file.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
# The CMake target is `piper`; its OUTPUT_NAME is `piper-plus`, which is
# where the C++ CI job builds it. `build/piper` was the only path looked at
# before, so the tests were always skipped.
BIN_CANDIDATES = [
    REPO_ROOT / "build" / "piper-plus",
    REPO_ROOT / "build" / "piper",
]


def _find_bin() -> Path:
    explicit = os.environ.get("PIPER_PLUS_CPP_CLI")
    if explicit:
        path = Path(explicit)
        return path if path.is_absolute() else REPO_ROOT / path
    return next((p for p in BIN_CANDIDATES if p.is_file()), BIN_CANDIDATES[0])


BIN = _find_bin()
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
REQUIRE_CLI = os.environ.get("PIPER_PLUS_REQUIRE_CPP_CLI") == "1"

# `^ a _ i _ u _ e _ o _ $` — same canonical fixture as
# tests/fixtures/audio-corpus/parity/phoneme_ids.jsonl, kept inline so the
# integration test does not silently drift if the fixture changes.
CANONICAL_IDS = [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2]


_MISSING = [str(p) for p in (BIN, MODEL) if not p.is_file()]

if _MISSING and REQUIRE_CLI:
    raise FileNotFoundError(
        "PIPER_PLUS_REQUIRE_CPP_CLI=1 but not found: " + ", ".join(_MISSING)
    )

pytestmark = pytest.mark.skipif(
    bool(_MISSING),
    reason=(
        "C++ CLI (build/piper-plus or $PIPER_PLUS_CPP_CLI) or test model not "
        "found — run `cmake --build build --target piper` first"
    ),
)

# Deterministic synthesis: noise off, unit length scale, no warmup.
DETERMINISTIC = [
    "--noise_scale",
    "0",
    "--noise_w",
    "0",
    "--length_scale",
    "1",
    "--no-warmup",
]


def _run_cli(args, stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 — args/BIN are trusted local paths
        [str(BIN), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _read_wav_meta(path: Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        return {
            "channels": wf.getnchannels(),
            "sample_width": wf.getsampwidth(),
            "sample_rate": wf.getframerate(),
            "frames": wf.getnframes(),
        }


def test_cli_phoneme_ids_to_file_outputs_valid_wav(tmp_path):
    out = tmp_path / "out.wav"
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    meta = _read_wav_meta(out)
    assert meta["channels"] == 1
    assert meta["sample_width"] == 2
    assert meta["sample_rate"] == 22050
    assert meta["frames"] > 0


def test_cli_phoneme_ids_to_stdout(tmp_path):
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
    # `-` is shorthand for stdout. text=False so we can capture raw bytes.
    proc = subprocess.run(  # noqa: S603 — args/BIN are trusted local paths
        [
            str(BIN),
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            "-",
        ],
        input=(line + "\n").encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    # First 4 bytes must be "RIFF" — the WAV magic
    assert proc.stdout.startswith(b"RIFF"), (
        f"stdout must contain a WAV with a RIFF header; got {proc.stdout[:8]!r}"
    )
    # data chunk size declared in WAV header should match payload tail
    chunk_size = struct.unpack_from("<I", proc.stdout, 40)[0]
    assert len(proc.stdout) - 44 == chunk_size


def test_cli_phoneme_ids_takes_precedence_over_text(tmp_path):
    """If both `phoneme_ids` and `text` are present in one JSONL line,
    the new C++ phoneme_ids path must win (G2P bypass)."""
    out = tmp_path / "out.wav"
    line = json.dumps(
        {
            "phoneme_ids": CANONICAL_IDS,
            "text": "this text would otherwise drive G2P",
            "language_id": 0,
        }
    )
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    # Strategy A short-text padding still applies; the duration should be
    # consistent with the 12-ID input, not the 8-word English text path.
    meta = _read_wav_meta(out)
    assert meta["frames"] > 0
    # 12 IDs × hop_length / sample_rate is well below 5 seconds. If the text
    # path were used instead, the synthesized audio would be 1-2 seconds longer.
    duration_sec = meta["frames"] / meta["sample_rate"]
    assert duration_sec < 3.0, f"unexpected duration {duration_sec:.2f}s"


def test_cli_phoneme_ids_to_directory(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_dir",
            str(out_dir),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    wavs = list(out_dir.glob("*.wav"))
    assert len(wavs) == 1
    meta = _read_wav_meta(wavs[0])
    assert meta["frames"] > 0


def test_cli_phoneme_ids_per_line_output_file_overrides_cli_flag(tmp_path):
    """JSONL entry's `output_file` field must take precedence over the
    CLI `--output_file` flag, mirroring the Rust / C# / Go contract."""
    cli_out = tmp_path / "should-not-be-written.wav"
    line_out = tmp_path / "per-line.wav"
    line = json.dumps(
        {
            "phoneme_ids": CANONICAL_IDS,
            "language_id": 0,
            "output_file": str(line_out),
        }
    )
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(cli_out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert line_out.exists(), "per-line output_file must be honoured"


def test_cli_phoneme_ids_missing_field_falls_back_to_text_requirement(tmp_path):
    """A JSONL line with neither `phoneme_ids` nor `text` should fail
    because the text field is still required when phoneme_ids is absent.
    Captures the contract that the new code path does not break the legacy
    text-only mode."""
    out = tmp_path / "out.wav"
    line = json.dumps({"language_id": 0})  # neither phoneme_ids nor text
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode != 0, "missing both fields must fail"
    assert not out.exists() or out.stat().st_size == 0


def test_cli_phoneme_ids_multi_line_stdin_directory_mode(tmp_path):
    """Multiple JSONL lines in directory-output mode should produce one
    WAV per utterance."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    lines = [
        json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0}),
        json.dumps({"phoneme_ids": [1, 10, 2], "language_id": 0}),  # minimal
    ]
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_dir",
            str(out_dir),
        ],
        stdin_text="\n".join(lines) + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 2, f"expected 2 WAVs, got {wavs}"
    for w in wavs:
        meta = _read_wav_meta(w)
        assert meta["frames"] > 0


# ---------------------------------------------------------------------------
# --output-raw reads JSONL phoneme_ids
# ---------------------------------------------------------------------------


def test_cli_phoneme_ids_output_raw_matches_wav_data(tmp_path):
    """``--output-raw`` must synthesize the line's ``phoneme_ids``.

    It used to ignore them and phonemize the line's ``text`` (empty here),
    so the raw stream was empty. With noise off the raw samples are the
    data chunk of the same IDs written with ``--output_file``.
    """
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0}) + "\n"
    out = tmp_path / "out.wav"
    to_file = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(out),
            *DETERMINISTIC,
        ],
        stdin_text=line,
    )
    assert to_file.returncode == 0, to_file.stderr
    with wave.open(str(out), "rb") as wf:
        expected = wf.readframes(wf.getnframes())
    assert expected

    raw = subprocess.run(  # noqa: S603 — args/BIN are trusted local paths
        [
            str(BIN),
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output-raw",
            *DETERMINISTIC,
        ],
        input=line.encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert raw.returncode == 0, raw.stderr.decode("utf-8", errors="replace")
    assert raw.stdout == expected


# ---------------------------------------------------------------------------
# --output-raw reads SSML (Issue #1080)
# ---------------------------------------------------------------------------

_SSML = '<speak>Hola.<break time="200ms"/>Adios. Buenas.</speak>'


@pytest.mark.parametrize("streaming", [False, True], ids=["regular", "streaming"])
def test_cli_output_raw_reads_ssml(tmp_path, streaming):
    """``--output-raw`` synthesizes an SSML line the way ``--output_file`` does.

    It used to hand the line to the plain-text path, which read the tags out
    and (with ``--streaming``) split ``<speak>Hola.`` from the rest of the
    document. With noise off the raw samples are the data chunk of the same
    document written with ``--output_file``.
    """
    out = tmp_path / "ssml.wav"
    to_file = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--language",
            "es",
            "--output_file",
            str(out),
            *DETERMINISTIC,
        ],
        stdin_text=_SSML + "\n",
    )
    assert to_file.returncode == 0, to_file.stderr
    with wave.open(str(out), "rb") as wf:
        expected = wf.readframes(wf.getnframes())
    assert expected

    raw = subprocess.run(  # noqa: S603 — args/BIN are trusted local paths
        [
            str(BIN),
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--language",
            "es",
            "--output-raw",
            *(["--streaming"] if streaming else []),
            *DETERMINISTIC,
        ],
        input=(_SSML + "\n").encode("utf-8"),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert raw.returncode == 0, raw.stderr.decode("utf-8", errors="replace")
    assert raw.stdout == expected


# ---------------------------------------------------------------------------
# [[ ]] and --raw-phonemes: the IDs the Python runtime hands the model
# ---------------------------------------------------------------------------

_CONVERTED_RE = re.compile(r"Converted \d+ phoneme\(s\) to \d+ phoneme id\(s\): ([0-9, ]*)")


def _config_with_phoneme_type(tmp_path: Path, phoneme_type: str) -> Path:
    """The test model's config, read in the given layout.

    The repository has no openjtalk test model; the multilingual model with
    ``phoneme_type: openjtalk`` takes the openjtalk ID layout (no PAD, BOS
    and EOS written by the phonemizer), which is what is checked here.
    """
    doc = json.loads(CONFIG.read_text(encoding="utf-8"))
    doc["phoneme_type"] = phoneme_type
    path = tmp_path / f"{phoneme_type}.onnx.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _id(symbol: str) -> int:
    (value,) = json.loads(CONFIG.read_text(encoding="utf-8"))["phoneme_id_map"][symbol]
    return value


def _text_ids(config: Path, text: str, tmp_path: Path) -> list[list[int]]:
    """The IDs of each phrase the CLI synthesizes for ``--text``, from its
    ``--debug`` log."""
    proc = subprocess.run(  # noqa: S603 — args/BIN are trusted local paths
        [
            str(BIN),
            "--model",
            str(MODEL),
            "--config",
            str(config),
            "--text",
            text,
            "--output_file",
            str(tmp_path / "text.wav"),
            "--debug",
            *DETERMINISTIC,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    log = proc.stdout + proc.stderr
    return [
        [int(v) for v in m.group(1).replace(",", " ").split()]
        for m in _CONVERTED_RE.finditer(log)
    ]


def _wav_frames(args: list[str], stdin_text: str, out: Path) -> bytes:
    proc = _run_cli([*args, "--output_file", str(out), *DETERMINISTIC], stdin_text)
    assert proc.returncode == 0, proc.stderr
    with wave.open(str(out), "rb") as wf:
        return wf.readframes(wf.getnframes())


@pytest.mark.parametrize(
    ("layout", "text", "expected"),
    [
        # inline_cases.json assembly_cases openjtalk_alone: the BOS and EOS
        # the OpenJTalk phonemizer writes for text, which a [[ ]]-only input
        # used to go without.
        ("openjtalk", "[[ o i ]]", ["^", "o", "i", "$"]),
        ("openjtalk", "[[ ^ o $ ]]", ["^", "o", "$"]),
        ("openjtalk", "[[ o ? ]]", ["^", "o", "?"]),
        # multilingual: BOS, PAD, (id, PAD)..., EOS. A '^' the user writes
        # first and a '$' last are that BOS and EOS (PiperVoice.phonemes_to_ids),
        # not written twice.
        ("multilingual", "[[ o i ]]", ["^", "_", "o", "_", "i", "_", "$"]),
        ("multilingual", "[[ ^ o $ ]]", ["^", "_", "o", "_", "$"]),
        ("multilingual", "[[ ^ o i ]]", ["^", "_", "o", "_", "i", "_", "$"]),
    ],
)
def test_cli_inline_phonemes_ids_match_python_runtime(tmp_path, layout, text, expected):
    config = _config_with_phoneme_type(tmp_path, layout)
    assert _text_ids(config, text, tmp_path) == [[_id(s) for s in expected]]


@pytest.mark.parametrize(
    ("layout", "line", "expected"),
    [
        ("openjtalk", "o i", ["^", "o", "i", "$"]),
        ("openjtalk", "^ o i $", ["^", "o", "i", "$"]),
        ("multilingual", "o i", ["^", "_", "o", "_", "i", "_", "$"]),
        # A multilingual line read like "[[ ^ o i $ ]]": one BOS, one EOS.
        ("multilingual", "^ o i $", ["^", "_", "o", "_", "i", "_", "$"]),
    ],
)
def test_cli_raw_phonemes_ids_match_python_runtime(tmp_path, layout, line, expected):
    """``--raw-phonemes`` writes the same audio as the expected
    ``phoneme_ids`` (both go to the same synthesize call; noise off)."""
    config = _config_with_phoneme_type(tmp_path, layout)
    base = ["--model", str(MODEL), "--config", str(config)]
    raw = _wav_frames([*base, "--raw-phonemes"], line + "\n", tmp_path / "raw.wav")
    ids = json.dumps({"phoneme_ids": [_id(s) for s in expected]})
    want = _wav_frames([*base, "--json-input"], ids + "\n", tmp_path / "ids.wav")
    assert raw == want


@pytest.mark.parametrize(
    ("layout", "text", "expected"),
    [
        # A block with no phoneme of the model is the frame alone, which
        # PiperVoice synthesizes; the multilingual layout used to skip it.
        ("multilingual", "[[ ]]", ["^", "_", "$"]),
        ("multilingual", "[[ Q ]]", ["^", "_", "$"]),
        ("openjtalk", "[[ ]]", ["^", "$"]),
    ],
)
def test_cli_inline_block_without_phonemes_is_the_frame(tmp_path, layout, text, expected):
    config = _config_with_phoneme_type(tmp_path, layout)
    assert _text_ids(config, text, tmp_path) == [[_id(s) for s in expected]]


def test_cli_multilingual_text_is_one_inference_per_sentence(tmp_path):
    """PiperVoice splits text at sentence ends and synthesizes each sentence
    on its own; the C++ multilingual path used to make "Hello. World." one
    inference."""
    phrases = _text_ids(CONFIG, "Hello. World.", tmp_path)
    assert len(phrases) == 2
    for ids in phrases:
        assert ids[0] == _id("^")
        assert ids[-1] == _id("$")


def test_cli_raw_phonemes_skips_blank_lines(tmp_path):
    """``rules.raw``: a blank line is no utterance, no file is written for it
    (the C# and Python CLIs skip a blank line too)."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    proc = _run_cli(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--raw-phonemes",
            "--output_dir",
            str(out_dir),
            *DETERMINISTIC,
        ],
        stdin_text="   \n\no i\n\t\nQ\n",
    )
    assert proc.returncode == 0, proc.stderr
    # "o i" and "Q" (no known token: the frame alone, still an utterance).
    assert len(list(out_dir.glob("*.wav"))) == 2
