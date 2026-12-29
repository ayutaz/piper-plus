"""The columns of the metadata that ``piper_train.preprocess`` accepts.

* ``--dataset-format ljspeech`` reads ``id|text`` and ``id|speaker|text``
  (with ``--single-speaker`` a third column is the LJSpeech
  ``id|text|normalized_text``: the last column is the text). A row of 4 or
  more columns took ``row[1]`` as the speaker and ``row[-1]`` as the text and
  dropped the columns between them without a word. It is now an error naming
  the file and line: a text cannot contain ``|``.
* An empty id, an empty text, or (multi-speaker) an empty speaker was read
  as is: an empty id found no audio file (or, with ``--skip-audio``, a
  directory), an empty text an utterance without phonemes, an empty speaker
  a speaker named ``""``. It is now an error naming the file and line, in
  the mycroft ``*-metadata.txt`` files too. A mycroft row of 4 or more
  columns (a text with ``|``) cut the text and read the rest as the length;
  it is now the same error as for ljspeech.
* A multi-speaker layout naming one speaker only (``id|speaker|text`` with
  one speaker, or one mycroft speaker directory without ``--single-speaker``)
  stopped with a ``KeyError``. It is now a single-speaker dataset.
* The output directory and the audio cache directory were created before the
  metadata was read, so a run stopped by a metadata error left an empty
  ``--output-dir`` (and ``cache/``) behind. They are now created after the
  metadata has been read and checked (still read once).

Every test runs ``python -m piper_train.preprocess`` (``main``) in a
subprocess, once as is and once under ``python -O``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for preprocess")
# preprocess imports f0_extraction, which needs torch.
pytest.importorskip("torch", reason="torch required to import preprocess")

RUN_TIMEOUT_SECONDS = 180

TEXTS = [
    "Hello world, this is a test.",
    "Where are you going?",
    "The weather is nice today.",
]

# Run once as is and once under ``python -O`` (asserts removed).
_OPTIMIZE = pytest.mark.parametrize("optimize", [(), ("-O",)], ids=["plain", "O"])


def _argv(
    in_dir: Path,
    out_dir: Path,
    *extra: str,
    dataset_format: str = "ljspeech",
    single_speaker: bool = True,
) -> list[str]:
    return [
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        "en",
        "--sample-rate",
        "22050",
        "--dataset-format",
        dataset_format,
        "--max-workers",
        "1",
        "--skip-audio",
        *(["--single-speaker"] if single_speaker else []),
        *extra,
    ]


def _run(argv: list[str], optimize: tuple[str, ...]):
    cmd = [sys.executable, *optimize, "-m", "piper_train.preprocess", *argv]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=RUN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        pytest.fail(f"preprocess did not finish:\n{stdout[-2000:]}\n{stderr[-4000:]}")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _write_metadata(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _rows(out_dir: Path) -> list[dict]:
    path = out_dir / "dataset.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _assert_metadata_error(proc, out_dir: Path, *expected: str) -> None:
    """Status 1, the expected text in the log, no traceback, nothing written."""
    assert proc.returncode == 1, proc.stderr[-4000:]
    assert "Traceback" not in proc.stderr, proc.stderr[-4000:]
    for text in expected:
        assert text in proc.stderr, proc.stderr[-4000:]
    # Stopped before anything was created: no empty --output-dir, cache/ or
    # config.json is left behind.
    assert not out_dir.exists(), sorted(p.name for p in out_dir.rglob("*"))


# ---------------------------------------------------------------------------
# Accepted layouts (these pass before and after the fix)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
def test_ljspeech_single_speaker_third_column_is_the_text(tmp_path, optimize):
    """LJSpeech ``id|text|normalized_text``: the normalized text is used."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(
        in_dir / "metadata.csv",
        [
            f"utt00|{TEXTS[0]}",
            f"utt01|raw text 1|{TEXTS[1]}",
            # The raw text may be empty: it is not read.
            f"utt02||{TEXTS[2]}",
        ],
    )
    proc = _run(_argv(in_dir, out_dir), optimize)
    assert proc.returncode == 0, proc.stderr[-4000:]
    rows = sorted(_rows(out_dir), key=lambda row: row["text"])
    assert [row["text"] for row in rows] == sorted(TEXTS)
    assert {row["speaker"] for row in rows} == {None}


@pytest.mark.integration
@_OPTIMIZE
def test_ljspeech_multi_speaker_id_speaker_text(tmp_path, optimize):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(
        in_dir / "metadata.csv",
        [f"utt00|alice|{TEXTS[0]}", f"utt01|bob|{TEXTS[1]}", f"utt02|bob|{TEXTS[2]}"],
    )
    proc = _run(_argv(in_dir, out_dir, single_speaker=False), optimize)
    assert proc.returncode == 0, proc.stderr[-4000:]
    by_text = {row["text"]: row["speaker"] for row in _rows(out_dir)}
    assert by_text == {TEXTS[0]: "alice", TEXTS[1]: "bob", TEXTS[2]: "bob"}
    config = json.loads((out_dir / "config.json").read_text("utf-8"))
    assert config["speaker_id_map"] == {"bob": 0, "alice": 1}


# ---------------------------------------------------------------------------
# Too many columns
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize("single_speaker", [False, True], ids=["multi", "single"])
@pytest.mark.parametrize("columns", [4, 5])
def test_ljspeech_row_with_too_many_columns_names_file_and_line(
    tmp_path, optimize, single_speaker, columns
):
    """A 4th column used to drop the columns between row[1] and row[-1]."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    extra = "|".join(f"part{i}" for i in range(columns - 1))
    metadata = _write_metadata(
        in_dir / "metadata.csv",
        [
            f"utt00|alice|{TEXTS[0]}",
            f"utt01|{extra}",
            f"utt02|bob|{TEXTS[2]}",
        ],
    )
    proc = _run(_argv(in_dir, out_dir, single_speaker=single_speaker), optimize)
    _assert_metadata_error(
        proc,
        out_dir,
        f"{metadata}:2: expected at most 3 columns separated by '|'",
        f"got {columns}",
        "cannot contain '|'",
    )


# ---------------------------------------------------------------------------
# Empty columns
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize(
    "row, single_speaker, column",
    [
        (f"|{TEXTS[1]}", True, "id (column 1)"),
        (f"  |{TEXTS[1]}", True, "id (column 1)"),
        ("utt01|", True, "text (column 2)"),
        ("utt01|   ", True, "text (column 2)"),
        (f"utt01|{TEXTS[1]}|", True, "text (column 3)"),
        (f"|bob|{TEXTS[1]}", False, "id (column 1)"),
        (f"utt01||{TEXTS[1]}", False, "speaker (column 2)"),
        ("utt01|bob|", False, "text (column 3)"),
        ("utt01|", False, "text (column 2)"),
    ],
    ids=[
        "single-empty-id",
        "single-blank-id",
        "single-empty-text",
        "single-blank-text",
        "single-empty-normalized-text",
        "multi-empty-id",
        "multi-empty-speaker",
        "multi-empty-text",
        "two-columns-empty-text",
    ],
)
def test_ljspeech_empty_column_names_file_and_line(
    tmp_path, optimize, row, single_speaker, column
):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    first = f"utt00|alice|{TEXTS[0]}" if not single_speaker else f"utt00|{TEXTS[0]}"
    metadata = _write_metadata(
        in_dir / "metadata.csv", [first, row, f"utt02|bob|{TEXTS[2]}"]
    )
    proc = _run(_argv(in_dir, out_dir, single_speaker=single_speaker), optimize)
    _assert_metadata_error(proc, out_dir, f"{metadata}:2: empty {column}")


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize(
    "row, column",
    [
        (f"|{TEXTS[1]}|1.0", "filename (column 1)"),
        ("b.wav||1.0", "text (column 2)"),
        ("b.wav|  ", "text (column 2)"),
    ],
    ids=["empty-filename", "empty-text", "blank-text"],
)
@pytest.mark.parametrize("single_speaker", [False, True], ids=["multi", "single"])
def test_mycroft_empty_column_names_file_and_line(
    tmp_path, optimize, row, column, single_speaker
):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    metadata = _write_metadata(
        in_dir / "speaker_a" / "voice-metadata.txt",
        [f"a.wav|{TEXTS[0]}|1.0", row],
    )
    proc = _run(
        _argv(in_dir, out_dir, dataset_format="mycroft", single_speaker=single_speaker),
        optimize,
    )
    _assert_metadata_error(proc, out_dir, f"{metadata}:2: empty {column}")


# ---------------------------------------------------------------------------
# Nothing is created when the metadata stops the run
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize(
    "lines, expected",
    [
        (None, "does not exist"),
        ([f"utt00|{TEXTS[0]}", "utt01"], ":2: expected at least 2 columns"),
        # --skip-audio is not given below: every listed audio file is missing.
        ([f"utt00|{TEXTS[0]}"], "No utterances found"),
    ],
    ids=["missing-metadata", "too-few-columns", "no-utterance"],
)
def test_metadata_error_creates_no_output_or_cache_dir(
    tmp_path, optimize, lines, expected
):
    in_dir, out_dir = tmp_path / "in", tmp_path / "data" / "out"
    cache_dir = tmp_path / "cache"
    in_dir.mkdir()
    if lines is not None:
        _write_metadata(in_dir / "metadata.csv", lines)
    argv = _argv(in_dir, out_dir, "--cache-dir", str(cache_dir))
    argv.remove("--skip-audio")
    proc = _run(argv, optimize)
    _assert_metadata_error(proc, out_dir, expected)
    assert not cache_dir.exists()
    assert not out_dir.parent.exists()


# ---------------------------------------------------------------------------
# mycroft: too many columns
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize("single_speaker", [False, True], ids=["multi", "single"])
def test_mycroft_row_with_too_many_columns_names_file_and_line(
    tmp_path, optimize, single_speaker
):
    """``filename|text|length``: a text with ``|`` was cut, its rest read as length."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    metadata = _write_metadata(
        in_dir / "speaker_a" / "voice-metadata.txt",
        [f"a.wav|{TEXTS[0]}|1.0", "b.wav|first half|second half|1.0"],
    )
    proc = _run(
        _argv(in_dir, out_dir, dataset_format="mycroft", single_speaker=single_speaker),
        optimize,
    )
    _assert_metadata_error(
        proc,
        out_dir,
        f"{metadata}:2: expected at most 3 columns separated by '|'",
        "got 4",
        "cannot contain '|'",
    )


# ---------------------------------------------------------------------------
# A multi-speaker layout that names one speaker only
# ---------------------------------------------------------------------------


@pytest.mark.integration
@_OPTIMIZE
def test_ljspeech_one_named_speaker_is_a_single_speaker_dataset(tmp_path, optimize):
    """``id|speaker|text`` with one speaker used to stop with a KeyError."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(
        in_dir / "metadata.csv",
        [f"utt0{i}|bob|{text}" for i, text in enumerate(TEXTS)],
    )
    proc = _run(_argv(in_dir, out_dir, single_speaker=False), optimize)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "Traceback" not in proc.stderr, proc.stderr[-4000:]
    rows = _rows(out_dir)
    assert sorted(row["text"] for row in rows) == sorted(TEXTS)
    assert {row["speaker_id"] for row in rows} == {None}
    config = json.loads((out_dir / "config.json").read_text("utf-8"))
    assert config["num_speakers"] == 1
    assert config["speaker_id_map"] == {}


@pytest.mark.integration
@_OPTIMIZE
def test_mycroft_one_speaker_dir_is_a_single_speaker_dataset(tmp_path, optimize):
    """One speaker directory without --single-speaker used to stop with a KeyError."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(
        in_dir / "speaker_a" / "voice-metadata.txt",
        [f"{i}.wav|{text}|1.0" for i, text in enumerate(TEXTS)],
    )
    proc = _run(
        _argv(in_dir, out_dir, dataset_format="mycroft", single_speaker=False),
        optimize,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "Traceback" not in proc.stderr, proc.stderr[-4000:]
    rows = _rows(out_dir)
    assert len(rows) == len(TEXTS)
    assert {row["speaker_id"] for row in rows} == {None}
    config = json.loads((out_dir / "config.json").read_text("utf-8"))
    assert config["num_speakers"] == 1
