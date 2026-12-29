"""``piper_train.preprocess`` when utterances or workers fail.

* Issue #1009: ``--extract-f0`` dropped every utterance (it read an
  undefined ``args.hop_length``) and the run still finished with an empty
  ``dataset.jsonl``. F0 now uses the hop length of the spectrogram cache, and
  a run in which no utterance produced a result fails.
* Issue #1010: the parent waited forever for results when a worker process
  died. A worker that exits with work outstanding now stops preprocessing
  with an error naming its exit code.
* An utterance that raised once in a worker (a transient failure) was left
  out of ``dataset.jsonl`` and the run still exited 0. A worker now retries
  an utterance once (not after a timeout); an utterance that still fails is
  listed in ``failed_utterances.txt`` and the run exits 1 unless
  ``--allow-failed-utterances`` is given.
* ``--single-speaker`` with ``--speaker-id`` logged an error and exited 0;
  it is now a usage error (status 2).
* The mycroft reader skipped missing and empty audio files without a word
  (the ljspeech reader warns).
* The parent read the dataset twice (to count it and to queue it): a file
  that appeared or went away in between made the two disagree, and a
  missing result left the parent waiting forever. It now reads it once.
* The metadata was checked with ``assert``, which ``python -O`` removes, and
  the mycroft reader did not check the number of columns at all. A missing
  metadata.csv, a row with too few columns and a dataset with no utterance
  now exit 1 with an error naming the file (and line), under ``-O`` too.

The end-to-end tests run preprocess in a subprocess (real worker processes)
with a time limit, so a regression to the hang fails instead of hanging the
test session. Faults are injected by a small driver script that patches the
phonemizer at import time; worker processes import the driver as their main
module under every start method (fork, spawn, forkserver), so they see the
patch too.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import signal
import struct
import subprocess
import sys
import textwrap
import wave
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for preprocess")
# preprocess imports f0_extraction, which needs torch; the Windows CI job
# installs no torch.
pytest.importorskip("torch", reason="torch required to import preprocess")

from piper_train import preprocess  # noqa: E402


# Generous: a healthy run of these tests takes a few seconds; the hang of
# Issue #1010 never ends.
RUN_TIMEOUT_SECONDS = int(os.environ.get("PREPROCESS_TEST_TIMEOUT", "120"))

TEXTS = [
    "Hello world, this is a test.",
    "Where are you going?",
    "The weather is nice today.",
    "Good morning everyone.",
]

# Patched into the driver: ``MODE`` selects the fault, ``"CRASH"`` in a text
# marks the utterance it hits.
_DRIVER = textwrap.dedent(
    """
    import os
    import signal
    import sys
    import time

    from piper_train import preprocess

    MODE = os.environ["PREPROCESS_FAULT"]
    # Texts already hit once in this worker process (the *-once modes).
    _hit = set()
    _orig_phonemize = preprocess.MultilingualPhonemizer.phonemize_with_prosody
    _orig_init = preprocess.MultilingualPhonemizer.__init__


    def _phonemize(self, text):
        if MODE == "exit" and "CRASH" in text:
            os._exit(3)  # dies without a result and without cleanup
        if MODE == "kill" and "CRASH" in text:
            os.kill(os.getpid(), signal.SIGKILL)  # like the OOM killer
        if MODE == "raise-all" or (MODE == "raise" and "CRASH" in text):
            raise ValueError("injected phonemizer failure")
        if MODE == "raise-once" and "CRASH" in text and text not in _hit:
            _hit.add(text)
            raise ValueError("injected transient failure")
        if MODE == "slow-once" and "CRASH" in text and text not in _hit:
            _hit.add(text)
            time.sleep(float(os.environ.get("PREPROCESS_SLEEP", "5")))
        return _orig_phonemize(self, text)


    def _init(self, *args, **kwargs):
        if MODE == "init":
            raise RuntimeError("injected worker setup failure")
        _orig_init(self, *args, **kwargs)
        if MODE == "slow-once":
            # Load the lazy G2P backends before the 1 s timeouts start.
            _orig_phonemize(self, "Warm up.")


    preprocess.MultilingualPhonemizer.phonemize_with_prosody = _phonemize
    preprocess.MultilingualPhonemizer.__init__ = _init

    if __name__ == "__main__":
        sys.argv = ["preprocess", *sys.argv[1:]]
        preprocess.main()
    """
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_dataset(in_dir: Path, texts: list[str], *, audio: bool = False) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "metadata.csv").write_text(
        "".join(f"utt{i:02d}|{t}\n" for i, t in enumerate(texts)), encoding="utf-8"
    )
    if audio:
        for i in range(len(texts)):
            _write_sine_wav(in_dir / "wavs" / f"utt{i:02d}.wav")


def _write_sine_wav(path: Path, seconds: float = 0.6, rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * n / rate)))
        for n in range(int(seconds * rate))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)


def _preprocess_argv(
    in_dir: Path, out_dir: Path, *extra: str, workers: int = 1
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
        "ljspeech",
        "--max-workers",
        str(workers),
        "--single-speaker",
        *extra,
    ]


def _run(cmd: list[str], env: dict[str, str] | None = None):
    """Run *cmd* in its own process group; kill the whole group on timeout.

    Worker processes are not daemons: when the parent hangs they would
    outlive a plain ``subprocess.run(timeout=...)``.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=RUN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        pytest.fail(
            f"preprocess did not finish within {RUN_TIMEOUT_SECONDS} s "
            f"(hang):\n{stdout[-2000:]}\n{stderr[-4000:]}"
        )
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _run_faulty(
    tmp_path: Path,
    fault: str,
    texts: list[str],
    workers: int = 1,
    extra: tuple[str, ...] = (),
):
    driver = tmp_path / "driver" / "faulty_preprocess.py"
    driver.parent.mkdir(parents=True, exist_ok=True)
    driver.write_text(_DRIVER, encoding="utf-8")
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, texts)
    argv = _preprocess_argv(in_dir, out_dir, "--skip-audio", *extra, workers=workers)
    proc = _run([sys.executable, str(driver), *argv], env={"PREPROCESS_FAULT": fault})
    return proc, out_dir


def _rows(out_dir: Path) -> list[dict]:
    path = out_dir / "dataset.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _failed(out_dir: Path) -> list[list[str]]:
    """``failed_utterances.txt`` as [utt_id, reason] rows."""
    path = out_dir / "failed_utterances.txt"
    assert path.is_file(), f"{path} was not written"
    return [line.split("\t") for line in path.read_text("utf-8").splitlines()]


# ---------------------------------------------------------------------------
# Issue #1009: --extract-f0
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_spectrogram_hop_length_matches_model():
    """F0 and spectrogram frames use the model's hop length."""
    pytest.importorskip("pytorch_lightning", reason="pytorch_lightning required")
    from piper_train.norm_audio import (  # noqa: PLC0415
        cache_norm_audio,
        cache_norm_audio_fast,
    )
    from piper_train.vits.lightning import VitsModel  # noqa: PLC0415

    model_defaults = inspect.signature(VitsModel.__init__).parameters
    assert model_defaults["hop_length"].default == preprocess.SPEC_HOP_LENGTH
    assert model_defaults["filter_length"].default == preprocess.SPEC_FILTER_LENGTH
    assert model_defaults["win_length"].default == preprocess.SPEC_WINDOW_LENGTH
    for cache in (cache_norm_audio, cache_norm_audio_fast):
        params = inspect.signature(cache).parameters
        assert params["hop_length"].default == preprocess.SPEC_HOP_LENGTH


@pytest.mark.integration
def test_extract_f0_keeps_every_utterance(tmp_path):
    pytest.importorskip("pyworld", reason="pyworld required for --extract-f0")
    import torch  # noqa: PLC0415

    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    texts = TEXTS[:3]
    _write_dataset(in_dir, texts, audio=True)
    proc = _run(
        [
            sys.executable,
            "-m",
            "piper_train.preprocess",
            *_preprocess_argv(in_dir, out_dir, "--extract-f0", workers=2),
        ]
    )
    assert proc.returncode == 0, proc.stderr[-4000:]

    rows = _rows(out_dir)
    assert sorted(Path(r["audio_path"]).name for r in rows) == [
        f"utt{i:02d}.wav" for i in range(len(texts))
    ]
    for row in rows:
        assert row["f0_path"] is not None
        f0_path = Path(row["f0_path"])
        assert f0_path.is_file()
        cached = torch.load(f0_path, weights_only=False)
        assert cached["hop_length"] == preprocess.SPEC_HOP_LENGTH
        assert cached["sample_rate"] == 22050
        # The 220 Hz sine is read and resampled correctly.
        voiced_f0 = cached["f0"][cached["voiced"] > 0]
        assert abs(float(voiced_f0.median()) - 220.0) < 5.0
        # Same hop as the spectrogram: frame counts differ only by the STFT
        # edges (the sine has no silence for the VAD to trim).
        spec = torch.load(row["audio_spec_path"], weights_only=True)
        assert abs(cached["f0"].numel() - spec.shape[-1]) <= 5


@pytest.mark.unit
def test_extract_f0_without_pyworld_is_refused(tmp_path, monkeypatch, capsys):
    """Without pyworld every ``f0_path`` would silently be null."""
    monkeypatch.setattr(preprocess.f0_extraction, "HAS_PYWORLD", False)
    monkeypatch.setattr(
        preprocess.f0_extraction,
        "PYWORLD_IMPORT_ERROR",
        "ModuleNotFoundError: No module named 'pkg_resources'",
    )
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, TEXTS[:1], audio=True)
    monkeypatch.setattr(
        sys, "argv", ["preprocess", *_preprocess_argv(in_dir, out_dir, "--extract-f0")]
    )
    with pytest.raises(SystemExit) as excinfo:
        preprocess.main()
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "requires pyworld" in err
    assert "No module named 'pkg_resources'" in err
    assert "pyworld-prebuilt" in err
    assert "piper-train[train]" in err
    assert not (out_dir / "dataset.jsonl").exists()


# ---------------------------------------------------------------------------
# Utterances that produce no result
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("allow", [False, True])
def test_all_utterances_dropped_fails(tmp_path, allow):
    """An empty dataset is an error even with --allow-failed-utterances."""
    extra = ("--allow-failed-utterances",) if allow else ()
    proc, out_dir = _run_faulty(tmp_path, "raise-all", TEXTS, extra=extra)
    assert proc.returncode != 0
    assert f"0 of {len(TEXTS)}" in proc.stderr
    assert _rows(out_dir) == []
    assert len(_failed(out_dir)) == len(TEXTS)


@pytest.mark.integration
@pytest.mark.parametrize("workers", [1, 2])
def test_transient_failure_is_retried(tmp_path, workers):
    """An utterance that raises once is retried and kept (exit 0)."""
    texts = [*TEXTS[:3], "CRASH here."]
    proc, out_dir = _run_faulty(tmp_path, "raise-once", texts, workers=workers)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert sorted(row["text"] for row in _rows(out_dir)) == sorted(texts)
    assert _failed(out_dir) == []
    assert "could not be processed" not in proc.stderr


@pytest.mark.integration
@pytest.mark.parametrize("workers", [1, 2])
def test_persistent_failure_exits_nonzero_and_lists_it(tmp_path, workers):
    texts = [*TEXTS[:3], "CRASH here."]
    proc, out_dir = _run_faulty(tmp_path, "raise", texts, workers=workers)
    assert proc.returncode == 1, proc.stderr[-4000:]
    # The other rows are still written.
    assert sorted(row["text"] for row in _rows(out_dir)) == sorted(texts[:3])
    failed = _failed(out_dir)
    assert [row[0] for row in failed] == ["utt03"]
    assert "injected phonemizer failure" in failed[0][1]
    assert f"1 of {len(texts)} utterance(s) could not be processed" in proc.stderr
    assert "utt03" in proc.stderr
    assert "--allow-failed-utterances" in proc.stderr


@pytest.mark.integration
@pytest.mark.parametrize("workers", [1, 2])
def test_allow_failed_utterances_exits_zero(tmp_path, workers):
    texts = [*TEXTS[:3], "CRASH here."]
    proc, out_dir = _run_faulty(
        tmp_path,
        "raise",
        texts,
        workers=workers,
        extra=("--allow-failed-utterances",),
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert len(_rows(out_dir)) == 3
    assert [row[0] for row in _failed(out_dir)] == ["utt03"]
    assert f"1 of {len(texts)} utterance(s) could not be processed" in proc.stderr


@pytest.mark.integration
def test_failed_ids_in_the_log_are_capped_at_20(tmp_path):
    texts = [*TEXTS[:2], *(f"CRASH {i}." for i in range(22))]
    proc, out_dir = _run_faulty(tmp_path, "raise", texts, workers=2)
    assert proc.returncode == 1, proc.stderr[-4000:]
    failed_ids = [f"utt{i:02d}" for i in range(2, 24)]
    assert [row[0] for row in _failed(out_dir)] == failed_ids
    log = proc.stderr
    assert all(utt_id in log for utt_id in failed_ids[:20])
    assert failed_ids[20] not in log and failed_ids[21] not in log
    assert "and 2 more" in log


@pytest.mark.integration
@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs SIGALRM")
@pytest.mark.parametrize("workers", [1, 2])
def test_timeout_is_not_retried(tmp_path, workers):
    """A timed-out utterance is not tried again (it would time out again)."""
    texts = [*TEXTS[:3], "CRASH here."]
    proc, out_dir = _run_faulty(
        tmp_path,
        "slow-once",
        texts,
        workers=workers,
        extra=("--timeout-seconds", "1"),
    )
    assert proc.returncode == 1, proc.stderr[-4000:]
    assert all("CRASH" not in row["text"] for row in _rows(out_dir))
    failed = _failed(out_dir)
    assert [row[0] for row in failed] == ["utt03"]
    assert "timed out after 1 s" in failed[0][1]


@pytest.mark.unit
@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs SIGALRM")
def test_failed_utterance_does_not_leave_the_alarm_armed():
    """A worker that waits for work after a failure must not time out.

    The alarm armed for an utterance that raised used to stay armed: in a
    worker idle in ``queue_in.get()`` it fired later, the worker exited, and
    the parent stopped the run as if the worker had crashed.
    """
    import argparse  # noqa: PLC0415
    import queue as queue_mod  # noqa: PLC0415

    class _Failing:
        def phonemize_with_prosody(self, text):
            raise ValueError("always fails")

    class _Queue:
        def __init__(self, items):
            self._items = list(items)

        def get(self):
            return self._items.pop(0)

        def task_done(self):
            pass

    args = argparse.Namespace(
        debug=True,
        text_casing="ignore",
        energy_vad=True,
        phoneme_id_map={"_": [0], "^": [1], "$": [2]},
        timeout_seconds=30,
        skip_audio=True,
    )
    utt = preprocess.Utterance(text="x", audio_path=Path("utt00.wav"))
    queue_out = queue_mod.Queue()
    old_handler = signal.getsignal(signal.SIGALRM)
    try:
        preprocess._phonemize_batch_multilingual_impl(
            args, _Queue([[utt], None]), queue_out, _Failing(), "test"
        )
        remaining = signal.alarm(0)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    assert remaining == 0
    assert queue_out.qsize() == 1


# ---------------------------------------------------------------------------
# Issue #1010: worker process dies
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("workers", [1, 2])
def test_worker_killed_mid_run_fails_instead_of_hanging(tmp_path, workers):
    texts = [*TEXTS, "CRASH now.", *TEXTS]
    proc, out_dir = _run_faulty(tmp_path, "exit", texts, workers=workers)
    assert proc.returncode != 0
    assert "exit code 3" in proc.stderr
    assert "never produced a result" in proc.stderr
    # Rows written before the stop are kept (dataset.jsonl is appended to),
    # but never the crashed utterance.
    assert all("CRASH" not in row["text"] for row in _rows(out_dir))


@pytest.mark.integration
@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL (POSIX)")
def test_worker_killed_by_signal_is_named(tmp_path):
    texts = [*TEXTS, "CRASH now."]
    proc, _out_dir = _run_faulty(tmp_path, "kill", texts)
    assert proc.returncode != 0
    assert "exit code -9 (killed by SIGKILL)" in proc.stderr


@pytest.mark.integration
def test_worker_that_cannot_start_fails_instead_of_hanging(tmp_path):
    """A worker whose setup raises exits before it takes any work."""
    proc, _out_dir = _run_faulty(tmp_path, "init", TEXTS)
    assert proc.returncode != 0
    assert "exit code 1" in proc.stderr
    assert f"{len(TEXTS)} of {len(TEXTS)} utterance(s) never produced" in proc.stderr


# ---------------------------------------------------------------------------
# Arguments and dataset readers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_single_speaker_with_speaker_id_is_a_usage_error(tmp_path, monkeypatch, capsys):
    """Both flags used to log an error and finish with status 0."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, TEXTS[:1], audio=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["preprocess", *_preprocess_argv(in_dir, out_dir, "--speaker-id", "0")],
    )
    with pytest.raises(SystemExit) as excinfo:
        preprocess.main()
    assert excinfo.value.code == 2
    assert "--single-speaker and --speaker-id" in capsys.readouterr().err
    assert not out_dir.exists()


@pytest.mark.integration
def test_mycroft_warns_about_missing_and_empty_audio(tmp_path):
    """Like the ljspeech reader: each skipped file is named in a warning."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    speaker_dir = in_dir / "speaker_a"
    speaker_dir.mkdir(parents=True)
    _write_sine_wav(speaker_dir / "good.wav")
    (speaker_dir / "empty.wav").write_bytes(b"")
    (speaker_dir / "voice-metadata.txt").write_text(
        f"good.wav|{TEXTS[0]}|1.0\n"
        f"missing.wav|{TEXTS[1]}|1.0\n"
        f"empty.wav|{TEXTS[2]}|1.0\n",
        encoding="utf-8",
    )
    argv = _preprocess_argv(in_dir, out_dir)
    argv[argv.index("ljspeech")] = "mycroft"
    proc = _run([sys.executable, "-m", "piper_train.preprocess", *argv])
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert [Path(row["audio_path"]).name for row in _rows(out_dir)] == ["good.wav"]
    assert "Missing missing.wav" in proc.stderr
    assert f"Empty file: {speaker_dir / 'empty.wav'}" in proc.stderr
    # Read once: each file is named once.
    assert proc.stderr.count("Missing missing.wav") == 1


# Wraps the ljspeech reader: when its first read is done (the parent used to
# read the dataset once to count it and again to queue it), it changes the
# audio files as ``PREPROCESS_CHANGE`` says. The number of calls goes to
# ``PREPROCESS_CALLS``.
_CHANGING_DRIVER = textwrap.dedent(
    """
    import os
    import sys
    from pathlib import Path

    from piper_train import preprocess

    _orig = preprocess.ljspeech_dataset
    _calls = 0


    def _reader(args):
        global _calls
        _calls += 1
        Path(os.environ["PREPROCESS_CALLS"]).write_text(str(_calls))
        yield from _orig(args)
        if _calls == 1:
            change, wav = os.environ["PREPROCESS_CHANGE"].split(":", 1)
            if change == "remove":
                os.remove(wav)
            else:
                Path(wav).write_bytes(Path(os.environ["PREPROCESS_SOURCE"]).read_bytes())


    preprocess.ljspeech_dataset = _reader

    if __name__ == "__main__":
        sys.argv = ["preprocess", *sys.argv[1:]]
        preprocess.main()
    """
)


def _run_changing(tmp_path: Path, change: str, wav_index: int):
    """Preprocess 3 utterances with ``utt<wav_index>.wav`` changed mid-run."""
    driver = tmp_path / "driver" / "changing_preprocess.py"
    driver.parent.mkdir(parents=True, exist_ok=True)
    driver.write_text(_CHANGING_DRIVER, encoding="utf-8")
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, TEXTS[:3], audio=True)
    wav = in_dir / "wavs" / f"utt{wav_index:02d}.wav"
    if change == "add":
        wav.unlink()
    calls = tmp_path / "calls.txt"
    proc = _run(
        [sys.executable, str(driver), *_preprocess_argv(in_dir, out_dir)],
        env={
            "PREPROCESS_CHANGE": f"{change}:{wav}",
            "PREPROCESS_SOURCE": str(in_dir / "wavs" / "utt00.wav"),
            "PREPROCESS_CALLS": str(calls),
        },
    )
    return proc, out_dir, int(calls.read_text())


@pytest.mark.integration
def test_audio_removed_after_reading_is_a_failed_utterance(tmp_path):
    """The run used to count 3, queue 2 and wait forever for the third."""
    proc, out_dir, calls = _run_changing(tmp_path, "remove", 1)
    assert calls == 1
    assert proc.returncode == 1, proc.stderr[-4000:]
    assert sorted(Path(row["audio_path"]).name for row in _rows(out_dir)) == [
        "utt00.wav",
        "utt02.wav",
    ]
    assert [row[0] for row in _failed(out_dir)] == ["utt01"]
    assert "1 of 3 utterance(s) could not be processed" in proc.stderr


@pytest.mark.integration
def test_audio_added_after_reading_is_not_queued(tmp_path):
    """The run used to count 2 and queue 3, so one result was never read."""
    proc, out_dir, calls = _run_changing(tmp_path, "add", 2)
    assert calls == 1
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert sorted(Path(row["audio_path"]).name for row in _rows(out_dir)) == [
        "utt00.wav",
        "utt01.wav",
    ]
    assert _failed(out_dir) == []
    assert "Processing 2 utterance(s)" in proc.stderr


# ---------------------------------------------------------------------------
# Input checks that ``python -O`` removed, and metadata rows with too few
# columns
# ---------------------------------------------------------------------------
#
# The readers checked the metadata with ``assert``: under ``python -O`` a
# missing metadata.csv was a FileNotFoundError traceback, a dataset with no
# utterance finished with status 0 and an empty dataset.jsonl, and a row with
# too few columns was an IndexError traceback (mycroft: always). They now stop
# with status 1 and an error naming the file (and line) at fault, under -O too.

# Run once as is and once under ``python -O`` (asserts removed).
_OPTIMIZE = pytest.mark.parametrize("optimize", [(), ("-O",)], ids=["plain", "O"])


def _run_preprocess(argv: list[str], optimize: tuple[str, ...]):
    return _run([sys.executable, *optimize, "-m", "piper_train.preprocess", *argv])


def _assert_input_error(proc, *expected: str) -> None:
    """Status 1, the expected text in the log, no traceback."""
    assert proc.returncode == 1, proc.stderr[-4000:]
    assert "Traceback" not in proc.stderr, proc.stderr[-4000:]
    for text in expected:
        assert text in proc.stderr, proc.stderr[-4000:]


def _mycroft_argv(in_dir: Path, out_dir: Path, *extra: str) -> list[str]:
    argv = _preprocess_argv(in_dir, out_dir, *extra)
    argv[argv.index("ljspeech")] = "mycroft"
    return argv


@pytest.mark.integration
@_OPTIMIZE
def test_missing_metadata_csv_is_an_error(tmp_path, optimize):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    proc = _run_preprocess(_preprocess_argv(in_dir, out_dir), optimize)
    _assert_input_error(proc, f"{in_dir / 'metadata.csv'} does not exist")
    assert _rows(out_dir) == []


@pytest.mark.integration
@_OPTIMIZE
@pytest.mark.parametrize(
    "row, columns",
    [("utt01", 1), ("", 0)],
    ids=["one-column", "empty-line"],
)
def test_ljspeech_row_with_too_few_columns_names_file_and_line(
    tmp_path, optimize, row, columns
):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    metadata = in_dir / "metadata.csv"
    metadata.write_text(
        f"utt00|{TEXTS[0]}\n{row}\nutt02|{TEXTS[2]}\n", encoding="utf-8"
    )
    proc = _run_preprocess(_preprocess_argv(in_dir, out_dir, "--skip-audio"), optimize)
    _assert_input_error(
        proc,
        f"{metadata}:2: expected at least 2 columns separated by '|'",
        f"got {columns}",
    )
    # Stopped before any utterance was processed.
    assert _rows(out_dir) == []


@pytest.mark.integration
@_OPTIMIZE
def test_mycroft_row_with_too_few_columns_names_file_and_line(tmp_path, optimize):
    """The mycroft reader indexed row[1] unchecked: IndexError traceback."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    speaker_dir = in_dir / "speaker_a"
    speaker_dir.mkdir(parents=True)
    metadata = speaker_dir / "voice-metadata.txt"
    metadata.write_text(f"good.wav|{TEXTS[0]}|1.0\nno-text.wav\n", encoding="utf-8")
    proc = _run_preprocess(_mycroft_argv(in_dir, out_dir, "--skip-audio"), optimize)
    _assert_input_error(
        proc,
        f"{metadata}:2: expected at least 2 columns separated by '|'",
        "got 1",
    )
    assert _rows(out_dir) == []


@pytest.mark.integration
@_OPTIMIZE
def test_ljspeech_without_any_utterance_is_an_error(tmp_path, optimize):
    """Every listed audio file missing: -O used to finish with status 0."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, TEXTS[:2])  # no audio files
    proc = _run_preprocess(_preprocess_argv(in_dir, out_dir), optimize)
    _assert_input_error(proc, "No utterances found", str(in_dir / "metadata.csv"))
    assert "Missing utt00" in proc.stderr
    assert _rows(out_dir) == []


@pytest.mark.integration
@_OPTIMIZE
def test_mycroft_without_metadata_files_is_an_error(tmp_path, optimize):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    (in_dir / "speaker_a").mkdir(parents=True)
    proc = _run_preprocess(_mycroft_argv(in_dir, out_dir), optimize)
    _assert_input_error(proc, "No utterances found", "*-metadata.txt", str(in_dir))
    assert _rows(out_dir) == []


# os.cpu_count() returns None when the number of CPUs cannot be determined.
_NO_CPU_COUNT_DRIVER = textwrap.dedent(
    """
    import os
    import sys

    os.cpu_count = lambda: None

    from piper_train import preprocess

    if __name__ == "__main__":
        sys.argv = ["preprocess", *sys.argv[1:]]
        preprocess.main()
    """
)


@pytest.mark.integration
@_OPTIMIZE
def test_unknown_cpu_count_uses_one_worker(tmp_path, optimize):
    """Without --max-workers: an assert stopped the run; -O hit a TypeError."""
    driver = tmp_path / "driver" / "no_cpu_count_preprocess.py"
    driver.parent.mkdir(parents=True, exist_ok=True)
    driver.write_text(_NO_CPU_COUNT_DRIVER, encoding="utf-8")
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dataset(in_dir, TEXTS[:2])
    argv = _preprocess_argv(in_dir, out_dir, "--skip-audio")
    del argv[argv.index("--max-workers") : argv.index("--max-workers") + 2]
    proc = _run([sys.executable, *optimize, str(driver), *argv])
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "Processing 2 utterance(s) with 1 worker(s)" in proc.stderr
    assert len(_rows(out_dir)) == 2
