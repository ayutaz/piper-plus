#!/usr/bin/env python3
"""End-to-end gate for the C++ CLI's ``--output-timing`` flag (issue #652).

Issue #652 was reported against the CLI, not the library: ``--output-timing``
was accepted, ``--debug`` printed ``Extracted timing for 38 phonemes``, and
then no file appeared and no ``Wrote phoneme timing to ...`` line was logged.
The cause was in ``piper.cpp`` (per-phrase timings were never forwarded to the
caller's ``SynthesisResult``), but the *symptom* the reporter could observe
lived entirely in ``main.cpp``'s write path:

    if (runConfig.outputTimingPath && result.hasTimingInfo) { ...write... }

Nothing in CI ever ran the CLI binary with ``--output-timing``. The gtest
suites added in PR #658 drive ``textToAudio`` / the C API directly, so they
cover the propagation but not this gate, the JSON/TSV writers invoked from it,
or the flag parsing in front of it. ``main.cpp`` has no test-reachable entry
point at all, which is why the reporter's exact command had to be turned into
a CI step instead of another unit test.

What each case defends, and how it fails if the defence is removed:

``single_sentence_json``
    The reporter's own command. Fails with "timing file was not created" the
    moment timing stops reaching the final result.

``multi_unit_offsets``
    The entry after each phrase boundary must start at least half the
    inserted ``--phoneme-silence`` after the boundary entry ends. With
    ``--phoneme-silence`` the line is split into phrases, so several
    ``synthesize`` calls contribute; if the concatenation offset is dropped and
    each unit's timings stay relative to itself, the next unit restarts near 0
    and the gap goes negative, while every per-unit assertion still holds. The
    case also asserts how many inferences ran so it cannot decay into a
    single-unit run.

    It does NOT count entries at ``start_ms == 0``: every unit starts with BOS
    and PAD (the training layout, issue #1067), and those ids advance the
    cursor without emitting an entry (contract ``[calculation.special_ids]``),
    so the first entry starts after them, not at 0.

``tsv_format``
    The TSV writer is reached only from ``main.cpp``, so no unit test can see
    a change to its header or column count.

``srt_format``
    ``--timing-format srt`` (issue #657). The contract declares srt for all six
    runtimes and ``outputTimingsAsSRT`` existed all along; only the CLI
    exposure was missing, so the flag exited 1.

``missing_timing_is_diagnosed``
    When ``--output-timing`` is requested and no timing is available, the CLI
    must say so. Before this gate it wrote nothing and exited 0 -- byte-for-byte
    the same observable behaviour as the #652 bug, which is why the reporter
    could not tell a broken build from a model without a ``durations`` output.

``no_flag_writes_nothing``
    Guards the opposite direction: the writer must stay behind the flag.

``streaming_refuses_output_timing``
    ``--streaming`` with ``--output-timing`` exits 1 with the C# CLI's message
    and writes neither audio nor a timing file (issue #1089). The two used to
    be accepted together, and only when ``--output-raw`` came with them.

``streaming_alone_writes_raw_pcm_per_sentence``
    ``--streaming`` without ``--output-raw`` writes raw PCM int16 to stdout,
    one sentence at a time (issue #1089). It used to be ignored without
    ``--output-raw``: a WAV file landed in the working directory and stdout
    stayed empty.

Anti-vacuity: the fixture model must declare a ``durations`` output (byte scan)
and the binary must report it under ``--debug``. Without both checks this whole
file would pass on a model that cannot produce timing at all -- the same
"the gate goes green because its subject is absent" shape as #652 / #659.

Exit codes: 0 = all cases passed, 1 = at least one case failed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The reporter's text (issue #652), kept verbatim including the accent.
REPORTER_TEXT = "Hola, esta es una prueba de sincronización."
MULTI_SENTENCE_TEXT = "Hola mundo. Adios amigo. Buenos dias."
# Split into phrases by --phoneme-silence so the CLI runs several inferences.
MULTI_UNIT_TEXT = "Hola mundo. Adios amigo."
# The C++ text path synthesizes each sentence of a line separately, like
# PiperVoice, so the two sentences above are two units before any phrase split.
MULTI_UNIT_SENTENCES = 2
# The phoneme that ends a phrase and the silence inserted after it.
PHRASE_SPLIT_PHONEME = "l"
PHRASE_SPLIT_SECONDS = 0.3
# The <break> between the two SSML segments of case_ssml_timing_is_written.
SSML_BREAK_SECONDS = 0.3


def _boundary_gap_floor_ms(silence_seconds: float) -> float:
    """Least gap a unit boundary may show between two timing entries.

    The gap is not exactly the inserted silence: the special ids around the
    boundary (the previous unit's trailing PAD and EOS, the next unit's BOS and
    PAD) advance the cursor without an entry, and Strategy A's front trim
    shortens the unit without moving its timings. Measured on the fixture
    model these terms stay within 60 ms, while the gap between two entries
    inside a unit stays below 60 ms. Half the silence separates the two, and a
    dropped offset makes the gap negative.
    """
    return silence_seconds * 1000.0 / 2.0


# docs/spec/phoneme-timing-contract.toml [output_formats.tsv].header.
# The C++ CLI emitted eight columns led by `phoneme` until issue #716.
TSV_HEADER = "start_ms\tend_ms\tduration_ms\tphoneme"
TSV_COLUMNS = 4

# Rust/Go emit `ph_0` / `p0` instead of phoneme names (#656). The C++ path uses
# the PUA reverse map and must never degrade to that shape.
PLACEHOLDER_RE = re.compile(r"^(?:ph_\d+|p\d+)$")

BINARY_CANDIDATES = (
    "build/piper-plus",
    "build-full/piper-plus",
    "build/piper",
    "build-full/piper",
)

DEFAULT_MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"


class CaseFailure(Exception):
    """A single case failed. Message is reported verbatim."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise CaseFailure(message)


def find_binary(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    for rel in BINARY_CANDIDATES:
        path = REPO_ROOT / rel
        if path.is_file():
            return path
    return None


def run_cli(
    binary: Path,
    model: Path,
    config: Path,
    text: str,
    workdir: Path,
    *,
    timing_path: Path | None = None,
    timing_format: str | None = None,
    debug: bool = False,
    extra_args: list[str] | None = None,
    output_mode: str = "file",
) -> subprocess.CompletedProcess[str]:
    """Invoke the CLI exactly as a user would, feeding `text` on stdin.

    `output_mode` selects which of the CLI's four sinks to use. They are
    separate code paths in `processLine`, and each has to record the emitted
    sample count for `total_duration_ms` (issue #662) -- the non-streaming
    `--output-raw` path shipped without it because every case here used
    `--output_file`.
    """
    cmd = [
        str(binary),
        "--model",
        str(model),
        "--config",
        str(config),
        "--language",
        "es",
    ]
    if output_mode == "file":
        cmd += ["--output_file", str(workdir / "out.wav")]
    elif output_mode == "dir":
        cmd += ["--output_dir", str(workdir)]
    elif output_mode == "stdout":
        # `-f -` selects OUTPUT_STDOUT; omitting a sink flag would fall through
        # to OUTPUT_DIRECTORY (cwd), which is a different branch entirely.
        cmd += ["--output_file", "-"]
    elif output_mode == "raw":
        cmd.append("--output-raw")
    elif output_mode == "streaming":
        # --streaming selects raw PCM on stdout by itself (issue #1089).
        cmd.append("--streaming")
    else:
        raise AssertionError(f"unknown output_mode {output_mode!r}")
    if timing_path is not None:
        cmd += ["--output-timing", str(timing_path)]
    if timing_format is not None:
        cmd += ["--timing-format", timing_format]
    if debug:
        cmd.append("--debug")
    if extra_args:
        cmd += extra_args

    if output_mode in {"stdout", "raw", "streaming"}:
        # Audio goes to stdout, so it must not be decoded as text.
        raw = subprocess.run(
            cmd,
            input=(text + "\n").encode("utf-8"),
            capture_output=True,
            cwd=REPO_ROOT,
            timeout=300,
        )
        # Persist the bytes so the caller can measure what the sink received;
        # returning them as `stdout` would mean decoding audio as text.
        (workdir / "sink.bin").write_bytes(raw.stdout)
        return subprocess.CompletedProcess(
            raw.args,
            raw.returncode,
            stdout="",
            stderr=raw.stderr.decode("utf-8", errors="replace"),
        )

    return subprocess.run(
        cmd,
        input=text + "\n",
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )


def wav_info(path: Path) -> tuple[int, float]:
    with wave.open(str(path)) as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return rate, (frames / rate if rate else 0.0)


def assert_timing_json(payload: dict, wav: Path, *, label: str) -> list[dict]:
    """Shared structural assertions for one timing JSON document."""
    for key in ("phonemes", "total_duration_ms", "sample_rate", "frame_shift_ms"):
        _check(key in payload, f"{label}: timing JSON is missing key '{key}'")

    entries = payload["phonemes"]
    _check(
        isinstance(entries, list) and len(entries) > 0,
        f"{label}: 'phonemes' is empty -- the CLI wrote a timing file with no "
        "entries, which is the #652 symptom one layer further in",
    )

    for index, entry in enumerate(entries):
        for key in (
            "phoneme",
            "start_ms",
            "end_ms",
            "duration_ms",
            "start_frame",
            "end_frame",
        ):
            _check(key in entry, f"{label}: entry {index} is missing key '{key}'")
        name = entry["phoneme"]
        _check(
            isinstance(name, str) and name != "",
            f"{label}: entry {index} has an empty phoneme name",
        )
        _check(
            not PLACEHOLDER_RE.match(name),
            f"{label}: entry {index} phoneme is the placeholder '{name}' "
            "instead of a phoneme name (see #656 for the Rust/Go shape)",
        )
        _check(
            entry["start_ms"] >= 0.0,
            f"{label}: entry {index} has a negative start_ms {entry['start_ms']}",
        )
        _check(
            entry["end_ms"] >= entry["start_ms"],
            f"{label}: entry {index} ends before it starts "
            f"({entry['end_ms']} < {entry['start_ms']})",
        )

    starts = [entry["start_ms"] for entry in entries]
    for index in range(1, len(starts)):
        _check(
            starts[index] >= starts[index - 1],
            f"{label}: start_ms goes backwards at entry {index} "
            f"({starts[index]} < {starts[index - 1]})",
        )

    max_end = max(entry["end_ms"] for entry in entries)
    # NOT asserted equal to total_duration_ms: the contract makes the aggregate
    # total the emitted stream length, which is longer than the last entry's end
    # by the trailing pad/eos frames, the trailing silence, and the pre-ceil gap
    # of #653. It must not EXCEED the stream, though.
    _check(
        max_end <= payload["total_duration_ms"] + 1e-6,
        f"{label}: the last entry ends at {max_end} ms, past the reported "
        f"total_duration_ms {payload['total_duration_ms']}",
    )

    rate, duration_sec = wav_info(wav)

    # `[concatenation].aggregate_total_duration_ms` defines the aggregate total
    # as the EMITTED STREAM LENGTH -- the offset after the last unit, inter-unit
    # silence included -- explicitly "NOT the sum of the per-unit cursor walks".
    # The writer used to derive it from max(end_ms) over the entries, which
    # omits the trailing pad/eos frames and the trailing silence, and (because
    # the durations tensor is pre-ceil, #653) understates the rest as well. The
    # WAV is written from the same buffer the offsets are anchored to, so the
    # two must agree to within a sample.
    wav_ms = duration_sec * 1000.0
    _check(
        abs(payload["total_duration_ms"] - wav_ms) <= 1000.0 / rate,
        f"{label}: total_duration_ms is {payload['total_duration_ms']} ms but "
        f"the emitted stream is {wav_ms} ms. The contract defines the aggregate "
        "total as the emitted stream length, not max(end_ms) over the entries "
        "(issue #662)",
    )
    _check(
        payload["sample_rate"] == rate,
        f"{label}: timing sample_rate {payload['sample_rate']} does not match "
        f"the WAV's {rate}",
    )
    _check(
        payload["frame_shift_ms"] > 0.0,
        f"{label}: frame_shift_ms must be positive, got "
        f"{payload['frame_shift_ms']}",
    )
    # One-sided only: timing is known to run SHORT of the real audio (#653),
    # so a lower bound would fail for reasons unrelated to this gate.
    _check(
        max_end <= duration_sec * 1000.0 + 1.0,
        f"{label}: timing extends to {max_end} ms, past the {duration_sec * 1000.0} "
        "ms of audio actually written",
    )
    return entries


# ── cases ────────────────────────────────────────────────────────────────


def case_single_sentence_json(binary: Path, model: Path, config: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.json"
        proc = run_cli(
            binary, model, config, REPORTER_TEXT, workdir,
            timing_path=timing, debug=True,
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")

        # Anti-vacuity: the run must have had timing to write in the first place.
        _check(
            "Model supports duration output" in log,
            "the fixture model did not report duration support, so this gate "
            f"would pass vacuously\n{log}",
        )
        _check(
            "Extracted timing for" in log,
            f"no 'Extracted timing for N phonemes' line in --debug output\n{log}",
        )
        # The reporter's missing line.
        _check(
            "Wrote phoneme timing to" in log,
            "the CLI never logged 'Wrote phoneme timing to ...' -- this is the "
            f"exact #652 symptom\n{log}",
        )
        _check(
            timing.is_file() and timing.stat().st_size > 0,
            "the timing file was not created (or is empty) even though "
            "--output-timing was passed -- this is issue #652",
        )
        entries = assert_timing_json(
            json.loads(timing.read_text(encoding="utf-8")),
            workdir / "out.wav",
            label="single_sentence_json",
        )
        return f"{len(entries)} phonemes, file {timing.stat().st_size} bytes"


def case_multi_unit_offsets(binary: Path, model: Path, config: Path) -> str:
    """Concatenation offsets survive a run with more than one inference.

    The C++ text path synthesizes each sentence separately (like PiperVoice),
    and `--phoneme-silence` further splits a sentence into phrases at the
    given phoneme, so `Hola mundo. Adios amigo.` runs one inference per phrase
    of each sentence. The phrase boundary is the one checked below because it
    inserts a known silence.

    The unit count is therefore asserted, not assumed -- otherwise this case
    would silently decay back into a duplicate of single_sentence_json.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.json"
        proc = run_cli(
            binary, model, config, MULTI_UNIT_TEXT, workdir,
            timing_path=timing, debug=True,
            extra_args=[
                "--phoneme-silence", PHRASE_SPLIT_PHONEME, str(PHRASE_SPLIT_SECONDS),
            ],
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        _check(timing.is_file(), "the timing file was not created (#652)")

        units = log.count("Extracted timing for")
        _check(
            units >= 2,
            f"only {units} inference(s) produced timing, so no concatenation "
            "offset was exercised and this case cannot detect an offset "
            "regression. --phoneme-silence must split the input into phrases.",
        )

        entries = assert_timing_json(
            json.loads(timing.read_text(encoding="utf-8")),
            workdir / "out.wav",
            label="multi_unit_offsets",
        )

        # The concatenation guard. The entry after each phrase boundary must
        # sit past the inserted silence; if the accumulated offset is dropped,
        # every unit restarts from its own start and the gap goes negative.
        boundaries = [
            i for i, e in enumerate(entries[:-1])
            if e["phoneme"] == PHRASE_SPLIT_PHONEME
        ]
        _check(
            len(boundaries) >= 1
            and len(boundaries) == units - MULTI_UNIT_SENTENCES,
            f"{len(boundaries)} '{PHRASE_SPLIT_PHONEME}' boundaries for {units} "
            f"units of {MULTI_UNIT_SENTENCES} sentences; the phrase split no "
            "longer matches the input",
        )
        floor_ms = _boundary_gap_floor_ms(PHRASE_SPLIT_SECONDS)
        for i in boundaries:
            gap = entries[i + 1]["start_ms"] - entries[i]["end_ms"]
            _check(
                gap >= floor_ms,
                f"the entry after the phrase boundary at index {i} starts "
                f"{gap:.1f} ms after it ends, below {floor_ms:.1f} ms; per-unit "
                "timings were concatenated without applying the emitted-sample "
                "offset",
            )
        return (
            f"{len(entries)} phonemes across {units} units, "
            f"{len(boundaries)} boundary gap(s) >= {floor_ms:.0f} ms"
        )


def case_tsv_format(binary: Path, model: Path, config: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.tsv"
        proc = run_cli(
            binary, model, config, MULTI_SENTENCE_TEXT, workdir,
            timing_path=timing, timing_format="tsv",
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        _check(timing.is_file(), "the TSV timing file was not created (#652)")

        lines = timing.read_text(encoding="utf-8").splitlines()
        _check(len(lines) >= 2, f"TSV has {len(lines)} line(s), expected a header + rows")
        _check(
            lines[0] == TSV_HEADER,
            f"TSV header changed.\n  expected: {TSV_HEADER!r}\n  actual:   {lines[0]!r}",
        )

        previous_start = -1.0
        max_start = 0.0
        for number, line in enumerate(lines[1:], start=2):
            columns = line.split("\t")
            _check(
                len(columns) == TSV_COLUMNS,
                f"TSV line {number} has {len(columns)} columns, expected "
                f"{TSV_COLUMNS}",
            )
            _check(
                not PLACEHOLDER_RE.match(columns[3]),
                f"TSV line {number} phoneme is the placeholder '{columns[3]}'",
            )
            start, end = float(columns[0]), float(columns[1])
            _check(end >= start, f"TSV line {number} ends before it starts")
            _check(
                start >= previous_start,
                f"TSV line {number} start_ms {start} goes backwards",
            )
            previous_start = start
            max_start = max(max_start, start)

        # Anti-vacuity for the locale half of this case: a digit-group
        # separator only appears past 1000, so a run whose timings all stay
        # under a second would parse cleanly even from a locale-dependent
        # writer. MULTI_SENTENCE_TEXT is long enough; assert that it stayed so.
        _check(
            max_start >= 1000.0,
            f"the largest start_ms is {max_start}, below the 1000 ms digit-"
            "grouping boundary, so this case cannot detect a locale-dependent "
            "numeric format. Lengthen MULTI_SENTENCE_TEXT.",
        )
        return f"{len(lines) - 1} rows, header exact, max start {max_start:.0f} ms"


def case_srt_format(binary: Path, model: Path, config: Path) -> str:
    """`--timing-format srt` must work (issue #657).

    `docs/spec/phoneme-timing-contract.toml` declares srt for all six
    runtimes and `piper::outputTimingsAsSRT` has existed all along; only the
    CLI exposure was missing, so the flag exited 1 with
    "Invalid timing format: srt (must be json or tsv)".
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.srt"
        proc = run_cli(
            binary, model, config, MULTI_SENTENCE_TEXT, workdir,
            timing_path=timing, timing_format="srt",
        )
        log = proc.stdout + proc.stderr
        _check(
            proc.returncode == 0,
            f"CLI rejected --timing-format srt (exit {proc.returncode}); the "
            f"contract declares srt for every runtime\n{log}",
        )
        _check(timing.is_file(), "the SRT timing file was not created")

        text = timing.read_text(encoding="utf-8")
        _check(text != "", "the SRT file is empty")

        # Cues are separated by a blank line: "N\n<start> --> <end>\n<phoneme>".
        cues = [block for block in text.split("\n\n") if block.strip()]
        _check(len(cues) > 0, "no SRT cues were written")

        previous_start = -1.0
        for position, cue in enumerate(cues, start=1):
            lines = cue.strip("\n").split("\n")
            _check(
                len(lines) == 3,
                f"cue {position} has {len(lines)} line(s), expected "
                f"index/timestamps/phoneme: {lines!r}",
            )
            _check(
                lines[0] == str(position),
                f"cue index is {lines[0]!r}, expected {position} "
                "(1-based, sequential per the contract)",
            )
            match = re.fullmatch(
                r"(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> "
                r"(\d{2}):(\d{2}):(\d{2}),(\d{3})",
                lines[1],
            )
            _check(
                match is not None,
                f"cue {position} timestamp line does not match "
                f"HH:MM:SS,mmm --> HH:MM:SS,mmm: {lines[1]!r}",
            )
            groups = [int(g) for g in match.groups()]
            start = (
                groups[0] * 3_600_000 + groups[1] * 60_000
                + groups[2] * 1000 + groups[3]
            )
            end = (
                groups[4] * 3_600_000 + groups[5] * 60_000
                + groups[6] * 1000 + groups[7]
            )
            _check(end >= start, f"cue {position} ends before it starts")
            _check(
                start >= previous_start,
                f"cue {position} start {start} ms goes backwards",
            )
            previous_start = start
            _check(
                not PLACEHOLDER_RE.match(lines[2]),
                f"cue {position} phoneme is the placeholder {lines[2]!r}",
            )
        return f"{len(cues)} cues, 1-based sequential, timestamps well-formed"


def case_total_duration_in_every_output_mode(
    binary: Path, model: Path, config: Path
) -> str:
    """`total_duration_ms` must be the emitted length in every sink (#662).

    `processLine` has a separate branch per sink, and each has to record the
    emitted sample count. The non-streaming `--output-raw` path shipped without
    it and silently fell back to max(end_ms) -- 1715 ms reported for a 2475 ms
    stream -- because every other case in this file uses `--output_file`.
    `--streaming` is not among the sinks here: it refuses `--output-timing`
    (issue #1089, case_streaming_refuses_output_timing).

    The emitted length is read back from the sink itself (the WAV, or the raw
    PCM on stdout), so the assertion compares the JSON against what the user
    actually received rather than against another copy of the same number.
    """
    results: list[str] = []
    for mode in ("file", "dir", "stdout", "raw"):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            timing = workdir / "timing.json"
            proc = run_cli(
                binary, model, config, REPORTER_TEXT, workdir,
                timing_path=timing, output_mode=mode,
            )
            log = proc.stdout + proc.stderr
            _check(
                proc.returncode == 0,
                f"{mode}: CLI exited {proc.returncode}\n{log}",
            )
            _check(timing.is_file(), f"{mode}: no timing file was written")

            payload = json.loads(timing.read_text(encoding="utf-8"))
            emitted_ms = _emitted_ms_for_mode(mode, workdir, proc)
            _check(
                emitted_ms is not None,
                f"{mode}: could not determine the emitted stream length, so "
                "this mode is not actually being checked",
            )
            _check(
                abs(payload["total_duration_ms"] - emitted_ms) <= 1000.0 / 22050,
                f"{mode}: total_duration_ms is {payload['total_duration_ms']} ms "
                f"but the sink received {emitted_ms} ms. This mode is not "
                "recording the emitted sample count (issue #662)",
            )
            results.append(f"{mode}={payload['total_duration_ms']:.1f}ms")
    return ", ".join(results)


def _emitted_ms_for_mode(
    mode: str, workdir: Path, proc: subprocess.CompletedProcess[str]
) -> float | None:
    """Length of what the chosen sink actually received, in milliseconds."""
    if mode == "file":
        return wav_info(workdir / "out.wav")[1] * 1000.0
    if mode == "dir":
        # The CLI names the file itself and prints the path on stdout.
        wavs = sorted(workdir.glob("*.wav"))
        if len(wavs) != 1:
            return None
        return wav_info(wavs[0])[1] * 1000.0
    if mode in {"stdout", "raw"}:
        # stdout was captured as bytes and discarded by run_cli, so re-derive
        # the length from the sink file the caller wrote instead.
        path = workdir / "sink.bin"
        if not path.is_file():
            return None
        size = path.stat().st_size
        samples = size // 2 if mode != "stdout" else None
        if samples is None:
            # WAV on stdout: 44-byte canonical header written by the CLI.
            samples = max(0, (size - 44)) // 2
        return samples / 22050.0 * 1000.0
    return None


def case_streaming_refuses_output_timing(
    binary: Path, model: Path, config: Path
) -> str:
    """`--streaming --output-timing` is refused, as in the C# CLI (#1089)."""
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.json"
        proc = run_cli(
            binary, model, config, MULTI_SENTENCE_TEXT, workdir,
            timing_path=timing, output_mode="streaming",
        )
        log = proc.stdout + proc.stderr
        _check(
            proc.returncode == 1,
            f"--streaming with --output-timing exited {proc.returncode}, not 1\n{log}",
        )
        _check(
            "--output-timing cannot be combined with --streaming" in log,
            f"the refusal does not name the two flags\n{log}",
        )
        _check(not timing.exists(), "a timing file was written")
        _check(
            (workdir / "sink.bin").stat().st_size == 0,
            "audio reached stdout although the flags were refused",
        )
        return "exit 1, no audio, no timing file"


def case_streaming_alone_writes_raw_pcm_per_sentence(
    binary: Path, model: Path, config: Path
) -> str:
    """`--streaming` alone writes raw PCM to stdout, sentence by sentence (#1089).

    `--debug` logs each sentence the streaming path synthesizes; the three
    sentences of MULTI_SENTENCE_TEXT must each appear. Without `--output-raw`
    the flag used to be ignored, so stdout stayed empty and the WAV went to
    the working directory.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        proc = run_cli(
            binary, model, config, MULTI_SENTENCE_TEXT, workdir,
            debug=True, output_mode="streaming",
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        pcm = (workdir / "sink.bin").read_bytes()
        _check(len(pcm) > 0, f"--streaming wrote nothing to stdout\n{log}")
        _check(len(pcm) % 2 == 0, f"{len(pcm)} bytes is not whole int16 samples")
        _check(
            not pcm.startswith(b"RIFF"),
            "--streaming wrote a WAV header; it must write raw PCM",
        )
        for k in (1, 2, 3):
            _check(
                f"Streaming sentence {k}/3" in log,
                f"sentence {k} of 3 was not synthesized on its own\n{log}",
            )
        return f"{len(pcm) // 2} samples of raw PCM, 3 sentences"


def case_missing_timing_is_diagnosed(binary: Path, model: Path, config: Path) -> str:
    """--output-timing with nothing to write must not fail silently.

    Empty input produces no synthesis, so `hasTimingInfo` stays false and the
    write path is skipped. Before this gate the CLI then produced no file, no
    message and exit 0 -- indistinguishable from the #652 bug for a user.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        timing = workdir / "timing.json"
        proc = run_cli(binary, model, config, "", workdir, timing_path=timing)
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        _check(
            not timing.exists(),
            "a timing file was created for input that produced no phonemes",
        )
        _check(
            "--output-timing" in log and "no phoneme timing" in log.lower(),
            "the CLI skipped the timing write without saying why. Requesting "
            "--output-timing and receiving neither a file nor a diagnostic is "
            "exactly what made #652 hard to identify.\n" + log,
        )
        return "diagnostic emitted, no file written"


def case_no_flag_writes_nothing(binary: Path, model: Path, config: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        stray = workdir / "timing.json"
        proc = run_cli(binary, model, config, "Hola mundo.", workdir)
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        _check(
            not stray.exists(),
            "a timing file appeared without --output-timing being passed",
        )
        _check(
            "Wrote phoneme timing to" not in log,
            f"the CLI logged a timing write without --output-timing\n{log}",
        )
        return "no timing side effects"


def case_ssml_timing_is_written(binary: Path, model: Path, config: Path) -> str:
    """`--ssml --output-timing` must write a file with shifted offsets.

    ssml_synth.cpp accumulated inferSeconds and audioSeconds per segment but
    never forwarded phonemeTimings, so result.hasTimingInfo stayed false and
    main.cpp's write gate never fired -- the CLI logged "no phoneme timing is
    available" and produced nothing (issue #692). The audio was fine, which is
    why it read as a timing-only gap.

    Two assertions matter: the file exists, and exactly ONE gap between
    consecutive entries spans the <break> (at least half of it). Without the
    per-segment cursor shift the second segment would restart near 0, so the
    gap is what distinguishes "forwarded" from "forwarded but unshifted".

    Entries at ``start_ms == 0`` are not counted: each segment starts with BOS
    and PAD, which advance the cursor without an entry (contract
    ``[calculation.special_ids]``, issue #1067), so no entry starts at 0.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        wav = workdir / "out.wav"
        timing = workdir / "t.json"
        proc = subprocess.run(
            [
                str(binary.resolve()),
                "--model", str(model.resolve()),
                "--config", str(config.resolve()),
                "--ssml",
                "--output_file", str(wav),
                "--output-timing", str(timing),
            ],
            input=(
                "<speak>Hola mundo. "
                f'<break time="{int(SSML_BREAK_SECONDS * 1000)}ms"/> '
                "Buenas noches.</speak>\n"
            ),
            capture_output=True,
            text=True,
            timeout=300,
            cwd=workdir,
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")
        _check(
            timing.exists(),
            f"--ssml --output-timing wrote no file\n{log}",
        )

        data = json.loads(timing.read_text(encoding="utf-8"))
        entries = data["phonemes"]
        _check(len(entries) > 0, f"timing file has no entries\n{log}")

        floor_ms = _boundary_gap_floor_ms(SSML_BREAK_SECONDS)
        gaps = [
            entries[i + 1]["start_ms"] - entries[i]["end_ms"]
            for i in range(len(entries) - 1)
        ]
        wide = [round(g, 1) for g in gaps if g >= floor_ms]
        _check(
            len(wide) == 1,
            f"expected exactly 1 gap >= {floor_ms:.1f} ms (the <break> between "
            f"the two segments), got {wide} -- segments are not being shifted "
            f"by the cursor\n{log}",
        )

        starts = [e["start_ms"] for e in entries]
        _check(
            starts == sorted(starts),
            "entries are not monotonically ordered across segments",
        )

        _frames, wav_seconds = wav_info(wav)
        wav_ms = wav_seconds * 1000.0
        _check(
            abs(data["total_duration_ms"] - wav_ms) < 1.0,
            f"total_duration_ms {data['total_duration_ms']:.3f} != wav "
            f"{wav_ms:.3f}",
        )
        return (
            f"{len(entries)} entries, segment gap {wide[0]}ms, "
            f"total={wav_ms:.1f}ms"
        )


def case_output_dir_names_are_unique_and_plain(
    binary: Path, model: Path, config: Path
) -> str:
    """`--output_dir` must write one file per line, with parseable names.

    Two properties, both previously untested (issue #696):

      1. Uniqueness -- the name used to be a bare timestamp, so two utterances
         in the same clock tick produced one file with exit code 0 and a
         "Wrote ..." line for each. Silent data loss.
      2. No locale grouping -- main() installs a global "en_US.UTF-8" locale
         and the name is composed on a stream that inherited it, so the
         nanosecond timestamp came out as
         "1,790,576,108,571,824,000.wav" (measured). Commas break shell
         globbing and any consumer that parses the name.

    Three short lines are used because short utterances are what land in the
    same tick.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        out_dir = workdir / "out"
        out_dir.mkdir()
        proc = subprocess.run(
            [
                str(binary.resolve()),
                "--model", str(model.resolve()),
                "--config", str(config.resolve()),
                "--output_dir", str(out_dir),
            ],
            input="Hola.\nSol\nBuenas noches.\n",
            capture_output=True,
            text=True,
            timeout=300,
            cwd=workdir,
        )
        log = proc.stdout + proc.stderr
        _check(proc.returncode == 0, f"CLI exited {proc.returncode}\n{log}")

        wavs = sorted(out_dir.glob("*.wav"))
        _check(
            len(wavs) == 3,
            f"expected 3 WAVs for 3 input lines, got {len(wavs)}: "
            f"{[w.name for w in wavs]}\n{log}",
        )
        for wav in wavs:
            _check(
                "," not in wav.name,
                f"filename carries locale thousands separators: {wav.name}",
            )
            _check(
                wav.stat().st_size > 44,
                f"{wav.name} is header-only ({wav.stat().st_size} bytes)",
            )
        return f"3 distinct plain names: {wavs[0].name} .. {wavs[-1].name}"

CASES = (
    ("single_sentence_json", case_single_sentence_json),
    ("multi_unit_offsets", case_multi_unit_offsets),
    ("tsv_format", case_tsv_format),
    ("srt_format", case_srt_format),
    ("total_duration_in_every_output_mode",
     case_total_duration_in_every_output_mode),
    ("missing_timing_is_diagnosed", case_missing_timing_is_diagnosed),
    ("no_flag_writes_nothing", case_no_flag_writes_nothing),
    ("streaming_refuses_output_timing", case_streaming_refuses_output_timing),
    ("streaming_alone_writes_raw_pcm_per_sentence",
     case_streaming_alone_writes_raw_pcm_per_sentence),
    ("ssml_timing_is_written", case_ssml_timing_is_written),
    ("output_dir_names_are_unique_and_plain",
     case_output_dir_names_are_unique_and_plain),
)


def model_declares_durations(model: Path) -> bool:
    """Byte-scan the ONNX for a ``durations`` output name.

    Cheap stand-in for parsing the graph: if the fixture model were replaced by
    one exported without the pre-ceil ``durations`` output, every case above
    would still be structurally satisfiable while testing nothing.
    """
    return b"durations" in model.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="path to the piper-plus CLI binary")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--config", help="model config JSON (default: <model>.json)")
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="exit 0 when the binary or model is absent (local convenience; CI "
        "must NOT pass this, or a missing build would silently pass the gate)",
    )
    args = parser.parse_args()

    binary = find_binary(args.binary)
    model = Path(args.model)
    config = Path(args.config) if args.config else Path(str(model) + ".json")

    missing = []
    if binary is None:
        # Name what was actually looked for: reporting the default candidates
        # after an explicit --binary would send the reader to the wrong path.
        looked_for = args.binary or ", ".join(BINARY_CANDIDATES)
        missing.append(f"CLI binary (looked for {looked_for})")
    if not model.is_file():
        missing.append(f"model {model}")
    if not config.is_file():
        missing.append(f"model config {config}")

    if missing:
        detail = "; ".join(missing)
        if args.allow_skip:
            print(f"[skip] not available: {detail}")
            return 0
        print(f"ERROR: cannot run the CLI timing gate: {detail}", file=sys.stderr)
        print(
            "Build the CLI first (cmake --build build) or pass --allow-skip to "
            "make this a local no-op.",
            file=sys.stderr,
        )
        return 1

    if not model_declares_durations(model):
        print(
            f"ERROR: {model} does not declare a 'durations' output, so the "
            "timing gate cannot mean anything",
            file=sys.stderr,
        )
        return 1

    print(f"binary: {binary}")
    print(f"model:  {model}")

    failures = []
    executed = 0
    for name, case in CASES:
        try:
            detail = case(binary, model, config)
        except CaseFailure as failure:
            failures.append((name, str(failure)))
            print(f"  FAIL {name}: {failure}")
        except Exception as error:  # noqa: BLE001 - report, do not mask
            failures.append((name, f"{type(error).__name__}: {error}"))
            print(f"  ERROR {name}: {type(error).__name__}: {error}")
        else:
            print(f"  ok   {name}: {detail}")
        executed += 1

    if executed != len(CASES):
        print(
            f"ERROR: ran {executed} of {len(CASES)} cases",
            file=sys.stderr,
        )
        return 1

    if failures:
        print(
            f"\nFAILED: {len(failures)} of {len(CASES)} CLI timing cases",
            file=sys.stderr,
        )
        return 1

    print(f"\nOK: all {len(CASES)} CLI timing cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
