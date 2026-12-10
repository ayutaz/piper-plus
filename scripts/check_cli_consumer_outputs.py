"""Run real CLI subprocesses and inspect WAV and timing artifacts."""

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path


# Inserted phoneme silence is an exact run of zero samples; the fixture model
# emits a constant non-zero signal, so 4000 zero frames (0.25 s at 16 kHz)
# can only come from the requested gap.
SILENCE_GAP = b"\0\0" * 4000


def run(runtime, executable, model, root):
    command = (
        ["dotnet", str(executable)]
        if executable.suffix == ".dll"
        else [str(executable)]
    )
    base = command + ["--model", str(model), "--config", str(model) + ".json"]
    record = {"phoneme_ids": [1] + [10, 0, 11, 0] * 8 + [2]}
    stdin = (json.dumps(record) + "\n") * 2
    runs = []

    def invoke(name, args, text=stdin):
        """Run the CLI once in a fresh directory of its own and return it.

        Every run writes into a new, empty directory (also its cwd), so a
        check can only see files that this run wrote -- never a WAV left
        behind by an earlier run (issue #1032).
        """
        assert name not in runs, f"duplicate run name: {name}"
        runs.append(name)
        out = root / name
        out.mkdir()
        result = subprocess.run(
            base + [arg.format(out=out) for arg in args],
            input=text,
            stdin=subprocess.DEVNULL if text is None else None,
            text=True,
            capture_output=True,
            check=False,
            cwd=out,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(
                f"CLI failed ({result.returncode}): {result.stderr}\n{result.stdout}"
            )
        return out

    def check_wav(path):
        assert path.is_file(), f"missing WAV: {path} (this run did not write it)"
        with wave.open(str(path)) as wav:
            assert wav.getnframes() > 0, f"empty WAV: {path}"
            return wav.readframes(wav.getnframes())

    def check_silence_gap(path):
        assert SILENCE_GAP in check_wav(path), (
            f"missing requested silence gap in {path}"
        )

    one_record = json.dumps(record) + "\n"
    if runtime == "rust":
        out = invoke("stdin", [])
        for name in ("1.wav", "2.wav"):
            check_wav(out / name)
        # No model duration requirement: the configured boundary causes actual
        # separate inference and an exact zero-filled inter-phrase gap.
        out = invoke(
            "silence",
            ["--output-file", "silence.wav", "--phoneme-silence", "a 0.25"],
            one_record,
        )
        check_silence_gap(out / "silence.wav")
        return

    for mode in ("stdin", "batch") if runtime == "go" else ("stdin",):
        for fmt in ("json", "tsv", "srt"):
            prefix = f"{mode}-{fmt}"
            args = [
                "--output-dir",
                "{out}",
                "--output-timing",
                f"{{out}}/{prefix}.{fmt}",
                "--timing-format",
                fmt,
            ]
            if runtime == "csharp":
                args += ["--json-input"]
            text = stdin
            if mode == "batch":
                batch = root / f"{prefix}.jsonl"
                batch.write_text(stdin, encoding="utf-8")
                args += ["--batch", str(batch)]
                # An open, empty stdin pipe, as docker -i or
                # subprocess(stdin=PIPE) attach: --batch must still win.
                text = ""
            out = invoke(prefix, args, text)
            for index in (1, 2):
                timing = out / f"{prefix}_{index:03d}.{fmt}"
                assert timing.is_file() and timing.stat().st_size > 0, (
                    f"missing timing: {timing}"
                )
                if fmt == "json":
                    data = json.loads(timing.read_text(encoding="utf-8"))
                    assert data["phonemes"] and data["sample_rate"] == 16000
                check_wav(
                    out
                    / (
                        f"{index - 1}.wav"
                        if runtime == "csharp"
                        else f"line_{index:03d}.wav"
                    )
                )

    if runtime == "go":
        # Go spells the value phoneme:seconds. C# (--phoneme_silence only)
        # is left for after PR #1018.
        out = invoke(
            "silence",
            ["--output-dir", "{out}", "--phoneme-silence", "a:0.25"],
            one_record,
        )
        check_silence_gap(out / "line_001.wav")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=["rust", "go", "csharp"], required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(
        prefix=f"piper-{args.runtime}-consumer-"
    ) as directory:
        run(
            args.runtime,
            args.executable.resolve(),
            args.model.resolve(),
            Path(directory),
        )
    print(f"{args.runtime}: CLI WAV/timing consumer checks passed")


if __name__ == "__main__":
    main()
