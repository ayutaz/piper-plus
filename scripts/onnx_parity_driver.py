#!/usr/bin/env python3
"""Synthesize the ONNX compatibility cases with one runtime's CLI (#1442).

Reads ``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json`` and runs
every case through the runtime's production entry point:

* fixed phoneme IDs: one JSONL line on stdin (``--json-input``; the Rust CLI
  reads JSONL whenever there is no ``--text``)
* text (E2E): ``--text`` / ``--language``, plus ``--output-timing``
* streaming: ``--streaming``; the raw PCM int16 on stdout is wrapped in a WAV
  at the model's sample rate

with noise 0 and no sentence silence. It writes ``<out>/<case>/audio.wav``
(``timing.json`` for E2E) and ``<out>/report.json`` (schema
``onnx-compat-dump/1``, see ``scripts/onnx_compat_report.py``). A case that
fails is recorded with ``status = "failed"`` and the run exits 1 after the
remaining cases; it never counts as a pass.

The WASM runtime has its own runner with the same output
(``src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs``).

    python scripts/onnx_parity_driver.py run --runtime rust \\
        --executable src/rust/target/release/piper-plus-cli --out /tmp/dump-rust
    python scripts/onnx_parity_driver.py run --runtime csharp \\
        --executable dotnet --executable-arg path/PiperPlus.Cli.dll --out /tmp/dump-cs
    python scripts/onnx_parity_driver.py validate-dump /tmp/dump-rust
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
DUMP_SCHEMA = "onnx-compat-dump/1"
NATIVE_RUNTIMES = ("python", "rust", "go", "csharp", "cpp")
ALL_RUNTIMES = (*NATIVE_RUNTIMES, "wasm")
SEED_NOTE = "noise_scale = noise_w = 0: no random draw"
STDERR_TAIL = 2000

REPORT_KEYS = (
    "schema",
    "runtime",
    "runtime_version",
    "ort_version",
    "provider",
    "commit",
    "fixture",
    "fixture_sha256",
    "seed",
    "seed_note",
    "models",
    "cases",
)
CASE_KEYS = (
    "key",
    "status",
    "reason",
    "wav",
    "timing",
    "sha256",
    "frames",
    "sample_rate",
    "command",
    "env",
    "returncode",
    "seconds",
    "stderr_tail",
)
CASE_STATUSES = ("ok", "failed", "skipped")


class DumpError(ValueError):
    """A dump directory that does not follow onnx-compat-dump/1."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_info(path: Path) -> tuple[int, int]:
    """(frames, sample rate) of a WAV file."""
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes(), stream.getframerate()


def write_pcm_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Wrap mono int16 little-endian PCM (the --streaming output) in a WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm[: len(pcm) - len(pcm) % 2])


def jsonl_line(given: dict) -> str:
    """The JSONL line of a fixed-ID case; null fields are left out."""
    keys = (
        "phoneme_ids",
        "language_id",
        "speaker_id",
        "speaker_embedding",
        "prosody_features",
    )
    entry = {key: given[key] for key in keys if given.get(key) is not None}
    return json.dumps(entry, separators=(",", ":")) + "\n"


def _resolve(path: str) -> str:
    candidate = Path(path)
    return str(candidate if candidate.is_absolute() else REPO_ROOT / candidate)


def build_command(
    runtime: str,
    executable: list[str],
    case: dict,
    model: dict,
    case_dir: Path,
    *,
    sentence_silence: float,
) -> list[str]:
    """The CLI arguments of one case (stdin is ``jsonl_line`` for fixed IDs)."""
    if runtime not in NATIVE_RUNTIMES:
        raise ValueError(f"no CLI driver for runtime {runtime!r}")
    cmd = list(executable)
    if runtime == "python":
        cmd += ["-m", "piper_plus"]
    cmd += ["--model", _resolve(model["model"]), "--config", _resolve(model["config"])]
    underscore = runtime == "cpp"  # C++ spells the scale flags with _
    scales = case["scales"]
    flags = {
        "noise_scale": scales["noise_scale"],
        "noise_w": scales["noise_w"],
        "length_scale": scales["length_scale"],
        "sentence_silence": sentence_silence,
    }
    for name, value in flags.items():
        flag = "--" + (name if underscore else name.replace("_", "-"))
        cmd += [flag, str(float(value))]
    if runtime == "rust":
        # The other CLIs read PIPER_PLUS_DISABLE_WARMUP (set by the fixture's
        # env); Rust does not, so it alone gets the flag. Released Python
        # 2.1.0 and Go v0.3.2 reject --no-warmup, so it is not passed to all.
        cmd.append("--no-warmup")
    e2e = case["layer"] == "e2e"
    if e2e:
        cmd += ["--language", case["input"]["language"]]
        if runtime != "python":
            cmd += ["--text", case["input"]["text"]]
    elif runtime != "rust":
        # Rust reads stdin as JSONL whenever --text and --batch are absent.
        cmd.append("--json-input")
    wav = case_dir / "audio.wav"
    if case["mode"] == "streaming":
        cmd.append("--streaming")
    elif runtime == "go" and not e2e:
        # Go's JSONL mode writes <dir>/line_001.wav and ignores --output-file.
        cmd += ["--output-dir", str(case_dir)]
    else:
        cmd += ["--output_file" if underscore else "--output-file", str(wav)]
    if case.get("timing"):
        cmd += [
            "--output-timing",
            str(case_dir / "timing.json"),
            "--timing-format",
            "json",
        ]
    if e2e and runtime == "python":
        # The Python CLI takes the text as its positional argument (no --text).
        cmd += ["--", case["input"]["text"]]
    return cmd


def case_env(base: dict, defaults: dict, overrides: dict) -> dict:
    """The environment of one case: ``base`` + defaults + case overrides.

    An override of ``None`` removes the variable (the cache case turns the
    ORT optimisation cache back on).
    """
    env = dict(base)
    for key, value in {**defaults, **overrides}.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = str(value)
    return env


def _piper_env(env: dict) -> dict:
    return {k: v for k, v in sorted(env.items()) if k.startswith("PIPER_PLUS_")}


def runtime_version(runtime: str, executable: list[str]) -> str | None:
    cmd = (
        list(executable)
        + (["-m", "piper_plus"] if runtime == "python" else [])
        + ["--version"]
    )
    try:
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (done.stdout + "\n" + done.stderr).splitlines():
        if line.strip():
            return line.strip()
    return None


def _commit(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def select_cases(
    fixture: dict, groups: list[str] | None, keys: list[str] | None
) -> list[dict]:
    cases = fixture["cases"]
    known = {case["key"] for case in cases}
    for key in keys or []:
        if key not in known:
            raise ValueError(f"unknown case key {key!r}")
    if groups:
        cases = [case for case in cases if case["group"] in groups]
    if keys:
        cases = [case for case in cases if case["key"] in keys]
    return cases


def _invoke(
    cmd: list[str], stdin: str, env: dict, timeout: float
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        input=stdin.encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def run_case(
    runtime: str,
    executable: list[str],
    fixture: dict,
    case: dict,
    out: Path,
    *,
    timeout: float,
) -> dict:
    model = fixture["models"][case["model"]]
    case_dir = out / case["key"]
    case_dir.mkdir(parents=True)
    defaults = fixture["defaults"]
    cmd = build_command(
        runtime,
        executable,
        case,
        model,
        case_dir,
        sentence_silence=defaults["sentence_silence"],
    )
    env = case_env(dict(os.environ), defaults.get("env", {}), case.get("env", {}))
    stdin = "" if case["layer"] == "e2e" else jsonl_line(case["input"])
    entry = {
        "key": case["key"],
        "status": "failed",
        "reason": None,
        "wav": None,
        "timing": None,
        "sha256": None,
        "frames": None,
        "sample_rate": None,
        "command": cmd,
        "env": _piper_env(env),
        "returncode": None,
        "seconds": None,
        "stderr_tail": "",
    }
    wav = case_dir / "audio.wav"
    produced = (
        case_dir / "line_001.wav"
        if runtime == "go" and case["layer"] != "e2e" and case["mode"] == "batch"
        else wav
    )
    started = time.monotonic()
    try:
        for _ in range(int(case.get("warm_cache_runs", 0))):
            _invoke(cmd, stdin, env, timeout)
            produced.unlink(missing_ok=True)
        done = _invoke(cmd, stdin, env, timeout)
    except subprocess.TimeoutExpired:
        entry["reason"] = f"timed out after {timeout:g} s"
        entry["seconds"] = round(time.monotonic() - started, 3)
        return entry
    except OSError as error:
        entry["reason"] = f"could not start: {error}"
        return entry
    entry["seconds"] = round(time.monotonic() - started, 3)
    entry["returncode"] = done.returncode
    entry["stderr_tail"] = done.stderr.decode("utf-8", "replace")[-STDERR_TAIL:]
    (case_dir / "stderr.log").write_bytes(done.stderr)
    if done.returncode != 0:
        entry["reason"] = f"exit {done.returncode}"
        return entry
    if case["mode"] == "streaming":
        if not done.stdout:
            entry["reason"] = "--streaming wrote nothing to stdout"
            return entry
        write_pcm_wav(wav, done.stdout, model["sample_rate"])
    else:
        (case_dir / "stdout.log").write_bytes(done.stdout)
        if produced != wav and produced.exists():
            produced.replace(wav)
    if not wav.exists():
        entry["reason"] = "no WAV written"
        return entry
    try:
        frames, rate = wav_info(wav)
    except (wave.Error, EOFError) as error:
        entry["reason"] = f"unreadable WAV: {error}"
        return entry
    if case.get("timing"):
        timing = case_dir / "timing.json"
        if not timing.exists():
            entry["reason"] = "no timing written"
            return entry
        entry["timing"] = f"{case['key']}/timing.json"
    entry.update(
        status="ok",
        wav=f"{case['key']}/audio.wav",
        sha256=sha256_of(wav),
        frames=frames,
        sample_rate=rate,
    )
    return entry


def cmd_run(args: argparse.Namespace) -> int:
    if args.runtime == "wasm":
        print(
            "the WASM runtime has its own runner: "
            "node src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs",
            file=sys.stderr,
        )
        return 2
    fixture_path = args.cases
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    try:
        cases = select_cases(
            fixture,
            args.groups.split(",") if args.groups else None,
            args.keys.split(",") if args.keys else None,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    executable = [args.executable, *args.executable_arg]
    if args.dry_run:
        plan = []
        for case in cases:
            model = fixture["models"][case["model"]]
            cmd = build_command(
                args.runtime,
                executable,
                case,
                model,
                args.out / case["key"],
                sentence_silence=fixture["defaults"]["sentence_silence"],
            )
            plan.append(
                {
                    "key": case["key"],
                    "command": cmd,
                    "stdin": ""
                    if case["layer"] == "e2e"
                    else jsonl_line(case["input"]),
                    "env": {
                        **fixture["defaults"].get("env", {}),
                        **case.get("env", {}),
                    },
                }
            )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.out.exists() and any(args.out.iterdir()):
        print(f"{args.out} is not empty", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    entries = []
    for case in cases:
        entry = run_case(
            args.runtime, executable, fixture, case, args.out, timeout=args.timeout
        )
        print(
            f"{args.runtime} {case['key']}: {entry['status']}"
            + (f" ({entry['reason']})" if entry["reason"] else "")
        )
        entries.append(entry)
    used = sorted({case["model"] for case in cases})
    report = {
        "schema": DUMP_SCHEMA,
        "runtime": args.runtime,
        "runtime_version": runtime_version(args.runtime, executable),
        "ort_version": args.ort_version or os.environ.get("ORT_VERSION") or None,
        "provider": "native CPU",
        "commit": _commit(args.commit),
        "fixture": _display(fixture_path),
        "fixture_sha256": sha256_of(fixture_path),
        "seed": None,
        "seed_note": SEED_NOTE,
        "models": {
            key: {
                "path": fixture["models"][key]["model"],
                "sha256": sha256_of(Path(_resolve(fixture["models"][key]["model"]))),
            }
            for key in used
        },
        "cases": entries,
    }
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failed = [entry["key"] for entry in entries if entry["status"] != "ok"]
    if failed:
        print(
            f"{args.runtime}: {len(failed)} case(s) failed: {', '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    return 0


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_dump(
    directory: Path, fixture: dict | None = None, fixture_sha256: str | None = None
) -> dict:
    """Read and check ``<directory>/report.json``; raise ``DumpError`` if it is wrong.

    Every ``ok`` case must have its WAV with the recorded sha256 and frames
    (and its timing file when it names one). With ``fixture``, every case
    key must be one of the fixture's.
    """
    path = directory / "report.json"
    if not path.is_file():
        raise DumpError(f"{directory}: no report.json")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DumpError(f"{path}: {error}") from error
    missing = [key for key in REPORT_KEYS if key not in report]
    if missing:
        raise DumpError(f"{path}: missing {', '.join(missing)}")
    if report["schema"] != DUMP_SCHEMA:
        raise DumpError(
            f"{path}: schema {report['schema']!r}, expected {DUMP_SCHEMA!r}"
        )
    if report["runtime"] not in ALL_RUNTIMES:
        raise DumpError(f"{path}: unknown runtime {report['runtime']!r}")
    if fixture_sha256 is not None and report["fixture_sha256"] != fixture_sha256:
        raise DumpError(
            f"{path}: made from another fixture ({report['fixture_sha256'][:12]})"
        )
    known = {case["key"] for case in fixture["cases"]} if fixture else None
    seen = set()
    for case in report["cases"]:
        absent = [key for key in CASE_KEYS if key not in case]
        if absent:
            raise DumpError(
                f"{path}: case {case.get('key')!r} misses {', '.join(absent)}"
            )
        if case["status"] not in CASE_STATUSES:
            raise DumpError(f"{path}: case {case['key']!r} status {case['status']!r}")
        if case["key"] in seen:
            raise DumpError(f"{path}: case {case['key']!r} twice")
        seen.add(case["key"])
        if known is not None and case["key"] not in known:
            raise DumpError(f"{path}: case {case['key']!r} is not in the fixture")
        if case["status"] != "ok":
            continue
        wav = directory / case["wav"]
        if not wav.is_file():
            raise DumpError(f"{path}: {case['wav']} is missing")
        if sha256_of(wav) != case["sha256"]:
            raise DumpError(f"{path}: {case['wav']} does not match its sha256")
        frames, rate = wav_info(wav)
        if frames != case["frames"] or rate != case["sample_rate"]:
            raise DumpError(f"{path}: {case['wav']} has {frames} frames @ {rate} Hz")
        if case["timing"] is not None and not (directory / case["timing"]).is_file():
            raise DumpError(f"{path}: {case['timing']} is missing")
    return report


def cmd_validate(args: argparse.Namespace) -> int:
    fixture = None
    if args.cases is not None:
        fixture = json.loads(args.cases.read_text(encoding="utf-8"))
    try:
        report = load_dump(args.directory, fixture)
    except (DumpError, wave.Error, EOFError) as error:
        print(error, file=sys.stderr)
        return 1
    print(
        f"{args.directory}: {report['runtime']}, {len(report['cases'])} case(s), valid"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="synthesize the cases with one runtime")
    run.add_argument("--runtime", required=True, choices=ALL_RUNTIMES)
    run.add_argument(
        "--executable", required=True, help="the CLI (python: the interpreter)"
    )
    run.add_argument(
        "--executable-arg",
        action="append",
        default=[],
        help="an argument placed right after --executable (repeatable)",
    )
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cases", type=Path, default=FIXTURE)
    run.add_argument("--groups", help="comma-separated groups to run")
    run.add_argument("--keys", help="comma-separated case keys to run")
    run.add_argument("--commit")
    run.add_argument("--ort-version")
    run.add_argument("--timeout", type=float, default=180.0)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)
    validate = sub.add_parser("validate-dump", help="check a dump directory")
    validate.add_argument("directory", type=Path)
    validate.add_argument("--cases", type=Path, default=None)
    validate.set_defaults(func=cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
