"""Tests for scripts/check_cli_consumer_outputs.py (Issue #1032).

The checker drives a real CLI several times. Each run must be judged on the
WAV files that run wrote: a CLI that writes WAVs only on its first run must
fail, and Go's --phoneme-silence must be checked the same way Rust's is.
The tests stand in a tiny fake Go-style CLI for the real binary.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "check_cli_consumer_outputs.py"
)

# Mimics the Go CLI surface the checker uses: JSONL from stdin or --batch,
# line_NNN.wav into --output-dir, per-line timing files, and
# --phoneme-silence phoneme:seconds as a run of zero samples.
FAKE_CLI = r"""
import json, os, sys, wave
from pathlib import Path

argv = sys.argv[1:]
opts, silence = {}, False
i = 0
while i < len(argv):
    flag = argv[i]
    if flag == "--phoneme-silence":
        silence = True
        i += 2
    elif flag in ("--json-input",):
        i += 1
    else:
        opts[flag] = argv[i + 1]
        i += 2

if "--batch" in opts:
    lines = Path(opts["--batch"]).read_text(encoding="utf-8").splitlines()
else:
    lines = sys.stdin.read().splitlines()
lines = [line for line in lines if line.strip()]

mode = os.environ["FAKE_CLI_MODE"]
state = Path(os.environ["FAKE_CLI_STATE"])
write_wav = not (mode == "once" and state.exists())
state.touch()

out_dir = Path(opts.get("--output-dir", "."))
timing = opts.get("--output-timing")
fmt = opts.get("--timing-format", "json")
for index, _ in enumerate(lines, start=1):
    if timing:
        stem, ext = os.path.splitext(timing)
        body = json.dumps({"phonemes": [{"phoneme": "a"}], "sample_rate": 16000})
        Path(f"{stem}_{index:03d}{ext}").write_text(
            body if fmt == "json" else "a\t0\t10\n", encoding="utf-8"
        )
    if write_wav:
        frames = b"\x01\x00" * 1600
        if silence and mode != "no-silence":
            frames += b"\x00\x00" * 4000 + b"\x01\x00" * 1600
        with wave.open(str(out_dir / f"line_{index:03d}.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(frames)
"""


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_cli_consumer_outputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fake_cli(tmp_path: Path, mode: str, monkeypatch) -> Path:
    body = tmp_path / "fake_cli.py"
    body.write_text(FAKE_CLI, encoding="utf-8")
    exe = tmp_path / "piper-go"
    exe.write_text(f"#!{sys.executable}\nexec(open({str(body)!r}).read())\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_CLI_MODE", mode)
    monkeypatch.setenv("FAKE_CLI_STATE", str(tmp_path / "state"))
    return exe


def _run(tmp_path: Path, exe: Path) -> None:
    root = tmp_path / "work"
    root.mkdir()
    _load_checker().run("go", exe, tmp_path / "model.onnx", root)


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_well_behaved_cli_passes(tmp_path, monkeypatch):
    _run(tmp_path, _fake_cli(tmp_path, "good", monkeypatch))


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_cli_that_writes_wav_only_once_fails(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match="WAV"):
        _run(tmp_path, _fake_cli(tmp_path, "once", monkeypatch))


@pytest.mark.skipif(os.name == "nt", reason="fake CLI uses a shebang script")
def test_go_cli_that_ignores_phoneme_silence_fails(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match="silence"):
        _run(tmp_path, _fake_cli(tmp_path, "no-silence", monkeypatch))
