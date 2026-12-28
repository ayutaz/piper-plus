"""The per-runtime driver of the ONNX compatibility check (#1442).

``scripts/onnx_parity_driver.py run`` synthesizes every case of
``onnx_compat_cases.json`` with one runtime's CLI (the production entry
point: JSONL phoneme IDs on stdin, ``--text`` / ``--language``,
``--streaming``, ``--output-timing``) and writes ``<out>/<case>/audio.wav``
plus ``<out>/report.json`` (schema ``onnx-compat-dump/1``). A case that fails
is recorded as failed and the run exits 1; it never counts as a pass.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import textwrap
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "onnx_parity_driver.py"
FIXTURE = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
RATE = 22050


def _load():
    spec = importlib.util.spec_from_file_location("onnx_parity_driver", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def drv():
    return _load()


def _case(key, **over):
    case = {
        "key": key,
        "group": "lang",
        "layer": "fixed_ids",
        "model": "m",
        "language": "ja",
        "mode": "batch",
        "input": {
            "phoneme_ids": [1, 0, 5, 0, 2],
            "language_id": 0,
            "speaker_id": None,
            "speaker_embedding": None,
            "prosody_features": None,
        },
        "scales": {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0},
        "env": {},
        "warm_cache_runs": 0,
        "timing": False,
        "cells": ["fixed_ids"],
        "compare": {"cross_runtime": True, "same_runtime_as": None},
    }
    case.update(over)
    return case


def _fixture(tmp: Path, cases: list[dict]) -> Path:
    model = tmp / "m.onnx"
    model.write_bytes(b"model")
    config = tmp / "m.onnx.json"
    config.write_text('{"audio": {"sample_rate": 22050}}', encoding="utf-8")
    data = {
        "schema_version": 1,
        "generated_by": "test",
        "defaults": {
            "scales": {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0},
            "sentence_silence": 0.0,
            "env": {"PIPER_PLUS_DISABLE_WARMUP": "1", "PIPER_PLUS_DISABLE_CACHE": "1"},
        },
        "models": {
            "m": {
                "model": str(model),
                "config": str(config),
                "kind": "test",
                "model_sha256": "x",
                "config_sha256": "y",
                "sample_rate": RATE,
                "hop_length": 256,
            }
        },
        "cases": cases,
        "controls": [],
    }
    path = tmp / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def test_jsonl_line_omits_nulls(drv):
    line = drv.jsonl_line(
        {
            "phoneme_ids": [1, 2],
            "language_id": None,
            "speaker_id": 1,
            "speaker_embedding": None,
            "prosody_features": [[0, 0, 0], [1, 2, 3]],
        }
    )
    assert json.loads(line) == {
        "phoneme_ids": [1, 2],
        "speaker_id": 1,
        "prosody_features": [[0, 0, 0], [1, 2, 3]],
    }
    assert line.endswith("\n") and line.count("\n") == 1


# Absolute on every OS (a bare "/m/m.onnx" has no drive on Windows and is
# joined to the repository root).
MODEL = str(Path("/m/m.onnx").resolve())
CONFIG = str(Path("/m/m.onnx.json").resolve())


def _cmd(drv, runtime, case, executable=("piper",), tmp=Path("/w")):
    model = {"model": MODEL, "config": CONFIG}
    return drv.build_command(
        runtime, list(executable), case, model, tmp / case["key"], sentence_silence=0.0
    )


@pytest.mark.parametrize("runtime", ["python", "rust", "go", "csharp", "cpp"])
def test_fixed_id_commands_pass_zero_noise(drv, runtime):
    cmd = _cmd(drv, runtime, _case("c"))
    joined = " ".join(cmd)
    if runtime == "cpp":
        assert "--noise_scale 0.0" in joined and "--noise_w 0.0" in joined
        assert "--length_scale 1.0" in joined and "--sentence_silence 0.0" in joined
    else:
        assert "--noise-scale 0.0" in joined and "--noise-w 0.0" in joined
        assert "--length-scale 1.0" in joined and "--sentence-silence 0.0" in joined
    assert f"--model {MODEL}" in joined and f"--config {CONFIG}" in joined


def test_runtime_specific_entry_points(drv):
    py = _cmd(drv, "python", _case("c"), executable=("python3",))
    assert py[:3] == ["python3", "-m", "piper_plus"]
    assert "--json-input" in py and "--output-file" in py
    rust = _cmd(drv, "rust", _case("c"))
    assert "--json-input" not in rust
    # Rust is the one CLI that ignores PIPER_PLUS_DISABLE_WARMUP, so only it
    # gets the flag (released Python 2.1.0 / Go v0.3.2 reject --no-warmup).
    assert "--no-warmup" in rust
    assert "--output-file" in rust
    go = _cmd(drv, "go", _case("c"))
    assert "--json-input" in go and "--output-dir" in go and "--output-file" not in go
    cs = _cmd(drv, "csharp", _case("c"), executable=("dotnet", "PiperPlus.Cli.dll"))
    assert cs[:2] == ["dotnet", "PiperPlus.Cli.dll"]
    assert "--json-input" in cs and "--output-file" in cs
    cpp = _cmd(drv, "cpp", _case("c"))
    assert "--json-input" in cpp and "--output_file" in cpp


@pytest.mark.parametrize("runtime", ["python", "rust", "go", "csharp", "cpp"])
def test_e2e_command_uses_text_language_and_timing(drv, runtime):
    case = _case(
        "e",
        layer="e2e",
        input={"text": "こんにちは。", "language": "ja"},
        timing=True,
    )
    cmd = _cmd(drv, runtime, case)
    if runtime == "python":
        # The Python CLI takes the text as its positional argument (no --text).
        assert "--text" not in cmd
        assert cmd[-2:] == ["--", "こんにちは。"]
    else:
        assert cmd[cmd.index("--text") + 1] == "こんにちは。"
    assert cmd[cmd.index("--language") + 1] == "ja"
    assert cmd[cmd.index("--output-timing") + 1].endswith("timing.json")
    assert cmd[cmd.index("--timing-format") + 1] == "json"
    assert "--json-input" not in cmd
    flag = "--output_file" if runtime == "cpp" else "--output-file"
    assert cmd[cmd.index(flag) + 1].endswith("audio.wav")


@pytest.mark.parametrize("runtime", ["python", "rust", "go", "csharp", "cpp"])
def test_streaming_command_writes_to_stdout(drv, runtime):
    cmd = _cmd(drv, runtime, _case("s", mode="streaming"))
    assert "--streaming" in cmd
    for flag in ("--output-file", "--output_file", "--output-dir"):
        assert flag not in cmd


def test_length_scale_is_passed(drv):
    case = _case("l", scales={"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.3})
    cmd = _cmd(drv, "rust", case)
    assert cmd[cmd.index("--length-scale") + 1] == "1.3"


def test_environment_overrides(drv):
    defaults = {"PIPER_PLUS_DISABLE_WARMUP": "1", "PIPER_PLUS_DISABLE_CACHE": "1"}
    base = {"PATH": "/bin", "PIPER_PLUS_DISABLE_CACHE": "0"}
    env = drv.case_env(base, defaults, {"PIPER_PLUS_DISABLE_CACHE": None})
    assert env["PIPER_PLUS_DISABLE_WARMUP"] == "1"
    assert "PIPER_PLUS_DISABLE_CACHE" not in env
    assert env["PATH"] == "/bin"
    env = drv.case_env(base, defaults, {})
    assert env["PIPER_PLUS_DISABLE_CACHE"] == "1"


def test_repo_fixture_commands_build_for_every_case(drv):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for runtime in ("python", "rust", "go", "csharp", "cpp"):
        for case in data["cases"]:
            model = data["models"][case["model"]]
            cmd = drv.build_command(
                runtime,
                ["exe"],
                case,
                model,
                Path("out") / case["key"],
                sentence_silence=0.0,
            )
            assert cmd, (runtime, case["key"])


# --------------------------------------------------------------------------
# Running against a fake CLI
# --------------------------------------------------------------------------

FAKE_CLI = textwrap.dedent(
    r"""
    import json, math, os, struct, sys, wave

    args = sys.argv[1:]
    log = os.environ.get("FAKE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"args": args, "cache": os.environ.get("PIPER_PLUS_DISABLE_CACHE")}) + "\n")
    if "--version" in args:
        print("fake-cli 9.9.9")
        sys.exit(0)

    def value(flag):
        return args[args.index(flag) + 1] if flag in args else None

    stdin = "" if "--text" in args else sys.stdin.read()
    fail = os.environ.get("FAKE_FAIL")
    if fail and fail in " ".join(args) + stdin:
        sys.stderr.write("boom\n")
        sys.exit(3)
    n = 2205
    samples = [int(8000 * math.sin(2 * math.pi * 440 * i / 22050)) for i in range(n)]
    pcm = struct.pack(f"<{n}h", *samples)
    if "--streaming" in args:
        sys.stdout.buffer.write(pcm)
        sys.exit(0)
    out = value("--output-file") or value("--output_file")
    if out is None:
        out = os.path.join(value("--output-dir"), "line_001.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes(pcm)
    timing = value("--output-timing")
    if timing:
        with open(timing, "w", encoding="utf-8") as fh:
            json.dump({"phonemes": [{"phoneme": "a", "start_ms": 0.0, "end_ms": 10.0, "duration_ms": 10.0}], "total_duration_ms": 10.0, "sample_rate": 22050}, fh)
    """
)


@pytest.fixture
def fake_cli(tmp_path):
    path = tmp_path / "fake_cli.py"
    path.write_text(FAKE_CLI, encoding="utf-8")
    return path


def _run(
    drv, tmp, cases, runtime="rust", *extra, fake=None, env=None, monkeypatch=None
):
    fixture = _fixture(tmp, cases)
    out = tmp / f"out-{runtime}"
    argv = [
        "run",
        "--runtime",
        runtime,
        "--executable",
        sys.executable,
        "--executable-arg",
        str(fake),
        "--cases",
        str(fixture),
        "--out",
        str(out),
        "--commit",
        "deadbeef",
        *extra,
    ]
    if monkeypatch is not None:
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
    code = drv.main(argv)
    report = (
        json.loads((out / "report.json").read_text(encoding="utf-8"))
        if (out / "report.json").exists()
        else None
    )
    return code, out, report


def _frames(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


@pytest.mark.parametrize("runtime", ["rust", "go", "csharp", "cpp"])
def test_run_writes_one_wav_per_case_and_a_report(drv, tmp_path, fake_cli, runtime):
    cases = [
        _case("c1"),
        _case("s1", mode="streaming", cells=["streaming"]),
        _case("e1", layer="e2e", input={"text": "hi", "language": "en"}, timing=True),
    ]
    code, out, report = _run(drv, tmp_path, cases, runtime, fake=fake_cli)
    assert code == 0, report
    assert report["schema"] == "onnx-compat-dump/1"
    assert report["runtime"] == runtime
    assert report["runtime_version"] == "fake-cli 9.9.9"
    assert report["commit"] == "deadbeef"
    assert report["seed"] is None
    assert len(report["fixture_sha256"]) == 64
    assert report["models"]["m"]["sha256"]
    by_key = {c["key"]: c for c in report["cases"]}
    assert set(by_key) == {"c1", "s1", "e1"}
    for key, entry in by_key.items():
        assert entry["status"] == "ok", entry
        assert entry["wav"] == f"{key}/audio.wav"
        assert entry["frames"] == _frames(out / entry["wav"]) == 2205
        assert entry["sample_rate"] == RATE
        assert entry["returncode"] == 0
        assert entry["env"]["PIPER_PLUS_DISABLE_WARMUP"] == "1"
    assert by_key["e1"]["timing"] == "e1/timing.json"
    assert (out / "e1" / "timing.json").exists()
    assert not (out / "c1" / "line_001.wav").exists()
    assert (
        drv.main(["validate-dump", str(out), "--cases", str(tmp_path / "cases.json")])
        == 0
    )


def test_a_failing_case_is_recorded_and_exits_1(drv, tmp_path, fake_cli, monkeypatch):
    cases = [
        _case("c1"),
        _case("c2", input={**_case("c2")["input"], "phoneme_ids": [1, 0, 77, 0, 2]}),
    ]
    code, _out, report = _run(
        drv,
        tmp_path,
        cases,
        fake=fake_cli,
        env={"FAKE_FAIL": "77"},
        monkeypatch=monkeypatch,
    )
    assert code == 1
    by_key = {c["key"]: c for c in report["cases"]}
    assert by_key["c1"]["status"] == "ok"
    assert by_key["c2"]["status"] == "failed"
    assert by_key["c2"]["returncode"] == 3
    assert "boom" in by_key["c2"]["stderr_tail"]
    assert by_key["c2"]["wav"] is None


def test_cache_case_runs_once_first_without_the_disable_flag(
    drv, tmp_path, fake_cli, monkeypatch
):
    log = tmp_path / "log.jsonl"
    cases = [
        _case("c1"),
        _case(
            "k1",
            env={"PIPER_PLUS_DISABLE_CACHE": None},
            warm_cache_runs=1,
            cells=["cache"],
        ),
    ]
    code, _, report = _run(
        drv,
        tmp_path,
        cases,
        fake=fake_cli,
        env={"FAKE_LOG": str(log)},
        monkeypatch=monkeypatch,
    )
    assert code == 0
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    synth = [c for c in calls if "--version" not in c["args"]]
    assert [c["cache"] for c in synth] == ["1", None, None]
    k1 = next(c for c in report["cases"] if c["key"] == "k1")
    assert "PIPER_PLUS_DISABLE_CACHE" not in k1["env"]


def test_filters_select_cases(drv, tmp_path, fake_cli):
    cases = [_case("c1"), _case("c2", group="short")]
    code, _, report = _run(
        drv, tmp_path, cases, "rust", "--groups", "short", fake=fake_cli
    )
    assert code == 0
    assert [c["key"] for c in report["cases"]] == ["c2"]


def test_wasm_is_left_to_its_own_runner(drv, tmp_path, fake_cli):
    code, _out, report = _run(drv, tmp_path, [_case("c1")], "wasm", fake=fake_cli)
    assert code == 2
    assert report is None


def test_a_non_empty_output_directory_is_refused(drv, tmp_path, fake_cli):
    out = tmp_path / "out-rust"
    out.mkdir()
    (out / "stale.wav").write_bytes(b"x")
    code, _, _ = _run(drv, tmp_path, [_case("c1")], fake=fake_cli)
    assert code == 2


def test_dry_run_prints_commands_without_running(drv, tmp_path, fake_cli, capsys):
    code, _out, report = _run(
        drv, tmp_path, [_case("c1")], "rust", "--dry-run", fake=fake_cli
    )
    assert code == 0
    assert report is None
    printed = json.loads(capsys.readouterr().out)
    assert printed[0]["key"] == "c1"
    assert "--noise-scale" in printed[0]["command"]
    assert printed[0]["stdin"].startswith('{"phoneme_ids"')


def test_validate_dump_rejects_a_tampered_wav(drv, tmp_path, fake_cli):
    code, out, _ = _run(drv, tmp_path, [_case("c1")], fake=fake_cli)
    assert code == 0
    wav = out / "c1" / "audio.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(struct.pack("<3h", 1, 2, 3))
    assert drv.main(["validate-dump", str(out)]) == 1


def test_validate_dump_rejects_missing_fields(drv, tmp_path, fake_cli):
    _code, out, report = _run(drv, tmp_path, [_case("c1")], fake=fake_cli)
    del report["fixture_sha256"]
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    assert drv.main(["validate-dump", str(out)]) == 1


def test_raw_pcm_is_wrapped_at_the_model_rate(drv, tmp_path):
    pcm = struct.pack("<4h", 0, 1000, -1000, 0)
    path = tmp_path / "s.wav"
    drv.write_pcm_wav(path, pcm, 16000)
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnframes() == 4
        assert w.getsampwidth() == 2 and w.getnchannels() == 1


@pytest.mark.parametrize("runtime", ["python", "go", "csharp", "cpp"])
def test_warmup_is_turned_off_by_env_not_flag(drv, runtime):
    cmd = _cmd(drv, runtime, _case("c"), executable=("x",))
    assert "--no-warmup" not in cmd
