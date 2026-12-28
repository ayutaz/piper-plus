"""The runtime CLI and public API refuse invalid input before synthesis.

docs/spec/inference-input-contract.toml / onnx-io-signature.toml
``[runtime_feed.cli]`` (B-2): an invalid inference input is one stderr line
``piper-plus: <field>: <code> (...)``, exit 1, no inference and no audio
written (an existing output file is left as it was), and the neighbouring
valid inputs still synthesize with the expected feed.

The cases come from ``tests/fixtures/onnx_io_kinds/invalid_input_cases.json``
(made by running the training-side ``piper_train.infer_onnx``); only the
cases whose ``applies_to`` names ``python_runtime`` (CLI) or whose
``api_cases`` entry names it (public API) run here. The expectations are read
from the fixture, never from this runtime's output.

- Every CLI case runs ``piper_plus.__main__.main`` in this process with the
  case's argv and stdin (``--json-input`` and ``--streaming --json-input``
  for a JSONL case, the positional text with and without ``--streaming`` for
  a text case), so the values given to ``InferenceSession.run`` are seen.
- One case per error line prefix (and the bytes-on-stdin case) also runs
  ``python -m piper_plus`` as a child process, all of them at once, for the
  process's own exit status and stderr.

A config.json case (``config_text``, the file's whole text, written as it
is so that ``2.0`` stays ``2.0``) is read as ``--config``; a wrong-dtype /
out-of-range line ends with `` [<that path>]``. The API cases with
``config_text`` load the voice from it: an error one stops ``PiperVoice.load``
and ``PiperPlus(...)`` before the session runs, the others synthesize.

The HTTP cases are in ``test_invalid_input_http.py``; the server's start
with a wrong config.json is ``test_http_server_refuses_a_wrong_config``.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES_FILE = FIXTURE_DIR / "invalid_input_cases.json"
RUNTIME = "python_runtime"

pytestmark = pytest.mark.skipif(
    not CASES_FILE.exists(), reason=f"fixture not available at {CASES_FILE}"
)


def _load() -> dict:
    if not CASES_FILE.exists():
        return {"cases": [], "api_cases": [], "flag_names": {}, "embedding_files": {}}
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


FIXTURE = _load()
CLI_CASES = [c for c in FIXTURE["cases"] if RUNTIME in c.get("applies_to", [])]
API_CASES = [c for c in FIXTURE["api_cases"] if RUNTIME in c.get("applies_to", [])]
FLAG_NAMES = {
    name: spellings[RUNTIME]
    for name, spellings in FIXTURE.get("flag_names", {}).items()
    if RUNTIME in spellings
}
WIDTH = FIXTURE.get("embedding_files", {}).get("width", 192)
CALLER = 1.0 / math.sqrt(WIDTH)
ALTERNATE = -1.0 / math.sqrt(WIDTH)
# model_file "not-onnx": bytes onnxruntime cannot load.
NOT_ONNX = b"this file is not an ONNX model\n"
CONDITIONING = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")
# The model's output errors are found when the session's outputs are read.
MODEL_FIELDS = ("output",)
# What an existing output file holds before an error case runs.
EXISTING_BYTES = b"an existing file the failed run must leave as it was"
# Log lines of the CLI (logging.basicConfig at INFO) and onnxruntime's own
# info lines are not what the run says about the input.
LOG_PREFIXES = ("INFO:", "DEBUG:")


def _is_log(line: str) -> bool:
    return line.startswith(LOG_PREFIXES) or "[I:onnxruntime" in line


ENTRIES = ["plain", "streaming"]


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    # The warmup runs the session at load ("no inference" means no synthesis
    # of the input); the optimized-graph cache would write next to the model.
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")


@pytest.fixture
def feed_spy(monkeypatch):
    """Every feed given to ``onnxruntime.InferenceSession.run`` (copied)."""
    import onnxruntime

    calls: list[dict[str, np.ndarray]] = []
    real_run = onnxruntime.InferenceSession.run

    def run(self, output_names, input_feed, run_options=None):
        calls.append({k: np.array(v, copy=True) for k, v in input_feed.items()})
        return real_run(self, output_names, input_feed, run_options)

    monkeypatch.setattr(onnxruntime.InferenceSession, "run", run)
    return calls


def _write_embedding(path: Path, which: str) -> None:
    value = CALLER if which == "caller" else ALTERNATE
    np.save(path, np.full((WIDTH,), value, dtype=np.float32))


class Prepared:
    """A case's argv (without the entry's own flags), stdin and output."""

    def __init__(self, case: dict, work: Path):
        work.mkdir(parents=True, exist_ok=True)
        self.work = work
        model = FIXTURE_DIR / f"{case['model']}.onnx"
        config: Path | None = FIXTURE_DIR / f"{case['model']}.onnx.json"
        if "config_text" in case:
            config = work / "config.json"
            config.write_text(case["config_text"], encoding="utf-8")
        if "config_drop" in case:
            data = json.loads(config.read_text(encoding="utf-8"))
            for key in case["config_drop"]:
                data.pop(key)
            config = work / "config.json"
            config.write_text(json.dumps(data), encoding="utf-8")
        if case.get("model_file") == "not-onnx":
            model = work / "model.onnx"
            model.write_bytes(NOT_ONNX)
        elif case.get("model_file") == "nonexistent":
            model = work / "none" / "model.onnx"
        kind = case.get("config")
        if kind == "directory":
            config = work / "config.json"
            config.mkdir()
        elif kind == "nonexistent":
            config = work / "none" / "config.json"
        elif kind == "absent":
            # The model alone in a directory: no <model>.json, no
            # config.json, and no --config.
            model_dir = work / "model"
            model_dir.mkdir()
            copied = model_dir / model.name
            shutil.copyfile(model, copied)
            model, config = copied, None
        argv = ["--model", str(model)]
        if config is not None:
            argv += ["--config", str(config)]
        flags = case.get("flags", {})
        if "speaker" in flags:
            argv += [f"{FLAG_NAMES['speaker']}={flags['speaker']}"]
        if "speaker_embedding_file" in flags:
            emb = work / "embedding.npy"
            _write_embedding(emb, flags["speaker_embedding_file"])
            argv += [FLAG_NAMES["speaker_embedding"], str(emb)]
        self.text_entry = case["entry"] == "text"
        if self.text_entry:
            argv += [FLAG_NAMES["language"], case["language"]]
            self.stdin = b""
            self.text = case["text"]
        elif "stdin_hex" in case:
            self.stdin = bytes.fromhex(case["stdin_hex"])
        else:
            self.stdin = (case["jsonl_text"] + "\n").encode("utf-8")
        self.argv = argv
        self.config = config
        self.out = work / "out.wav"

    def entry_argv(self, entry: str) -> list[str]:
        argv = list(self.argv)
        if not self.text_entry:
            argv.append("--json-input")
        if entry == "streaming":
            argv.append("--streaming")
        else:
            argv += ["--output_file", str(self.out)]
        if self.text_entry:
            argv.append(self.text)
        return argv


def _run_main(monkeypatch, argv: list[str], stdin: bytes, cwd: Path) -> int:
    """``python -m piper_plus`` in this process; returns the exit status."""
    from piper_plus.__main__ import main

    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "argv", ["piper_plus", *argv])
    monkeypatch.setattr(
        sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin), encoding="utf-8")
    )
    try:
        main()
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return int(exc.code or 0)
        print(exc.code, file=sys.stderr)  # what the interpreter would print
        return 1
    return 0


def _expected_value(spec: dict) -> np.ndarray:
    if "fill" in spec:
        return np.full(spec["shape"], spec["fill"], dtype=spec["dtype"])
    return np.array(spec["values"], dtype=spec["dtype"]).reshape(spec["shape"])


def _assert_feed(calls: list[dict], expected: dict, where: str) -> None:
    """Every run got exactly the conditioning inputs of *expected*."""
    assert calls, f"{where}: the session never ran"
    for fed in calls:
        assert sorted(n for n in CONDITIONING if n in fed) == sorted(expected), (
            where,
            sorted(fed),
        )
        for name, spec in expected.items():
            got = fed[name]
            assert got.dtype == np.dtype(spec["dtype"]), (where, name, got.dtype)
            assert list(got.shape) == spec["shape"], (where, name, got.shape)
            np.testing.assert_allclose(
                got, _expected_value(spec), rtol=1e-6, atol=0, err_msg=f"{where} {name}"
            )


def _accepted_prefixes(expect: dict) -> list[str]:
    prefixes = [expect["line_prefix"]]
    any_ = expect.get("expect_any")
    if any_ and RUNTIME in any_.get("runtimes", []):
        prefixes = list(any_["line_prefixes"])
    return prefixes


def _assert_error_line(
    lines: list[str], expect: dict, where: str, config: Path | None = None
) -> None:
    assert len(lines) == expect["stderr_error_lines"], (where, lines)
    line = lines[0]
    assert line.startswith(tuple(_accepted_prefixes(expect))), (where, line)
    if "jsonl_line" in expect:
        assert line.endswith(f"[JSONL line {expect['jsonl_line']}]"), (where, line)
    if "keypath" in expect:
        # [config_file.wrong_dtype]: the config's line ends with the path read.
        assert line == f"{expect['line_prefix']} [{config}]", (where, line)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("case", CLI_CASES, ids=[c["id"] for c in CLI_CASES])
def test_cli_invalid_input_case(
    case, entry, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    prepared = Prepared(case, tmp_path / "work")
    expect = case["expect"]
    is_error = expect["exit"] != 0
    if is_error and entry == "plain":
        prepared.out.write_bytes(EXISTING_BYTES)

    status = _run_main(
        monkeypatch, prepared.entry_argv(entry), prepared.stdin, tmp_path / "work"
    )
    captured = capsysbinary.readouterr()
    stderr = captured.err.decode("utf-8", "replace")
    lines = [x for x in stderr.splitlines() if x.strip() and not _is_log(x)]
    where = f"{case['id']} ({entry})"
    assert "Traceback" not in stderr, (where, stderr)

    if is_error:
        assert status == expect["exit"], (where, status, lines)
        _assert_error_line(lines, expect, where, prepared.config)
        if expect["field"] not in MODEL_FIELDS:
            assert feed_spy == [], f"{where}: the input was synthesized"
        if entry == "plain":
            assert prepared.out.read_bytes() == EXISTING_BYTES, where
        assert captured.out == b"", where
        return

    assert status == 0, (where, lines)
    _assert_feed(feed_spy, expect["feed"], where)
    if entry == "streaming":
        assert len(captured.out) > 0, where
    else:
        with wave.open(str(prepared.out), "rb") as wf:
            assert wf.getnframes() > 0, where


def _process_cases() -> list[dict]:
    """One error case per accepted line prefix, and every stdin_hex case."""
    seen: set[str] = set()
    picked = []
    for case in CLI_CASES:
        expect = case["expect"]
        if expect["exit"] == 0:
            continue
        key = expect["line_prefix"]
        if key in seen and "stdin_hex" not in case:
            continue
        seen.add(key)
        picked.append(case)
    return picked


PROCESS_CASES = _process_cases()


@pytest.fixture(scope="module")
def process_results(tmp_path_factory):
    """Run every PROCESS_CASES case as ``python -m piper_plus`` at once."""
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_CACHE"] = "1"
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    # Some CI jobs import piper_plus from src/python_run instead of an
    # installed package; the child runs in a temporary directory, so put the
    # package's parent on its import path.
    package_parent = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_parent, env.get("PYTHONPATH", "")) if p
    )

    def run(case: dict):
        work = tmp_path_factory.mktemp(case["id"])
        prepared = Prepared(case, work / "work")
        prepared.out.write_bytes(EXISTING_BYTES)
        proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
            [sys.executable, "-m", "piper_plus", *prepared.entry_argv("plain")],
            input=prepared.stdin,
            capture_output=True,
            timeout=180,
            check=False,
            env=env,
            cwd=work / "work",
        )
        return proc, prepared.out.read_bytes(), prepared.config

    workers = max(1, min(8, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, PROCESS_CASES))
    return {c["id"]: r for c, r in zip(PROCESS_CASES, results, strict=True)}


@pytest.mark.parametrize("case", PROCESS_CASES, ids=[c["id"] for c in PROCESS_CASES])
def test_cli_process_invalid_input_case(case, process_results):
    """The child process: exit 1, exactly the error line on stderr (besides
    the log), no traceback, the existing output file untouched."""
    proc, out_bytes, config = process_results[case["id"]]
    expect = case["expect"]
    stderr = proc.stderr.decode("utf-8", "replace")
    lines = [x for x in stderr.splitlines() if x.strip() and not _is_log(x)]
    assert "Traceback" not in stderr, stderr
    assert proc.returncode == expect["exit"], (proc.returncode, stderr)
    _assert_error_line(lines, expect, case["id"], config)
    assert out_bytes == EXISTING_BYTES
    assert proc.stdout == b""


# ---------------------------------------------------------------------------
# Public API (PiperVoice and PiperPlus)
# ---------------------------------------------------------------------------

PHONEME_IDS: list[int] = FIXTURE.get("phoneme_ids", [])


def _api_embedding(value):
    """The case's ``speaker_embedding`` call value as the API gets it."""
    if value == "caller":
        return np.full((WIDTH,), CALLER, dtype=np.float32)
    if isinstance(value, dict):
        array = np.full((WIDTH,), CALLER if value["fill"] == "caller" else ALTERNATE)
        array[0] = float(value["first"].replace("+inf", "inf"))
        return array.astype(np.float32)
    return value


def _api_kwargs(case: dict) -> dict:
    kwargs = {}
    call = case["call"]
    if "speaker_id" in call:
        kwargs["speaker_id"] = call["speaker_id"]
    if "speaker_embedding" in call:
        kwargs["speaker_embedding"] = _api_embedding(call["speaker_embedding"])
    return kwargs


def _model_paths(case: dict, work: Path) -> tuple[Path, Path]:
    """The case's model and config.json (its ``config_text`` written to
    *work* as it is, else the model's own config)."""
    model = FIXTURE_DIR / f"{case['model']}.onnx"
    if "config_text" in case:
        work.mkdir(parents=True, exist_ok=True)
        config = work / "config.json"
        config.write_text(case["config_text"], encoding="utf-8")
        return model, config
    return model, FIXTURE_DIR / f"{case['model']}.onnx.json"


def _loaders() -> dict:
    """The public entry points that read a config.json, each called with
    ``(model, config)``."""
    from piper_plus.api import PiperPlus
    from piper_plus.voice import PiperVoice

    return {
        "PiperVoice.load": lambda model, config: PiperVoice.load(
            model, config_path=config
        ),
        "PiperPlus": lambda model, config: PiperPlus(
            str(model), config=str(config), device="cpu", download=False
        ),
    }


def _voice_calls(case: dict, work: Path):
    """The PiperVoice and PiperPlus entry points, each a zero-arg call."""
    from piper_plus.api import PiperPlus
    from piper_plus.voice import PiperVoice

    model, config = _model_paths(case, work)
    voice = PiperVoice.load(model, config_path=config)
    # The fixture's phoneme_id_map holds ASCII symbols; the check under test
    # starts after the G2P.
    voice.phonemize = lambda text, language_id=None: [["a", "b", "c", "d"]]
    tts = PiperPlus(str(model), config=str(config), device="cpu", download=False)
    tts._phonemize = lambda text, language=None: (list(PHONEME_IDS), None, None)
    kwargs = _api_kwargs(case)
    return {
        "voice.synthesize_ids_to_raw": lambda: voice.synthesize_ids_to_raw(
            list(PHONEME_IDS), **kwargs
        ),
        "voice.synthesize_stream_raw": lambda: b"".join(
            voice.synthesize_stream_raw("abcd", **kwargs)
        ),
        "piper_plus.synthesize_ids": lambda: tts.synthesize_ids(
            list(PHONEME_IDS), **kwargs
        ),
        "piper_plus.synthesize": lambda: tts.synthesize("abcd", **kwargs),
        "piper_plus.synthesize_stream": lambda: [
            c.audio for c in tts.synthesize_stream("abcd", **kwargs)
        ],
    }


@pytest.mark.parametrize("case", API_CASES, ids=[c["id"] for c in API_CASES])
def test_api_invalid_input_case(case, feed_spy, tmp_path):
    expect = case["expect"]
    if "config_text" in case and "line_prefix" in expect:
        # A config.json error stops the load, before any synthesis.
        model, config = _model_paths(case, tmp_path)
        for name, load in _loaders().items():
            where = f"{case['id']} ({name})"
            with pytest.raises(ValueError) as excinfo:
                load(model, config)
            message = str(excinfo.value)
            assert message.startswith(expect["line_prefix"]), (where, message)
            if "keypath" in expect:
                assert message == f"{expect['line_prefix']} [{config}]", (
                    where,
                    message,
                )
            assert "\n" not in message, (where, message)
            assert feed_spy == [], f"{where}: the session ran"
        return
    for name, call in _voice_calls(case, tmp_path).items():
        feed_spy.clear()
        where = f"{case['id']} ({name})"
        if "line_prefix" in expect:
            with pytest.raises(ValueError) as excinfo:
                call()
            message = str(excinfo.value)
            assert message.startswith(expect["line_prefix"]), (where, message)
            assert "\n" not in message, (where, message)
            assert feed_spy == [], f"{where}: the session ran"
            continue
        call()
        _assert_feed(feed_spy, expect["feed"], where)
