"""The runtime CLI reads a JSONL line's ``language_id`` / ``language`` as the
shared cases say.

docs/spec/cli-flag-contract.toml ``[language_resolution]``: the cases come
from ``tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json`` (made by
running the training-side ``piper_train.infer_onnx._resolve_jsonl_languages``).
Each case runs ``<model>.onnx`` with ``<model>.onnx.json`` after
``config_patch`` (a ``null`` value removes the key) and hands the case's JSONL
line to both JSONL entry points of ``python -m piper_plus``: ``--json-input``
and ``--streaming --json-input``.

- ``warn``: one warning line on stderr, exit 0, audio, the graph's ``lid``
  gets ``expect.lid`` (0). The runtime CLI has no ``--quiet``.
- ``pass``: no stderr line, exit 0, audio, ``lid`` gets ``expect.lid``.
- ``error``: one stderr line starting with ``expect.line_prefix``
  (``piper-plus: language_id: out-of-range`` for an id,
  ``unknown-language-code`` for a code), ending in ``[JSONL line 1]``,
  exit 1, no audio (an existing output file is left as it was) and no
  inference.

The model and config are copied to a temporary directory: nothing is written
to the fixture directory.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES_FILE = FIXTURE_DIR / "jsonl_language_id_cases.json"

pytestmark = pytest.mark.skipif(
    not CASES_FILE.exists(), reason=f"fixture not available at {CASES_FILE}"
)


def _load_cases() -> list[dict]:
    if not CASES_FILE.exists():
        return []
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))["cases"]


CASES = _load_cases()
CASE_IDS = [case["id"] for case in CASES]
ERROR_CASES = [case for case in CASES if case["expect"]["result"] == "error"]
ENTRY_POINTS = ["json-input", "streaming-json-input"]
LOG_PREFIXES = ("INFO:", "DEBUG:")


def ORT_LOG(line: str) -> bool:  # noqa: N802 — reads as a constant predicate
    return "[I:onnxruntime" in line or "[W:onnxruntime" in line


def _named_value(line: dict) -> str:
    """What an error line names: the line's ``language_id``, else its
    ``language`` code (quoted)."""
    if line.get("language_id") is not None:
        return str(line["language_id"])
    return repr(line["language"])


# What an existing output file holds before an error case runs.
EXISTING_BYTES = b"an existing file the failed run must leave as it was"


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    # The warmup would run the session before the line is read ("no
    # inference" means no synthesis of the line); the cache is not under test.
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


def _case_model(case: dict, work: Path) -> tuple[Path, Path]:
    """The case's model and patched config, copied under *work*."""
    work.mkdir(parents=True, exist_ok=True)
    model = work / f"{case['model']}.onnx"
    shutil.copyfile(FIXTURE_DIR / f"{case['model']}.onnx", model)
    config = json.loads(
        (FIXTURE_DIR / f"{case['model']}.onnx.json").read_text(encoding="utf-8")
    )
    for key, value in case["config_patch"].items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    config_path = work / f"{case['model']}.onnx.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return model, config_path


def _argv(model: Path, config: Path, entry: str, out: Path) -> list[str]:
    argv = ["--model", str(model), "--config", str(config), "--json-input"]
    if entry == "streaming-json-input":
        return [*argv, "--streaming"]
    return [*argv, "--output_file", str(out)]


def _run_main(monkeypatch, argv: list[str], stdin: str) -> int:
    """``python -m piper_plus`` in this process; returns the exit status."""
    from piper_plus.__main__ import main

    monkeypatch.setattr(sys, "argv", ["piper_plus", *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    try:
        main()
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return int(exc.code or 0)
        print(exc.code, file=sys.stderr)  # what the interpreter would print
        return 1
    return 0


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_cli_jsonl_language_id_case(
    case, entry, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    model, config = _case_model(case, tmp_path / "model")
    out = tmp_path / "out.wav"
    expect = case["expect"]
    if expect["result"] == "error":
        out.write_bytes(EXISTING_BYTES)

    status = _run_main(
        monkeypatch,
        _argv(model, config, entry, out),
        json.dumps(case["jsonl"]) + "\n",
    )
    captured = capsysbinary.readouterr()
    err_lines = [
        line
        for line in captured.err.decode("utf-8", "replace").splitlines()
        if line.strip()
    ]
    assert not any("Traceback" in line for line in err_lines), err_lines

    if expect["result"] == "error":
        assert status == 1, err_lines
        assert len(err_lines) == 1, err_lines
        assert err_lines[0].startswith(expect["line_prefix"]), err_lines
        assert err_lines[0].endswith("[JSONL line 1]"), err_lines
        assert _named_value(case["jsonl"]) in err_lines[0], err_lines
        assert feed_spy == [], "the line was synthesized"
        assert out.read_bytes() == EXISTING_BYTES
        assert captured.out == b""
        return

    assert status == 0, err_lines
    expected_lines = 1 if expect["result"] == "warn" else 0
    assert len(err_lines) == expected_lines, err_lines
    if expect["result"] == "warn":
        assert "language_id_map" in err_lines[0], err_lines
    assert [fed["lid"].tolist() for fed in feed_spy] == [[expect["lid"]]]
    if entry == "streaming-json-input":
        assert len(captured.out) > 0
    else:
        with wave.open(str(out), "rb") as wf:
            assert wf.getnframes() > 0


@pytest.mark.parametrize("entry", ENTRY_POINTS)
@pytest.mark.parametrize("case", ERROR_CASES, ids=[c["id"] for c in ERROR_CASES])
def test_cli_jsonl_language_id_error_case_process(case, entry, tmp_path):
    """The process of an ``error`` case: a non-zero exit status and exactly
    one stderr line, no audio on stdout or in the existing output file."""
    model, config = _case_model(case, tmp_path / "model")
    out = tmp_path / "out.wav"
    out.write_bytes(EXISTING_BYTES)
    env = dict(os.environ)
    env["PIPER_PLUS_DISABLE_CACHE"] = "1"
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [sys.executable, "-m", "piper_plus", *_argv(model, config, entry, out)],
        input=(json.dumps(case["jsonl"]) + "\n").encode(),
        capture_output=True,
        timeout=180,
        check=False,
        env=env,
    )
    stderr = proc.stderr.decode("utf-8", "replace")
    assert "Traceback" not in stderr, stderr
    # The CLI logs INFO by default (logging.basicConfig) and onnxruntime may
    # print its own info / warning lines; the rest is what the run says.
    err_lines = [
        line
        for line in stderr.splitlines()
        if line.strip() and not line.startswith(LOG_PREFIXES) and not ORT_LOG(line)
    ]
    assert proc.returncode == 1, stderr
    assert len(err_lines) == 1, err_lines
    assert err_lines[0].startswith(case["expect"]["line_prefix"]), err_lines
    assert proc.stdout == b""
    assert out.read_bytes() == EXISTING_BYTES
