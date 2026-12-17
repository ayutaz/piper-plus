#!/usr/bin/env python3
"""End-to-end gate: the C++ CLI warms the ORT session up after loading a model.

Issue #1073. ``warmupModel`` existed in ``piper.cpp`` but its only call, in
``main.cpp``, was lost in #579, so the CLI served every first request cold
while still accepting ``--no-warmup``. ``main.cpp`` has no test-reachable
entry point (see ``scripts/test_cpp_cli_timing.py``), so this runs the built
binary with ``--debug`` and counts the ``Warmup run i/N completed`` lines that
``warmupModel`` logs after each ORT ``Run()``.

Contract: ``docs/spec/ort-session-contract.toml`` (``[warmup].default_runs``
and ``[env_vars].disable_warmup``; the CLI flag wins over the env var), read
through the JSON fixture generated from it
(``tests/fixtures/ort_session/contract.json``) so any Python 3 runs this.

Cases:

``default``
    No flag, no env: exactly ``default_runs`` warmup runs.
``no_warmup`` / ``no_warmup_underscore``
    ``--no-warmup`` and its ``--no_warmup`` alias: no warmup run.
``env_disables`` (``1`` / ``true`` / ``YES``)
    ``PIPER_PLUS_DISABLE_WARMUP`` with a truthy value: no warmup run.
``env_falsy`` (``0``)
    Any other value leaves warmup on.

Every case also synthesizes a WAV, so a warmup that broke the session would
fail here too.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = REPO_ROOT / "tests" / "fixtures" / "ort_session" / "contract.json"
DEFAULT_MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
BINARY_CANDIDATES = ("build/piper-plus", "build-full/piper-plus", "build/piper")

WARMUP_RUN_RE = re.compile(r"Warmup run (\d+)/(\d+) completed")


def find_binary(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    for rel in BINARY_CANDIDATES:
        path = REPO_ROOT / rel
        if path.is_file():
            return path
    return None


def load_contract() -> tuple[int, str]:
    doc = json.loads(CONTRACT.read_text(encoding="utf-8"))
    return int(doc["warmup"]["default_runs"]), str(doc["env_vars"]["disable_warmup"])


def run_cli(
    binary: Path, model: Path, out: Path, flags: list[str], env_value: str | None, env_name: str
) -> tuple[int, list[tuple[int, int]], str]:
    env = dict(os.environ)
    env.pop(env_name, None)
    if env_value is not None:
        env[env_name] = env_value
    cmd = [
        str(binary),
        "--model",
        str(model),
        "--config",
        str(model) + ".json",
        "--language",
        "en",
        "--debug",
        "--text",
        "Hello world.",
        "--output_file",
        str(out),
        *flags,
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False, env=env)
    log = proc.stderr.decode("utf-8", "replace") + proc.stdout.decode("utf-8", "replace")
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"CLI failed (rc={proc.returncode}) for flags={flags} env={env_value!r}:\n{log[-2000:]}")
    runs = [(int(m.group(1)), int(m.group(2))) for m in WARMUP_RUN_RE.finditer(log)]
    return proc.returncode, runs, log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", help="path to the piper-plus CLI")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    binary = find_binary(args.binary)
    model = Path(args.model)
    if binary is None or not model.is_file():
        print(f"FAIL: binary ({args.binary}) or model ({model}) not found", file=sys.stderr)
        return 1

    default_runs, env_name = load_contract()
    if default_runs <= 0:
        print(f"FAIL: {CONTRACT} [warmup].default_runs must be positive", file=sys.stderr)
        return 1

    # (label, extra flags, env value, expected warmup runs)
    cases: list[tuple[str, list[str], str | None, int]] = [
        ("default", [], None, default_runs),
        ("no_warmup", ["--no-warmup"], None, 0),
        ("no_warmup_underscore", ["--no_warmup"], None, 0),
        ("env_disables=1", [], "1", 0),
        ("env_disables=true", [], "true", 0),
        ("env_disables=YES", [], "YES", 0),
        ("env_falsy=0", [], "0", default_runs),
    ]

    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (label, flags, env_value, want) in enumerate(cases):
            out = Path(tmp) / f"out-{i}.wav"
            try:
                _, runs, log = run_cli(binary, model, out, flags, env_value, env_name)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                failures.append(f"{label}: {exc}")
                continue
            if len(runs) != want:
                failures.append(f"{label}: {len(runs)} warmup run(s) logged, want {want}")
                continue
            if want and runs != [(n, want) for n in range(1, want + 1)]:
                failures.append(f"{label}: warmup runs logged as {runs}, want 1..{want} of {want}")

    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    print(f"{len(cases) - len(failures)}/{len(cases)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
