#!/usr/bin/env python3
"""Every CLI writes its output files, and reports failing to, the same way.

Contract: ``docs/spec/output-file-contract.toml``.
Shared cases: ``tests/fixtures/output_file/output_file_cases.json``, written
by ``scripts/build_output_file_fixtures.py``.

Why this gate exists: in 2026-12 the six CLIs wrote ``--output-file`` six
ways. Three renamed a temporary file over a symlink, one seeked back into
``/dev/stdout``, one truncated the file fd 1 pointed at, one exited 0 without
writing, and the errors were tracebacks, unhandled exceptions and ONNX
Runtime log lines. Each runtime re-implements the rule, so this gate holds
the shared pieces together:

* the fixture's cases are what the generator writes now (a case edited by
  hand, or a generator change not re-run, fails);
* the fixture and the contract agree on the error line (regex, subsystems,
  codes per subsystem), the std device paths, and the exit status; the
  reserved subsystem ``output`` (the ONNX output tensor's) is not used;
* every case the contract cites exists, and every case is cited by a rule;
  every expected error is a (subsystem, code) the contract lists; every flag
  a case requires is a flag some CLI of ``[cli.runtimes]`` has;
* every ``[cli.runtimes.*]`` names a runtime of ``scripts/runtime_registry.py``
  (or the canonical) that has a ``[[consumers]]`` row; when that row is
  ``covered`` it lists the CLI's test, and a CLI test that exists declares a
  test and names the fixture as a path literal in code
  (``scripts/gate_source.py``: a comment or a message does not count);
* the pre-commit hook's ``files:`` matches every path the contract names, so
  a change to one of them runs this gate.

The ``[[consumers]]`` rows themselves are checked by
``scripts/check_contract_consumers.py``. The run-error model's bytes are
checked by ``build_output_file_fixtures.py --check`` (it needs onnx), from
``tests/scripts/test_check_output_file_contract.py``.

Exit codes: 0 = no violations, 1 = at least one violation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path


# Files this gate reads (Issue #1053): the contract and every tracked path it
# names (the fixture, the generator, the CLI tests), the hook config and the
# runtime registry.
INPUTS = (
    "toml:docs/spec/output-file-contract.toml",
    ".pre-commit-config.yaml",
    "scripts/runtime_registry.py",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from contract_consumers import read_registry  # noqa: E402  (intentional sys.path)
from gate_source import count_test_functions, names_path_literal  # noqa: E402


CONTRACT = "docs/spec/output-file-contract.toml"
HOOK_ID = "output-file-contract"
CANONICAL = "piper_train.infer_onnx"
KNOWN_FLAGS = ("output-file", "output-dir", "output-timing", "json-input")
RESERVED = "output"


def _hook_files_regex(root: Path) -> re.Pattern[str] | None:
    """The ``files:`` regex of the hook; None without a config.

    Read by line, not with PyYAML, so the gate runs on a bare setup-python.
    """
    config = root / ".pre-commit-config.yaml"
    if not config.exists():
        return None
    in_hook = False
    for line in config.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- id:"):
            in_hook = stripped.split(":", 1)[1].strip() == HOOK_ID
            continue
        if in_hook and stripped.startswith("files:"):
            return re.compile(stripped.split(":", 1)[1].strip())
    return re.compile(r"(?!)")


def _contract_paths(contract: dict) -> list[str]:
    paths = [CONTRACT]
    meta = contract.get("meta", {})
    for key in ("fixture", "fixture_generator", "run_error_model"):
        if isinstance(meta.get(key), str):
            paths.append(meta[key])
    for cli in contract.get("cli", {}).get("runtimes", {}).values():
        if isinstance(cli.get("test"), str):
            paths.append(cli["test"])
    return paths


def _expected_cases(root: Path) -> dict | None:
    """The generator's cases, or None when the generator is not in ``root``."""
    path = root / "scripts" / "build_output_file_fixtures.py"
    if not path.is_file():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_output_file_fixtures", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_cases()


def _check_agreement(contract: dict, fixture: dict) -> list[str]:
    errors: list[str] = []
    line = contract.get("error_line", {})
    fx_line = fixture.get("error_line", {})
    if line.get("regex") != fx_line.get("regex"):
        errors.append(
            f"{CONTRACT}: [error_line] regex differs from the fixture's error_line.regex"
        )
    if line.get("subsystems") != fx_line.get("subsystems"):
        errors.append(f"{CONTRACT}: [error_line] subsystems differ from the fixture's")
    if line.get("codes") != fx_line.get("codes"):
        errors.append(
            f"{CONTRACT}: [error_line.codes] differ from the fixture's error_line.codes"
        )
    if line.get("exit_code") != fx_line.get("exit_code"):
        errors.append(f"{CONTRACT}: [error_line] exit_code differs from the fixture's")
    if set(line.get("codes", {})) != set(line.get("subsystems", [])):
        errors.append(
            f"{CONTRACT}: [error_line.codes] has a key for each subsystem and nothing else"
        )
    if RESERVED in line.get("subsystems", []):
        errors.append(
            f"{CONTRACT}: subsystem {RESERVED!r} is the ONNX output tensor's "
            "(onnx-io-signature.toml); output files use output-file / output-dir / output-timing"
        )
    if RESERVED not in line.get("reserved_subsystems", []):
        errors.append(
            f"{CONTRACT}: [error_line] reserved_subsystems keeps {RESERVED!r}"
        )
    regex = line.get("regex")
    if isinstance(regex, str):
        try:
            compiled = re.compile(regex)
        except re.error as exc:
            errors.append(f"{CONTRACT}: [error_line] regex does not compile ({exc})")
        else:
            for subsystem, codes in line.get("codes", {}).items():
                for code in codes:
                    sample = f"piper-plus: {subsystem}: {code} (x)"
                    if not compiled.match(sample):
                        errors.append(
                            f"{CONTRACT}: [error_line] regex does not match {sample!r}"
                        )
            if compiled.match(f"piper-plus: {RESERVED}: missing (x)"):
                errors.append(
                    f"{CONTRACT}: [error_line] regex matches the reserved {RESERVED!r} subsystem"
                )
    std = contract.get("std_device", {})
    fx_std = fixture.get("std_device_paths", {})
    for platform in ("posix", "windows"):
        for stream in ("stdout", "stderr"):
            want = std.get(f"{stream}_{platform}")
            have = fx_std.get(platform, {}).get(stream)
            if want != have:
                errors.append(
                    f"{CONTRACT}: [std_device] {stream}_{platform} = {want} but the fixture has {have}"
                )
    for row in fixture.get("path_classification", []):
        path = row.get("path")
        for platform in ("posix", "windows"):
            if row.get(platform) == "stdout":
                in_list = path in (std.get(f"stdout_{platform}") or [])
            elif row.get(platform) == "stderr":
                in_list = path in (std.get(f"stderr_{platform}") or [])
            else:
                in_list = path not in (std.get(f"stdout_{platform}") or []) + (
                    std.get(f"stderr_{platform}") or []
                )
            if not in_list:
                errors.append(
                    f"fixture path_classification: {path!r} is {row.get(platform)} on {platform}, "
                    f"which [std_device] does not say"
                )
    return errors


def _check_cases(contract: dict, fixture: dict) -> list[str]:
    errors: list[str] = []
    cases = fixture.get("cases", [])
    if not cases:
        return ["fixture: no cases"]
    ids = [c.get("id") for c in cases]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    errors += [f"fixture: case id {i!r} appears more than once" for i in dupes]
    cited: set[str] = set()
    for section, body in contract.items():
        if isinstance(body, dict) and isinstance(body.get("cases"), list):
            for case_id in body["cases"]:
                if case_id not in ids:
                    errors.append(
                        f"{CONTRACT}: [{section}] cites case {case_id!r}, which the fixture lacks"
                    )
                cited.add(case_id)
    errors += [
        f"fixture: case {i!r} is cited by no rule of {CONTRACT} (add it to a section's cases)"
        for i in ids
        if i not in cited
    ]
    codes = contract.get("error_line", {}).get("codes", {})
    flags = {
        f
        for cli in contract.get("cli", {}).get("runtimes", {}).values()
        for f in cli.get("flags", [])
    }
    for case in cases:
        where = f"fixture case {case.get('id')!r}"
        error = case.get("expect", {}).get("error")
        if error is not None:
            if error.get("code") not in codes.get(error.get("subsystem"), []):
                errors.append(
                    f"{where}: error {error} is not a (subsystem, code) of [error_line.codes]"
                )
            if case["expect"].get("exit_code") != contract.get("error_line", {}).get(
                "exit_code"
            ):
                errors.append(
                    f"{where}: an error case exits with [error_line] exit_code"
                )
        elif case.get("expect", {}).get("exit_code") != 0:
            errors.append(f"{where}: a case with no error line exits 0")
        for flag in case.get("requires", []):
            if flag not in KNOWN_FLAGS:
                errors.append(f"{where}: requires unknown flag {flag!r}")
            elif flag not in flags:
                errors.append(
                    f"{where}: requires {flag!r}, which no CLI of [cli.runtimes] has"
                )
        if case.get("input") not in ("default", "jsonl"):
            errors.append(f"{where}: input is default or jsonl")
        elif case["input"] == "jsonl" and "json-input" not in case.get("requires", []):
            errors.append(f"{where}: a jsonl case requires json-input")
        if case.get("model") not in fixture.get("models", {}):
            errors.append(
                f"{where}: model {case.get('model')!r} is not in the fixture's models"
            )
    return errors


def _check_clis(root: Path, contract: dict, fixture_rel: str) -> list[str]:
    errors: list[str] = []
    runtimes, reg_errors = read_registry(root)
    if reg_errors:
        return reg_errors
    labels = {r.label for r in runtimes}
    rows: dict[str, dict] = {}
    for row in contract.get("consumers", []):
        names = row.get("runtime")
        for label in names if isinstance(names, list) else [names]:
            rows[label] = row
    clis = contract.get("cli", {}).get("runtimes", {})
    if not clis:
        return [f"{CONTRACT}: no [cli.runtimes.*]"]
    basename = fixture_rel.rsplit("/", 1)[-1]
    for key, cli in clis.items():
        where = f"{CONTRACT}: [cli.runtimes.{key}]"
        label = cli.get("runtime")
        if label != CANONICAL and label not in labels:
            errors.append(
                f"{where}: runtime {label!r} is not a label of scripts/runtime_registry.py"
            )
            continue
        unknown = [f for f in cli.get("flags", []) if f not in KNOWN_FLAGS]
        if unknown or not cli.get("flags"):
            errors.append(
                f"{where}: flags must be a non-empty subset of {list(KNOWN_FLAGS)}"
            )
        if cli.get("input") not in ("text", "jsonl"):
            errors.append(f"{where}: input is text or jsonl")
        test = cli.get("test")
        if not isinstance(test, str):
            errors.append(f"{where}: names its consumer test")
            continue
        if label != CANONICAL:
            row = rows.get(label)
            if row is None:
                errors.append(f"{where}: {label!r} has no [[consumers]] row")
            elif row.get("status") == "covered":
                tests = row.get("test")
                tests = tests if isinstance(tests, list) else [tests]
                if test not in tests:
                    errors.append(
                        f"{where}: the covered [[consumers]] row of {label!r} does not list {test}"
                    )
            elif row.get("status") == "n/a":
                errors.append(
                    f"{where}: {label!r} has a CLI here but its [[consumers]] row is n/a"
                )
        path = root / test
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            declared = count_test_functions(text, path.suffix)
        except ValueError as exc:
            errors.append(f"{where}: {test}: {exc}")
            continue
        if declared == 0:
            errors.append(f"{where}: {test} declares no test in code")
        if not names_path_literal(text, path.suffix, basename):
            errors.append(
                f"{where}: {test} does not name {basename} as a path literal in code"
            )
    return errors


def check(root: Path) -> list[str]:
    contract_path = root / CONTRACT
    if not contract_path.is_file():
        return [f"{CONTRACT} does not exist"]
    try:
        contract = tomllib.loads(contract_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        return [f"{CONTRACT}: {exc}"]
    fixture_rel = contract.get("meta", {}).get("fixture")
    if not isinstance(fixture_rel, str) or not (root / fixture_rel).is_file():
        return [f"{CONTRACT}: [meta] fixture {fixture_rel!r} does not exist"]
    try:
        fixture = json.loads((root / fixture_rel).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{fixture_rel}: {exc}"]
    errors: list[str] = []
    expected = _expected_cases(root)
    if expected is not None and expected != fixture:
        errors.append(
            f"{fixture_rel} is not what scripts/build_output_file_fixtures.py writes; "
            "run: uv run --no-sync python scripts/build_output_file_fixtures.py"
        )
    if fixture.get("contract") != CONTRACT:
        errors.append(
            f"{fixture_rel}: contract is {fixture.get('contract')!r}, expected {CONTRACT}"
        )
    for name, spec in fixture.get("models", {}).items():
        for key in ("model", "config"):
            rel = spec.get(key)
            if not isinstance(rel, str) or not (root / rel).is_file():
                errors.append(
                    f"{fixture_rel}: models.{name}.{key} {rel!r} does not exist"
                )
    errors += _check_agreement(contract, fixture)
    errors += _check_cases(contract, fixture)
    errors += _check_clis(root, contract, fixture_rel)
    files = _hook_files_regex(root)
    if files is not None:
        for path in _contract_paths(contract):
            if not files.match(path):
                errors.append(
                    f"{path}: not in the files: of the {HOOK_ID} pre-commit hook, "
                    "so a change to it never runs this gate"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    errors = check(args.root.resolve())
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        print(f"output-file contract: {len(errors)} violation(s)")
        return 1
    print("output-file contract: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
