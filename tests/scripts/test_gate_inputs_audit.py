"""A gate's ``INPUTS`` declaration must cover what the gate really opens.

``scripts/check_trigger_coverage.py`` reads ``INPUTS`` statically and requires
the hook's ``files:`` / the workflow's ``paths:`` to cover it (Issue #1053).
A declaration is only as good as its completeness, so this test runs every
script that declares ``INPUTS`` under ``sys.addaudithook``, records each
tracked file it opens, and fails on one the trigger gate would not demand.

Chosen over running every gate under the audit hook inside the trigger gate
itself: that needs all ~125 gates to execute (some take 30-120 s or call
cargo / go / git blame), it only sees the branches the current tree takes,
and its result changes with the environment. A static declaration is checked
in about two seconds on every commit; this test keeps it honest, and
scripts-tests.yml runs it on every pull request with no paths: filter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_trigger_coverage as tc  # noqa: E402

# Runs the script as ``python SCRIPT ARGS`` would, and writes every path it
# opened for reading and every module file it loaded to argv[1] as JSON.
_WRAPPER = textwrap.dedent(
    """
    import json, os, runpy, sys

    out_path, script, *args = sys.argv[1:]
    opened = []

    def hook(event, payload):
        if event != "open" or not payload or isinstance(payload[0], int):
            return
        mode = payload[1] if len(payload) > 1 else "r"
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            return
        path = os.fsdecode(payload[0])
        opened.append(os.path.abspath(path))

    sys.argv = [script, *args]
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    sys.dont_write_bytecode = True
    sys.addaudithook(hook)
    code = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    modules = [
        os.path.abspath(m.__file__)
        for m in list(sys.modules.values())
        if getattr(m, "__file__", None)
    ]
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"code": code, "opened": opened, "modules": modules}, fh)
    sys.exit(code)
    """
)


def opened_tracked_files(
    script_rel: str, args: list[str], root: Path, tracked: set[str], tmp_path: Path
) -> tuple[int, set[str]]:
    """Tracked files the script opened for reading, minus imported modules."""
    out = tmp_path / "audit.json"
    wrapper = tmp_path / "audit_wrapper.py"
    wrapper.write_text(_WRAPPER, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(wrapper), str(out), str(root / script_rel), *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    modules = {os.path.normcase(path) for path in data["modules"]}
    resolved_root = root.resolve()
    found: set[str] = set()
    for raw in data["opened"]:
        if os.path.normcase(raw) in modules:
            continue
        try:
            rel = Path(raw).resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        if rel in tracked:
            found.add(rel)
    found.discard(script_rel)
    assert data["code"] == proc.returncode
    return proc.returncode, found


def undeclared_reads(
    script_rel: str, args: list[str], tracked: set[str], tmp_path: Path
) -> list[str]:
    code, opened = opened_tracked_files(script_rel, args, tc.REPO_ROOT, tracked, tmp_path)
    assert code == 0, f"{script_rel} must pass on this tree to be audited (exit {code})"
    return sorted(opened - tc.gate_script_inputs(script_rel, tracked))


def _scripts_declaring_inputs() -> list[str]:
    scripts = []
    for path in sorted((REPO_ROOT / "scripts").glob("*.py")):
        if tc._declares_inputs(path.read_text(encoding="utf-8", errors="replace")):
            scripts.append(f"scripts/{path.name}")
    return scripts


def _hook_args(script_rel: str) -> list[str]:
    """The arguments the pre-commit hook passes, so the audited run is the
    run pre-commit makes."""
    for hook in tc._precommit_local_hooks():
        entry = str(hook.get("entry", ""))
        if script_rel in entry.split():
            tail = entry.split(script_rel, 1)[1].split()
            return [*tail, *[str(arg) for arg in hook.get("args") or []]]
    return []


DECLARED = _scripts_declaring_inputs()


def test_some_gates_declare_inputs() -> None:
    """Anti-vacuity: the parametrized audit below must have something to run."""
    assert len(DECLARED) >= 5, DECLARED


@pytest.mark.parametrize("script_rel", DECLARED)
def test_declared_gate_opens_nothing_its_trigger_would_miss(script_rel, tmp_path) -> None:
    tracked = tc.tracked_files()
    missing = undeclared_reads(script_rel, _hook_args(script_rel), tracked, tmp_path)
    assert missing == [], (
        f"{script_rel} opened tracked files that neither its INPUTS nor its "
        f"literal paths name; add them to INPUTS: {missing}"
    )


def test_audit_reports_a_read_the_declaration_misses(tmp_path, monkeypatch) -> None:
    """The audit itself: an undeclared read is found, a declared one is not."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "data/declared.json").write_text("{}", encoding="utf-8")
    (repo / "data/hidden.json").write_text("{}", encoding="utf-8")
    (repo / "scripts/check_fake.py").write_text(
        "import pathlib\n"
        "INPUTS = ('data/declared.json',)\n"
        "ROOT = pathlib.Path(__file__).resolve().parent.parent\n"
        "for name in ('declared', 'hidden'):\n"
        "    (ROOT / 'data' / (name + '.json')).read_text()\n",
        encoding="utf-8",
    )
    tracked = {"scripts/check_fake.py", "data/declared.json", "data/hidden.json"}
    monkeypatch.setattr(tc, "REPO_ROOT", repo)
    work = tmp_path / "work"
    work.mkdir()

    assert undeclared_reads("scripts/check_fake.py", [], tracked, work) == [
        "data/hidden.json"
    ]
