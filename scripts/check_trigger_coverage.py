#!/usr/bin/env python3
"""A gate only guards what its trigger lets it see.

GitHub skips a workflow entirely when nothing in its ``on.*.paths`` list
changed, and pre-commit skips a hook when nothing matches its ``files:``
regex. So a job that asserts "file X exists" or "file X is in sync" never runs
on a PR that touches only X -- the one change it was written to catch.

This was not hypothetical:

* ``timing-parity.yml`` declared "If you remove a parity test, this workflow
  fails -- that is intentional", yet none of the six parity tests its
  ``per-runtime-presence`` job checks were in ``paths:``. Deleting one skipped
  the workflow.
* The ``reverse-map-parity`` pre-commit hook read
  ``src/rust/piper-cli/src/main.rs`` but did not list it, so a CLI-only change
  never ran the hook.
* ``docs/spec/loanword-mirrors.toml`` -- the declaration of WHICH mirrors the
  ZH-EN gate compares -- appears in no workflow trigger and in no hook's
  ``files:``. Deleting a ``[[groups]]`` entry shrinks coverage silently, and
  the gate that would notice does not run.

What counts as "guarding" is narrow on purpose. For a workflow it is a path
named on a line that ASSERTS something (``diff``, ``cmp``, ``test -f``, the
``check`` helper presence jobs use, ``--check``, ``::error``) plus any
``scripts/{check,test,verify}_*.py`` the workflow invokes -- a checker has to
re-run when the checker itself changes. Merely reading a file, for a cache key
or as build input, does not count; requiring a trigger entry for every read
produced ~85 findings, and a gate needing 85 exemptions is a gate nobody
maintains. For a pre-commit hook the referenced set is the paths its script
names, which for a sync gate IS the list it compares.

Residual over-reporting (a doc link, a transitive import) is what ``ALLOWLIST``
is for -- every entry carries a reason, so an exemption is a decision someone
wrote down rather than an oversight.

One class gets no exemption at all: a ``docs/spec/*-mirrors.toml`` file must be
in the trigger of the gate that reads it. It is the list of things to compare,
so editing it is exactly when the comparison must re-run.

Exit codes: 0 = every trigger covers what it guards, 1 = at least one gap.
"""

from __future__ import annotations

import fnmatch
import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency is in project dev extras
    raise SystemExit("PyYAML is required by check_trigger_coverage.py") from exc

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_DIR = REPO_ROOT / ".github/workflows"
PRECOMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"

# Paths that look repo-relative and carry a file extension.
PATH_RE = re.compile(
    r"(?<![\w./-])"
    r"((?:src|scripts|docs|tests|test|cmake|android|Sources|data|tools|docker)"
    r"/[\w./-]+\.\w{1,6})"
)

# A mirror declaration is the list of files a gate compares. Editing it changes
# the gate's coverage, so it must always re-run. No allowlist entry may exempt
# one of these.
MIRROR_DECLARATION_RE = re.compile(r"^docs/spec/[\w-]+-mirrors\.toml$")

# (trigger, referenced path) pairs that are deliberately NOT wired up.
# Key: workflow filename or "precommit:<hook-id>". Value: {path: reason}.
ALLOWLIST: dict[str, dict[str, str]] = {
    "deploy-huggingface.yml": {
        "scripts/check_ruff_version_sync.py": (
            "same docstring cross-reference as in test-hf-space.yml: "
            "check_hf_space_gradio_sync.py names it to cite a convention "
            "(\"This mirrors the existing ...\"), not to read it"
        ),
        "scripts/check_trigger_coverage.py": (
            "mentioned in the static INPUTS declaration comment; this workflow "
            "does not invoke the trigger-coverage audit"
        ),
        "environments/webui/pyproject.toml": (
            "the pin is verified by test-hf-space.yml on pull requests and "
            "pushes; deploy-huggingface.yml is reserved for deploy inputs"
        ),
    },
    "cli-help-extract.yml": {
        "src/rust/Cargo.toml": (
            "read only to discover the workspace version string; a version bump "
            "already triggers via src/rust/piper-cli/**"
        ),
    },
    "coinstall-smoke.yml": {
        "docs/design/piper-plus-module-rename-v2.md": (
            "prose reference in a comment, not an artifact the job checks"
        ),
    },
    "python-tests.yml": {
        "docs/spec/test-flake-retry-contract.toml": (
            "read by the retry wrapper for its own settings; the contract has "
            "its own gate (test-flake-retry-contract) which does list it"
        ),
    },
    "release-shared-lib.yml": {
        "docs/reference/ios-shared-lib.md": "documentation link only",
        "scripts/generate_model_card.py": (
            "invoked only on tag releases, where the workflow runs regardless "
            "of paths (push tags has no paths filter)"
        ),
    },
    "test-hf-space.yml": {
        "scripts/check_ruff_version_sync.py": (
            "cross-reference in check_hf_space_gradio_sync.py's docstring "
            "(\"This mirrors the existing ... convention\"), not an input it reads"
        ),
        "scripts/check_trigger_coverage.py": (
            "mentioned in the static INPUTS declaration comment; this workflow "
            "does not invoke the trigger-coverage audit"
        ),
        "src/python/piper_train/vits/utils.py": (
            "transitive import of infer_onnx.py, which is listed"
        ),
        "src/python/piper_train/vits/wavfile.py": (
            "transitive import of infer_onnx.py, which is listed"
        ),
        "test/models/multilingual-test-medium.onnx.json": (
            "test asset used for a smoke run; regenerating it is gated by "
            "model-sha256-manifest instead"
        ),
    },
    "consumer-contracts.yml": {
        "scripts/check_trigger_coverage.py": (
            "mentioned in the static INPUTS declaration comment; this workflow "
            "does not invoke the trigger-coverage audit"
        ),
    },
    "integration-tests-issue-426.yml": {
        "src/python/tests/test_infer_onnx_speaker_embedding_integration.py": (
            "run by python-tests.yml, which covers src/python/** already"
        ),
    },
    "precommit:no-legacy-piper-imports": {
        "scripts/check_secret_path_reference.py": (
            "named only in prose (a comment explaining the allowlist "
            "convention this gate borrowed); that gate has its own hook"
        ),
    },
    "precommit:speaker-encoder-contract": {
        "docs/reference/speaker-encoder-contract.md": "documentation link only",
    },
}


# This gate cannot analyse itself with its own heuristic. Every path in
# ALLOWLIST is a string literal in this file, so "paths the script names"
# treats them as files it inspects -- including the *-mirrors.toml entries,
# which the not-exemptible rule then flags. They are configuration data, not
# inputs whose content is compared.
#
# The hook is not left unguarded by the exclusion: its `files:` regex lists
# this script, so editing the gate re-runs the gate.
# Scripts that name repo paths as DATA rather than reading them as inputs.
# Resolving their "inputs" would demand that every workflow invoking them list
# everything they enumerate.
#
#   check_trigger_coverage.py   -- audits every workflow and hook, so it names
#                                  all of them
#   test_sync_gates_meta.py     -- a meta-test over the other sync gates: it
#                                  names 7 `scripts/check_*.py` and their
#                                  contract TOMLs in order to mutate each one
#                                  and assert the gate notices. Measured: not
#                                  exempting it produced 41 of 54 findings
#                                  (21 on zh-en-loanword-sync.yml, 20 on
#                                  pua-consistency.yml), all of them demands
#                                  that those workflows trigger on contracts
#                                  they have nothing to do with.
SELF_ANALYSIS_EXEMPT_SCRIPTS = {
    "scripts/check_trigger_coverage.py",
    "scripts/test_sync_gates_meta.py",
}


def tracked_files() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return set(out.stdout.split())


def glob_covers(path: str, globs: list[str]) -> bool:
    for pattern in globs:
        if fnmatch.fnmatch(path, pattern):
            return True
        if pattern.endswith("/**") and path.startswith(pattern[:-3] + "/"):
            return True
        if "**" in pattern:
            regex = re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
            if re.fullmatch(regex, path):
                return True
    return False


def workflow_path_filters(text: str) -> list[list[str]] | None:
    """One glob list per `paths:` block, NOT their union.

    Each block belongs to a different event (`pull_request`, `push`, ...) and
    every one of them must cover what the workflow guards. Taking the union
    hides the asymmetric case: a path listed under `push` but missing from
    `pull_request` means the guard does not run at review time, which is when
    it matters. Measured -- removing one parity test path from only the
    `pull_request` block left a union-based check green.

    Returns None when no event filters by path (the workflow always runs).
    A `paths-ignore` list also means "runs unless excluded", so it is treated
    as unfiltered rather than being inverted.
    """
    try:
        document = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"workflow YAML is malformed: {exc}") from exc
    trigger = document.get("on", document.get(True))
    if not isinstance(trigger, dict):
        return None

    filters: list[list[str]] = []
    for event in ("pull_request", "push"):
        if event not in trigger:
            continue
        spec = trigger[event]
        if spec is None:
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"{event} trigger must be a mapping")
        if "paths-ignore" in spec:
            continue
        paths = spec.get("paths")
        if paths is None:
            continue
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError(f"{event}.paths must be a list of strings")
        filters.append([str(path) for path in paths])
    return filters or None


def _resolve_root_path(node: ast.AST) -> list[str] | None:
    """Resolve ``ROOT / "src" / "file.py"`` into repo-relative parts."""
    if isinstance(node, ast.Name) and node.id in {"ROOT", "REPO_ROOT"}:
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _resolve_root_path(node.left)
        if left is None or not isinstance(node.right, ast.Constant):
            return None
        if not isinstance(node.right.value, str):
            return None
        return [*left, *Path(node.right.value).parts]
    return None


def _ast_root_paths(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    paths: set[str] = set()
    for node in ast.walk(tree):
        parts = _resolve_root_path(node)
        if parts:
            paths.add(Path(*parts).as_posix())
    return paths


def _declared_inputs(source: str) -> set[str] | None:
    """Read a literal ``INPUTS`` list/tuple without executing the script."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        value: ast.AST | None = None
        if isinstance(node, ast.Assign) and any(
            isinstance(item, ast.Name) and item.id == "INPUTS"
            for item in node.targets
        ):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "INPUTS":
                value = node.value
        if value is None or not isinstance(value, (ast.List, ast.Tuple)):
            continue
        try:
            items = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError):
            return None
        if isinstance(items, (list, tuple)) and all(
            isinstance(item, str) for item in items
        ):
            return set(items)
        return None
    return None


def _mirror_group_inputs(paths: set[str], tracked: set[str]) -> set[str]:
    """Expand canonical/mirror paths declared by tracked mirror TOMLs."""
    expanded: set[str] = set()
    for rel in paths:
        if not MIRROR_DECLARATION_RE.match(rel):
            continue
        path = REPO_ROOT / rel
        try:
            document = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        groups = document.get("groups", [])
        if not isinstance(groups, list):
            continue
        for group in groups:
            if not isinstance(group, dict):
                continue
            candidates = [group.get("canonical"), *group.get("mirrors", [])]
            expanded.update(
                candidate for candidate in candidates if isinstance(candidate, str)
            )
    return {path for path in expanded if path in tracked}


# A workflow line that ASSERTS something about a file, as opposed to merely
# reading it. Only these count as "guarding".
#
# The distinction matters: a job that `cat`s a lockfile for a cache key does
# not guard it, and demanding a trigger entry for every such read would need
# ~85 allowlist entries -- a gate nobody would maintain, so a gate that would
# be bypassed. Narrowing to assertions keeps the finding set small enough that
# each one is a real decision.
ASSERTION_RE = re.compile(
    r"""(?x)
      \bdiff\b                    # diff committed vs regenerated
    | \bcmp\b
    | \btest\s+-[ef]\b           # test -f X
    | \[\s*!?\s*-[ef]\s         # [ -f X ] / [ ! -f X ]
    | ^\s*check\s                 # the `check()` helper used by presence jobs
    | --check\b                   # regenerate-and-compare mode
    | \bsha256sum\b
    | ::error
    """,
    re.MULTILINE,
)

# A gate script the workflow invokes. Editing the checker must re-run it,
# otherwise a broken checker ships in the same PR that broke it.
# The lookbehind keeps ``tests/scripts/test_x.py`` from reading as the root
# ``scripts/test_x.py`` (#813).
GATE_SCRIPT_RE = re.compile(r"(?<![\w./-])(scripts/(?:check|test|verify)_[\w_]+\.py)")


def gate_script_inputs(script_rel: str, tracked: set[str]) -> set[str]:
    """Repo files a gate script reads.

    The pre-commit side has always done this (``check_precommit`` opens the
    entry script and takes every tracked path it names). The workflow side did
    NOT: it only scanned the workflow YAML, so it required the SCRIPT to be in
    ``paths:`` but never its INPUTS. A gate could therefore be given a new file
    to compare and go un-triggered by changes to that file.

    Measured on dev before this was added:

      * ``contract-gates-extended.yml`` invokes
        ``check_audio_format_contract.py``, which names
        ``src/python_run/piper_plus/voice.py``,
        ``src/go/piperplus/synthesize.go`` and
        ``src/csharp/PiperPlus.Core/Inference/PiperSession.cs`` -- none of
        which were in that workflow's (fully explicit, no-glob) paths list.
      * ``dictionary-consistency.yml`` invokes
        ``check_dictionary_consistency.py``, which reads
        ``docs/spec/dictionary-mirrors.toml`` -- a MIRROR DECLARATION, which
        this gate's own rule says may never be exempted.
      * ``test-hf-space.yml`` invokes ``check_hf_space_gradio_sync.py``, which
        gained ``src/python_run/requirements_webui.txt`` as a third pin site.
        That gap was known: CHANGELOG records it as "別途必要" because nothing
        caught it automatically.

    Scripts under SELF_ANALYSIS_EXEMPT_SCRIPTS are skipped for the same reason
    they are on the pre-commit side -- a checker that names paths as DATA
    (this file names every workflow it audits) would otherwise demand them all.
    """
    if script_rel in SELF_ANALYSIS_EXEMPT_SCRIPTS:
        return set()
    script = REPO_ROOT / script_rel
    if not script.is_file():
        return set()
    source = script.read_text(encoding="utf-8", errors="replace")
    paths = {p for p in PATH_RE.findall(source) if p in tracked}
    paths.update(p for p in _ast_root_paths(source) if p in tracked)
    declared = _declared_inputs(source)
    if declared is not None:
        paths.update(p for p in declared if p in tracked)
    paths.update(_mirror_group_inputs(paths, tracked))
    return paths


def referenced_paths(text: str, tracked: set[str]) -> set[str]:
    """Repo files the workflow ASSERTS on, the gate scripts it invokes, and
    the files those scripts read."""
    found: set[str] = set()
    # The captured region starts ON the ``run:`` line, not after it: a gate
    # invoked as a one-liner (``run: python scripts/check_x.py``) puts the
    # script name on that very line. Anchoring after the newline read only
    # ``run: |`` bodies, so every one-liner gate was invisible -- 20 of the
    # workflows here invoke a gate that way.
    for block in re.findall(r"run:([^\n]*\n(?:[ \t]+[^\n]*\n|\n)*)", text):
        for line in block.splitlines():
            if ASSERTION_RE.search(line):
                for candidate in PATH_RE.findall(line):
                    if candidate in tracked:
                        found.add(candidate)
            for candidate in GATE_SCRIPT_RE.findall(line):
                if candidate in tracked:
                    found.add(candidate)
        # Mirror declarations always count, however they are referenced.
        for candidate in PATH_RE.findall(block):
            if candidate in tracked and MIRROR_DECLARATION_RE.match(candidate):
                found.add(candidate)

    # What the invoked gates READ, not just the gates themselves.
    for script_rel in sorted(g for g in found if GATE_SCRIPT_RE.fullmatch(g)):
        found |= gate_script_inputs(script_rel, tracked)
    return found


# A step condition that reads a dorny/paths-filter output of the same job:
# `steps.<filter step id>.outputs.<filter name>`.
STEP_FILTER_OUTPUT_RE = re.compile(r"steps\.([\w-]+)\.outputs\.([\w-]+)")


def _flatten_globs(items: object) -> list[str]:
    """dorny flattens nested lists (``- *shared``); do the same."""
    if isinstance(items, str):
        return [items]
    if isinstance(items, list):
        return [glob for item in items for glob in _flatten_globs(item)]
    return []


def step_filter_failures(
    workflow_name: str, document: dict, tracked: set[str]
) -> list[str]:
    """A step gated on a paths-filter output only guards what that filter sees.

    sync-gates.yml runs five former workflows' gates in one job; on a pull
    request each gate's steps run only when the `filter` step's output for
    that gate is true. The workflow-level ``paths:`` is the union of every
    filter, so the workflow-level check alone would stay green when a
    filter missed a file its own steps compare -- that gate would be skipped
    on exactly the change it guards. Each step whose ``if:`` reads a filter
    output must have its referenced paths covered by the filters it reads.
    A filter name that does not exist is a failure too: the output is then
    empty and the step never runs on a pull request.
    """
    failures: list[str] = []
    jobs = document.get("jobs")
    if not isinstance(jobs, dict):
        return failures
    allowed = ALLOWLIST.get(workflow_name, {})
    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            continue
        steps = [step for step in job.get("steps") or [] if isinstance(step, dict)]
        filters: dict[str, dict[str, list[str]]] = {}
        for step in steps:
            if not str(step.get("uses", "")).startswith("dorny/paths-filter@"):
                continue
            raw = (step.get("with") or {}).get("filters")
            try:
                parsed = yaml.safe_load(raw) if isinstance(raw, str) else raw
            except yaml.YAMLError as exc:
                failures.append(
                    f"{workflow_name}: job {job_id}: paths-filter filters are "
                    f"malformed: {exc}"
                )
                continue
            if step.get("id") and isinstance(parsed, dict):
                filters[str(step["id"])] = {
                    str(name): _flatten_globs(globs) for name, globs in parsed.items()
                }
        if not filters:
            continue
        for step in steps:
            refs = [
                (step_id, name)
                for step_id, name in STEP_FILTER_OUTPUT_RE.findall(str(step.get("if", "")))
                if step_id in filters
            ]
            if not refs or not isinstance(step.get("run"), str):
                continue
            label = step.get("name") or step.get("id") or "<unnamed step>"
            globs: list[str] = []
            for step_id, name in refs:
                if name not in filters[step_id]:
                    failures.append(
                        f"{workflow_name}: step '{label}' reads "
                        f"steps.{step_id}.outputs.{name}, which no filter defines"
                    )
                    continue
                globs.extend(filters[step_id][name])
            names = ", ".join(sorted({name for _, name in refs}))
            body = "".join(f"  {line}\n" for line in step["run"].splitlines())
            for path in sorted(referenced_paths(f"run: |\n{body}", tracked)):
                if glob_covers(path, globs):
                    continue
                note = ""
                if MIRROR_DECLARATION_RE.match(path):
                    note = " [MIRROR DECLARATION -- not exemptible]"
                elif path in allowed:
                    continue
                failures.append(
                    f"{workflow_name}: step '{label}' guards {path} but its "
                    f"paths filter ({names}) fails to match it{note}"
                )
    return failures


def check_workflows(tracked: set[str]) -> list[str]:
    failures: list[str] = []
    for workflow in sorted(WORKFLOW_DIR.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8", errors="replace")
        try:
            document = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            failures.append(f"{workflow.name}: malformed workflow: {exc}")
            continue
        if isinstance(document, dict):
            failures.extend(step_filter_failures(workflow.name, document, tracked))
        try:
            filters = workflow_path_filters(text)
        except ValueError as exc:
            failures.append(f"{workflow.name}: malformed trigger: {exc}")
            continue
        if filters is None:
            continue
        allowed = ALLOWLIST.get(workflow.name, {})
        for path in sorted(referenced_paths(text, tracked)):
            uncovered = sum(1 for globs in filters if not glob_covers(path, globs))
            if uncovered == 0:
                continue
            note = ""
            if MIRROR_DECLARATION_RE.match(path):
                note = " [MIRROR DECLARATION -- not exemptible]"
            elif path in allowed:
                continue
            where = (
                "every paths: filter"
                if uncovered == len(filters)
                else f"{uncovered} of its {len(filters)} paths: filters"
            )
            failures.append(
                f"{workflow.name}: guards {path} but {where} fails to match "
                f"it{note}"
            )
    return failures


def precommit_hooks() -> list[tuple[str, str, str]]:
    """(hook_id, script_relpath, files_regex) for script-backed hooks."""
    text = PRECOMMIT_CONFIG.read_text(encoding="utf-8", errors="replace")
    hooks: list[tuple[str, str, str]] = []
    for block in re.split(r"\n      - id: ", text)[1:]:
        hook_id = block.split("\n", 1)[0].strip()
        entry = re.search(r"entry:\s*(.+)", block)
        files = re.search(r"\n        files:\s*(.+)", block)
        if not entry or not files:
            continue
        script = re.search(r"(?<![\w./-])(scripts/[\w_]+\.py)", entry.group(1))
        if not script:
            continue
        hooks.append((hook_id, script.group(1), files.group(1).strip()))
    return hooks


def check_precommit(tracked: set[str]) -> list[str]:
    failures: list[str] = []
    for hook_id, script_rel, pattern in precommit_hooks():
        if script_rel in SELF_ANALYSIS_EXEMPT_SCRIPTS:
            continue
        script = REPO_ROOT / script_rel
        if not script.is_file():
            failures.append(f"precommit:{hook_id}: entry script missing: {script_rel}")
            continue
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            failures.append(f"precommit:{hook_id}: files: regex does not compile: {exc}")
            continue

        source = script.read_text(encoding="utf-8", errors="replace")
        read_paths = {p for p in PATH_RE.findall(source) if p in tracked}
        allowed = ALLOWLIST.get(f"precommit:{hook_id}", {})
        for path in sorted(read_paths):
            if regex.search(path):
                continue
            if MIRROR_DECLARATION_RE.match(path):
                failures.append(
                    f"precommit:{hook_id}: reads {path} but files: does not "
                    "match it [MIRROR DECLARATION -- not exemptible]"
                )
                continue
            if path in allowed:
                continue
            failures.append(
                f"precommit:{hook_id}: reads {path} but files: does not match it"
            )
    return failures


def check_precommit_entries_avoid_sync() -> list[str]:
    """`uv run` without `--no-sync` or `--frozen` lets a hook rewrite uv.lock.

    pre-commit then reports "files were modified by this hook" and fails the
    run even though the gate itself passed -- which is exactly what happened:
    three of 63 script-backed hooks omitted the flag, and one of them failed
    CI with its own output reading "aligned with all upload steps".
    """
    text = PRECOMMIT_CONFIG.read_text(encoding="utf-8", errors="replace")
    failures: list[str] = []
    for block in re.split(r"\n      - id: ", text)[1:]:
        hook_id = block.split("\n", 1)[0].strip()
        entry = re.search(r"entry:\s*(.+)", block)
        if not entry:
            continue
        command = entry.group(1)
        # --no-sync skips the sync; --frozen refuses to update the lockfile.
        # Either one keeps uv.lock untouched, so both are accepted.
        if "uv run" in command and not any(
            flag in command for flag in ("--no-sync", "--frozen")
        ):
            failures.append(
                f"precommit:{hook_id}: `uv run` without `--no-sync` or "
                "`--frozen` can rewrite uv.lock, which pre-commit reports as "
                '"files were modified by this hook"'
            )
    return failures


def check_allowlist_is_live(tracked: set[str]) -> list[str]:
    """An allowlist entry for a path nobody references any more is dead weight.

    Without this, exemptions accumulate and quietly start covering paths that
    a later edit brought back into scope. The same holds for an entry keyed by
    a workflow that was deleted or merged into another.
    """
    failures: list[str] = []
    for key, entries in sorted(ALLOWLIST.items()):
        if not key.startswith("precommit:") and not (WORKFLOW_DIR / key).is_file():
            failures.append(
                f"ALLOWLIST[{key}] names no such workflow under .github/workflows; "
                "drop the entry"
            )
        for path, reason in sorted(entries.items()):
            if not reason.strip():
                failures.append(f"ALLOWLIST[{key}][{path}] has an empty reason")
            if path not in tracked:
                failures.append(
                    f"ALLOWLIST[{key}][{path}] names a path that is not tracked; "
                    "drop the entry"
                )
    return failures


def main() -> int:
    tracked = tracked_files()
    failures = (
        check_allowlist_is_live(tracked)
        + check_precommit_entries_avoid_sync()
        + check_workflows(tracked)
        + check_precommit(tracked)
    )

    if failures:
        print(
            f"ERROR: {len(failures)} trigger(s) do not cover what they guard:",
            file=sys.stderr,
        )
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(
            "\nAdd the path to the trigger, or add an ALLOWLIST entry with a "
            "reason in scripts/check_trigger_coverage.py.\n"
            "A docs/spec/*-mirrors.toml file can never be allowlisted: it is "
            "the list of files the gate compares, so editing it is exactly "
            "when the gate must re-run.",
            file=sys.stderr,
        )
        return 1

    n_wf = sum(
        1
        for w in WORKFLOW_DIR.glob("*.yml")
        if workflow_path_filters(w.read_text(encoding="utf-8", errors="replace"))
        is not None
    )
    print(
        f"OK: {n_wf} path-filtered workflow(s) and "
        f"{sum(1 for _, script, _ in precommit_hooks() if script not in SELF_ANALYSIS_EXEMPT_SCRIPTS)}"
        " script-backed pre-commit hook(s) cover what they guard"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
