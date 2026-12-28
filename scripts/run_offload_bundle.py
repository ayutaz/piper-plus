#!/usr/bin/env python3
"""Run a bundle of GitHub Actions jobs in one CircleCI job.

A same-repository pull request to dev runs several short Linux Actions jobs
in one CircleCI job (docs/ci/circleci-pilot.md, "PR offload"). The jobs are
the .circleci/offload.toml entries whose ``circleci_job`` is the one named
and that have a ``job`` (the job id in the workflow) and, for a matrix job, a
``matrix`` (the leg's values). Each job's steps run with
scripts/run_workflow_job_steps.py, read from the workflow at run time::

    python scripts/run_offload_bundle.py --map .circleci/offload.toml \\
        --circleci-job bundle-python --base-sha <dev> --pr-head-sha <head> \\
        --out-dir /tmp/run-steps [--cpus N] [--clean-tmp /tmp] [--select-only] [--all]

Which jobs run: the ones Actions starts on this pull request with the offload
off (``vars.CIRCLECI_PR_OFFLOAD == 'false'``), found with
scripts/ci_job_matrix.py ``expand()`` on the pull request's files (the head's
changes since its fork point from dev, ``git diff --no-renames``, the files
dorny/paths-filter reads): the workflow's ``paths``, the dorny/paths-filter
outputs and the job's ``if:``. ``expand()`` reads every need as succeeded,
so a job whose ``if:`` uses ``failure()`` / ``always()`` / ``cancelled()`` is
also selected when its workflow starts and the bundle runs one of its
ancestors; its ``if:`` is then decided with the real results. A change under
``.circleci/`` or to the
runners (this file, run_workflow_job_steps.py, ci_job_matrix.py) selects every
entry, and so does ``--all``; a paths filter then reads as matched, so a
selected job is not skipped by its own ``if:``.

How they run, the way Actions runs them:

* one after another in the same workspace and ``--out-dir`` (an artifact one
  job uploads is there for a later job's download-artifact), in ``needs``
  order within a workflow, else in the map's order;
* ``needs.<id>`` of a job: ``result`` and ``outputs`` of a job this bundle
  ran (a matrix job: failure when a leg failed, success when a leg
  succeeded, else skipped; the outputs of the last leg that ran), ``skipped``
  for a bundle job that is not selected, the dorny/paths-filter outputs for a
  paths-filter job that is not in the bundle, and ``success`` without outputs
  for any other job (one that stays on Actions);
* ``vars.CIRCLECI_PR_OFFLOAD`` reads ``'false'`` (the Actions decision with
  the offload off);
* the job's ``if:`` gets ``success()`` when it uses no status function;
  ``success()`` is true when every need succeeded, ``failure()`` when a need
  or an ancestor failed, ``always()`` is true, ``cancelled()`` false. A job
  whose ``if:`` is false is skipped; the bundle still fails when a job failed.

Every Actions job starts on a fresh runner. Before the second and every
later job, ``git checkout -- .`` puts back the tracked files and ``git clean
-ffdqx`` removes the untracked and the ignored ones (an earlier job's CMake
build tree, ``.venv``), except ``KEEP_IGNORED``: the build caches CircleCI's
restore_cache put in the workspace and save_cache keeps (``src/rust/target``).
Before every job RUNNER_TEMP (``<out-dir>/tmp``) is emptied except
``KEEP_TEMP``, the entries save_cache keeps (``ort-cache``). With
``--clean-tmp DIR`` (``/tmp`` on CircleCI), what a job made in DIR is removed
after it (``/tmp/parity``); what was there before the bundle started stays.
``--out-dir`` is never removed.

``--select-only`` prints the selected and the not selected entries with the
reason and runs nothing. Exit status: 2 for a bad map or workflow name; with
``--select-only`` 3 when nothing is selected, else 0; otherwise 1 when a job
failed, else 0.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_workflow_job_steps as runner  # noqa: E402


# The ci_job_matrix module the step runner patched (status functions,
# hashFiles), so both read expressions the same way.
m = runner.m

OFF_VARS = {"CIRCLECI_PR_OFFLOAD": "false"}
# Ignored workspace paths a later job keeps: the CircleCI build caches the
# bundle jobs of .circleci/pr-offload.yml restore and save there.
KEEP_IGNORED: tuple[str, ...] = ("src/rust/target",)
# RUNNER_TEMP entries a later job keeps: the bundle jobs' save_cache paths
# under /tmp/run-steps/tmp (ort-cache's RUNNER_TEMP/ort-cache; the OpenJTalk
# build under go-ci.yml's key that runtime-parity-deep's dump-go and
# dump-csharp restore, RUNNER_TEMP/openjtalk; .github/actions/nltk-data's
# RUNNER_TEMP/nltk_data). A restored entry is an Actions cache hit there
# (run_workflow_job_steps.act_cache), as on Actions.
KEEP_TEMP: tuple[str, ...] = ("ort-cache", "openjtalk", "nltk_data")
EVENT = "pull_request"
# A change to these runs every entry: they decide how every job runs.
OWN_FILES = frozenset(
    {
        "scripts/run_workflow_job_steps.py",
        "scripts/ci_job_matrix.py",
        "scripts/run_offload_bundle.py",
    }
)
_STATUS_FUNCS = re.compile(r"\b(success|failure|always|cancelled)\s*\(", re.I)
_NOT_SUCCESS_FUNCS = re.compile(r"\b(failure|always|cancelled)\s*\(", re.I)


class BundleError(Exception):
    """A map entry or workflow that cannot be found (exit 2)."""


@dataclass
class Entry:
    circleci_job: str
    workflow: str  # the workflow's `name:`
    gha_job: str  # the job's display name in a pull request run
    job: str  # the job id
    matrix: dict[str, str]
    path: Path  # the workflow file
    doc: dict

    @property
    def label(self) -> str:
        leg = ", ".join(f"{k}={v}" for k, v in self.matrix.items())
        return f"{self.workflow} / {self.gha_job}" + (f" [{leg}]" if leg else "")


@dataclass
class Choice:
    entry: Entry
    selected: bool
    reason: str


# ---------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------


def find_workflow(workflows: Path, name: str) -> Path:
    """The workflow file whose ``name:`` is ``name``."""
    found = []
    for path in sorted(workflows.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("name") == name:
            found.append(path)
    if len(found) != 1:
        raise BundleError(
            f"workflow {name!r}: {len(found)} files in {workflows} have that name"
            + (f" ({', '.join(p.name for p in found)})" if found else "")
        )
    return found[0]


def load_entries(map_path: Path, circleci_job: str, workspace: Path) -> list[Entry]:
    """The map's entries of ``circleci_job`` that have a ``job``, in order."""
    raw = tomllib.loads(map_path.read_text(encoding="utf-8")).get("job") or []
    workflows = workspace / ".github" / "workflows"
    docs: dict[str, tuple[Path, dict]] = {}
    entries = []
    for item in raw:
        if item.get("circleci_job") != circleci_job or "job" not in item:
            continue
        name = str(item["workflow"])
        if name not in docs:
            path = find_workflow(workflows, name)
            docs[name] = (path, yaml.safe_load(path.read_text(encoding="utf-8")))
        path, doc = docs[name]
        job = str(item["job"])
        if job not in (doc.get("jobs") or {}):
            raise BundleError(f"{path.name} has no job {job!r}")
        entries.append(
            Entry(
                circleci_job,
                name,
                str(item["gha_job"]),
                job,
                {
                    str(k): runner._shown(v)
                    for k, v in (item.get("matrix") or {}).items()
                },
                path,
                doc,
            )
        )
    if not entries:
        raise BundleError(f"{map_path} has no entry with job for {circleci_job!r}")
    return entries


# ---------------------------------------------------------------------------
# Choosing the jobs
# ---------------------------------------------------------------------------


def everything_reason(files: list[str], all_: bool = False) -> str | None:
    """Why every entry runs, or None."""
    if all_:
        return "--all"
    own = sorted(f for f in files if f.startswith(".circleci/") or f in OWN_FILES)
    if own:
        return f"the pull request changes .circleci/ or the bundle runner ({', '.join(own[:3])})"
    return None


def select(
    entries: list[Entry], files: list[str], workflows: Path, all_: bool = False
) -> list[Choice]:
    """Each entry, selected when Actions would start that job on a pull
    request changing ``files`` with the offload off."""
    everything = everything_reason(files, all_)
    if everything:
        return [Choice(e, True, everything) for e in entries]
    runner._STATE.__init__()
    jobs, _ = m.expand(EVENT, workflows, files, dict(OFF_VARS))
    started = {(j.workflow, j.name) for j in jobs}
    out = []
    for e in entries:
        if (e.path.name, e.gha_job) in started:
            out.append(Choice(e, True, "Actions starts it on this pull request"))
        elif not m.starts_on(e.doc, EVENT):
            out.append(
                Choice(e, False, f"{e.path.name} does not run on a pull request to dev")
            )
        elif not m.path_filter_passes(m._triggers(e.doc)[EVENT], files):
            out.append(
                Choice(
                    e, False, f"the pull request changes none of {e.path.name}'s paths"
                )
            )
        else:
            out.append(
                Choice(
                    e,
                    False,
                    f"{e.path.name} starts, but Actions leaves this job out "
                    "(a paths-filter output, the job's if: or its matrix)",
                )
            )
    _select_failure_paths(out, files)
    return out


def _select_failure_paths(choices: list[Choice], files: list[str]) -> None:
    """``expand()`` reads every need as succeeded, so it leaves out a job
    whose ``if:`` runs it after a need failed or was skipped (``failure()``,
    ``always()``, ``!cancelled() && needs.x.result == 'skipped'``). Select
    such a job of a started workflow when this bundle runs one of its
    ancestors: the job's ``if:`` is then decided with the real results."""
    changed = True
    while changed:
        changed = False
        ran = {(c.entry.path, c.entry.job) for c in choices if c.selected}
        for c in choices:
            e = c.entry
            cond = str(e.doc["jobs"][e.job].get("if") or "")
            if c.selected or not _NOT_SUCCESS_FUNCS.search(cond):
                continue
            if not m.path_filter_passes(m._triggers(e.doc).get(EVENT) or {}, files):
                continue
            hit = sorted(a for a in _ancestors(e.doc, e.job) if (e.path, a) in ran)
            if hit:
                c.selected = True
                c.reason = (
                    f"its if: reads how {', '.join(hit)} ended, which this bundle runs"
                )
                changed = True


def _needs(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else [str(n) for n in needs]


def _ancestors(doc: dict, job_id: str) -> set[str]:
    out: set[str] = set()
    todo = _needs(doc["jobs"][job_id])
    while todo:
        need = todo.pop()
        if need in out:
            continue
        out.add(need)
        todo += _needs((doc.get("jobs") or {}).get(need) or {})
    return out


def order(entries: list[Entry]) -> list[Entry]:
    """``entries`` in ``needs`` order within each workflow, otherwise in the
    given order (a stable topological sort)."""
    pending = list(entries)
    done: list[Entry] = []
    while pending:
        for e in pending:
            deps = set(_needs(e.doc["jobs"][e.job]))
            if not any(o.path == e.path and o.job in deps for o in pending):
                done.append(e)
                pending.remove(e)
                break
        else:
            raise BundleError(
                "a needs cycle among " + ", ".join(e.label for e in pending)
            )
    return done


# ---------------------------------------------------------------------------
# needs and the job's if:
# ---------------------------------------------------------------------------

Legs = dict[str, list[tuple[str, dict]]]  # job id -> (result, outputs) per leg


def aggregate(legs: list[tuple[str, dict]]) -> str:
    results = [r for r, _ in legs]
    if "failure" in results:
        return "failure"
    if "success" in results:
        return "success"
    return "skipped"


def needs_context(
    doc: dict, job_id: str, results: Legs, unselected: set[str], files: list[str] | None
) -> dict[str, dict]:
    """``needs`` of ``job_id``: see the module docstring. ``files=None``
    matches every paths filter."""
    out: dict[str, dict] = {}
    for need in _needs(doc["jobs"][job_id]):
        legs = results.get(need)
        if legs:
            ran = [o for r, o in legs if r != "skipped"]
            out[need] = {"result": aggregate(legs), "outputs": ran[-1] if ran else {}}
        elif need in unselected:
            out[need] = {"result": "skipped", "outputs": {}}
        else:
            job = (doc.get("jobs") or {}).get(need) or {}
            outputs = m._paths_filter_outputs(job, files, EVENT)
            out[need] = {"result": "success", "outputs": outputs or {}}
    return out


def _ancestor_failed(doc: dict, job_id: str, results: Legs, seen: set[str]) -> bool:
    for need in _needs(doc["jobs"][job_id]):
        if need in seen:
            continue
        seen.add(need)
        legs = results.get(need)
        if legs and aggregate(legs) == "failure":
            return True
        if need in doc["jobs"] and _ancestor_failed(doc, need, results, seen):
            return True
    return False


def job_runs(doc: dict, job_id: str, needs: dict[str, dict], results: Legs) -> bool:
    """The job's ``if:`` with the job-level status functions."""
    ok = all(v["result"] == "success" for v in needs.values())
    failed = any(v["result"] == "failure" for v in needs.values()) or _ancestor_failed(
        doc, job_id, results, set()
    )
    cond = doc["jobs"][job_id].get("if")
    if cond is None:
        return ok
    if isinstance(cond, bool):
        return cond and ok
    text = str(cond).strip()
    whole = m._EXPR.fullmatch(text)
    expr = whole.group(1) if whole else text
    status = {"success": ok, "failure": failed, "always": True, "cancelled": False}
    ctx = {**m._context(EVENT, {}, vars=dict(OFF_VARS)), "needs": needs}
    saved = m._call

    def call(name: str, args: list) -> Any:
        if name.lower() in status:
            return status[name.lower()]
        return saved(name, args)

    m._call = call
    try:
        value = m._truthy(m._Parser(expr, ctx).parse())
    finally:
        m._call = saved
    if not _STATUS_FUNCS.search(expr):
        value = value and ok
    return value


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def clean_checkout(workspace: Path, out_dir: Path) -> None:
    """Undo an earlier job: tracked files back, untracked and ignored files
    gone; ``KEEP_IGNORED`` and ``out_dir`` stay (see the module docstring)."""
    subprocess.run(["git", "checkout", "--", "."], cwd=workspace, check=True)
    cmd = ["git", "clean", "-ffdqx"]
    for keep in KEEP_IGNORED:
        cmd += ["-e", f"/{keep.strip('/')}/"]
    try:
        rel = out_dir.resolve().relative_to(workspace.resolve())
    except ValueError:
        # out_dir is outside the workspace (/tmp/run-steps on CircleCI):
        # git clean does not reach it, so nothing needs excluding.
        rel = None
    if rel is not None:
        cmd += ["-e", f"/{rel.as_posix()}/"]
    subprocess.run(cmd, cwd=workspace, check=True)


def _remove(path: Path) -> None:
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    except OSError as exc:
        print(f"warning: cannot remove {path}: {exc}")


def fresh_temp(temp: Path) -> None:
    """RUNNER_TEMP as a new runner has it, but for ``KEEP_TEMP``."""
    temp.mkdir(parents=True, exist_ok=True)
    for child in temp.iterdir():
        if child.name not in KEEP_TEMP:
            _remove(child)


def clean_tmp(root: Path, before: set[str]) -> None:
    """Remove what a job made directly under ``root``."""
    for child in root.iterdir():
        if child.name not in before:
            _remove(child)


def _outputs(run: runner.Run, e: Entry, doc: dict, job_id: str, inputs: dict) -> dict:
    """``needs.<job>.outputs`` after the job ran; for a reusable-workflow
    call, the callee's ``workflow_call`` outputs."""
    inner = runner.job_outputs(run, doc["jobs"][job_id], inputs)
    if "uses" not in e.doc["jobs"][e.job]:
        return inner
    specs = (m._triggers(doc).get("workflow_call") or {}).get("outputs") or {}
    ctx = runner.context(run, inputs)
    ctx["jobs"] = {job_id: {"outputs": inner, "result": "success"}}
    return {
        name: runner._shown(runner.render((spec or {}).get("value", ""), ctx))
        for name, spec in specs.items()
    }


def run_bundle(
    run: runner.Run,
    choices: list[Choice],
    filter_files: list[str] | None,
    out_dir: Path,
    clean_tmp_dir: Path | None = None,
) -> dict[int, tuple[str, str]]:
    """Run the selected entries; ``{id(entry): (result, note)}``."""
    tmp_before = {c.name for c in clean_tmp_dir.iterdir()} if clean_tmp_dir else set()
    selected = [c.entry for c in choices if c.selected]
    ran_jobs = {(e.path, e.job) for e in selected}
    unselected: dict[Path, set[str]] = {}
    for c in choices:
        if not c.selected and (c.entry.path, c.entry.job) not in ran_jobs:
            unselected.setdefault(c.entry.path, set()).add(c.entry.job)
    rows: dict[int, tuple[str, str]] = {}
    results: dict[Path, Legs] = {}
    ordered = order(selected)
    ran_one = False
    try:
        for i, e in enumerate(ordered, 1):
            tag = f"[{i}/{len(ordered)}] {e.label}"
            legs = results.setdefault(e.path, {})
            needs = needs_context(
                e.doc, e.job, legs, unselected.get(e.path, set()), filter_files
            )
            try:
                runs = job_runs(e.doc, e.job, needs, legs)
            except (m.ExprError, TypeError, ValueError) as exc:
                print(f"\n::error::{tag}: the job's if: cannot be read ({exc})")
                legs.setdefault(e.job, []).append(("failure", {}))
                rows[id(e)] = ("failure", f"if: not readable ({exc})")
                continue
            if not runs:
                shown = {k: v["result"] for k, v in needs.items()}
                note = f"if: false (needs: {shown})" if needs else "if: false"
                print(f"\n--- {tag}: skipped, {note}")
                legs.setdefault(e.job, []).append(("skipped", {}))
                rows[id(e)] = ("skipped", note)
                continue
            if ran_one:
                clean_checkout(run.workspace, out_dir)
                if clean_tmp_dir:
                    clean_tmp(clean_tmp_dir, tmp_before)
            fresh_temp(run.temp)
            ran_one = True
            bar = "=" * 78
            print(f"\n{bar}\n>>> {tag}  ({e.path.name}: {e.job})\n{bar}", flush=True)
            runner._NEEDS.clear()
            runner._NEEDS.update(needs)
            runner._VARS.clear()
            runner._VARS.update(OFF_VARS)
            outputs: dict = {}
            try:
                doc, job_id, inputs, matrix = runner.resolve_job(
                    run, e.doc, e.job, e.matrix
                )
                rc = runner.run_job(run, doc, job_id, inputs, matrix)
                outputs = _outputs(run, e, doc, job_id, inputs)
            except (
                OSError,
                ValueError,
                KeyError,
                m.ExprError,
                subprocess.CalledProcessError,
            ) as exc:
                print(f"::error::{tag}: {exc}")
                rc = 1
            result = "success" if rc == 0 else "failure"
            legs.setdefault(e.job, []).append((result, outputs))
            rows[id(e)] = (result, "")
            print(f"\n<<< {tag}: {result}\n{bar}", flush=True)
    finally:
        runner._NEEDS.clear()
        runner._VARS.clear()
    return rows


def _table(choices: list[Choice], rows: dict[int, tuple[str, str]]) -> None:
    print("\n| workflow | job | result | note |\n|---|---|---|---|")
    for c in choices:
        e = c.entry
        result, note = rows.get(id(e), ("not selected", c.reason))
        job = e.gha_job
        print(f"| {e.workflow} | {job} | {result} | {note} |")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--map", type=Path, required=True, help=".circleci/offload.toml")
    p.add_argument("--circleci-job", required=True, help="the bundle's CircleCI job")
    p.add_argument("--base-sha", required=True, help="the dev the head is merged with")
    p.add_argument(
        "--pr-head-sha", required=True, help="the pull request head before the merge"
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="artifacts, JUnit test results, the step summary and RUNNER_TEMP (tmp/)",
    )
    p.add_argument(
        "--cpus",
        type=int,
        help="the resource class's vCPUs: an nproc that prints it goes first on the PATH",
    )
    p.add_argument(
        "--select-only",
        action="store_true",
        help="print which entries run and why; run nothing",
    )
    p.add_argument(
        "--clean-tmp",
        type=Path,
        help="a directory (/tmp) where what a job made is removed before the next job",
    )
    p.add_argument("--all", action="store_true", help="select every entry")
    args = p.parse_args(argv)
    workspace = Path.cwd()
    out = args.out_dir.resolve()
    run = runner.Run(
        workspace,
        out / "tmp",
        out / "artifacts",
        out / "artifacts" / "step-summary.md",
        "",
        args.base_sha,
        args.pr_head_sha,
        EVENT,
        args.cpus,
    )
    try:
        entries = load_entries(args.map, args.circleci_job, workspace)
        files = runner._pr_changed_files(run)
    except (BundleError, OSError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(files)} file(s) changed by the pull request")
    everything = everything_reason(files, args.all)
    choices = select(entries, files, workspace / ".github" / "workflows", args.all)
    picked = [c for c in choices if c.selected]
    for c in choices:
        state = "selected    " if c.selected else "not selected"
        print(f"{state}  {c.entry.label}: {c.reason}")
    if args.select_only:
        print(f"{len(picked)} of {len(choices)} selected")
        return 0 if picked else 3
    if not picked:
        print("Nothing to run: Actions starts none of these jobs on this pull request.")
        _table(choices, {})
        return 0
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    (out / "test-results").mkdir(parents=True, exist_ok=True)
    run.temp.mkdir(parents=True, exist_ok=True)
    run.summary.touch()
    run.sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True
    ).strip()
    rows = run_bundle(
        run,
        choices,
        None if everything else files,
        out,
        args.clean_tmp.resolve() if args.clean_tmp else None,
    )
    _table(choices, rows)
    failed = [
        c.entry.label for c in choices if rows.get(id(c.entry), ("",))[0] == "failure"
    ]
    if failed:
        print(f"\n{len(failed)} job(s) failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
