#!/usr/bin/env python3
"""Pure policy helpers for reporting trusted dev/scheduled workflow failures.

This module deliberately has no GitHub client or issue-writing side effect. A
future workflow can use its derived inventory and decision helpers after a
separate review of permissions and event metadata.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


REPOSITORY = "ayutaz/piper-plus"
DEV_REF = "refs/heads/dev"
RERUN_WORKFLOW = "rerun-runner-cancels.yml"
# Dev run events rerun-runner-cancels.yml re-runs (its classify job's ``if:``).
RERUN_EVENTS = frozenset({"push", "schedule"})


@dataclass(frozen=True)
class WorkflowTarget:
    workflow: str
    name: str
    events: tuple[str, ...]


def _on(document: dict[str, Any]) -> dict[str, Any]:
    value = document.get("on", document.get(True, {}))
    return value if isinstance(value, dict) else {}


def _push_targets(spec: Any) -> bool:
    if spec is None:
        return True
    if not isinstance(spec, dict):
        return False
    branches = spec.get("branches")
    if branches and "dev" not in branches:
        return False
    return "dev" not in (spec.get("branches-ignore") or [])


def derive_inventory(workflows_dir: Path) -> list[WorkflowTarget]:
    """Derive notification targets from workflow ``on:`` declarations."""
    targets: list[WorkflowTarget] = []
    for path in sorted(workflows_dir.glob("*.y*ml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        triggers = _on(document)
        events: list[str] = []
        if "schedule" in triggers:
            events.append("schedule")
        if "push" in triggers and _push_targets(triggers["push"]):
            events.append("push:dev")
        if events:
            targets.append(
                WorkflowTarget(
                    path.name, str(document.get("name", path.stem)), tuple(events)
                )
            )
    return targets


def inventory_by_name(workflows_dir: Path) -> dict[str, WorkflowTarget]:
    return {target.name: target for target in derive_inventory(workflows_dir)}


def rerun_inventory(workflows_dir: Path) -> frozenset[str]:
    """Workflow names that ``rerun-runner-cancels.yml`` listens to.

    Only those runs can be re-run automatically, so only those may be left to
    it. Filter escapes (``C\\+\\+ Tests``) are undone; a missing file means
    nothing is left to it.
    """
    path = workflows_dir / RERUN_WORKFLOW
    if not path.is_file():
        return frozenset()
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    spec = _on(document).get("workflow_run")
    names = (spec.get("workflows") if isinstance(spec, dict) else None) or []
    return frozenset(re.sub(r"\\(.)", r"\1", str(name)) for name in names)


def may_defer_to_rerun(run: dict[str, Any], rerun_workflows: frozenset[str]) -> bool:
    """True when the rerun workflow may own this failure (#1100).

    A first-attempt failure of a dev push or dev schedule run, in a workflow
    the rerun workflow listens to. Whether every failed job really never got
    a runner is asked of scripts/classify_runner_cancels.py by the reporter;
    only then is the Issue left to the rerun workflow, which re-runs the
    jobs and dispatches this notifier with the result. A schedule run is
    included because the nightly macOS Python versions run on it only and
    were cancelled for want of a runner two nights in a row (#1397). A
    second attempt is always reported here.
    """
    return (
        run.get("event") in RERUN_EVENTS
        and run.get("head_branch") == "dev"
        and run.get("conclusion") == "failure"
        and run.get("run_attempt") == 1
        and str(run.get("name", "")) in rerun_workflows
    )


def eligible_workflow_run(
    run: dict[str, Any],
    inventory: dict[str, WorkflowTarget],
    *,
    repository: str = REPOSITORY,
    default_branch: str = "dev",
) -> tuple[bool, str]:
    """Validate workflow_run metadata before any privileged reporter action."""
    if repository != REPOSITORY:
        return False, "caller repository is not canonical"
    if run.get("conclusion") != "failure":
        return False, "conclusion is not failure"
    event = run.get("event")
    expected_event = (
        "push:dev" if event == "push" else "schedule" if event == "schedule" else None
    )
    target = inventory.get(str(run.get("name", "")))
    if expected_event is None or target is None or expected_event not in target.events:
        return False, "workflow/event is not in derived inventory"
    if run.get("head_branch") != default_branch:
        return False, "head branch is not the protected default"
    source = run.get("repository") or {}
    head = run.get("head_repository") or {}
    if source.get("full_name") != REPOSITORY or head.get("full_name") != REPOSITORY:
        return False, "run repository is not the trusted repository"
    actor = (run.get("actor") or {}).get("login", "")
    if str(actor).lower().startswith("dependabot"):
        return False, "automation actor is not eligible"
    return True, "eligible"


ISSUE_TITLE = "[ci-failure] dev CI failures"
STATE_MARKER = "dev-failure-state"
STATE_VERSION = 1
_STATE_RE = re.compile(r"<!-- " + STATE_MARKER + r": (\{.*?\}) -->", re.DOTALL)
_TRACKED_EVENTS = frozenset({"push", "schedule"})
# Not a result: a newer dev push cancels the waiting run of the same workflow
# (concurrency), so such a run says nothing about the commit (#1397).
_NO_RESULT_CONCLUSIONS = frozenset({"cancelled", "skipped"})


def issue_title() -> str:
    """The one tracking Issue for every dev failure (not one per workflow)."""
    return ISSUE_TITLE


def _safe_name(workflow_name: object) -> str:
    return " ".join(str(workflow_name).split())[:120]


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _safe_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.startswith("https://"):
        return None
    if any(ch.isspace() or ch in "()<>|[]" for ch in value):
        return None
    return value


# A workflow that runs on both a dev push and a schedule gets one row per
# event. Its schedule may run more than its push: python-tests, rust-tests and
# G2P Python CI run the macOS Python versions other than 3.13 nightly only
# (docs/ci/pr-vs-dev-matrix.md). With one row, the next dev push that passed
# dropped a nightly failure within hours, though no push runs those entries.
# Each row is checked against the runs of its own event.
SCHEDULE_ROW_SUFFIX = " (schedule)"


def _push_and_schedule(target: WorkflowTarget | None) -> bool:
    return target is not None and {"push:dev", "schedule"} <= set(target.events)


def row_key(
    workflow_name: object, event: object, inventory: dict[str, WorkflowTarget]
) -> str:
    """The table row a failed run of ``event`` goes to.

    The workflow name, with ``SCHEDULE_ROW_SUFFIX`` for a schedule run of a
    workflow that also runs on a dev push.
    """
    name = _safe_name(workflow_name)
    if event == "schedule" and _push_and_schedule(inventory.get(str(workflow_name))):
        return name + SCHEDULE_ROW_SUFFIX
    return name


def row_keys(inventory: dict[str, WorkflowTarget]) -> frozenset[str]:
    """Every row the table may hold; rows of other names are dropped."""
    keys = {_safe_name(name) for name in inventory}
    keys |= {
        _safe_name(name) + SCHEDULE_ROW_SUFFIX
        for name, target in inventory.items()
        if _push_and_schedule(target)
    }
    return frozenset(keys)


def row_source(
    key: str, inventory: dict[str, WorkflowTarget]
) -> tuple[WorkflowTarget, str | None] | None:
    """The workflow of a row and the event of the runs that update it.

    ``None`` as the event: every dev ``push`` / ``schedule`` run counts (a
    workflow with one of the two). ``None`` overall: not a row of the
    inventory.
    """
    by_key = {_safe_name(name): target for name, target in inventory.items()}
    if key in by_key:
        target = by_key[key]
        return target, "push" if _push_and_schedule(target) else None
    base = key.removesuffix(SCHEDULE_ROW_SUFFIX)
    if base != key and _push_and_schedule(by_key.get(base)):
        return by_key[base], "schedule"
    return None


def run_entry(
    run: dict[str, Any],
    run_url: str | None = None,
    *,
    unfinished: bool = False,
    no_runner: bool = False,
) -> dict[str, Any]:
    """One table row for a failed run (the workflow name is the state key).

    ``no_runner`` marks a run whose failed jobs of its latest attempt all
    never got a runner (#1397). It is stored only when true, so older rows
    keep their shape.
    """
    failed_at = next(
        (
            run[key]
            for key in ("updated_at", "run_started_at", "created_at")
            if isinstance(run.get(key), str)
        ),
        None,
    )
    entry = {
        "run_id": int(run["id"]),
        "run_url": _safe_url(run_url) or _safe_url(run.get("html_url")),
        "run_attempt": _int(run.get("run_attempt")),
        "failed_at": failed_at,
        "failures": 1,
        "unfinished": unfinished,
    }
    if no_runner:
        entry["no_runner"] = True
    return entry


def parse_state(body: str | None) -> dict[str, dict[str, Any]]:
    """Read the hidden state comment of the tracking Issue body.

    A missing or broken comment, or a malformed row, reads as no state for
    that row: the report then rebuilds the table from this run.
    """
    match = _STATE_RE.search(body or "")
    if not match:
        return {}
    try:
        document = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    workflows = document.get("workflows") if isinstance(document, dict) else None
    if not isinstance(workflows, dict):
        return {}
    state: dict[str, dict[str, Any]] = {}
    for name, raw in workflows.items():
        if not isinstance(name, str) or not isinstance(raw, dict):
            continue
        run_id = _int(raw.get("run_id"))
        if run_id is None:
            continue
        failures = _int(raw.get("failures"))
        state[_safe_name(name)] = {
            "run_id": run_id,
            "run_url": _safe_url(raw.get("run_url")),
            "run_attempt": _int(raw.get("run_attempt")),
            "failed_at": raw.get("failed_at")
            if isinstance(raw.get("failed_at"), str)
            else None,
            "failures": failures if failures and failures > 0 else 1,
            "unfinished": raw.get("unfinished") is True,
        }
        if raw.get("no_runner") is True:
            state[_safe_name(name)]["no_runner"] = True
    return state


def counts_as_dev_result(run: object) -> bool:
    """True when the run is a finished dev ``push`` / ``schedule`` result.

    Cancelled and skipped runs are left out: a run that a newer push replaced
    must not hide the success before it, which would keep a fixed workflow
    in the table (#1397). ``workflow_dispatch`` and ``pull_request`` runs do
    not say how the dev pushes fare either.
    """
    return (
        isinstance(run, dict)
        and _int(run.get("id")) is not None
        and run.get("event") in _TRACKED_EVENTS
        and run.get("head_branch") == "dev"
        and run.get("status") == "completed"
        and run.get("conclusion") not in _NO_RESULT_CONCLUSIONS
    )


def newest_dev_result(runs: list[Any]) -> dict[str, Any] | None:
    """The newest run of ``runs`` that ``counts_as_dev_result``, or None.

    ``runs`` are the runs of one workflow (``/actions/workflows/{file}/runs``),
    so the run's ``name`` is not checked: a run recorded before the workflow
    was renamed is still that workflow's result.
    """
    results = [run for run in runs if counts_as_dev_result(run)]
    return max(results, key=lambda run: run["id"], default=None)


def _newer(run: dict[str, Any], entry: dict[str, Any]) -> bool:
    run_id = int(run["id"])
    if run_id != entry["run_id"]:
        return run_id > entry["run_id"]
    # Same run, re-run: a later attempt replaces the stored one.
    attempt = _int(run.get("run_attempt")) or 1
    return attempt > (entry.get("run_attempt") or 1)


def merge_state(
    previous: dict[str, dict[str, Any]],
    workflow_name: str,
    entry: dict[str, Any],
    *,
    inventory_names: frozenset[str] | set[str],
    latest: dict[str, dict[str, Any]] | None,
    no_runner: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, dict[str, Any]]:
    """Previous rows plus this failure, refreshed from the newest dev runs.

    ``latest`` maps a workflow name to its newest dev result; ``None`` or a
    missing name (its runs could not be read, or none counted) keeps the row
    as it is. A row whose newest dev run succeeded after the stored failure
    is dropped; a newer failure replaces the stored one. The reported run's
    row always stays.

    ``no_runner`` says whether such a newer failure never got a runner, the
    same mark ``run_entry`` stores for the reported run (#1397): without it,
    a runner-only run that nobody reported (run 52286694202) entered the
    table as a real failure through another workflow's report. ``None``
    leaves refreshed rows unmarked.
    """
    name = _safe_name(workflow_name)
    rows = {key: dict(row) for key, row in previous.items() if key in inventory_names}
    stored = rows.get(name)
    if stored is None:
        rows[name] = dict(entry)
    elif entry["run_id"] >= stored["run_id"]:
        rows[name] = {
            **entry,
            "failures": stored.get("failures", 1)
            + (entry["run_id"] != stored["run_id"]),
        }
    state: dict[str, dict[str, Any]] = {}
    for key, row in rows.items():
        run = (latest or {}).get(key)
        if run is not None and _newer(run, row):
            if run.get("conclusion") == "success" and key != name:
                continue
            if run.get("conclusion") == "failure":
                row = {
                    **run_entry(run, no_runner=bool(no_runner and no_runner(run))),
                    "failures": row.get("failures", 1)
                    + (int(run["id"]) != row["run_id"]),
                }
        state[key] = row
    return state


def state_has_run(
    state: dict[str, dict[str, Any]], workflow_name: str, run_id: int
) -> bool:
    """True when the row of ``workflow_name`` holds this run or a newer one."""
    row = state.get(_safe_name(workflow_name))
    return row is not None and row["run_id"] >= run_id


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _utc(stamp: str | None) -> str:
    if not stamp:
        return "-"
    # GitHub timestamps are ISO 8601 UTC (2026-12-22T01:02:03Z).
    return stamp.replace("T", " ").removesuffix("Z")[:16]


ISSUE_INTRO = (
    "Dev workflows whose latest `push` / `schedule` run on `dev` failed. "
    "`Dev failure notifier` (`.github/workflows/dev-failure-notifier.yml`) "
    "rewrites this table on every reported failure and drops a row once a "
    "newer dev run of that workflow succeeds. A workflow that runs on both "
    "has a separate `(schedule)` row for its nightly / weekly runs, dropped "
    "only by a newer schedule run that succeeds. It never closes this Issue."
)


def issue_body(state: dict[str, dict[str, Any]]) -> str:
    """Tracking Issue body: a table of the failing workflows and its state."""
    lines = [ISSUE_INTRO, ""]
    if state:
        lines += [
            "| Workflow | Latest failed run | Attempt | Failed at (UTC) | Failures recorded |",
            "|---|---|---|---|---|",
        ]
        rows = sorted(state.items(), key=lambda item: item[1]["run_id"], reverse=True)
        for name, row in rows:
            link = (
                f"[{row['run_id']}]({row['run_url']})"
                if row.get("run_url")
                else str(row["run_id"])
            )
            attempt = str(row.get("run_attempt") or "-")
            if row.get("unfinished"):
                attempt += " (did not finish after its automatic re-run)"
            if row.get("no_runner"):
                attempt += (
                    " (no runner was assigned to this attempt:"
                    " GitHub's runner capacity or an external macOS runner,"
                    " not a test failure)"
                )
            lines.append(
                f"| {_cell(name)} | {link} | {attempt} | "
                f"{_utc(row.get('failed_at'))} | {row.get('failures', 1)} |"
            )
    else:
        lines.append(
            "No workflow is currently failing on dev. Close this Issue by hand "
            "when you have checked that; the next failure opens a new one."
        )
    document = {"version": STATE_VERSION, "workflows": state}
    payload = json.dumps(document, ensure_ascii=True, sort_keys=True)
    # Keep the payload from ending the HTML comment early.
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")
    lines += ["", f"<!-- {STATE_MARKER}: {payload} -->", ""]
    return "\n".join(lines)


def trusted_source(
    *,
    event: str,
    repository: str,
    ref: str,
    actor: str,
    head_repository: str | None = None,
    ref_protected: bool = False,
) -> bool:
    """Allow writes only for protected, same-repository dev sources."""
    if event not in {"push", "schedule"}:
        return False
    if repository != REPOSITORY or ref != DEV_REF or not ref_protected:
        return False
    if actor.lower().startswith("dependabot"):
        return False
    return head_repository in (None, REPOSITORY)


def dedup_action(existing_titles: list[str], title: str) -> str:
    """Return a side-effect-free create/edit/fail-closed decision."""
    matches = sum(existing == title for existing in existing_titles)
    if matches == 0:
        return "create"
    if matches == 1:
        return "edit"
    return "fail-closed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflows", type=Path, default=Path(".github/workflows"))
    args = parser.parse_args(argv)
    print(
        json.dumps(
            [asdict(item) for item in derive_inventory(args.workflows)],
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
