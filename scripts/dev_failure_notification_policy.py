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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


REPOSITORY = "ayutaz/piper-plus"
DEV_REF = "refs/heads/dev"
RERUN_WORKFLOW = "rerun-runner-cancels.yml"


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

    A first-attempt failure of a dev push, in a workflow the rerun workflow
    listens to. Whether every failed job really never got a runner is asked
    of scripts/classify_runner_cancels.py by the reporter; only then is the
    Issue left to the rerun workflow, which re-runs the jobs and dispatches
    this notifier with the result. A second attempt is always reported here.
    """
    return (
        run.get("event") == "push"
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


def issue_title(workflow_name: str) -> str:
    safe_name = " ".join(str(workflow_name).split())[:120]
    return f"[ci-failure] {safe_name} failed on dev"


def issue_body(
    workflow_name: str,
    run_id: int,
    run_url: str,
    run_attempt: int | None = None,
    *,
    unfinished: bool = False,
) -> str:
    safe_name = " ".join(str(workflow_name).split())[:120]
    outcome = (
        "did not finish after its automatic re-run "
        "(rerun-runner-cancels.yml stopped waiting)"
        if unfinished
        else "completed with failure"
    )
    attempt = f"Run attempt: {run_attempt}\n" if run_attempt else ""
    return (
        f"The trusted dev workflow **{safe_name}** {outcome}.\n\n"
        f"Run: {run_url}\n"
        f"Run id: {run_id}\n"
        f"{attempt}"
    )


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
    """Return a side-effect-free create/comment/fail-closed decision."""
    matches = sum(existing == title for existing in existing_titles)
    if matches == 0:
        return "create"
    if matches == 1:
        return "comment"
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
