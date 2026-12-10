#!/usr/bin/env python3
"""Pure policy helpers for reporting trusted dev/scheduled workflow failures.

This module deliberately has no GitHub client or issue-writing side effect. A
future workflow can use its derived inventory and decision helpers after a
separate review of permissions and event metadata.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


REPOSITORY = "ayutaz/piper-plus"
DEV_REF = "refs/heads/dev"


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


def issue_body(workflow_name: str, run_id: int, run_url: str) -> str:
    safe_name = " ".join(str(workflow_name).split())[:120]
    return (
        f"The trusted dev workflow **{safe_name}** "
        "completed with failure.\n\n"
        f"Run: {run_url}\n"
        f"Run id: {run_id}\n"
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
