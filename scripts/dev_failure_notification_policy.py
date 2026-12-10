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
            targets.append(WorkflowTarget(path.name, tuple(events)))
    return targets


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
