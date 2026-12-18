#!/usr/bin/env python3
"""Every continue-on-error in .github/workflows and .github/actions must be on the allowlist.

The allowlist is docs/spec/continue-on-error-allowlist.toml. The gate fails
when:

* a workflow or a composite action has a ``continue-on-error`` that is not
  literally ``false`` and no allowlist entry matches it. A workflow key is
  (workflow file, job id, step name, occurrence); a composite action key is
  (action directory under .github/actions, step name, occurrence).
  ``occurrence`` is the 1-based position of the step among the steps of the
  same job (or action) with the same name, counted whether or not they have
  ``continue-on-error``; it defaults to 1. Without it two steps with the same
  name were one key, so one entry let a second, new continue-on-error in
  (#1057),
* an entry matches nothing (the key was removed; drop the entry),
* an entry has no reason, an unknown kind or field, a bad ``occurrence``,
  not exactly one of ``workflow`` / ``action``, or is a job-level
  ``harmless`` entry (a whole job can always hide a check),
* a ``tracked`` entry has no valid ``expires`` date, or the date has passed.

Usage:
    uv run python scripts/check_continue_on_error.py
    uv run python scripts/check_continue_on_error.py --today 2027-02-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import tomllib
from pathlib import Path

import yaml
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = Path("docs/spec/continue-on-error-allowlist.toml")
KINDS = ("harmless", "tracked")
FIELDS = {"workflow", "action", "job", "step", "occurrence", "kind", "expires", "reason"}
ACTION_PREFIX = "action "

# (source, job, step, occurrence). ``source`` is the workflow file name, or
# ``action <dir>`` for a composite action (``job`` is then ""). ``step`` is
# the step name (or ``uses`` when unnamed); ``""`` means the key sits on the
# job itself.
Key = tuple[str, str, str, int]


def describe(key: Key) -> str:
    source, job, step, occurrence = key
    label = step or "<job>"
    if occurrence > 1:
        label += f" (#{occurrence})"
    return " / ".join(part for part in (source, job, label) if part)


def _step_sites(source: str, job: str, steps, sites: dict[Key, str]) -> None:
    seen: dict[str, int] = {}
    for step in steps or []:
        if not isinstance(step, dict):
            continue
        label = step.get("name") or step.get("uses") or "<unnamed step>"
        seen[label] = seen.get(label, 0) + 1
        value = step.get("continue-on-error")
        if value is not None and value != "false":
            sites[(source, job, label, seen[label])] = value


def _load(path: Path) -> dict:
    doc = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader) or {}
    return doc if isinstance(doc, dict) else {}


def find_sites(root: Path) -> dict[Key, str]:
    """Map every continue-on-error key to its value."""
    sites: dict[Key, str] = {}
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        jobs = _load(path).get("jobs") or {}
        for job_id, job in jobs.items() if isinstance(jobs, dict) else ():
            if not isinstance(job, dict):
                continue
            value = job.get("continue-on-error")
            if value is not None and value != "false":
                sites[(path.name, job_id, "", 1)] = value
            _step_sites(path.name, job_id, job.get("steps"), sites)
    actions = root / ".github" / "actions"
    for path in sorted([*actions.rglob("action.yml"), *actions.rglob("action.yaml")]):
        runs = _load(path).get("runs")
        if isinstance(runs, dict) and runs.get("using") == "composite":
            name = path.parent.relative_to(actions).as_posix()
            _step_sites(ACTION_PREFIX + name, "", runs.get("steps"), sites)
    return sites


def _entry_key(entry: dict, errors: list[str], i: int) -> Key:
    workflow, action = entry.get("workflow", ""), entry.get("action", "")
    source = workflow or (ACTION_PREFIX + action if action else "")
    occurrence = entry.get("occurrence", 1)
    key: Key = (source, entry.get("job", ""), entry.get("step", ""), occurrence)
    where = f"entry {i} ({describe(key) if isinstance(occurrence, int) else key})"
    if bool(workflow) == bool(action):
        errors.append(f"{where}: needs exactly one of workflow or action")
    if action and key[1]:
        errors.append(f"{where}: a composite action has no job; drop job")
    if action and not key[2]:
        errors.append(f"{where}: an action entry needs step")
    if isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1:
        errors.append(f"{where}: occurrence must be a positive integer, got {occurrence!r}")
    return key


def check(root: Path, today: dt.date) -> list[str]:
    errors: list[str] = []
    entries = tomllib.loads((root / ALLOWLIST).read_text(encoding="utf-8")).get("entry", [])
    sites = find_sites(root)

    seen: set[Key] = set()
    for i, entry in enumerate(entries, 1):
        key = _entry_key(entry, errors, i)
        where = f"entry {i} ({describe(key) if isinstance(key[3], int) else key})"
        if key in seen:
            errors.append(f"{where}: duplicate entry")
        seen.add(key)
        unknown = sorted(set(entry) - FIELDS)
        if unknown:
            errors.append(f"{where}: unknown field(s) {unknown}")
        if key not in sites:
            errors.append(f"{where}: no such continue-on-error any more; remove the entry")
        kind = entry.get("kind")
        if kind not in KINDS:
            errors.append(f"{where}: kind must be one of {KINDS}, got {kind!r}")
        if not str(entry.get("reason", "")).strip():
            errors.append(f"{where}: reason is empty")
        if kind == "harmless" and not key[2]:
            errors.append(f"{where}: a job-level continue-on-error cannot be 'harmless'")
        if kind == "tracked":
            raw = entry.get("expires")
            try:
                expires = dt.date.fromisoformat(str(raw))
            except ValueError:
                errors.append(f"{where}: tracked entries need expires = YYYY-MM-DD, got {raw!r}")
                continue
            if expires < today:
                errors.append(
                    f"{where}: expired on {expires}; fix the check and remove "
                    "continue-on-error, or renew the entry with a new reason"
                )

    for key, value in sites.items():
        if key not in seen:
            errors.append(
                f"{describe(key)}: continue-on-error: {value} "
                f"is not in {ALLOWLIST.as_posix()} (add an entry with a reason, "
                "and an expiry date if it hides a check; a second step with the "
                "same name needs occurrence = 2)"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today())
    args = ap.parse_args(argv)
    errors = check(args.root, args.today)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"OK: every continue-on-error is in {ALLOWLIST.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
