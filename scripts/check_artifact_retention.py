#!/usr/bin/env python3
"""Workflow `retention-days:` ↔ docs/spec/artifact-retention-contract.toml gate (M2 T-006).

Walks every `.github/workflows/*.yml`, extracts each
`actions/upload-artifact@<sha>` step's `with.retention-days`, and asserts
that the value matches one of the four categories declared in the spec
(ephemeral=1 / pr-debug=7 / regression-baseline=30 / release-publish=90).

It also enforces the same-run handoff rule (Issue #1223): an artifact that
a later job of the same workflow run downloads must be kept for at least
`[handoff].min_retention_days`. "Re-run failed jobs" does not re-run the
job that uploaded the artifact, so a shorter retention makes every re-run
after the artifact expired fail with "Artifact not found". Matching rules:

  * `${{ ... }}` in an upload or download name is treated as a wildcard.
  * A download without `name:` / `pattern:` takes every artifact of the run.
  * An upload in a reusable workflow (`on: workflow_call`) is matched against
    the downloads of every workflow that calls it via `uses: ./.github/...`.

Exit policy:
  spec [meta].mode == "warn" → drift exits 0 (::warning:: per step).
  spec [meta].mode == "fail" → drift exits 1 (::error:: per step).

  `--strict` overrides mode to "fail" (pre-push / release gate use).

Exit codes:
  0 -- aligned, OR mode=warn with drift (drift surfaced as ::warning::)
  1 -- mode=fail (or --strict) with drift
  2 -- spec missing / malformed / invalid mode
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import yaml

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC = REPO_ROOT / "docs" / "spec" / "artifact-retention-contract.toml"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

# A `retention-days:` line may sit anywhere under a `with:` block. Walking
# the YAML stream proper (PyYAML) is robust against indentation but
# extracts a *graph*, not the surrounding step name needed for the
# violation report. The regex below scans for the literal directive line
# instead — same approach used by check_action_pins.py for SHA pins.
RETENTION_RE = re.compile(r"^\s*retention-days:\s*([^\s#]+)", re.MULTILINE)


EXPRESSION_RE = re.compile(r"\$\{\{.*?\}\}")
LOCAL_REUSABLE_PREFIX = "./.github/workflows/"


@dataclass(frozen=True)
class Handoff:
    """An upload that a later job of the same run downloads."""

    upload_workflow: Path
    upload_job: str
    artifact: str
    retention_days: int
    consumer_workflow: Path
    consumer_job: str


def _as_glob(name: str) -> str:
    return EXPRESSION_RE.sub("*", name.strip())


def _globs_may_overlap(a: str, b: str) -> bool:
    """Conservative overlap test for two artifact-name globs.

    Exact for literals; for wildcards, compares the literal prefix before
    the first `*` and the literal suffix after the last `*`. Over-matching
    only makes the rule stricter, never silently skips a handoff.
    """
    if "*" not in a and "*" not in b:
        return a == b
    pa, pb = a.split("*", 1)[0], b.split("*", 1)[0]
    sa, sb = a.rsplit("*", 1)[-1], b.rsplit("*", 1)[-1]
    prefix_ok = pa.startswith(pb) or pb.startswith(pa)
    suffix_ok = sa.endswith(sb) or sb.endswith(sa)
    return prefix_ok and suffix_ok


def _load_workflow(path: Path) -> dict:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _steps(job: dict) -> list[dict]:
    steps = job.get("steps")
    if not isinstance(steps, list):
        return []
    return [s for s in steps if isinstance(s, dict)]


def _uses(step: dict, action: str) -> bool:
    uses = step.get("uses")
    return isinstance(uses, str) and uses.split("@", 1)[0] == action


def find_handoffs(workflows_dir: Path) -> list[Handoff]:
    """Return every (upload, downloading job) pair within one workflow run."""
    uploads: dict[Path, list[tuple[str, str, int]]] = {}
    downloads: dict[Path, list[tuple[str, str]]] = {}
    calls: dict[Path, set[str]] = {}
    if not workflows_dir.is_dir():
        return []
    for path in sorted(workflows_dir.glob("*.y*ml")):
        jobs = _load_workflow(path).get("jobs")
        if not isinstance(jobs, dict):
            continue
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            uses = job.get("uses")
            if isinstance(uses, str) and uses.startswith(LOCAL_REUSABLE_PREFIX):
                called = uses[len(LOCAL_REUSABLE_PREFIX) :].split("@", 1)[0]
                calls.setdefault(path, set()).add(called)
            for step in _steps(job):
                with_ = step.get("with")
                with_ = with_ if isinstance(with_, dict) else {}
                if _uses(step, "actions/upload-artifact"):
                    raw = str(with_.get("retention-days", "")).strip()
                    try:
                        days = int(raw)
                    except ValueError:
                        # Missing (GitHub default 90, see #1051) or templated.
                        continue
                    name = _as_glob(str(with_.get("name") or "artifact"))
                    uploads.setdefault(path, []).append((job_name, name, days))
                elif _uses(step, "actions/download-artifact"):
                    wanted = with_.get("name") or with_.get("pattern") or "*"
                    downloads.setdefault(path, []).append(
                        (job_name, _as_glob(str(wanted)))
                    )

    by_name = {p.name: p for p in uploads}
    handoffs: list[Handoff] = []
    for consumer, wanted_list in downloads.items():
        sources = [consumer] + [
            by_name[c] for c in sorted(calls.get(consumer, ())) if c in by_name
        ]
        for consumer_job, wanted in wanted_list:
            for source in sources:
                for upload_job, name, days in uploads.get(source, []):
                    if source == consumer and upload_job == consumer_job:
                        continue  # same job: no cross-job handoff
                    if _globs_may_overlap(name, wanted):
                        handoffs.append(
                            Handoff(source, upload_job, name, days, consumer, consumer_job)
                        )
    return handoffs


def _rel(path: Path) -> Path:
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def evaluate_handoffs(handoffs: list[Handoff], minimum: int) -> list[str]:
    violations: list[str] = []
    seen: set[tuple] = set()
    for h in handoffs:
        if h.retention_days >= minimum:
            continue
        key = (h.upload_workflow, h.upload_job, h.artifact, h.consumer_workflow)
        if key in seen:
            continue
        seen.add(key)
        violations.append(
            f"{_rel(h.upload_workflow)} job '{h.upload_job}' uploads "
            f"'{h.artifact}' with retention-days={h.retention_days}, but job "
            f"'{h.consumer_job}' in {_rel(h.consumer_workflow)} downloads it in "
            f"the same run (handoff min_retention_days={minimum}; a shorter "
            "retention breaks 'Re-run failed jobs', Issue #1223)"
        )
    return violations


def handoff_minimum(spec: dict) -> int | None:
    """Return `[handoff].min_retention_days`, None if the table is absent.

    Raises ValueError for a present but invalid value.
    """
    table = spec.get("handoff")
    if table is None:
        return None
    value = table.get("min_retention_days") if isinstance(table, dict) else None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(
            f"[handoff].min_retention_days must be an integer >= 1 (got {value!r})"
        )
    return value


def _silent_zero_log(*, workflows: int, steps: int) -> None:
    msg = f"Collected upload steps (workflows={workflows}, steps={steps})"
    print(msg, file=sys.stderr)
    if workflows == 0 or steps == 0:
        print(
            "::warning::artifact-retention scan found 0 upload steps —"
            " path filter mismatch?",
            file=sys.stderr,
        )


def load_spec(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return tomllib.loads(path.read_text(encoding="utf-8"))


def allowed_values(spec: dict) -> dict[int, str]:
    """Return {retention_days: category_name} from the spec."""
    out: dict[int, str] = {}
    for cat in spec.get("categories", []):
        if "name" in cat and "retention_days" in cat:
            out[int(cat["retention_days"])] = cat["name"]
    return out


def scan_workflows(workflows_dir: Path) -> list[tuple[Path, int, int]]:
    """Walk YAML files and yield (path, line_no, retention_days).

    Reads file content as text (regex). Skips files unreadable as utf-8.
    """
    results: list[tuple[Path, int, int]] = []
    if not workflows_dir.is_dir():
        return results
    for path in sorted(workflows_dir.glob("*.y*ml")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for m in RETENTION_RE.finditer(text):
            raw = m.group(1).strip().strip('"').strip("'")
            try:
                value = int(raw)
            except ValueError:
                # Templated value like ${{ env.RETENTION }} — out of scope.
                continue
            line_no = text.count("\n", 0, m.start()) + 1
            results.append((path, line_no, value))
    return results


def evaluate(
    spec: dict,
    findings: list[tuple[Path, int, int]],
) -> tuple[list[str], int, int]:
    """Returns (violations, workflows_seen, steps_seen)."""
    allowed = allowed_values(spec)
    violations: list[str] = []
    workflows_seen: set[Path] = set()
    for path, line_no, value in findings:
        workflows_seen.add(path)
        if value not in allowed:
            try:
                rel = path.relative_to(REPO_ROOT)
            except ValueError:
                # Path is outside the repo (e.g. pytest tmp_path) — keep
                # absolute for clarity, no crash.
                rel = path
            violations.append(
                f"{rel}:{line_no} retention-days={value} is not in "
                f"allowed categories {sorted(allowed.keys())} "
                f"(spec categories: {sorted(allowed.values())})"
            )
    return violations, len(workflows_seen), len(findings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=WORKFLOWS_DIR,
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Force mode=fail (overrides spec [meta].mode)",
    )
    args = parser.parse_args(argv)

    try:
        spec = load_spec(args.spec)
    except FileNotFoundError:
        print(f"ERROR: spec missing: {args.spec}", file=sys.stderr)
        return 2
    except tomllib.TOMLDecodeError as exc:
        print(f"ERROR: spec malformed: {exc}", file=sys.stderr)
        return 2

    mode = "fail" if args.strict else spec.get("meta", {}).get("mode", "warn")
    if mode not in ("warn", "fail"):
        print(
            f"ERROR: spec [meta].mode must be 'warn' or 'fail' (got {mode!r})",
            file=sys.stderr,
        )
        return 2

    try:
        minimum = handoff_minimum(spec)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    findings = scan_workflows(args.workflows_dir)
    violations, workflows, steps = evaluate(spec, findings)
    _silent_zero_log(workflows=workflows, steps=steps)
    if minimum is not None:
        handoffs = find_handoffs(args.workflows_dir)
        print(f"Collected same-run handoffs: {len(handoffs)}", file=sys.stderr)
        violations += evaluate_handoffs(handoffs, minimum)

    if not violations:
        print(
            "artifact-retention-contract.toml aligned with all upload steps",
            file=sys.stderr,
        )
        return 0

    severity = "::error::" if mode == "fail" else "::warning::"
    print(
        f"{len(violations)} retention-days violation(s) (mode={mode}):", file=sys.stderr
    )
    for v in violations:
        print(f"  {severity} {v}", file=sys.stderr)
    return 1 if mode == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
