#!/usr/bin/env python3
"""Workflow `retention-days:` ↔ docs/spec/artifact-retention-contract.toml gate (M2 T-006).

Walks every `.github/workflows/*.yml` and every composite action under
`.github/actions/**/action.yml`, extracts each
`actions/upload-artifact@<sha>` step's `with.retention-days`, and asserts
that the value matches one of the four categories declared in the spec
(ephemeral=1 / pr-debug=7 / regression-baseline=30 / release-publish=90).

An upload step without `retention-days` is a violation too (invariant
`no-implicit-retention`, Issue #1051): GitHub would keep its artifact for
the default 90 days. Steps not yet fixed are listed in the spec's
`[[missing_retention_allowlist]]` (file / job / step / expires / reason).
An entry fails the gate once its `expires` date has passed, or once the
step it names has `retention-days` (or is gone), so the list only shrinks.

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
  A scan that finds no upload step, an expired allowlist entry and an
  allowlist entry that matches nothing exit 1 in either mode.

Exit codes:
  0 -- aligned, OR mode=warn with drift (drift surfaced as ::warning::)
  1 -- mode=fail (or --strict) with drift; no upload step found;
       expired or stale allowlist entry
  2 -- spec missing / malformed / invalid mode / malformed allowlist
"""

from __future__ import annotations

import argparse
import datetime as dt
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
ACTIONS_DIR = REPO_ROOT / ".github" / "actions"
UPLOAD_ACTION = "actions/upload-artifact"
ALLOWLIST_KEY = "missing_retention_allowlist"
ALLOWLIST_FIELDS = ("file", "job", "step", "expires", "reason")
COMPOSITE_JOB = "(composite)"

# A `retention-days:` line may sit anywhere under a `with:` block. Walking
# the YAML stream proper (PyYAML) is robust against indentation but
# extracts a *graph*, not the surrounding step name needed for the
# violation report. The regex below scans for the literal directive line
# instead — same approach used by check_action_pins.py for SHA pins.
RETENTION_RE = re.compile(r"^\s*retention-days:\s*([^\s#]+)", re.MULTILINE)


EXPRESSION_RE = re.compile(r"\$\{\{.*?\}\}")
LOCAL_REUSABLE_PREFIX = "./.github/workflows/"


@dataclass(frozen=True)
class Upload:
    """One `actions/upload-artifact` step, located by file / job / step."""

    file: str  # ".github/workflows/x.yml" or ".github/actions/y/action.yml"
    job: str  # job id, or COMPOSITE_JOB for a composite action
    step: str  # step `name`, or the action without its ref when unnamed
    retention: str | None  # raw `with.retention-days`, None when absent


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
                if _uses(step, UPLOAD_ACTION):
                    raw = str(with_.get("retention-days", "")).strip()
                    try:
                        days = int(raw)
                    except ValueError:
                        # Templated, or missing: GitHub's default 90 days
                        # satisfies the handoff minimum, and the missing value
                        # is its own violation (collect_uploads, #1051).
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


def _scan_targets(
    workflows_dir: Path, actions_dir: Path | None
) -> list[tuple[str, Path]]:
    """Return (label, path) for every workflow and composite action file.

    The label is ".github/<dir name>/<relative path>", so it reads the same
    for the real tree and for a pytest tmp_path layout.
    """
    out: list[tuple[str, Path]] = []
    if workflows_dir.is_dir():
        for path in sorted(workflows_dir.glob("*.y*ml")):
            out.append((f".github/{workflows_dir.name}/{path.name}", path))
    if actions_dir is not None and actions_dir.is_dir():
        for path in sorted(actions_dir.rglob("action.y*ml")):
            rel = path.relative_to(actions_dir).as_posix()
            out.append((f".github/{actions_dir.name}/{rel}", path))
    return out


def _step_label(step: dict) -> str:
    name = step.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    # Unnamed: the action without its ref, which Dependabot bumps.
    return str(step.get("uses", "")).split("@", 1)[0]


def collect_uploads(workflows_dir: Path, actions_dir: Path | None) -> list[Upload]:
    """Walk the YAML of workflows and composite actions for upload steps."""
    uploads: list[Upload] = []
    for label, path in _scan_targets(workflows_dir, actions_dir):
        data = _load_workflow(path)
        groups: list[tuple[str, list[dict]]] = []
        jobs = data.get("jobs")
        if isinstance(jobs, dict):
            for job_name, job in jobs.items():
                if isinstance(job, dict):
                    groups.append((str(job_name), _steps(job)))
        runs = data.get("runs")
        if isinstance(runs, dict):
            groups.append((COMPOSITE_JOB, _steps(runs)))
        for job_name, steps in groups:
            for step in steps:
                if not _uses(step, UPLOAD_ACTION):
                    continue
                with_ = step.get("with")
                with_ = with_ if isinstance(with_, dict) else {}
                raw = with_.get("retention-days")
                retention = str(raw).strip() if raw is not None else None
                uploads.append(
                    Upload(label, job_name, _step_label(step), retention or None)
                )
    return uploads


def _where(upload_or_entry) -> str:
    if upload_or_entry.job == COMPOSITE_JOB:
        return f"{upload_or_entry.file} composite step '{upload_or_entry.step}'"
    return (
        f"{upload_or_entry.file} job '{upload_or_entry.job}' "
        f"step '{upload_or_entry.step}'"
    )


@dataclass(frozen=True)
class AllowEntry:
    file: str
    job: str
    step: str
    expires: dt.date
    reason: str


def load_allowlist(spec: dict) -> list[AllowEntry]:
    """Parse `[[missing_retention_allowlist]]`. Raises ValueError if malformed."""
    raw_entries = spec.get(ALLOWLIST_KEY, [])
    if not isinstance(raw_entries, list):
        raise ValueError(f"[[{ALLOWLIST_KEY}]] must be an array of tables")
    entries: list[AllowEntry] = []
    seen: set[tuple[str, str, str]] = set()
    for i, raw in enumerate(raw_entries, 1):
        where = f"[[{ALLOWLIST_KEY}]] #{i}"
        if not isinstance(raw, dict):
            raise ValueError(f"{where}: must be a table")
        unknown = sorted(set(raw) - set(ALLOWLIST_FIELDS))
        if unknown:
            raise ValueError(f"{where}: unknown field(s) {unknown}")
        for field in ALLOWLIST_FIELDS:
            value = raw.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{where}: {field} must be a non-empty string")
        try:
            expires = dt.date.fromisoformat(raw["expires"])
        except ValueError:
            raise ValueError(
                f"{where}: expires must be YYYY-MM-DD (got {raw['expires']!r})"
            ) from None
        key = (raw["file"], raw["job"], raw["step"])
        if key in seen:
            raise ValueError(f"{where}: duplicate entry for {key}")
        seen.add(key)
        entries.append(AllowEntry(*key, expires, raw["reason"]))
    return entries


def evaluate_missing(
    uploads: list[Upload], allowlist: list[AllowEntry], today: dt.date
) -> tuple[list[str], list[str]]:
    """Return (drift, allowlist_errors) for upload steps without retention-days.

    drift follows [meta].mode; allowlist errors (expired / stale entries)
    always fail.
    """
    allowed = {(e.file, e.job, e.step): e for e in allowlist}
    matched: set[tuple[str, str, str]] = set()
    drift: list[str] = []
    for u in uploads:
        if u.retention is not None:
            continue
        key = (u.file, u.job, u.step)
        if key in allowed:
            matched.add(key)
            continue
        drift.append(
            f"{_where(u)} uploads with no retention-days (GitHub default 90 days;"
            " invariant no-implicit-retention, Issue #1051). Pick a category"
            " from the spec."
        )
    errors: list[str] = []
    for key, entry in allowed.items():
        if entry.expires < today:
            errors.append(
                f"[[{ALLOWLIST_KEY}]] {_where(entry)} expired on {entry.expires};"
                " add retention-days to the step and remove the entry"
            )
        elif key not in matched:
            errors.append(
                f"[[{ALLOWLIST_KEY}]] {_where(entry)} matches no upload step"
                " without retention-days; remove the entry"
            )
    return drift, errors


def _silent_zero_log(*, files: int, steps: int) -> bool:
    """Log the scan size; return True when nothing was found."""
    msg = f"Collected upload steps (files={files}, steps={steps})"
    print(msg, file=sys.stderr)
    if files == 0 or steps == 0:
        print(
            "::error::artifact-retention scan found 0 upload steps —"
            " path filter mismatch?",
            file=sys.stderr,
        )
        return True
    return False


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


def scan_workflows(
    workflows_dir: Path, actions_dir: Path | None = None
) -> list[tuple[Path, int, int]]:
    """Walk YAML files and yield (path, line_no, retention_days).

    Reads file content as text (regex). Skips files unreadable as utf-8.
    """
    results: list[tuple[Path, int, int]] = []
    for _label, path in _scan_targets(workflows_dir, actions_dir):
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
        "--actions-dir",
        type=Path,
        default=None,
        help="Composite actions to scan (default: actions/ next to --workflows-dir)",
    )
    parser.add_argument(
        "--today",
        type=dt.date.fromisoformat,
        default=dt.date.today(),
        help="Date for the allowlist expiry check (YYYY-MM-DD)",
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
        allowlist = load_allowlist(spec)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    actions_dir = args.actions_dir or args.workflows_dir.parent / "actions"
    uploads = collect_uploads(args.workflows_dir, actions_dir)
    if _silent_zero_log(files=len({u.file for u in uploads}), steps=len(uploads)):
        return 1

    findings = scan_workflows(args.workflows_dir, actions_dir)
    violations, _files, _steps = evaluate(spec, findings)
    missing, allowlist_errors = evaluate_missing(uploads, allowlist, args.today)
    violations += missing
    print(
        f"Upload steps without retention-days: {len(missing)} new,"
        f" {len(allowlist)} allowlisted",
        file=sys.stderr,
    )
    if minimum is not None:
        handoffs = find_handoffs(args.workflows_dir)
        print(f"Collected same-run handoffs: {len(handoffs)}", file=sys.stderr)
        violations += evaluate_handoffs(handoffs, minimum)

    if allowlist_errors:
        print(
            f"{len(allowlist_errors)} allowlist error(s) (fail in any mode):",
            file=sys.stderr,
        )
        for e in allowlist_errors:
            print(f"  ::error:: {e}", file=sys.stderr)

    if not violations:
        if allowlist_errors:
            return 1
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
    return 1 if mode == "fail" or allowlist_errors else 0


if __name__ == "__main__":
    sys.exit(main())
