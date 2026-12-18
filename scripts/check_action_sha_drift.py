#!/usr/bin/env python3
"""Action SHA drift detector (T-002, complement of the action-pin-gate check).

``check_action_pins.py`` (lint-gates.yml) enforces the SHA pin **shape** (40-hex or full
SemVer, never a floating ref). This script complements it by
verifying that each 40-hex SHA pin is still **alive** on GitHub (not
dangling and not force-pushed). The gate calls
``GET /repos/{owner}/{repo}/commits/{sha}`` per pin and classifies
the result.

Scan range: the same files and the same ``uses:`` reading as
``check_action_pins.py`` (``action_uses.py``) — workflows (``*.yml`` and
``*.yaml``), composite actions under ``.github/actions``, quoted values.
This gate used to scan ``.github/workflows/*.yml`` only and kept the quotes,
so a SHA pin in a composite action or in ``uses: 'x@<sha>'`` was never
checked (#1057).

Fail-closed rules (#1057) — each of these used to exit 0:
  - A lookup that still fails after ``MAX_ATTEMPTS`` tries (network error,
    5xx, rate limit) is a failure. An API outage must not let a
    force-pushed pin through as green.
  - Lower bound (NFR-5.3): fewer pins than ``SILENT_ZERO_RATIO`` of the
    baseline's ``expected_total_pins`` is a failure. It used to be a
    ``::warning::`` that printed on every run for months (expected 3, found
    1) without anyone acting on it. Removing SHA pins on purpose means
    updating the baseline in the same change.
  - Zero ``uses:`` lines at all means discovery broke.
  - ``--update-baseline`` refuses to write while a lookup errors, so a
    half-resolved scan cannot shrink the allowlist.

The defensive log ``Collected pins (N actions): ...`` is always echoed to
stderr.

Usage:
    python scripts/check_action_sha_drift.py
    python scripts/check_action_sha_drift.py --update-baseline
    python scripts/check_action_sha_drift.py --offline   # for tests
    python scripts/check_action_sha_drift.py --report path/to/report.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from action_uses import collect_uses, iter_target_files, iter_uses_refs
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = REPO_ROOT / "scripts/action_sha_baseline.json"

__all__ = ["collect_sha_pins", "iter_target_files", "iter_uses_refs"]

SHA_PIN_RE = re.compile(r"^([^/@\s]+/[^/@\s]+(?:/[^@\s]+)?)@([0-9a-f]{40})$")

SILENT_ZERO_RATIO = 0.5

# Lookup retries: attempts in total, and the first back-off in seconds
# (doubled after each failed attempt).
MAX_ATTEMPTS = 3
RETRY_BACKOFF = 2.0
# 404: the repository has no such commit. 422: GitHub's answer for a SHA that
# does not exist in an existing repository ("No commit found for SHA").
# Both are answers, not transient failures, so neither is retried.
MISSING_SHA_CODES = frozenset({404, 422})
# Rate limits (403 secondary limit, 429) and server errors are transient.
RETRYABLE_HTTP_CODES = frozenset({403, 429, 500, 502, 503, 504})


def collect_sha_pins(repo_root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """Return (action, sha) tuples for every 40-hex SHA pin.

    SemVer pins are ignored — check_action_pins.py already enforces that they
    are not floating. Resolving SemVer tags against the upstream API
    would be redundant with the registry's own tag-immutability.
    """
    pins: list[tuple[str, str]] = []
    for _path, _lineno, ref in collect_uses(repo_root):
        sha_match = SHA_PIN_RE.match(ref)
        if sha_match:
            action, sha = sha_match.groups()
            pins.append((action, sha))
    return pins


def _lookup_once(
    action: str, sha: str, token: str | None, timeout: float
) -> tuple[dict[str, Any], bool]:
    """One API call. Returns (result, retryable)."""
    owner_repo = "/".join(action.split("/")[:2])
    url = f"https://api.github.com/repos/{owner_repo}/commits/{sha}"
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {
                "action": action,
                "sha": sha,
                "status": "ok",
                "commit_url": data.get("html_url", ""),
                "resolved_tag": "(commit-only)",
            }, False
    except urllib.error.HTTPError as e:
        if e.code in MISSING_SHA_CODES:
            return {
                "action": action,
                "sha": sha,
                "status": "force-pushed",
                "error": f"HTTP {e.code} (commit not found)",
            }, False
        return {
            "action": action,
            "sha": sha,
            "status": "error",
            "error": f"HTTP {e.code}",
        }, e.code in RETRYABLE_HTTP_CODES
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return {
            "action": action,
            "sha": sha,
            "status": "error",
            "error": str(e),
        }, True


def resolve_sha_via_api(
    action: str, sha: str, token: str | None = None, timeout: float = 10.0
) -> dict[str, Any]:
    """Call ``GET /repos/{owner}/{repo}/commits/{sha}``, retrying transient
    failures up to ``MAX_ATTEMPTS`` times with exponential back-off.

    Returns a dict with ``status`` in ``{"ok", "force-pushed", "error"}``.

    Note: in live (API) mode the only failure signal exposed by this
    endpoint is 404 / 422 → ``force-pushed`` / SHA missing. Distinguishing
    a *dangling* commit (200 OK but no reachable tag/branch) requires
    a second call to ``/repos/.../git/matching-refs/...`` and is left
    as a future expansion. The ``dangling`` status is therefore only
    produced today by the ``--offline`` mode against a baseline that
    does not allowlist the (action, sha) tuple — useful for unit tests
    and for catching pins that fall out of the allowlist after the
    weekly --update-baseline run.
    """
    result: dict[str, Any] = {}
    for attempt in range(MAX_ATTEMPTS):
        result, retryable = _lookup_once(action, sha, token, timeout)
        if not retryable:
            return result
        if attempt + 1 < MAX_ATTEMPTS:
            time.sleep(RETRY_BACKOFF * (2**attempt))
    result["error"] = f"{result.get('error', '')} (after {MAX_ATTEMPTS} attempts)"
    return result


def load_baseline(path: Path) -> dict[str, Any]:
    """Load baseline JSON; return a default skeleton if absent."""
    if not path.exists():
        return {
            "schema_version": 1,
            "generated_at": "1970-01-01T00:00:00Z",
            "expected_total_pins": 0,
            "allowlist": [],
            "ignore_actions": [],
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported baseline schema_version: {data.get('schema_version')} "
            f"in {path} (expected 1)",
        )
    return data


def write_baseline(
    path: Path, pins: list[tuple[str, str]], results: list[dict[str, Any]]
) -> None:
    """Rewrite baseline JSON from current scan results."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    allowlist = [
        {
            "action": r["action"],
            "sha": r["sha"],
            "resolved_tag": r.get("resolved_tag", "(commit-only)"),
            "verified_at": now,
        }
        for r in results
        if r["status"] == "ok"
    ]
    existing_ignore: list[str] = []
    if path.exists():
        try:
            existing_ignore = load_baseline(path).get("ignore_actions", []) or []
        except (json.JSONDecodeError, ValueError):
            existing_ignore = []
    baseline = {
        "schema_version": 1,
        "generated_at": now,
        "expected_total_pins": len(pins),
        "allowlist": sorted(allowlist, key=lambda a: (a["action"], a["sha"])),
        "ignore_actions": sorted(set(existing_ignore)),
    }
    path.write_text(
        json.dumps(baseline, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def emit_collected_log(pins: list[tuple[str, str]]) -> None:
    """Print the silent-zero defensive log to stderr (always)."""
    if pins:
        summary = " ".join(f"{a}@{s[:7]}" for a, s in pins[:5])
        suffix = " ..." if len(pins) > 5 else ""
    else:
        summary = "(none)"
        suffix = ""
    print(
        f"Collected pins ({len(pins)} actions): {summary}{suffix}",
        file=sys.stderr,
    )


def render_report(results: list[dict[str, Any]], baseline: dict[str, Any]) -> str:
    """Build the markdown report shown as sticky comment / step summary."""
    lines = ["## Action SHA drift report", ""]
    expected = baseline.get("expected_total_pins", 0)
    total = len(results)
    summary: dict[str, int] = {}
    for r in results:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    lines.append(
        f"**Collected pins ({total} actions)** — expected_total_pins={expected}",
    )
    lines.append("")
    lines.append("| Action | Pinned SHA | Resolved | Status |")
    lines.append("|--------|------------|----------|--------|")
    for r in sorted(
        results,
        key=lambda x: (0 if x["status"] == "ok" else 1, x["action"]),
    ):
        resolved = r.get("resolved_tag", "—")
        sha_short = r["sha"][:7]
        raw = r["status"]
        status = "OK" if raw == "ok" else raw.upper()
        lines.append(
            f"| `{r['action']}` | `{sha_short}` | {resolved} | **{status}** |",
        )
    lines.append("")
    parts = [f"total={total}"]
    for k in ("ok", "dangling", "force-pushed", "ignored", "error"):
        if summary.get(k, 0) > 0:
            parts.append(f"{k}={summary[k]}")
    lines.append("Summary: " + ", ".join(parts))
    return "\n".join(lines) + "\n"


def run_drift_check(
    pins: list[tuple[str, str]],
    baseline: dict[str, Any],
    resolver: Callable[[str, str], dict[str, Any]],
    sleep_between: float = 0.0,
) -> list[dict[str, Any]]:
    """Apply ignore_actions, dispatch resolver for the rest, return results."""
    ignore_actions = set(baseline.get("ignore_actions", []) or [])
    results: list[dict[str, Any]] = []
    for action, sha in pins:
        if action in ignore_actions:
            results.append({"action": action, "sha": sha, "status": "ignored"})
            continue
        result = resolver(action, sha)
        if not isinstance(result, dict) or "status" not in result:
            raise TypeError(
                f"resolver must return dict with 'status'; got {type(result)}",
            )
        result.setdefault("action", action)
        result.setdefault("sha", sha)
        results.append(result)
        if sleep_between > 0:
            time.sleep(sleep_between)
    return results


def _offline_resolver(baseline: dict[str, Any]) -> Callable[[str, str], dict[str, Any]]:
    """Build a resolver that uses the baseline allowlist as the source of truth."""
    allowed = {(a["action"], a["sha"]): a for a in baseline.get("allowlist", [])}

    def resolve(action: str, sha: str) -> dict[str, Any]:
        match = allowed.get((action, sha))
        if match is None:
            return {
                "action": action,
                "sha": sha,
                "status": "dangling",
                "error": "not in baseline allowlist",
            }
        return {
            "action": action,
            "sha": sha,
            "status": "ok",
            "resolved_tag": match.get("resolved_tag", "(commit-only)"),
        }

    return resolve


def _api_resolver(token: str | None) -> Callable[[str, str], dict[str, Any]]:
    def resolve(action: str, sha: str) -> dict[str, Any]:
        return resolve_sha_via_api(action, sha, token=token)

    return resolve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Verify GitHub Actions SHA pins are still alive upstream.",
    )
    p.add_argument(
        "--baseline", type=Path, default=DEFAULT_BASELINE, help="Baseline JSON path."
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Scan this tree's .github/workflows and .github/actions (tests).",
    )
    p.add_argument(
        "--update-baseline",
        action="store_true",
        help="Re-scan + rewrite baseline JSON from results.",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Skip GitHub API; treat baseline allowlist as truth.",
    )
    p.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write markdown report to this path (also stdout).",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.05,
        help="Sleep between API calls (s); set 0 for tests.",
    )
    args = p.parse_args(argv)

    workflows_dir = args.repo_root / ".github/workflows"
    if not workflows_dir.is_dir():
        print(f"ERROR: {workflows_dir} not found", file=sys.stderr)
        return 1

    if not collect_uses(args.repo_root):
        print(
            "ERROR: discovery found 0 uses: lines — the scan range or USES_RE "
            "is broken (see action_uses.py)",
            file=sys.stderr,
        )
        return 1

    pins = collect_sha_pins(args.repo_root)
    emit_collected_log(pins)

    baseline = load_baseline(args.baseline)

    if args.offline:
        resolver = _offline_resolver(baseline)
        sleep_between = 0.0
    else:
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        resolver = _api_resolver(token)
        sleep_between = args.sleep

    results = run_drift_check(pins, baseline, resolver, sleep_between)
    errors = [r for r in results if r["status"] == "error"]

    if args.update_baseline:
        if errors:
            print(
                f"ERROR: {len(errors)} pin(s) could not be verified; refusing to "
                f"rewrite {args.baseline} from a partial scan:",
                file=sys.stderr,
            )
            for r in errors:
                print(
                    f"  {r['action']}@{r['sha'][:7]}: {r.get('error', '')}",
                    file=sys.stderr,
                )
            return 1
        write_baseline(args.baseline, pins, results)
        ok_count = sum(1 for r in results if r["status"] == "ok")
        print(
            f"Wrote baseline to {args.baseline}: "
            f"{ok_count} ok pin(s), expected_total_pins={len(pins)}",
            file=sys.stderr,
        )
        return 0

    report = render_report(results, baseline)
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    print(report)

    failed = False
    expected = int(baseline.get("expected_total_pins", 0) or 0)
    if expected > 0 and len(pins) < expected * SILENT_ZERO_RATIO:
        failed = True
        print(
            f"::error::Collected pins ({len(pins)}) is less than "
            f"{SILENT_ZERO_RATIO:.0%} of expected_total_pins ({expected}). "
            "Either discovery broke (workflow paths / regex) or SHA pins were "
            "removed on purpose — then run --update-baseline and commit "
            f"{DEFAULT_BASELINE.name} in the same change.",
            file=sys.stderr,
        )

    if errors:
        failed = True
        print(
            f"::error::{len(errors)} SHA pin(s) could not be verified after "
            f"{MAX_ATTEMPTS} attempts (network / rate limit / API outage). An "
            "unverified pin is not a passing pin; re-run the job.",
            file=sys.stderr,
        )
        for r in errors:
            print(
                f"  {r['action']}@{r['sha'][:7]}: {r.get('error', '')}", file=sys.stderr
            )

    drift_count = sum(1 for r in results if r["status"] in ("dangling", "force-pushed"))
    if drift_count > 0:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
