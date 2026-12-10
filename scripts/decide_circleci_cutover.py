#!/usr/bin/env python3
"""Simulate a fail-closed CircleCI/GitHub test-provider routing decision.

This is deliberately a local policy tool. It does not start a run, publish a
status, disable GitHub Actions, or write repository state. The default is the
existing GitHub Linux scripts-tests lane. CircleCI is eligible only when an
independently verified same-repository App result has exact PR identities,
successful workflow/job/test scope, and a fresh completion timestamp.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


TRUSTED_PROJECT = "ayutaz/piper-plus"
TRUSTED_BASE_REF = "dev"
TRUSTED_WORKFLOW = "circleci-pr-merge-ref-pilot"
TRUSTED_JOB = "circleci-linux-script-pilot"
GITHUB_FALLBACK = "github-actions/scripts-tests (ubuntu-latest)"
CIRCLECI_PROVIDER = "circleci"
SIMULATION_MODE = "typed-evidence-consistency-only"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _fallback(reason: str) -> dict[str, Any]:
    return {
        "provider": "github-actions",
        "route": "github_linux_fallback",
        "fallback_job": GITHUB_FALLBACK,
        "evidence_consistent": False,
        "verification_mode": SIMULATION_MODE,
        "reason": reason,
    }


def _blocked(reason: str) -> dict[str, Any]:
    return {
        "provider": "blocked",
        "route": "blocked_genuine_circleci_failure",
        "fallback_job": None,
        "evidence_consistent": True,
        "verification_mode": SIMULATION_MODE,
        "reason": reason,
    }


def _timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} timestamp is malformed") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} timestamp has no timezone")
    return parsed.astimezone(UTC)


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise ValueError(f"{label} SHA is missing or malformed")
    return value


def decide_route(
    evidence: dict[str, Any] | None,
    expected: dict[str, Any],
    *,
    enabled: bool = False,
    now: datetime | None = None,
    max_age_seconds: int = 900,
) -> dict[str, Any]:
    """Return a route; every uncertainty returns the GitHub fallback.

    ``expected`` is the trusted GitHub PR context (repository, PR number,
    base/head/merge SHAs). The evidence is the separately fetched CircleCI
    result. Neither a CircleCI success nor an enrollment token can override a
    mismatched identity or a stale/failing result.
    """
    if not enabled:
        return _fallback("circleci cutover is disabled")
    if not isinstance(evidence, dict):
        return _fallback("circleci evidence is missing")
    if not isinstance(expected, dict):
        return _fallback("trusted GitHub PR context is missing")
    try:
        if expected.get("project") != TRUSTED_PROJECT:
            raise ValueError("trusted project mismatch")
        if expected.get("head_repo") != TRUSTED_PROJECT:
            raise ValueError("trusted head repository mismatch")
        if expected.get("base_ref") != TRUSTED_BASE_REF:
            raise ValueError("base branch mismatch")
        _sha(expected.get("base_sha"), "expected base")
        _sha(expected.get("head_sha"), "expected head")
        _sha(expected.get("merge_sha"), "expected merge")
        if type(expected.get("pr_number")) is not int or expected["pr_number"] < 1:
            raise ValueError("PR number missing")

        if evidence.get("provider") != "github_app":
            raise ValueError("CircleCI provider is not GitHub App")
        if evidence.get("project") != TRUSTED_PROJECT:
            raise ValueError("CircleCI project mismatch")
        if evidence.get("head_repo") != TRUSTED_PROJECT:
            raise ValueError("CircleCI head repository is not same-repository")
        if evidence.get("workflow") != TRUSTED_WORKFLOW:
            raise ValueError("CircleCI workflow is not the allowlisted pilot")
        if evidence.get("job") != TRUSTED_JOB:
            raise ValueError("CircleCI job is not the allowlisted Linux lane")
        if evidence.get("pr_number") != expected["pr_number"]:
            raise ValueError("PR number mismatch")
        for field in (
            "project",
            "head_repo",
            "base_ref",
            "base_sha",
            "head_sha",
            "merge_sha",
        ):
            evidence_field = "base_ref" if field == "base_ref" else field
            if evidence.get(evidence_field) != expected[field]:
                raise ValueError(f"{field} identity mismatch")
        counts = evidence.get("tests")
        completed = _timestamp(evidence.get("completed_at"), "completion")
        created = _timestamp(evidence.get("created_at"), "creation")
        current = (now or datetime.now(UTC)).astimezone(UTC)
        age = (current - completed).total_seconds()
        if created > completed or age < 0 or age > max_age_seconds:
            raise ValueError("CircleCI result is stale or has invalid timing")

        status = evidence.get("status")
        if status in {"failed", "failure", "canceled", "cancelled", "error"}:
            return _blocked(
                "authenticated CircleCI test result failed; diagnose before override"
            )
        if status != "success":
            raise ValueError("CircleCI result is missing or not successful")
        if not isinstance(counts, dict):
            raise ValueError("CircleCI test scope is missing")
        passed, skipped, failed = (
            counts.get("passed"),
            counts.get("skipped"),
            counts.get("failed"),
        )
        total = counts.get("total")
        if not all(type(v) is int and v >= 0 for v in (total, passed, skipped, failed)):
            raise ValueError("CircleCI test counts are malformed")
        if passed <= 0:
            raise ValueError("CircleCI test scope has no executed passing tests")
        if failed != 0:
            return _blocked("authenticated CircleCI test result contains failures")
        if total != passed + skipped:
            raise ValueError("CircleCI test scope is not a complete success")
    except (ValueError, TypeError) as exc:
        return _fallback(str(exc))

    return {
        "provider": CIRCLECI_PROVIDER,
        "route": "circleci_verified_exact_result",
        "fallback_job": GITHUB_FALLBACK,
        "evidence_consistent": True,
        "verification_mode": SIMULATION_MODE,
        "reason": "fresh exact same-repository PR result verified",
        "tests": counts,
        "age_seconds": round(age, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="Required: this CLI accepts local typed evidence for simulation only.",
    )
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--max-age-seconds", type=int, default=900)
    args = parser.parse_args(argv)
    if not args.simulation:
        parser.error(
            "--simulation is required; production must use an authenticated typed receipt"
        )
    try:
        expected = json.loads(args.expected.read_text(encoding="utf-8"))
        evidence = (
            json.loads(args.evidence.read_text(encoding="utf-8"))
            if args.evidence is not None
            else None
        )
        decision = decide_route(
            evidence,
            expected,
            enabled=args.enable,
            max_age_seconds=args.max_age_seconds,
        )
    except (OSError, json.JSONDecodeError, ValueError):
        decision = _fallback("local evidence input unavailable or malformed")
    print(json.dumps(decision, sort_keys=True))
    return 0 if decision["provider"] in {"github-actions", "circleci", "blocked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
