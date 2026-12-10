#!/usr/bin/env python3
"""Evaluate one administrator-enrolled CircleCI Linux cutover receipt.

This is the production-shaped admission boundary for a future one-job
cutover. It deliberately has no JSON-evidence input: when enabled, a caller
must provide a typed ``CircleCIReceipt`` collected from the fixed provider API
and the selector must match every immutable PR/provider identity.

The current repository does not wire this into a live workflow. It is a
trusted read-only adapter behind an inactive selector, so it cannot disable a
GitHub job, trigger CircleCI, publish a status, or change branch protection.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any


# ``python scripts/admit_circleci_cutover.py`` is a supported smoke-test form;
# make the repository package importable before loading the shared adapters.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if TYPE_CHECKING:
    from scripts.build_circleci_receipt import CircleCIReceipt


DEFAULT_SELECTOR = (
    Path(__file__).resolve().parents[1] / "docs/spec/circleci-cutover-selector.toml"
)
PROJECT = "ayutaz/piper-plus"
SHA_RE = r"^[0-9a-f]{40}$"
SELECTOR_KEYS = frozenset(
    {
        "enabled",
        "project",
        "base_ref",
        "pr_number",
        "base_sha",
        "head_sha",
        "merge_sha",
        "pipeline_id",
        "workflow_id",
        "job_id",
    }
)


class AdmissionError(ValueError):
    """A selector is not safe to use."""


def _full_sha(value: object, label: str) -> bool:
    import re

    return isinstance(value, str) and re.fullmatch(SHA_RE, value) is not None


@dataclass(frozen=True)
class CutoverSelector:
    enabled: bool
    project: str
    base_ref: str
    pr_number: int
    base_sha: str
    head_sha: str
    merge_sha: str
    pipeline_id: str
    workflow_id: str
    job_id: str

    @classmethod
    def from_file(cls, path: Path = DEFAULT_SELECTOR) -> CutoverSelector:
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise AdmissionError(
                "cutover selector is unavailable or malformed"
            ) from exc
        values = data.get("selector") if isinstance(data, dict) else None
        if not isinstance(values, dict) or set(values) != SELECTOR_KEYS:
            raise AdmissionError("cutover selector keys are not the approved set")
        enabled = values.get("enabled")
        if type(enabled) is not bool:
            raise AdmissionError("cutover selector enabled flag is malformed")
        if values.get("project") != PROJECT or values.get("base_ref") != "dev":
            raise AdmissionError("cutover selector repository or base is not trusted")
        pr_number = values.get("pr_number")
        if type(pr_number) is not int or pr_number < 0:
            raise AdmissionError("cutover selector PR number is malformed")
        text_fields = {
            key: values.get(key)
            for key in (
                "base_sha",
                "head_sha",
                "merge_sha",
                "pipeline_id",
                "workflow_id",
                "job_id",
            )
        }
        if not all(isinstance(value, str) for value in text_fields.values()):
            raise AdmissionError("cutover selector identity fields are malformed")
        selector = cls(
            enabled=enabled,
            project=PROJECT,
            base_ref="dev",
            pr_number=pr_number,
            **text_fields,
        )
        if not enabled:
            if pr_number != 0 or any(text_fields.values()):
                raise AdmissionError(
                    "disabled cutover selector must contain no identity"
                )
            return selector
        if pr_number < 1:
            raise AdmissionError("enabled cutover selector PR number is missing")
        for value, label in (
            (selector.base_sha, "base"),
            (selector.head_sha, "head"),
            (selector.merge_sha, "merge"),
        ):
            if not _full_sha(value, label):
                raise AdmissionError(
                    f"enabled cutover selector {label} SHA is malformed"
                )
        for value, label in (
            (selector.pipeline_id, "pipeline"),
            (selector.workflow_id, "workflow"),
            (selector.job_id, "job"),
        ):
            try:
                uuid.UUID(value)
            except (ValueError, AttributeError) as exc:
                raise AdmissionError(
                    f"enabled cutover selector {label} ID is malformed"
                ) from exc
        return selector

    def matches(self, receipt: CircleCIReceipt) -> bool:
        github = receipt.github
        return (
            github.project == self.project
            and github.base_ref == self.base_ref
            and github.pr_number == self.pr_number
            and github.base_sha == self.base_sha
            and github.head_sha == self.head_sha
            and github.merge_sha == self.merge_sha
            and receipt.pipeline_id == self.pipeline_id
            and receipt.workflow_id == self.workflow_id
            and receipt.job_id == self.job_id
        )


def _fallback(reason: str) -> dict[str, Any]:
    from scripts.decide_circleci_cutover import decide_route

    decision = decide_route(None, {}, enabled=False)
    decision["reason"] = f"{reason}; GitHub Linux fallback remains required"
    return decision


def admit_receipt(
    receipt: CircleCIReceipt,
    selector: CutoverSelector,
    *,
    now: datetime | None = None,
    max_age_seconds: int = 900,
) -> dict[str, Any]:
    """Apply the selector and existing fail-closed policy to a typed receipt."""
    from scripts.decide_circleci_cutover import decide_route

    if not selector.enabled:
        return _fallback("cutover selector is disabled")
    if not selector.matches(receipt):
        return _fallback("cutover selector does not match the typed receipt")
    result = decide_route(
        receipt.as_policy_evidence(),
        receipt.github.as_expected(),
        enabled=True,
        now=now,
        max_age_seconds=max_age_seconds,
    )
    result["selector"] = "exact-protected-dev"
    return result


def inspect_selector_for_head(
    selector: CutoverSelector, head_sha: str
) -> dict[str, Any]:
    """Report selector enrollment without treating enrollment as success.

    The required gate runs this read-only diagnostic after a provider workflow
    completes. It deliberately has no provider receipt, so even an exact head
    match remains on the native GitHub fallback until a future trusted hook
    supplies an API-collected receipt before runner allocation.
    """
    if not selector.enabled:
        return _fallback("cutover selector is disabled") | {
            "selector_head_match": False
        }
    if not _full_sha(head_sha, "workflow head"):
        return _fallback("workflow head SHA is malformed") | {
            "selector_head_match": False
        }
    if selector.head_sha != head_sha:
        return _fallback(
            "cutover selector does not match the completed workflow head"
        ) | {"selector_head_match": False}
    return _fallback(
        "typed CircleCI receipt is required; enrollment is not success"
    ) | {"selector_head_match": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, default=DEFAULT_SELECTOR)
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="Print the inactive selector decision; no receipt input is accepted.",
    )
    parser.add_argument(
        "--shadow-head-sha",
        help="Inspect an exact workflow head for the required-gate diagnostic only.",
    )
    args = parser.parse_args(argv)
    if not args.simulation and args.shadow_head_sha is None:
        parser.error(
            "this inactive adapter has no production CLI; use a typed receipt caller"
        )
    try:
        selector = CutoverSelector.from_file(args.selector)
        if args.shadow_head_sha is not None:
            decision = inspect_selector_for_head(selector, args.shadow_head_sha)
        else:
            decision = _fallback("cutover selector is disabled")
            if selector.enabled:
                decision = _fallback(
                    "a trusted receipt caller is required before production admission"
                )
    except AdmissionError as exc:
        decision = _fallback("cutover selector is unavailable")
        decision["detail"] = str(exc)
    print(json.dumps(decision, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
