"""Tie a contract's implementation files to the runtimes of the registry.

Some contracts list the files that implement their rule
(``[runtime_sources]``, ``[rule_sources]``, ``[[runtime_sources.entries]]``)
and their consumer tests in ``[[consumers]]`` rows. Before this module the
gates of those contracts kept their own runtime keys (``python_runtime``,
``rust_core`` ...; ``REQUIRED_RULE_SOURCES``), so a runtime added to
``scripts/runtime_registry.py`` was never asked for, and a file could be
deleted from the list while its runtime stayed ``covered``.

``check_implementation_coverage`` maps each file to the registry runtime
whose path prefix holds it (longest prefix) and checks both directions:

* a runtime whose ``[[consumers]]`` row is ``covered`` or ``gap`` has an
  implementation file, or an ``[implementation_via]`` entry naming the
  runtime it reaches the rule through (with a reason);
* a runtime that holds a file the gate verifies has a row that is not
  ``n/a`` (the rule is in its code, so a test must hold it there);
* every file is under a runtime of the registry, except the contract's
  canonical source (the training side is not a runtime).

``consumer_errors`` runs the shared ``[[consumers]]`` and known-difference
checks of ``scripts/contract_consumers.py`` for one contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from contract_consumers import (
    REGISTRY,
    Runtime,
    check_consumers,
    check_known_differences,
    read_registry,
)


VIA_TABLE = "implementation_via"


@dataclass(frozen=True)
class Source:
    """One implementation file of a contract.

    name        the key the contract gives it (shown in messages)
    path        repository-relative path
    implements  counts as the runtime's implementation of the rule
    verified    the gate compares its content with the contract
    """

    name: str
    path: str
    implements: bool = True
    verified: bool = True


def runtime_of(path: str, runtimes: list[Runtime]) -> Runtime | None:
    """The registry runtime whose path prefix holds ``path`` (longest prefix)."""
    best: Runtime | None = None
    for runtime in runtimes:
        if path.startswith(runtime.path) and (
            best is None or len(runtime.path) > len(best.path)
        ):
            best = runtime
    return best


def _row_status(contract: dict) -> dict[str, str]:
    status: dict[str, str] = {}
    rows = contract.get("consumers")
    if not isinstance(rows, list):
        return status
    for row in rows:
        if not isinstance(row, dict):
            continue
        labels = row.get("runtime")
        labels = labels if isinstance(labels, list) else [labels]
        for label in labels:
            if isinstance(label, str) and isinstance(row.get("status"), str):
                status.setdefault(label, row["status"])
    return status


def check_implementation_coverage(
    contract_rel: str,
    contract: dict,
    sources: list[Source],
    runtimes: list[Runtime],
    *,
    section: str,
    canonical: str | None = None,
) -> list[str]:
    """Return one message per mismatch between implementation files and rows."""
    errors: list[str] = []
    labels = {r.label: r for r in runtimes}
    owners: dict[str, list[Source]] = {}
    for source in sources:
        runtime = runtime_of(source.path, runtimes)
        if runtime is None:
            if canonical is not None and source.path == canonical:
                continue
            errors.append(
                f"{contract_rel}: [{section}] {source.name} = {source.path} is under no "
                f"runtime of {REGISTRY}; add the runtime there or fix the path"
            )
            continue
        owners.setdefault(runtime.label, []).append(source)

    status = _row_status(contract)
    implementing = {
        label for label, files in owners.items() if any(s.implements for s in files)
    }

    via_table = contract.get(VIA_TABLE, {})
    if not isinstance(via_table, dict):
        errors.append(f"{contract_rel}: [{VIA_TABLE}] must be a table")
        via_table = {}
    via: dict[str, str] = {}
    for label, entry in via_table.items():
        at = f"{contract_rel}: [{VIA_TABLE}] {label!r}"
        if label not in labels:
            errors.append(f"{at}: unknown runtime (labels come from {REGISTRY})")
            continue
        if not isinstance(entry, dict):
            errors.append(f'{at}: write {{ via = "<runtime>", reason = "..." }}')
            continue
        target = entry.get("via")
        reason = entry.get("reason")
        if not (isinstance(reason, str) and reason.strip()):
            errors.append(f"{at}: has no reason")
        if target not in labels:
            errors.append(f"{at}: via {target!r} is not a runtime of {REGISTRY}")
            continue
        if label in implementing:
            errors.append(
                f"{at}: the runtime has its own [{section}] file; remove the via entry"
            )
            continue
        if status.get(label) not in ("covered", "gap"):
            errors.append(
                f"{at}: the runtime's [[consumers]] row is {status.get(label)!r}; "
                "a via entry is for a covered or gap runtime"
            )
            continue
        via[label] = target

    def reaches(label: str) -> bool:
        seen: set[str] = set()
        while label not in implementing:
            if label in seen or label not in via:
                return False
            seen.add(label)
            label = via[label]
        return True

    for label, row_status in status.items():
        if label not in labels or row_status not in ("covered", "gap"):
            continue
        if label in via and not reaches(label):
            errors.append(
                f"{contract_rel}: [{VIA_TABLE}] {label!r} -> {via[label]!r} does not reach "
                f"a runtime with a [{section}] file"
            )
        elif label not in via and label not in implementing:
            errors.append(
                f"{contract_rel}: runtime {label!r} has a {row_status!r} row but no "
                f"[{section}] file under {labels[label].path}; list the file that "
                f"implements the rule, or add [{VIA_TABLE}] {label!r} = "
                '{ via = "<runtime>", reason = "..." }'
            )

    for label, files in sorted(owners.items()):
        verified = [s for s in files if s.verified]
        if verified and status.get(label) == "n/a":
            names = ", ".join(f"{s.name} ({s.path})" for s in verified)
            errors.append(
                f"{contract_rel}: runtime {label!r} is n/a but holds the rule in "
                f"{names}; make the row covered or gap"
            )
    return errors


def consumer_errors(
    root: Path, contract_rel: str, contract: dict
) -> tuple[list[str], list[Runtime]]:
    """Return (errors, runtimes) of the shared consumer checks."""
    runtimes, errors = read_registry(root)
    if errors:
        return errors, runtimes
    labels = {r.label for r in runtimes}
    found = check_consumers(root, contract_rel, contract, runtimes=runtimes)
    found += check_known_differences(contract_rel, contract, labels=labels)
    return found, runtimes
