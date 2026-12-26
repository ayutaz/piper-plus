#!/usr/bin/env python3
"""Tie a contract's own runtime keys to the labels of the runtime registry.

Some contracts key a table by runtime in their own words:
``[api_signatures.wasm_js]``, ``[implementations.cpp]``. Their gates used to
carry a second, hand-written copy of those keys (``RUNTIME_KEY_MAP`` and
``MIN_RUNTIMES`` in the streaming gate, ``EXPECTED_RUNTIMES`` in the SRT
gate, ``REQUIRED_SEGMENTED_RUNTIMES`` in the timing gate), and a runtime
that was in neither list was never asked about.

Now the contract says once, in ``[runtime_labels]``, which runtimes of
``scripts/runtime_registry.py`` each key stands for::

    [runtime_labels]
    python = "Python runtime"
    rust = ["Rust core", "Rust CLI"]

and ``runtime_label_errors`` checks it against the contract's own keys and
its ``[[consumers]]`` rows:

* every key the contract uses has an entry, and every entry is a key the
  contract uses (no key on one side only);
* every label is a registry label, under one key only;
* a runtime the contract pins an implementation for (it is in
  ``[runtime_labels]``) has no ``n/a`` consumer row;
* a runtime whose consumer test is ``covered`` is in ``[runtime_labels]``:
  its tests prove it implements the rule, so the contract pins where. This is
  what keeps a runtime from being dropped quietly: removing its key also
  needs its consumer row changed to ``n/a`` with a reason.

Read without imports beyond the standard library, like the other gate
helpers; the gates run on a bare ``setup-python``.
"""

from __future__ import annotations

from collections.abc import Iterable


TABLE = "runtime_labels"


def normalize_key(name: str) -> str:
    """``wasm-js`` (an ``applies_to`` label) -> ``wasm_js`` (a table key)."""
    return name.replace("-", "_")


def _as_list(value: object) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def consumer_statuses(contract: dict) -> dict[str, str]:
    """``{registry label: status}`` of the contract's ``[[consumers]]`` rows."""
    statuses: dict[str, str] = {}
    rows = contract.get("consumers")
    if not isinstance(rows, list):
        return statuses
    for row in rows:
        if not isinstance(row, dict):
            continue
        for label in _as_list(row.get("runtime")):
            if isinstance(label, str):
                statuses.setdefault(label, str(row.get("status")))
    return statuses


def runtime_labels(contract: dict) -> dict[str, list[str]]:
    """``{key: [registry label, ...]}`` of ``[runtime_labels]`` (empty if absent)."""
    table = contract.get(TABLE)
    if not isinstance(table, dict):
        return {}
    return {key: _as_list(value) for key, value in table.items()}


def runtime_label_errors(
    contract_rel: str,
    contract: dict,
    registry_labels: Iterable[str],
    *,
    keys: Iterable[str],
    used_by: str,
) -> list[str]:
    """Problems with ``[runtime_labels]`` against ``keys`` and the consumer rows.

    ``keys``: the runtime keys the contract's own tables use; ``used_by``
    names where they come from, for the messages (``[api_signatures.*]``).
    """
    known = set(registry_labels)
    table = contract.get(TABLE)
    if not isinstance(table, dict) or not table:
        return [
            f"{contract_rel}: [{TABLE}] is missing or empty -- map each runtime key of "
            f"{used_by} to its labels in scripts/runtime_registry.py"
        ]
    errors: list[str] = []
    mapping = runtime_labels(contract)
    owner: dict[str, str] = {}
    for key, labels in mapping.items():
        if not labels:
            errors.append(f"{contract_rel}: [{TABLE}].{key} names no runtime")
        for label in labels:
            if not isinstance(label, str) or label not in known:
                errors.append(
                    f"{contract_rel}: [{TABLE}].{key}: {label!r} is not a runtime of "
                    "scripts/runtime_registry.py"
                )
            elif label in owner:
                errors.append(
                    f"{contract_rel}: [{TABLE}]: {label!r} is under both "
                    f"{owner[label]!r} and {key!r}"
                )
            else:
                owner[label] = key

    wanted = list(keys)
    if not wanted:
        errors.append(
            f"{contract_rel}: {used_by} names 0 runtimes (a contract that covers no "
            "runtime checks nothing)"
        )
    for key in sorted(set(wanted) - set(mapping)):
        errors.append(
            f"{contract_rel}: {used_by} has {key!r} but [{TABLE}] has no {key!r} -- "
            "say which registry runtimes it is"
        )
    for key in sorted(set(mapping) - set(wanted)):
        errors.append(
            f"{contract_rel}: [{TABLE}].{key} is not a runtime of {used_by} -- "
            "a runtime dropped from the contract must leave both"
        )

    statuses = consumer_statuses(contract)
    for label, key in sorted(owner.items()):
        if statuses.get(label) == "n/a":
            errors.append(
                f"{contract_rel}: {label!r} is in [{TABLE}].{key}, but its "
                "[[consumers]] row says n/a -- a runtime the contract pins an "
                "implementation for is covered or a gap"
            )
    for label, status in sorted(statuses.items()):
        if status == "covered" and label in known and label not in owner:
            errors.append(
                f"{contract_rel}: {label!r} has a covered [[consumers]] row but is "
                f"in no [{TABLE}] entry -- pin its implementation in {used_by}, or "
                'make its row "n/a" with the reason it does not implement the rule'
            )
    return errors
