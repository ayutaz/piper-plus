"""Helpers for the ``--json-input`` JSONL path (phoneme_ids, no G2P).

Spec: ``docs/spec/inference-input-contract.toml`` ``[prosody_features.jsonl]``
(Issue #1086). ``piper_train.infer_onnx.parse_jsonl_prosody_features`` is the
training-side twin; the two packages do not depend on each other.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .input_checks import INT64_MAX, INT64_MIN, short_repr


_PREFIX = "piper-plus: prosody_features: "
_KEYS = ("a1", "a2", "a3")


def _is_int(value: Any) -> bool:
    # JSON true/false decode to bool, which is an int subclass in Python.
    return isinstance(value, int) and not isinstance(value, bool)


def _decode_element(index: int, element: Any) -> list[int]:
    if element is None:
        return [0, 0, 0]
    if isinstance(element, Mapping):
        missing = [k for k in _KEYS if k not in element]
        if missing:
            raise ValueError(
                f"{_PREFIX}invalid-element (element {index} lacks {', '.join(missing)})"
            )
        values = [element[k] for k in _KEYS]
    elif isinstance(element, list):
        if len(element) != 3:
            raise ValueError(
                f"{_PREFIX}wrong-shape-feature-dim (element {index} has "
                f"{len(element)} items, expected 3)"
            )
        values = list(element)
    else:
        raise ValueError(
            f"{_PREFIX}invalid-element (element {index} is "
            f"{type(element).__name__}; expected an object, [a1, a2, a3] or null)"
        )
    for value in values:
        if not _is_int(value):
            raise ValueError(
                f"{_PREFIX}invalid-element (element {index} has non-integer "
                f"value {value!r})"
            )
        if not INT64_MIN <= value <= INT64_MAX:
            # The prosody_features tensor is int64.
            raise ValueError(
                f"{_PREFIX}out-of-range (element {index} has value {value}; "
                "must be within int64)"
            )
    return values


def parse_prosody_features(entry: Mapping[str, Any]) -> list[list[int]] | None:
    """Decode a JSONL line's ``prosody_features`` into ``[a1, a2, a3]`` rows.

    Each element is an object ``{"a1", "a2", "a3"}`` (other keys ignored), an
    array ``[a1, a2, a3]`` of integers, or ``null`` (= ``[0, 0, 0]``); the
    forms may be mixed. Returns one row per phoneme id, or ``None`` when the
    field is absent or ``null`` (no prosody). Lines without ``phoneme_ids``
    (``text`` lines) ignore the field and return ``None``.

    Raises
    ------
    ValueError
        Message starts with ``piper-plus: prosody_features: `` and holds the
        contract code: ``not-a-list``, ``wrong-shape-time-dim``,
        ``wrong-shape-feature-dim``, ``invalid-element`` or
        ``out-of-range`` (a value outside int64).
    """
    if "phoneme_ids" not in entry:
        return None
    field = entry.get("prosody_features")
    if field is None:
        return None
    if not isinstance(field, list):
        raise ValueError(
            f"{_PREFIX}not-a-list (got {type(field).__name__}; expected an "
            "array with one element per phoneme id, or null)"
        )
    num_ids = len(entry["phoneme_ids"])
    if len(field) != num_ids:
        raise ValueError(
            f"{_PREFIX}wrong-shape-time-dim ({len(field)} elements for "
            f"{num_ids} phoneme_ids)"
        )
    return [_decode_element(i, element) for i, element in enumerate(field)]


def parse_jsonl_id(entry: Mapping[str, Any], key: str) -> int | None:
    """A JSONL line's ``speaker_id`` / ``language_id`` (*key*), checked.

    ``docs/spec/onnx-io-signature.toml`` ``[runtime_feed.jsonl_ids]``: a JSON
    integer >= 0. ``null`` or a missing key returns ``None`` ("not given";
    the graph's input is then fed 0 or the CLI default).

    Raises
    ------
    ValueError
        ``piper-plus: <key>: wrong-dtype`` for a string (``"1"``), a float,
        a boolean or any other non-integer; ``piper-plus: <key>:
        out-of-range`` for a negative integer or one past int64 (the sid /
        lid tensors are int64).
    """
    value = entry.get(key)
    if value is None:
        return None
    if not _is_int(value):
        raise ValueError(
            f"piper-plus: {key}: wrong-dtype ({key} must be a JSON integer "
            f">= 0, got {type(value).__name__} {short_repr(value)})"
        )
    if value < 0:
        raise ValueError(
            f"piper-plus: {key}: out-of-range ({key} must be >= 0, got {value})"
        )
    if value > INT64_MAX:
        raise ValueError(
            f"piper-plus: {key}: out-of-range ({key} must be <= {INT64_MAX}, "
            f"got {value})"
        )
    return value
