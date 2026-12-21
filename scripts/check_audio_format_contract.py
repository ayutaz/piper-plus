#!/usr/bin/env python3
"""Drift check for docs/spec/audio-format-contract.toml.

The contract pins canonical WAV invariants (mono int16 LE, sample rate from
[forward_compat]) and the RIFF/WAVE container layout. This script confirms:

1. TOML parses and required top-level tables exist.
2. [format] values are still mono / int16 / little-endian (deviating from
    any of these is a v2.0 break, not a drift fix).
3. [format].sample_rate is a positive rate listed in
    [forward_compat].current_supported_sample_rates, which in turn is a
    subset of planned_supported_sample_rates. The rate is parameterized by
    the contract, so it is not pinned to 22050 here.
4. [format.derived] block_align / byte_rate are arithmetically consistent
    with [format] (drift between them = mis-encoded WAV header).
5. [container.field_order] lists the RIFF/WAVE fields in their canonical
    order and widths, and each offset is the running sum of the widths
    before it: a single shift here corrupts every emitted WAV. The fmt
    fields must add up to [container].fmt_chunk_size and the header to 44
    bytes.
6. Every path in [implementations] still exists on disk, under a runtime
    named in [meta].applies_to; deletion without replacement is a silent
    removal of canonical producer code.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path


# Files this gate reads (Issue #1053). ``toml:`` makes every path the
# contract names (its [implementations] table) an input too, so adding a
# writer to the contract needs no edit here (Issue #1060).
INPUTS = ("toml:docs/spec/audio-format-contract.toml",)
REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/audio-format-contract.toml"

# Byte width of each [container.field_order] width tag.
WIDTH_BYTES = {"ascii4": 4, "u32": 4, "u16": 2}

# The RIFF/WAVE PCM header, field by field, as the WAV format defines it.
# This is fixed by the file format, not by piper-plus, so it is pinned here
# rather than read from the contract it checks.
CANONICAL_FIELDS = [
    ("RIFF", "ascii4"),
    ("RIFF_chunk_size", "u32"),
    ("WAVE", "ascii4"),
    ("fmt_id", "ascii4"),
    ("fmt_size", "u32"),
    ("audio_format", "u16"),
    ("channels", "u16"),
    ("sample_rate", "u32"),
    ("byte_rate", "u32"),
    ("block_align", "u16"),
    ("bit_depth", "u16"),
    ("data_id", "ascii4"),
    ("data_size", "u32"),
    ("PCM_payload", "bytes"),
]
HEADER_BYTES = 44


def _check_sample_rate(fmt: dict, forward_compat: dict) -> list[str]:
    errors: list[str] = []
    sample_rate = fmt.get("sample_rate")
    current = forward_compat.get("current_supported_sample_rates")
    planned = forward_compat.get("planned_supported_sample_rates")
    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        errors.append(
            f"[format].sample_rate must be a positive integer (got {sample_rate!r})"
        )
    if not isinstance(current, list) or not current:
        errors.append(
            "[forward_compat].current_supported_sample_rates must be a non-empty list "
            f"(got {current!r})"
        )
        return errors
    if not isinstance(planned, list):
        errors.append(
            f"[forward_compat].planned_supported_sample_rates must be a list (got {planned!r})"
        )
        return errors
    if sample_rate not in current:
        errors.append(
            f"[format].sample_rate={sample_rate!r} is not in "
            f"[forward_compat].current_supported_sample_rates={current}"
        )
    outside = [rate for rate in current if rate not in planned]
    if outside:
        errors.append(
            f"[forward_compat].current_supported_sample_rates has {outside} that "
            f"[forward_compat].planned_supported_sample_rates={planned} does not"
        )
    return errors


def _check_field_order(fields: object, fmt_chunk_size: object) -> list[str]:
    """Order, widths, and offsets of [container.field_order].fields.

    Each offset must be the sum of the widths before it. Checking only the
    last header field let sample_rate move to offset 26, or byte_rate to 30,
    and still pass (Issue #1060).
    """
    if not isinstance(fields, list) or len(fields) != len(CANONICAL_FIELDS):
        count = len(fields) if isinstance(fields, list) else fields
        return [
            f"[container.field_order].fields must have {len(CANONICAL_FIELDS)} "
            f"entries (got {count!r})"
        ]
    errors: list[str] = []
    expected_offset = 0
    ends: dict[str, int] = {}
    for i, (field, (name, width)) in enumerate(
        zip(fields, CANONICAL_FIELDS, strict=True)
    ):
        if not isinstance(field, dict):
            return errors + [f"field {i} is not a table"]
        if field.get("name") != name or field.get("width") != width:
            return errors + [
                f"field {i} must be {name} ({width}) "
                f"(got {field.get('name')!r} ({field.get('width')!r}))"
            ]
        if field.get("offset") != expected_offset:
            return errors + [
                f"field {name} must be at offset {expected_offset}, the sum of the "
                f"widths before it (got {field.get('offset')!r})"
            ]
        if width == "bytes":
            break
        expected_offset += WIDTH_BYTES[width]
        ends[name] = expected_offset
    if expected_offset != HEADER_BYTES:
        errors.append(
            f"header fields add up to {expected_offset} bytes, not {HEADER_BYTES}"
        )
    fmt_body = ends["bit_depth"] - ends["fmt_size"]
    if fmt_chunk_size != fmt_body:
        errors.append(
            f"[container].fmt_chunk_size={fmt_chunk_size!r} != {fmt_body}, the "
            "width of the fields from audio_format to bit_depth"
        )
    return errors


def _check_implementations(table: object, applies_to: object) -> list[str]:
    if not isinstance(table, dict) or not table:
        return [
            "[implementations] must map each runtime to the files that write its WAV"
        ]
    runtimes = set(applies_to) if isinstance(applies_to, list) else set()
    errors: list[str] = []
    for runtime, paths in table.items():
        if runtime not in runtimes:
            errors.append(
                f"[implementations].{runtime} is not a runtime in [meta].applies_to="
                f"{applies_to!r}"
            )
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(p, str) and p for p in paths)
        ):
            errors.append(
                f"[implementations].{runtime} must be a non-empty list of paths (got {paths!r})"
            )
            continue
        for rel in paths:
            if not (REPO_ROOT / rel).exists():
                errors.append(
                    f"missing canonical implementation file: {rel} "
                    f"(if intentional, update [implementations].{runtime} in "
                    "docs/spec/audio-format-contract.toml)"
                )
    return errors


def main() -> int:
    if not CONTRACT_PATH.exists():
        print(f"ERROR: contract missing: {CONTRACT_PATH}", file=sys.stderr)
        return 1

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    for table in ("meta", "format", "format.derived", "container", "validation"):
        cursor: object = contract
        for part in table.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                errors.append(f"missing required table [{table}]")
                cursor = None
                break
            cursor = cursor[part]

    fmt = contract.get("format", {})
    if fmt.get("bit_depth") != 16:
        errors.append(f"[format].bit_depth must be 16 (got {fmt.get('bit_depth')})")
    if fmt.get("channels") != 1:
        errors.append(f"[format].channels must be 1 (got {fmt.get('channels')})")
    if fmt.get("sample_format") != "int16":
        errors.append(
            f"[format].sample_format must be 'int16' (got {fmt.get('sample_format')!r})"
        )
    if fmt.get("byte_order") != "little-endian":
        errors.append(
            f"[format].byte_order must be 'little-endian' (got {fmt.get('byte_order')!r})"
        )

    errors.extend(_check_sample_rate(fmt, contract.get("forward_compat", {})))

    derived = fmt.get("derived", {})
    sample_rate = fmt.get("sample_rate", 0)
    bit_depth = fmt.get("bit_depth", 0)
    channels = fmt.get("channels", 0)
    expected_block_align = channels * bit_depth // 8
    expected_byte_rate = sample_rate * expected_block_align
    if derived.get("block_align_bytes") != expected_block_align:
        errors.append(
            f"[format.derived].block_align_bytes={derived.get('block_align_bytes')} "
            f"!= channels*bit_depth/8={expected_block_align}"
        )
    if derived.get("byte_rate") != expected_byte_rate:
        errors.append(
            f"[format.derived].byte_rate={derived.get('byte_rate')} "
            f"!= sample_rate*block_align={expected_byte_rate}"
        )

    container = contract.get("container", {})
    if container.get("magic") != "RIFF":
        errors.append(
            f"[container].magic must be 'RIFF' (got {container.get('magic')!r})"
        )
    if container.get("form_type") != "WAVE":
        errors.append(
            f"[container].form_type must be 'WAVE' (got {container.get('form_type')!r})"
        )
    if container.get("audio_format_code") != 1:
        errors.append(
            f"[container].audio_format_code must be 1 (PCM) (got {container.get('audio_format_code')})"
        )
    if container.get("fmt_chunk_size") != 16:
        errors.append(
            f"[container].fmt_chunk_size must be 16 for PCM (got {container.get('fmt_chunk_size')})"
        )

    errors.extend(
        _check_field_order(
            container.get("field_order", {}).get("fields", []),
            container.get("fmt_chunk_size"),
        )
    )

    errors.extend(
        _check_implementations(
            contract.get("implementations"),
            contract.get("meta", {}).get("applies_to", []),
        )
    )

    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print("OK: audio-format-contract.toml schema + invariants validated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
