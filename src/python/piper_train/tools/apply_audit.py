"""Write a filtered copy of a dataset from ``audit_dataset`` decisions.

``piper_train.tools.audit_dataset`` only reads a dataset and writes
``audit.jsonl`` (one record per row with a ``decision``). This tool applies
those decisions: it writes a new directory holding

* ``dataset.jsonl`` -- the rows whose decision is not excluded, in input
  order, with every other field and the field order unchanged. Relative paths
  (``audio_path``, ``wav_path``, ``audio_norm_path``, ``audio_spec_path``,
  ``speaker_embedding_path``, ``f0_path``) become absolute against the source
  directory, because training resolves them against the directory of
  ``dataset.jsonl`` (``PiperDataset.load_utterance``).
* ``config.json`` -- a byte-for-byte copy. ``num_speakers`` and
  ``speaker_id_map`` are not renumbered even when a speaker loses every row:
  a speaker id is an index into the model's speaker embedding.
* ``apply_audit.json`` -- what was dropped (line, id, decision, reasons), the
  counts per decision and reason, the audit's ``tool`` block (git commit,
  thresholds hash) and the row counts before and after.

Rows and records are matched by ``(split, id)`` with the audit's id rule (see
``utterance_id``). A row without a record, a record without a row, a
duplicated ``(split, id)``, or a record whose ``audio_path`` differs from the
row's means the audit is stale or of other data, and is an error
(``--allow-unaudited`` keeps unaudited rows and ignores records without a row,
and lists both in the record).

Rows can also be dropped by external exclusion lists (``--exclude-ids FILE``,
repeatable), e.g. transcript mismatches found by an ASR run or by the
CML-TTS Levenshtein scores. A list holds one entry per line with three
fields:

* ``split`` -- entries of other splits than ``--split`` are ignored (as
  audit records are);
* ``id`` -- the row's id by the audit's rule (``utterance_id``: ``id``, else
  ``utt_id``, else ``audio_path`` / ``wav_path``), as a string;
* ``reason`` -- a non-empty string, recorded with the dropped row.

The format is chosen by the suffix: ``.jsonl`` holds one JSON object per line
(``{"split": "train", "id": "wav/a.wav", "reason": "asr_cer_high"}``; other
keys are ignored), ``.tsv`` starts with a header line naming the columns
(``split``, ``id`` and ``reason`` in any order; other columns are ignored)
and splits on tabs without quoting. Blank lines are skipped. An id that is in
a list but not in the dataset, or an ``(split, id)`` listed more than once (in
one list or across lists), is an error (``--allow-missing-exclude-ids`` lists
ids without a row in the record instead). A listed row is dropped whatever its
audit decision; it is recorded under ``excluded_by_list`` (row line and id,
list path and line, reason, audit decision), separately from ``excluded``
(rows dropped by an audit decision), and each list's path and sha256 are
recorded under ``exclude_ids``. A row dropped by both appears in both, and is
counted once in ``rows_excluded``.

The record holds no time stamp and no output path: two runs on the same
inputs write byte-identical ``dataset.jsonl`` and ``apply_audit.json``.

The inputs are only read. The output directory must not be the source
directory or inside it, and must be missing or empty.

Usage::

    python -m piper_train.tools.apply_audit \\
        --dataset-dir /path/to/training_dir \\
        --audit audit/audit.jsonl \\
        --output-dir /path/to/training_dir_filtered \\
        --exclude reject,review \\
        --exclude-ids asr_mismatch.tsv

Exit status 0 on success, 2 on an input error (as ``audit_dataset``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any


_LOGGER = logging.getLogger("piper_train.tools.apply_audit")

TOOL_NAME = "piper_train.tools.apply_audit"
RECORD_NAME = "apply_audit.json"
EXCLUDABLE = ("reject", "review")

# Path fields of a dataset row: written by ``piper_train.preprocess``
# (``audio_path`` / ``audio_norm_path`` / ``audio_spec_path`` / ``f0_path``),
# added by the speaker-embedding tools (``speaker_embedding_path``) and read
# by the audit as an alternative audio field (``wav_path``).
PATH_FIELDS = (
    "audio_path",
    "wav_path",
    "audio_norm_path",
    "audio_spec_path",
    "speaker_embedding_path",
    "f0_path",
)


class InputError(Exception):
    """An input that cannot be applied (exit status 2)."""


def utterance_id(row: dict[str, Any]) -> str:
    """The id ``audit_dataset`` gives a JSONL row.

    Must stay equal to ``audit_dataset._jsonl_items``::

        raw = str(row.get("audio_path") or row.get("wav_path") or "")
        utt_id = str(row.get("id") or row.get("utt_id") or raw)

    (``tests/test_apply_audit.py::test_utterance_id_matches_the_audit_reader``
    compares the two on the same rows.)
    """
    raw = str(row.get("audio_path") or row.get("wav_path") or "")
    return str(row.get("id") or row.get("utt_id") or raw)


def _audio_field(row: dict[str, Any]) -> str:
    return str(row.get("audio_path") or row.get("wav_path") or "")


def _read_jsonl_objects(path: Path, what: str) -> list[tuple[int, dict[str, Any]]]:
    """``(line number, object)`` of every non-blank line; anything else errors."""
    out: list[tuple[int, dict[str, Any]]] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise InputError(
                    f"{what} {path}:{lineno}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise InputError(f"{what} {path}:{lineno}: not a JSON object")
            out.append((lineno, obj))
    return out


def _absolute(row: dict[str, Any], base: Path) -> dict[str, Any]:
    """The row with relative path fields made absolute against ``base``."""
    new = dict(row)  # keeps the key order
    for key in PATH_FIELDS:
        value = new.get(key)
        if isinstance(value, str) and value and not Path(value).is_absolute():
            new[key] = str(base / value)
    return new


def _parse_exclude(spec: str) -> list[str]:
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        raise InputError("--exclude needs at least one of: " + ", ".join(EXCLUDABLE))
    unknown = sorted(set(names) - set(EXCLUDABLE))
    if unknown:
        raise InputError(
            f"--exclude accepts {', '.join(EXCLUDABLE)}; got {', '.join(unknown)}"
        )
    return [d for d in EXCLUDABLE if d in names]


def _check_output_dir(output: Path, source: Path) -> None:
    out = output.resolve()
    src = source.resolve()
    if out == src or out.is_relative_to(src):
        raise InputError(
            f"refusing to write into the source dataset directory: {output}"
        )
    if out.exists():
        if not out.is_dir():
            raise InputError(f"output exists and is not a directory: {output}")
        if any(out.iterdir()):
            raise InputError(f"output directory is not empty: {output}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


EXCLUDE_ID_FIELDS = ("split", "id", "reason")


def _read_exclude_ids(
    path: Path,
) -> tuple[str, bytes, list[tuple[int, dict[str, str]]]]:
    """``(format, file bytes, [(line, {split, id, reason})])`` of a list.

    The bytes that are parsed are the bytes that are hashed.
    """
    if not path.is_file():
        raise InputError(f"exclusion list not found: {path}")
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in ("jsonl", "tsv"):
        raise InputError(
            f"exclusion list {path}: unknown format {path.suffix!r} "
            "(use a .jsonl or .tsv file)"
        )
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError(f"exclusion list {path}: not UTF-8: {exc}") from exc
    entries: list[tuple[int, dict[str, str]]] = []
    columns: dict[str, int] | None = None
    width = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        where = f"exclusion list {path}:{lineno}"
        if fmt == "jsonl":
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                raise InputError(f"{where}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise InputError(f"{where}: not a JSON object")
            values = {key: obj.get(key) for key in EXCLUDE_ID_FIELDS}
        else:
            cells = raw.split("\t")
            if columns is None:
                if not set(EXCLUDE_ID_FIELDS) <= set(cells) or len(set(cells)) != len(
                    cells
                ):
                    raise InputError(
                        f"{where}: the first line must be a header naming the "
                        "columns split, id and reason (each once)"
                    )
                columns = {name: cells.index(name) for name in EXCLUDE_ID_FIELDS}
                width = len(cells)
                continue
            if len(cells) != width:
                raise InputError(
                    f"{where}: {len(cells)} column(s), the header has {width}"
                )
            values = {key: cells[i] for key, i in columns.items()}
        for key in EXCLUDE_ID_FIELDS:
            if not isinstance(values[key], str) or not values[key]:
                raise InputError(f"{where}: no non-empty string {key!r}")
        entries.append((lineno, values))  # type: ignore[arg-type]
    if fmt == "tsv" and columns is None:
        raise InputError(f"exclusion list {path}: no header line")
    return fmt, data, entries


def apply(
    dataset_dir: Path,
    audit_path: Path,
    output_dir: Path,
    exclude: Sequence[str],
    split: str,
    allow_unaudited: bool = False,
    exclude_ids: Sequence[Path] = (),
    allow_missing_exclude_ids: bool = False,
) -> dict[str, Any]:
    """Write the filtered copy and return the record written beside it."""
    manifest = dataset_dir / "dataset.jsonl"
    config = dataset_dir / "config.json"
    for path in (manifest, config):
        if not path.is_file():
            raise InputError(f"missing {path}")
    if not audit_path.is_file():
        raise InputError(f"audit not found: {audit_path}")
    _check_output_dir(output_dir, dataset_dir)

    # Records of the chosen split, by id.
    records: dict[str, dict[str, Any]] = {}
    tools: set[str] = set()
    tool: dict[str, Any] = {}
    for lineno, rec in _read_jsonl_objects(audit_path, "audit"):
        for key in ("id", "split", "decision"):
            if not isinstance(rec.get(key), str):
                raise InputError(f"audit {audit_path}:{lineno}: no string {key!r}")
        rec_tool = rec.get("tool") if isinstance(rec.get("tool"), dict) else {}
        tools.add(json.dumps(rec_tool, sort_keys=True))
        tool = rec_tool
        if rec["split"] != split:
            continue
        if rec["id"] in records:
            raise InputError(
                f"audit lists ({split!r}, {rec['id']!r}) more than once: "
                "cannot tell which decision applies"
            )
        records[rec["id"]] = rec
    if len(tools) > 1:
        raise InputError(
            f"audit {audit_path} mixes records of different audit runs "
            "(tool revision or thresholds differ)"
        )
    if not records:
        raise InputError(f"audit has no record of split {split!r}")

    # Entries of the exclusion lists for the chosen split, by id.
    listed: dict[str, dict[str, Any]] = {}
    lists: list[dict[str, Any]] = []
    for list_path in exclude_ids:
        fmt, data, entries = _read_exclude_ids(list_path)
        resolved = str(list_path.resolve())
        of_split = 0
        for lineno, entry in entries:
            if entry["split"] != split:
                continue
            of_split += 1
            prev = listed.get(entry["id"])
            if prev is not None:
                raise InputError(
                    f"exclusion list {list_path}:{lineno}: ({split!r}, "
                    f"{entry['id']!r}) is already listed at "
                    f"{prev['list']}:{prev['list_line']}; list each id once"
                )
            listed[entry["id"]] = {
                "list": resolved,
                "list_line": lineno,
                "reason": entry["reason"],
            }
        lists.append(
            {
                "path": resolved,
                "sha256": hashlib.sha256(data).hexdigest(),
                "format": fmt,
                "entries": len(entries),
                "entries_of_split": of_split,
                "ids_without_row": [],
            }
        )

    base = dataset_dir.resolve()
    rows = _read_jsonl_objects(manifest, "dataset")
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    excluded_by_list: list[dict[str, Any]] = []
    unaudited: list[dict[str, Any]] = []
    for lineno, row in rows:
        utt = utterance_id(row)
        if utt in seen:
            raise InputError(
                f"dataset {manifest}:{lineno}: id {utt!r} appears more than once"
            )
        seen.add(utt)
        rec = records.get(utt)
        if rec is None:
            if not allow_unaudited:
                raise InputError(
                    f"dataset {manifest}:{lineno}: no audit record for "
                    f"({split!r}, {utt!r}); the audit is stale or of other data "
                    "(rerun the audit, or pass --allow-unaudited to keep such rows)"
                )
        elif "audio_path" in rec and rec["audio_path"] != _audio_field(row):
            raise InputError(
                f"dataset {manifest}:{lineno}: id {utt!r} has audio "
                f"{_audio_field(row)!r} but the audit record has "
                f"{rec['audio_path']!r}; the audit is stale"
            )
        hit = listed.get(utt)
        if hit is not None:
            excluded_by_list.append(
                {
                    "line": lineno,
                    "id": utt,
                    **hit,
                    "audit_decision": None if rec is None else rec["decision"],
                }
            )
        if rec is None:
            # A listed unaudited row is dropped (excluded_by_list, decision null).
            if hit is None:
                unaudited.append({"line": lineno, "id": utt})
                kept.append(_absolute(row, base))
            continue
        if rec["decision"] in exclude:
            reasons = rec.get("reasons") if isinstance(rec.get("reasons"), list) else []
            excluded.append(
                {
                    "line": lineno,
                    "id": utt,
                    "decision": rec["decision"],
                    "reasons": [str(r) for r in reasons],
                }
            )
        elif hit is None:
            kept.append(_absolute(row, base))

    orphans = sorted(set(records) - seen)
    if orphans and not allow_unaudited:
        raise InputError(
            f"audit has {len(orphans)} record(s) of split {split!r} with no row "
            f"in {manifest} (first: {orphans[0]!r}); the audit is stale or of "
            "other data"
        )

    missing = [utt for utt in listed if utt not in seen]
    if missing and not allow_missing_exclude_ids:
        first = listed[missing[0]]
        raise InputError(
            f"exclusion lists have {len(missing)} id(s) of split {split!r} with "
            f"no row in {manifest} (first: {missing[0]!r} at "
            f"{first['list']}:{first['list_line']}); the list is of other data "
            "(pass --allow-missing-exclude-ids to ignore such ids)"
        )
    for info in lists:
        info["ids_without_row"] = sorted(
            utt for utt in missing if listed[utt]["list"] == info["path"]
        )
    dropped = {e["line"] for e in excluded} | {e["line"] for e in excluded_by_list}

    record = {
        "tool": TOOL_NAME,
        "dataset_dir": str(base),
        "audit": str(audit_path.resolve()),
        "split": split,
        "exclude": list(exclude),
        "audit_tool": {
            key: tool.get(key)
            for key in ("name", "git_commit", "thresholds_version", "thresholds_sha256")
        },
        "config_sha256": _sha256(config),
        "rows_in": len(rows),
        "rows_out": len(kept),
        "rows_excluded": len(dropped),
        "excluded_by_decision": dict(
            sorted(Counter(e["decision"] for e in excluded).items())
        ),
        "excluded_by_reason": dict(
            sorted(Counter(r for e in excluded for r in e["reasons"]).items())
        ),
        "unaudited_rows_kept": unaudited,
        "audit_records_without_row": orphans,
        "excluded": excluded,
        "exclude_ids": lists,
        "excluded_by_list_reason": dict(
            sorted(Counter(e["reason"] for e in excluded_by_list).items())
        ),
        "excluded_by_list": excluded_by_list,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config, output_dir / "config.json")
    with open(output_dir / "dataset.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in kept:
            # ensure_ascii=True as piper_train.preprocess writes it.
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    with open(output_dir / RECORD_NAME, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m piper_train.tools.apply_audit",
        description="Write a filtered copy of a dataset from audit_dataset decisions.",
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="source directory with dataset.jsonl and config.json",
    )
    p.add_argument(
        "--audit", type=Path, required=True, help="audit.jsonl of audit_dataset"
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="new directory (missing or empty, not inside --dataset-dir)",
    )
    p.add_argument(
        "--exclude",
        default="reject",
        help="comma-separated decisions to drop: reject, review (default: reject)",
    )
    p.add_argument(
        "--split",
        default="train",
        help="split of the audit records to apply (audit_dataset --dataset-split; "
        "default: train)",
    )
    p.add_argument(
        "--allow-unaudited",
        action="store_true",
        help="keep rows without an audit record and ignore records without a row "
        "(both are listed in apply_audit.json) instead of failing",
    )
    p.add_argument(
        "--exclude-ids",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="also drop the rows listed in FILE (.jsonl or .tsv with split, id "
        "and reason per entry; see the module docstring); repeatable",
    )
    p.add_argument(
        "--allow-missing-exclude-ids",
        action="store_true",
        help="ignore listed ids with no row in the dataset (listed in "
        "apply_audit.json) instead of failing",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parser().parse_args(argv)
    try:
        exclude = _parse_exclude(args.exclude)
        record = apply(
            args.dataset_dir,
            args.audit,
            args.output_dir,
            exclude,
            args.split,
            allow_unaudited=args.allow_unaudited,
            exclude_ids=args.exclude_ids,
            allow_missing_exclude_ids=args.allow_missing_exclude_ids,
        )
    except InputError as exc:
        print(f"apply_audit: error: {exc}", file=sys.stderr)
        return 2
    _LOGGER.info(
        "kept %d of %d rows (excluded %d: %s, by lists %d) -> %s",
        record["rows_out"],
        record["rows_in"],
        record["rows_excluded"],
        record["excluded_by_decision"],
        len(record["excluded_by_list"]),
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
