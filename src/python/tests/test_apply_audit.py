"""Tests for ``piper_train.tools.apply_audit``.

``apply_audit`` writes a filtered copy of a preprocessed dataset
(``dataset.jsonl`` + ``config.json``) from the decisions of
``piper_train.tools.audit_dataset``: rows whose decision is excluded are
dropped, relative paths become absolute so training reads the copy from its
new directory, ``config.json`` is copied byte for byte, and a small record
(``apply_audit.json``) lists what was dropped. The inputs are never written.

Every test goes through ``main(argv)``. One fixture runs the real audit
(``--no-f0``) so the row <-> record matching is checked against the ids the
audit actually writes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from piper_train.tools import apply_audit, audit_dataset as audit
from piper_train.vits.dataset import PiperDataset


pytestmark = pytest.mark.unit

SR = 22050

CONFIG = {
    "audio": {"sample_rate": SR, "quality": "medium"},
    "num_speakers": 3,
    "speaker_id_map": {"a": 0, "b": 1, "c": 2},
    "num_symbols": 173,
    "language_id_map": {"ja": 0},
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _speech_like(seconds: float = 1.6, f0: float = 150.0) -> np.ndarray:
    """Harmonic bursts with pauses: a ``keep`` candidate for the audit."""
    rng = np.random.default_rng(0)
    n = int(SR * seconds)
    t = np.arange(n) / SR
    phase = 2 * np.pi * f0 * t
    voiced = np.zeros(n)
    for k in range(1, int((SR / 2) / (f0 * 1.05))):
        voiced += np.sin(k * phase) / k
    env = np.zeros(n)
    for start, end in ((0.15, 0.55), (0.65, 1.05), (1.15, 1.45)):
        a, b = int(start * SR), int(end * SR)
        env[a:b] = np.hanning(b - a)
    signal = voiced * env
    signal = 0.5 * signal / np.max(np.abs(signal))
    signal += rng.normal(0.0, 1e-4, n)
    return signal.astype(np.float32)


def _row(name: str, speaker_id: int, *, f0: bool = True, emb: bool = False) -> dict:
    """A ``piper_train.preprocess`` row with relative cache paths."""
    row = {
        "text": f"text of {name}",
        "audio_path": f"wav/{name}.wav",
        "speaker": None,
        "speaker_id": speaker_id,
        "language_id": 0,
        "phonemes": ["a", "b"],
        "phoneme_ids": [1, 5, 6, 2],
        "prosody_ids": None,
        "prosody_features": None,
        "audio_norm_path": f"cache/{name}.norm.pt",
        "audio_spec_path": f"cache/{name}.spec.pt",
        "f0_path": f"cache/{name}.f0.npy" if f0 else None,
    }
    if emb:
        row["speaker_embedding_path"] = f"emb/{name}.npy"
    return row


def _write_dataset(root: Path, rows: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "dataset.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    (root / "config.json").write_text(
        json.dumps(CONFIG, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for row in rows:
        for key in ("audio_norm_path", "audio_spec_path", "f0_path"):
            if row.get(key):
                path = root / row[key]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"cache")
        if row.get("speaker_embedding_path"):
            path = root / row["speaker_embedding_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"emb")
    return root


def _record(row: dict, decision: str, reasons: list[str], split: str = "train"):
    return {
        "id": apply_audit.utterance_id(row),
        "split": split,
        "audio_path": row.get("audio_path") or row.get("wav_path") or "",
        "decision": decision,
        "reasons": reasons,
        "tool": {
            "name": "piper_train.tools.audit_dataset",
            "git_commit": "0123abc",
            "thresholds_version": "1",
            "thresholds_sha256": "f" * 64,
        },
    }


def _write_audit(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return path


@pytest.fixture
def handmade(tmp_path: Path) -> dict:
    """Five rows (keep / reject / review / reject / keep) and their audit."""
    rows = [
        _row("u0", 0),
        _row("u1", 1, emb=True),
        _row("u2", 1, f0=False),
        _row("u3", 2),
        _row("u4", 0),
    ]
    rows[2]["id"] = "explicit-id"  # id overrides audio_path
    root = _write_dataset(tmp_path / "ds", rows)
    records = [
        _record(rows[0], "keep", []),
        _record(rows[1], "reject", ["band_hi_ratio_low", "band_fmax999_low"]),
        _record(rows[2], "review", ["clipping"]),
        _record(rows[3], "reject", ["silent"]),
        _record(rows[4], "keep", []),
    ]
    audit_path = _write_audit(tmp_path / "audit" / "audit.jsonl", records)
    return {"root": root, "rows": rows, "records": records, "audit": audit_path}


def _apply(data: dict, out: Path, *extra: str) -> int:
    return apply_audit.main(
        [
            "--dataset-dir",
            str(data["root"]),
            "--audit",
            str(data["audit"]),
            "--output-dir",
            str(out),
            *extra,
        ]
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# ---------------------------------------------------------------------------
# The id rule is the audit's
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    [
        {"id": "x1", "utt_id": "y1", "audio_path": "wav/a.wav"},
        {"utt_id": "y2", "audio_path": "wav/b.wav"},
        {"audio_path": "wav/c.wav"},
        {"wav_path": "/abs/d.wav"},
        {"id": "", "utt_id": "", "audio_path": "wav/e.wav"},
        {"id": 0, "audio_path": "wav/f.wav"},
        {"id": 17, "audio_path": "wav/g.wav"},
        {"audio_path": "", "wav_path": "wav/h.wav"},
        {"text": "no path at all"},
    ],
)
def test_utterance_id_matches_the_audit_reader(tmp_path, row):
    manifest = tmp_path / "dataset.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    items, invalid = audit.read_items(manifest, "train", "unknown", "unknown")
    assert invalid == 0
    assert [item.id for item in items] == [apply_audit.utterance_id(row)]


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def test_excludes_reject_only_by_default(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u0", "text of u2", "text of u4"]


def test_excludes_reject_and_review(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude", "reject,review") == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u0", "text of u4"]


def test_exclude_rejects_unknown_decisions(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude", "keep") == 2
    assert _apply(handmade, out, "--exclude", "reject,bogus") == 2
    assert _apply(handmade, out, "--exclude", "") == 2
    assert not out.exists()


def test_other_fields_and_their_order_are_kept(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    originals = [handmade["rows"][i] for i in (0, 2, 4)]
    for new, old in zip(kept, originals, strict=True):
        assert list(new) == list(old)
        for key, value in old.items():
            if key not in apply_audit.PATH_FIELDS:
                assert new[key] == value


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def test_relative_paths_become_absolute_and_resolve_from_the_copy(tmp_path):
    rows = [_row("u0", 0, emb=True), _row("u1", 1), _row("u2", 2)]
    abs_audio = str((tmp_path / "elsewhere" / "u1.wav").resolve())
    rows[1]["audio_path"] = abs_audio
    root = _write_dataset(tmp_path / "ds", rows)
    records = [_record(r, "keep", []) for r in rows]
    audit_path = _write_audit(tmp_path / "audit.jsonl", records)
    out = tmp_path / "out"
    data = {"root": root, "audit": audit_path}
    assert _apply(data, out) == 0

    kept = _read_jsonl(out / "dataset.jsonl")
    base = root.resolve()
    assert kept[0]["audio_path"] == str(base / "wav/u0.wav")
    assert kept[0]["speaker_embedding_path"] == str(base / "emb/u0.npy")
    assert kept[1]["audio_path"] == abs_audio  # already absolute: unchanged
    for row in kept:
        for key in apply_audit.PATH_FIELDS:
            if row.get(key):
                assert Path(row[key]).is_absolute(), (key, row[key])

    lines = (out / "dataset.jsonl").read_text("utf-8").splitlines()
    for line in lines:
        utt = PiperDataset.load_utterance(line, out)
        assert utt.audio_norm_path.is_file()
        assert utt.audio_spec_path.is_file()
        assert utt.f0_path is not None and utt.f0_path.is_file()
    first = PiperDataset.load_utterance(lines[0], out)
    assert first.speaker_embedding_path is not None
    assert first.speaker_embedding_path.is_file()


def test_null_paths_stay_null(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert kept[1]["text"] == "text of u2"
    assert kept[1]["f0_path"] is None
    assert "speaker_embedding_path" not in kept[1]


# ---------------------------------------------------------------------------
# config.json, inputs, record
# ---------------------------------------------------------------------------


def test_config_is_copied_byte_for_byte(handmade, tmp_path):
    out = tmp_path / "out"
    # Speaker 2 (u3) disappears entirely; its id is an embedding index and
    # the map must not be renumbered.
    assert _apply(handmade, out) == 0
    src = (handmade["root"] / "config.json").read_bytes()
    assert (out / "config.json").read_bytes() == src


def test_inputs_are_not_modified(handmade, tmp_path):
    before_ds = _tree_digest(handmade["root"])
    before_audit = _tree_digest(handmade["audit"].parent)
    assert _apply(handmade, tmp_path / "out", "--exclude", "reject,review") == 0
    assert _tree_digest(handmade["root"]) == before_ds
    assert _tree_digest(handmade["audit"].parent) == before_audit


def test_record_counts_and_lists_the_dropped_rows(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude", "reject,review") == 0
    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["exclude"] == ["reject", "review"]
    assert record["split"] == "train"
    assert record["rows_in"] == 5
    assert record["rows_out"] == 2
    assert record["rows_excluded"] == 3
    assert record["excluded_by_decision"] == {"reject": 2, "review": 1}
    assert record["excluded_by_reason"] == {
        "band_fmax999_low": 1,
        "band_hi_ratio_low": 1,
        "clipping": 1,
        "silent": 1,
    }
    assert record["audit_tool"] == {
        "name": "piper_train.tools.audit_dataset",
        "git_commit": "0123abc",
        "thresholds_version": "1",
        "thresholds_sha256": "f" * 64,
    }
    assert [(e["line"], e["id"], e["decision"]) for e in record["excluded"]] == [
        (2, "wav/u1.wav", "reject"),
        (3, "explicit-id", "review"),
        (4, "wav/u3.wav", "reject"),
    ]
    assert record["excluded"][0]["reasons"] == [
        "band_hi_ratio_low",
        "band_fmax999_low",
    ]
    cfg = (handmade["root"] / "config.json").read_bytes()
    assert record["config_sha256"] == hashlib.sha256(cfg).hexdigest()
    assert sorted(p.name for p in out.iterdir()) == [
        "apply_audit.json",
        "config.json",
        "dataset.jsonl",
    ]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_refuses_to_write_into_the_source(handmade, tmp_path):
    root = handmade["root"]
    before = _tree_digest(root)
    assert _apply(handmade, root) == 2
    assert _apply(handmade, root / "filtered") == 2
    assert _tree_digest(root) == before
    assert not (root / "filtered").exists()


def test_refuses_a_non_empty_output_dir(handmade, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "dataset.jsonl").write_text("old\n", encoding="utf-8")
    assert _apply(handmade, out) == 2
    assert (out / "dataset.jsonl").read_text("utf-8") == "old\n"
    # An existing empty directory is fine.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _apply(handmade, empty) == 0


def test_refuses_an_output_path_that_is_a_file(handmade, tmp_path):
    out = tmp_path / "out"
    out.write_text("x", encoding="utf-8")
    assert _apply(handmade, out) == 2


def test_missing_inputs_are_errors(handmade, tmp_path):
    data = dict(handmade)
    data["audit"] = tmp_path / "nope.jsonl"
    assert _apply(data, tmp_path / "o1") == 2
    (handmade["root"] / "config.json").unlink()
    assert _apply(handmade, tmp_path / "o2") == 2
    assert not (tmp_path / "o1").exists()
    assert not (tmp_path / "o2").exists()


def test_row_without_audit_record_is_an_error(handmade, tmp_path):
    records = handmade["records"][:-1]  # u4 not audited
    _write_audit(handmade["audit"], records)
    out = tmp_path / "out"
    assert _apply(handmade, out) == 2
    assert not out.exists()


def test_audit_record_without_row_is_an_error(handmade, tmp_path):
    extra = _record(_row("ghost", 0), "keep", [])
    _write_audit(handmade["audit"], [*handmade["records"], extra])
    out = tmp_path / "out"
    assert _apply(handmade, out) == 2
    assert not out.exists()


def test_allow_unaudited_keeps_unaudited_rows_and_records_both_sides(
    handmade, tmp_path
):
    extra = _record(_row("ghost", 0), "reject", ["silent"])
    _write_audit(handmade["audit"], [*handmade["records"][:-1], extra])
    out = tmp_path / "out"
    assert _apply(handmade, out, "--allow-unaudited") == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u0", "text of u2", "text of u4"]
    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["unaudited_rows_kept"] == [{"line": 5, "id": "wav/u4.wav"}]
    assert record["audit_records_without_row"] == ["wav/ghost.wav"]


def test_duplicate_split_and_id_in_the_audit_is_an_error(handmade, tmp_path):
    records = [*handmade["records"], dict(handmade["records"][1], decision="keep")]
    _write_audit(handmade["audit"], records)
    out = tmp_path / "out"
    assert _apply(handmade, out) == 2
    assert not out.exists()


def test_duplicate_id_in_the_dataset_is_an_error(tmp_path):
    rows = [_row("u0", 0), _row("u0", 0)]
    root = _write_dataset(tmp_path / "ds", rows)
    audit_path = _write_audit(tmp_path / "audit.jsonl", [_record(rows[0], "keep", [])])
    data = {"root": root, "audit": audit_path}
    assert _apply(data, tmp_path / "out") == 2


def test_records_of_other_splits_are_ignored_and_split_is_selectable(
    handmade, tmp_path
):
    other = [dict(r, split="eval", decision="reject") for r in handmade["records"]]
    _write_audit(handmade["audit"], [*handmade["records"], *other])
    out = tmp_path / "out"
    assert _apply(handmade, out) == 0
    assert len(_read_jsonl(out / "dataset.jsonl")) == 3
    out2 = tmp_path / "out2"
    assert _apply(handmade, out2, "--split", "eval") == 0
    assert _read_jsonl(out2 / "dataset.jsonl") == []
    out3 = tmp_path / "out3"
    assert _apply(handmade, out3, "--split", "dev") == 2  # no records


def test_audit_path_mismatch_is_an_error(handmade, tmp_path):
    records = [dict(r) for r in handmade["records"]]
    records[2]["audio_path"] = "wav/other.wav"  # explicit id, stale audio
    _write_audit(handmade["audit"], records)
    assert _apply(handmade, tmp_path / "out") == 2


def test_invalid_rows_are_errors(handmade, tmp_path):
    manifest = handmade["root"] / "dataset.jsonl"
    original = manifest.read_text("utf-8")
    with open(manifest, "a", encoding="utf-8") as f:
        f.write("{not json\n")
    assert _apply(handmade, tmp_path / "out") == 2
    manifest.write_text(original, encoding="utf-8")
    assert _apply(handmade, tmp_path / "ok") == 0
    with open(handmade["audit"], "a", encoding="utf-8") as f:
        f.write("[1, 2]\n")
    assert _apply(handmade, tmp_path / "out2") == 2


def test_audit_mixing_runs_is_an_error(handmade, tmp_path):
    records = [dict(r) for r in handmade["records"]]
    records[0] = dict(records[0], tool=dict(records[0]["tool"], git_commit="zzz"))
    _write_audit(handmade["audit"], records)
    assert _apply(handmade, tmp_path / "out") == 2


# ---------------------------------------------------------------------------
# External exclusion lists (--exclude-ids)
# ---------------------------------------------------------------------------


def _write_exclude_ids(path: Path, entries: list[dict]) -> Path:
    """An exclusion list in the format chosen by the suffix (.jsonl / .tsv)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".tsv":
        lines = ["split\tid\treason"]
        lines += [f"{e['split']}\t{e['id']}\t{e['reason']}" for e in entries]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        with open(path, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return path


def _entry(row: dict, reason: str, split: str = "train") -> dict:
    return {"split": split, "id": apply_audit.utterance_id(row), "reason": reason}


@pytest.mark.parametrize("suffix", [".jsonl", ".tsv"])
def test_exclude_ids_drops_listed_rows(handmade, tmp_path, suffix):
    rows = handmade["rows"]
    lst = _write_exclude_ids(
        tmp_path / "lists" / f"asr{suffix}",
        [
            _entry(rows[0], "asr_cer_high"),  # audit: keep
            _entry(rows[2], "cmltts_levenshtein"),  # audit: review (not excluded)
            _entry(rows[0], "asr_cer_high", split="eval"),  # other split: ignored
        ],
    )
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude-ids", str(lst)) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u4"]

    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["rows_in"] == 5
    assert record["rows_out"] == 1
    assert record["rows_excluded"] == 4
    # The audit's own exclusions are unchanged and separate.
    assert [e["id"] for e in record["excluded"]] == ["wav/u1.wav", "wav/u3.wav"]
    assert record["excluded_by_list"] == [
        {
            "line": 1,
            "id": "wav/u0.wav",
            "list": str(lst.resolve()),
            "list_line": 2 if suffix == ".tsv" else 1,
            "reason": "asr_cer_high",
            "audit_decision": "keep",
        },
        {
            "line": 3,
            "id": "explicit-id",
            "list": str(lst.resolve()),
            "list_line": 3 if suffix == ".tsv" else 2,
            "reason": "cmltts_levenshtein",
            "audit_decision": "review",
        },
    ]
    assert record["excluded_by_list_reason"] == {
        "asr_cer_high": 1,
        "cmltts_levenshtein": 1,
    }
    assert record["exclude_ids"] == [
        {
            "path": str(lst.resolve()),
            "sha256": hashlib.sha256(lst.read_bytes()).hexdigest(),
            "format": suffix[1:],
            "entries": 3,
            "entries_of_split": 2,
            "ids_without_row": [],
        }
    ]


def test_exclude_ids_unknown_id_is_error(handmade, tmp_path):
    lst = _write_exclude_ids(
        tmp_path / "asr.jsonl",
        [_entry(handmade["rows"][0], "asr"), _entry(_row("ghost", 0), "asr")],
    )
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude-ids", str(lst)) == 2
    assert not out.exists()


def test_allow_missing_exclude_ids_lists_them(handmade, tmp_path):
    lst = _write_exclude_ids(
        tmp_path / "asr.jsonl",
        [_entry(handmade["rows"][0], "asr"), _entry(_row("ghost", 0), "asr")],
    )
    out = tmp_path / "out"
    assert (
        _apply(
            handmade,
            out,
            "--exclude-ids",
            str(lst),
            "--allow-missing-exclude-ids",
        )
        == 0
    )
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u2", "text of u4"]
    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["exclude_ids"][0]["ids_without_row"] == ["wav/ghost.wav"]
    assert [e["id"] for e in record["excluded_by_list"]] == ["wav/u0.wav"]


def test_exclude_ids_duplicate_is_error(handmade, tmp_path):
    row = handmade["rows"][0]
    same_list = _write_exclude_ids(
        tmp_path / "dup.jsonl", [_entry(row, "asr"), _entry(row, "levenshtein")]
    )
    assert _apply(handmade, tmp_path / "o1", "--exclude-ids", str(same_list)) == 2
    assert not (tmp_path / "o1").exists()

    a = _write_exclude_ids(tmp_path / "a.jsonl", [_entry(row, "asr")])
    b = _write_exclude_ids(tmp_path / "b.tsv", [_entry(row, "levenshtein")])
    assert (
        _apply(
            handmade, tmp_path / "o2", "--exclude-ids", str(a), "--exclude-ids", str(b)
        )
        == 2
    )
    assert not (tmp_path / "o2").exists()


def test_exclude_ids_combined_with_decisions(handmade, tmp_path):
    rows = handmade["rows"]
    a = _write_exclude_ids(tmp_path / "asr.jsonl", [_entry(rows[0], "asr_cer_high")])
    b = _write_exclude_ids(
        tmp_path / "lev.tsv",
        [_entry(rows[1], "cmltts_levenshtein")],  # also rejected by the audit
    )
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude-ids", str(a), "--exclude-ids", str(b)) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u2", "text of u4"]

    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["rows_excluded"] == 3  # u0, u1, u3: each row counted once
    assert record["rows_out"] == 2
    assert [(e["id"], e["decision"]) for e in record["excluded"]] == [
        ("wav/u1.wav", "reject"),
        ("wav/u3.wav", "reject"),
    ]
    assert record["excluded_by_decision"] == {"reject": 2}
    assert [
        (e["id"], e["list"], e["reason"], e["audit_decision"])
        for e in record["excluded_by_list"]
    ] == [
        ("wav/u0.wav", str(a.resolve()), "asr_cer_high", "keep"),
        ("wav/u1.wav", str(b.resolve()), "cmltts_levenshtein", "reject"),
    ]
    assert [e["path"] for e in record["exclude_ids"]] == [
        str(a.resolve()),
        str(b.resolve()),
    ]
    assert [e["format"] for e in record["exclude_ids"]] == ["jsonl", "tsv"]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad.jsonl", '{"split": "train", "id": "wav/u0.wav"}\n'),  # no reason
        ("bad.jsonl", '{"split": "train", "id": "wav/u0.wav", "reason": ""}\n'),
        ("bad.jsonl", '{"split": "train", "id": 17, "reason": "x"}\n'),
        ("bad.jsonl", "{not json\n"),
        ("bad.tsv", "wav/u0.wav\tasr\n"),  # no header
        ("bad.tsv", "split\tid\treason\ntrain\twav/u0.wav\n"),  # short row
        ("bad.csv", "split,id,reason\ntrain,wav/u0.wav,asr\n"),  # unknown format
    ],
)
def test_malformed_exclude_ids_are_errors(handmade, tmp_path, name, content):
    lst = tmp_path / name
    lst.write_text(content, encoding="utf-8")
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude-ids", str(lst)) == 2
    assert not out.exists()


def test_missing_exclude_ids_file_is_an_error(handmade, tmp_path):
    out = tmp_path / "out"
    assert _apply(handmade, out, "--exclude-ids", str(tmp_path / "no.jsonl")) == 2
    assert not out.exists()


def test_listed_unaudited_row_is_dropped_not_kept(handmade, tmp_path):
    _write_audit(handmade["audit"], handmade["records"][:-1])  # u4 not audited
    lst = _write_exclude_ids(
        tmp_path / "asr.jsonl", [_entry(handmade["rows"][4], "asr")]
    )
    out = tmp_path / "out"
    assert _apply(handmade, out, "--allow-unaudited", "--exclude-ids", str(lst)) == 0
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == ["text of u0", "text of u2"]
    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    assert record["unaudited_rows_kept"] == []
    assert [(e["id"], e["audit_decision"]) for e in record["excluded_by_list"]] == [
        ("wav/u4.wav", None)
    ]


def test_output_is_reproducible(handmade, tmp_path):
    rows = handmade["rows"]
    lst = _write_exclude_ids(
        tmp_path / "asr.tsv",
        [_entry(rows[4], "asr_cer_high"), _entry(rows[1], "cmltts_levenshtein")],
    )
    args = ("--exclude", "reject,review", "--exclude-ids", str(lst))
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    assert _apply(handmade, out1, *args) == 0
    assert _apply(handmade, out2, *args) == 0
    for name in ("dataset.jsonl", "apply_audit.json", "config.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name


# ---------------------------------------------------------------------------
# End to end with the real audit
# ---------------------------------------------------------------------------


def test_end_to_end_with_the_real_audit(tmp_path):
    rows = [
        _row("good", 0),
        _row("silent", 1),
        _row("gone", 2),  # no audio file: audio_missing
        _row("good_copy", 0),  # same audio as "good": duplicate_audio
    ]
    rows[1]["id"] = "spk1/silent"
    root = _write_dataset(tmp_path / "ds", rows)
    good = _speech_like()
    for name, audio in (
        ("good", good),
        ("silent", np.zeros(SR, np.float32)),
        ("good_copy", good),
    ):
        path = root / "wav" / f"{name}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), audio, SR, subtype="PCM_16")

    audit_out = tmp_path / "audit" / "audit.jsonl"
    assert (
        audit.main(["--dataset-dir", str(root), "--output", str(audit_out), "--no-f0"])
        == 0
    )
    records = _read_jsonl(audit_out)
    assert [r["id"] for r in records] == [apply_audit.utterance_id(r) for r in rows]
    decisions = {r["id"]: r["decision"] for r in records}
    assert decisions["wav/gone.wav"] == "reject"

    before = _tree_digest(root)
    out = tmp_path / "filtered"
    data = {"root": root, "audit": audit_out}
    assert _apply(data, out, "--exclude", "reject,review") == 0
    assert _tree_digest(root) == before

    expected = [
        r["text"]
        for r in rows
        if decisions[apply_audit.utterance_id(r)] not in ("reject", "review")
    ]
    kept = _read_jsonl(out / "dataset.jsonl")
    assert [r["text"] for r in kept] == expected
    assert "text of gone" not in expected

    record = json.loads((out / "apply_audit.json").read_text("utf-8"))
    summary = json.loads((tmp_path / "audit" / "audit.summary.json").read_text())
    assert (
        record["audit_tool"]["thresholds_sha256"]
        == (summary["tool"]["thresholds_sha256"])
    )
    assert record["audit_tool"]["git_commit"] == summary["tool"]["git_commit"]
    assert record["rows_in"] == 4
    assert record["rows_out"] == len(expected)
    for line in (out / "dataset.jsonl").read_text("utf-8").splitlines():
        utt = PiperDataset.load_utterance(line, out)
        assert utt.audio_norm_path.is_file()
        assert utt.audio_spec_path.is_file()
