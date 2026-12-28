"""The cell report of the ONNX compatibility check (#1442).

``scripts/onnx_compat_report.py`` reads the per-runtime dumps
(``<dir>/report.json`` + one WAV per case), compares them with
``scripts/audio_parity.py`` and judges every model x runtime x check cell
against its definition in ``docs/spec/onnx-compat-matrix.toml``:

    definition \\ result   pass   fail          insensitive   missing
    checked                pass   fail          fail          unverified (PR scope: unverified-pr-scope)
    gap                    fail   existing-gap  existing-gap  existing-gap-not-run
    n/a                    fail   fail          n/a           n/a

A run that could not produce a result is never a pass, and fail /
unverified exit 1.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "onnx_compat_report.py"
MATRIX = REPO_ROOT / "docs/spec/onnx-compat-matrix.toml"
FIXTURE = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
RATE = 22050
PRODUCER = "runtime-parity-deep:compare"


def _load():
    spec = importlib.util.spec_from_file_location("onnx_compat_report", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rep():
    return _load()


# --------------------------------------------------------------------------
# The status table
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expect", "result", "in_scope", "status"),
    [
        ("checked", "pass", True, "pass"),
        ("checked", "fail", True, "fail"),
        ("checked", "insensitive", True, "fail"),
        ("checked", "missing", True, "unverified"),
        ("checked", "missing", False, "unverified-pr-scope"),
        ("gap", "pass", True, "fail"),
        ("gap", "fail", True, "existing-gap"),
        ("gap", "insensitive", True, "existing-gap"),
        ("gap", "missing", True, "existing-gap-not-run"),
        ("gap", "missing", False, "existing-gap-not-run"),
        ("n/a", "pass", True, "fail"),
        ("n/a", "fail", True, "fail"),
        ("n/a", "insensitive", True, "n/a"),
        ("n/a", "missing", True, "n/a"),
        ("n/a", "missing", False, "n/a"),
    ],
)
def test_cell_status_table(rep, expect, result, in_scope, status):
    assert rep.cell_status(expect, result, in_scope=in_scope) == status


@pytest.mark.parametrize(
    ("status", "failing"),
    [
        ("pass", False),
        ("fail", True),
        ("unverified", True),
        ("unverified-pr-scope", False),
        ("existing-gap", False),
        ("existing-gap-not-run", False),
        ("n/a", False),
        ("elsewhere", False),
    ],
)
def test_failing_statuses(rep, status, failing):
    assert (status in rep.FAILING_STATUSES) is failing


def test_cell_status_rejects_unknown_values(rep):
    with pytest.raises(ValueError):
        rep.cell_status("maybe", "pass")
    with pytest.raises(ValueError):
        rep.cell_status("checked", "skipped")


# --------------------------------------------------------------------------
# A small world: contract, fixture, matrix and dumps in tmp_path
# --------------------------------------------------------------------------

RUNTIMES = ["python", "rust", "go"]
RUNTIMES_6 = ["python", "rust", "csharp", "go", "wasm", "cpp"]


def _sine(freq: float, n: int = 4410, amp: float = 0.3, phase: float = 0.0):
    return [
        int(32767 * amp * math.sin(2 * math.pi * freq * i / RATE + phase))
        for i in range(n)
    ]


def _write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contract(tmp: Path, runtimes: list[str] = RUNTIMES) -> Path:
    lines = [
        "[thresholds]",
        "peak_rms_max_diff = 0.005",
        "chromaprint_max_hamming = 32",
        "mel_spec_max_mse = 1.0e-3",
        "snr_min_db = 60.0",
        "",
        "[runtimes]",
    ]
    lines += [f'{r} = {{ id = "{r}", supports_dump_wav = true }}' for r in runtimes]
    path = tmp / "contract.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _case(key, cells, *, layer="fixed_ids", mode="batch", same=None, timing=False):
    return {
        "key": key,
        "group": "test",
        "layer": layer,
        "model": "m",
        "language": "ja",
        "mode": mode,
        "input": {"text": key, "language": "ja"}
        if layer == "e2e"
        else {
            "phoneme_ids": [1, 0, 5, 0, 2],
            "language_id": 0 if key != "lid1" else 1,
            "speaker_id": None,
            "speaker_embedding": None,
            "prosody_features": None,
        },
        "scales": {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0},
        "env": {},
        "warm_cache_runs": 0,
        "timing": timing,
        "cells": cells,
        "compare": {"cross_runtime": bool(cells), "same_runtime_as": same},
    }


def _fixture(tmp: Path, *, controls=None, cases=None) -> Path:
    model = tmp / "m.onnx"
    model.write_bytes(b"model")
    config = tmp / "m.onnx.json"
    config.write_text('{"audio": {"sample_rate": 22050}}', encoding="utf-8")
    data = {
        "schema_version": 1,
        "generated_by": "test",
        "contract": "contract.toml",
        "matrix": "matrix.toml",
        "sources": {},
        "defaults": {
            "scales": {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0},
            "sentence_silence": 0.0,
            "env": {},
        },
        "models": {
            "m": {
                "model": str(model),
                "config": str(config),
                "kind": "test",
                "model_sha256": _sha(model),
                "config_sha256": _sha(config),
                "sample_rate": RATE,
                "hop_length": 256,
            }
        },
        "cases": cases
        if cases is not None
        else [
            _case("c1", ["fixed_ids"]),
            _case("lid1", []),
            _case("s1", ["streaming"], mode="streaming", same="c1"),
            _case("e1", ["e2e", "timing"], layer="e2e", timing=True),
        ],
        "controls": controls
        if controls is not None
        else [
            {
                "key": "ctl-lid",
                "model": "m",
                "input": "lid",
                "check": "sensitivity:lid",
                "a": "c1",
                "b": "lid1",
                "expect": "differs",
                "reason": "test",
            }
        ],
    }
    path = tmp / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _matrix(tmp: Path, rows: list[dict], max_gaps: int | None = None) -> Path:
    gaps = 0
    out = ["schema_version = 1"]
    body = []
    for row in rows:
        row = {"runtimes": ["*"], "producer": PRODUCER, **row}
        if row["expect"] == "gap":
            gaps += len(RUNTIMES) if row["runtimes"] == ["*"] else len(row["runtimes"])
        body.append("[[cells]]")
        for key, value in row.items():
            body.append(f"{key} = {json.dumps(value)}")
        body.append("")
    out.append(f"max_gaps = {gaps if max_gaps is None else max_gaps}")
    out += [
        "",
        "[meta]",
        'fixture = "cases.json"',
        'model_level_runtime = "-"',
        "checks = "
        + json.dumps(
            [
                "signature",
                "load",
                "fixed_ids",
                "e2e",
                "timing",
                "streaming",
                "speaker",
                "sensitivity:lid",
                "released",
            ]
        ),
        "",
    ]
    path = tmp / "matrix.toml"
    path.write_text("\n".join(out + body), encoding="utf-8")
    return path


DEFAULT_ROWS = [
    {"model": "m", "check": "fixed_ids", "expect": "checked"},
    {"model": "m", "check": "streaming", "expect": "checked"},
    {"model": "m", "check": "e2e", "expect": "checked"},
    {"model": "m", "check": "timing", "expect": "checked"},
    {"model": "m", "check": "sensitivity:lid", "expect": "checked"},
]


def _timing(phonemes: list[str], shift_ms: float = 0.0) -> dict:
    rows, t = [], 0.0
    for p in phonemes:
        rows.append(
            {
                "phoneme": p,
                "start_ms": t + shift_ms,
                "end_ms": t + 50.0 + shift_ms,
                "duration_ms": 50.0,
            }
        )
        t += 50.0
    return {"phonemes": rows, "total_duration_ms": t, "sample_rate": RATE}


def _dump(
    tmp: Path,
    runtime: str,
    *,
    wavs: dict[str, list[int]] | None = None,
    timing: dict | None = None,
    drop: tuple[str, ...] = (),
    failed: tuple[str, ...] = (),
    skipped: tuple[str, ...] = (),
) -> Path:
    base = _sine(440)
    wavs = {
        "c1": base,
        "lid1": _sine(660),
        "s1": base,
        "e1": _sine(330),
        **(wavs or {}),
    }
    directory = tmp / f"dump-{runtime}"
    directory.mkdir()
    cases = []
    for key, samples in wavs.items():
        if key in drop:
            continue
        entry = {
            "key": key,
            "status": "ok",
            "reason": None,
            "wav": None,
            "timing": None,
            "sha256": None,
            "frames": None,
            "sample_rate": None,
            "command": [runtime],
            "env": {},
            "returncode": 0,
            "seconds": 0.1,
            "stderr_tail": "",
        }
        if key in failed:
            entry.update(status="failed", reason="exit 1", returncode=1)
        elif key in skipped:
            entry.update(status="skipped", reason="no speaker id", returncode=None)
        else:
            wav = directory / key / "audio.wav"
            _write_wav(wav, samples)
            entry.update(
                wav=f"{key}/audio.wav",
                sha256=_sha(wav),
                frames=len(samples),
                sample_rate=RATE,
            )
            if key == "e1":
                (directory / key / "timing.json").write_text(
                    json.dumps(timing or _timing(["^", "a", "$"])), encoding="utf-8"
                )
                entry["timing"] = f"{key}/timing.json"
        cases.append(entry)
    report = {
        "schema": "onnx-compat-dump/1",
        "runtime": runtime,
        "runtime_version": f"{runtime} 1.0",
        "ort_version": "1.24.4",
        "provider": "native CPU",
        "commit": "abc123",
        "fixture": "cases.json",
        "fixture_sha256": "f" * 64,
        "seed": None,
        "seed_note": "noise_scale = noise_w = 0: no random draw",
        "models": {"m": {"path": "m.onnx", "sha256": "0" * 64}},
        "cases": cases,
    }
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return directory


def _run(
    rep,
    tmp: Path,
    dumps: list[Path],
    *extra: str,
    rows=None,
    controls=None,
    cases=None,
    runtimes=RUNTIMES,
):
    contract = _contract(tmp, runtimes)
    fixture = _fixture(tmp, controls=controls, cases=cases)
    matrix = _matrix(tmp, rows if rows is not None else DEFAULT_ROWS)
    for dump in dumps:  # the dumps were made from this fixture
        path = dump / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["fixture_sha256"] == "f" * 64:
            report["fixture_sha256"] = _sha(fixture)
            path.write_text(json.dumps(report), encoding="utf-8")
    out = tmp / "report.json"
    md = tmp / "report.md"
    argv = [
        "--cases",
        str(fixture),
        "--matrix",
        str(matrix),
        "--contract",
        str(contract),
        "--producer",
        PRODUCER,
        "--out",
        str(out),
        "--markdown",
        str(md),
        "--commit",
        "abc123",
        "--event",
        "push",
        "--dumps",
        *[str(d) for d in dumps],
        *extra,
    ]
    code = rep.main(argv)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return code, data, md


def _cell(data, runtime, check, model="m"):
    (cell,) = [
        c
        for c in data["cells"]
        if c["model"] == model and c["runtime"] == runtime and c["check"] == check
    ]
    return cell


def test_all_runtimes_agree(rep, tmp_path):
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    code, data, _md = _run(rep, tmp_path, dumps)
    assert code == 0, data
    assert data["exit_code"] == 0
    for runtime in RUNTIMES:
        for check in ("fixed_ids", "streaming", "e2e", "timing", "sensitivity:lid"):
            assert _cell(data, runtime, check)["status"] == "pass", (runtime, check)
    assert data["summary"]["pass"] == 15
    assert data["summary"]["fail"] == 0


def test_report_records_what_1442_requires(rep, tmp_path):
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    _, data, _ = _run(
        rep, tmp_path, dumps, "--rerun", "gh workflow run x.yml --ref dev"
    )
    assert data["schema"] == "onnx-compat-report/1"
    assert data["producer"] == PRODUCER
    assert data["commit"] == "abc123"
    assert data["event"] == "push"
    assert data["rerun"] == "gh workflow run x.yml --ref dev"
    assert data["quality_approval"] is False
    assert data["seed"] is None and "noise" in data["seed_note"]
    assert len(data["fixture_sha256"]) == 64
    assert len(data["matrix_sha256"]) == 64
    assert len(data["contract_sha256"]) == 64
    assert data["models"]["m"]["sha256"]
    assert data["runtimes"]["rust"]["runtime_version"] == "rust 1.0"
    assert data["runtimes"]["rust"]["ort_version"] == "1.24.4"
    pair = next(
        p
        for p in data["pairs"]
        if p["case"] == "c1" and {p["a"], p["b"]} == {"python", "rust"}
    )
    assert pair["passed"] is True
    assert pair["frames"] == [4410, 4410]
    assert pair["snr_min_db"] == 60.0
    assert {"sha256_equal", "snr_db", "peak_rms_diff"} <= set(pair)
    control = next(c for c in data["controls"] if c["runtime"] == "go")
    assert control["outcome"] == "sensitive"


def test_one_runtime_differs(rep, tmp_path):
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", wavs={"c1": _sine(440, amp=0.3, phase=1.0)}),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    assert _cell(data, "rust", "fixed_ids")["status"] == "fail"
    assert _cell(data, "go", "fixed_ids")["status"] == "pass"
    assert _cell(data, "python", "fixed_ids")["status"] == "pass"


def test_a_missing_case_fails_the_runtime(rep, tmp_path):
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", drop=("c1",)),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    cell = _cell(data, "rust", "fixed_ids")
    assert cell["status"] == "fail"
    assert "c1" in cell["reason"]


def test_a_failed_case_fails_the_runtime(rep, tmp_path):
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", failed=("c1",)),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    assert _cell(data, "rust", "fixed_ids")["status"] == "fail"


def test_a_missing_dump_is_unverified_not_pass(rep, tmp_path):
    dumps = [_dump(tmp_path, "python"), _dump(tmp_path, "rust")]
    code, data, md = _run(rep, tmp_path, dumps)
    assert code == 1
    assert _cell(data, "go", "fixed_ids")["status"] == "unverified"
    assert {"runtime": "go", "reason": "no dump directory"} in data["not_run"]
    assert "unverified" in md.read_text(encoding="utf-8")


def test_pr_scope_leaves_other_runtimes_unverified_without_failing(rep, tmp_path):
    dumps = [_dump(tmp_path, "python"), _dump(tmp_path, "rust")]
    code, data, _ = _run(rep, tmp_path, dumps, "--runtimes", '["python", "rust"]')
    assert code == 0
    assert _cell(data, "go", "fixed_ids")["status"] == "unverified-pr-scope"
    assert _cell(data, "rust", "fixed_ids")["status"] == "pass"


def test_pr_scope_still_fails_a_runtime_that_should_have_run(rep, tmp_path):
    dumps = [_dump(tmp_path, "python")]
    code, data, _ = _run(rep, tmp_path, dumps, "--runtimes", '["python", "rust"]')
    assert code == 1
    assert _cell(data, "rust", "fixed_ids")["status"] == "unverified"


def test_a_single_runtime_has_no_peer_to_compare(rep, tmp_path):
    dumps = [_dump(tmp_path, "rust")]
    code, data, _ = _run(rep, tmp_path, dumps, "--runtimes", '["rust"]')
    cell = _cell(data, "rust", "fixed_ids")
    assert cell["status"] == "unverified"
    assert code == 1


def test_the_reference_runtime_fails_when_it_matches_nobody(rep, tmp_path):
    odd = _sine(440, phase=1.0)
    dumps = [
        _dump(tmp_path, "python", wavs={"c1": odd}),
        _dump(tmp_path, "rust"),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    assert _cell(data, "python", "fixed_ids")["status"] == "fail"


def test_gap_that_passes_fails(rep, tmp_path):
    rows = [dict(r) for r in DEFAULT_ROWS]
    rows[0] = {
        "model": "m",
        "check": "fixed_ids",
        "expect": "gap",
        "reason": "known",
        "gap_ref": "feature-matrix:x",
    }
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    assert code == 1
    cell = _cell(data, "rust", "fixed_ids")
    assert cell["status"] == "fail"
    assert "max_gaps" in cell["reason"]


def test_gap_that_fails_is_an_existing_gap(rep, tmp_path):
    rows = [dict(r) for r in DEFAULT_ROWS]
    rows[0] = {
        "model": "m",
        "check": "fixed_ids",
        "runtimes": ["rust"],
        "expect": "gap",
        "reason": "known",
        "gap_ref": "feature-matrix:x",
    }
    rows.insert(
        0,
        {
            "model": "m",
            "check": "fixed_ids",
            "runtimes": ["python", "go"],
            "expect": "checked",
        },
    )
    # Streaming follows the batch output, so rust's streaming is a gap too.
    rows[2:3] = [
        {
            "model": "m",
            "check": "streaming",
            "runtimes": ["python", "go"],
            "expect": "checked",
        },
        {
            "model": "m",
            "check": "streaming",
            "runtimes": ["rust"],
            "expect": "gap",
            "reason": "known",
            "gap_ref": "feature-matrix:x",
        },
    ]
    shifted = _sine(440, phase=1.0)
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", wavs={"c1": shifted, "s1": shifted}),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    assert code == 0, [c for c in data["cells"] if c["status"] == "fail"]
    assert _cell(data, "rust", "streaming")["status"] == "existing-gap"
    cell = _cell(data, "rust", "fixed_ids")
    assert cell["status"] == "existing-gap"
    assert cell["gap_ref"] == "feature-matrix:x"


# load counts the cases a runtime should run: a case whose every other cell
# is a gap for the runtime (the WASM API has no speaker id, so its
# speaker_id 1 case is skipped) does not fail its load (#1442).
LOAD_CASES = [
    _case("c1", ["load", "fixed_ids"]),
    _case("lid1", []),
    _case("s1", ["streaming"], mode="streaming", same="c1"),
    _case("e1", ["e2e", "timing"], layer="e2e", timing=True),
    _case("k1", ["speaker"]),
]
LOAD_ROWS = [
    *DEFAULT_ROWS,
    {"model": "m", "check": "load", "expect": "checked"},
]
SPEAKER_GAP_ROWS = [
    *LOAD_ROWS,
    {
        "model": "m",
        "check": "speaker",
        "runtimes": ["python", "go"],
        "expect": "checked",
    },
    {
        "model": "m",
        "check": "speaker",
        "runtimes": ["rust"],
        "expect": "gap",
        "reason": "no speaker id",
        "gap_ref": "speaker_select",
    },
]


def _load_dumps(tmp_path, **rust):
    k1 = {"k1": _sine(550)}
    return [
        _dump(tmp_path, "python", wavs=k1),
        _dump(tmp_path, "rust", wavs=k1, **rust),
        _dump(tmp_path, "go", wavs=k1),
    ]


def test_load_does_not_count_a_case_whose_cells_are_all_gaps(rep, tmp_path):
    dumps = _load_dumps(tmp_path, skipped=("k1",))
    code, data, _ = _run(rep, tmp_path, dumps, rows=SPEAKER_GAP_ROWS, cases=LOAD_CASES)
    assert code == 0, [c for c in data["cells"] if c["status"] == "fail"]
    cell = _cell(data, "rust", "load")
    assert cell["status"] == "pass"
    assert cell["evidence"][0] == "4 case(s) synthesized"
    assert any("not counted" in e and "k1" in e for e in cell["evidence"]), cell
    assert _cell(data, "rust", "speaker")["status"] == "existing-gap"
    # The other runtimes count every case.
    python = _cell(data, "python", "load")
    assert python["status"] == "pass"
    assert python["evidence"] == ["5 case(s) synthesized"]


def test_load_counts_a_gap_only_case_that_did_synthesize(rep, tmp_path):
    """Only a case the runtime could not run is left out of load."""
    dumps = _load_dumps(tmp_path)
    code, data, _ = _run(rep, tmp_path, dumps, rows=SPEAKER_GAP_ROWS, cases=LOAD_CASES)
    cell = _cell(data, "rust", "load")
    assert cell["status"] == "pass"
    assert cell["evidence"] == ["5 case(s) synthesized"]
    # The gap that now passes still fails (remove the row, lower max_gaps).
    assert _cell(data, "rust", "speaker")["status"] == "fail"
    assert code == 1


@pytest.mark.parametrize(
    ("rows", "rust", "bad"),
    (
        # No gap: the skipped case counts and fails the load.
        (
            [*LOAD_ROWS, {"model": "m", "check": "speaker", "expect": "checked"}],
            {"skipped": ("k1",)},
            "k1",
        ),
        # A gap on k1 does not excuse another case that was skipped.
        (SPEAKER_GAP_ROWS, {"skipped": ("k1", "c1")}, "c1"),
    ),
    ids=("no-gap", "gap-but-another-case"),
)
def test_load_still_fails_a_skipped_case_that_is_not_all_gaps(
    rep, tmp_path, rows, rust, bad
):
    dumps = _load_dumps(tmp_path, **rust)
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows, cases=LOAD_CASES)
    assert code == 1
    cell = _cell(data, "rust", "load")
    assert cell["status"] == "fail"
    assert f"not synthesized: {bad}" in cell["evidence"][0], cell


def test_na_with_a_result_is_a_definition_error(rep, tmp_path):
    rows = [dict(r) for r in DEFAULT_ROWS]
    rows[1] = {"model": "m", "check": "streaming", "expect": "n/a", "reason": "none"}
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    assert code == 1
    assert _cell(data, "rust", "streaming")["status"] == "fail"


def test_insensitive_control_never_passes(rep, tmp_path):
    same = _sine(440)
    dumps = [_dump(tmp_path, r, wavs={"lid1": same}) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    cell = _cell(data, "rust", "sensitivity:lid")
    assert cell["result"] == "insensitive"
    assert cell["status"] == "fail"


def test_insensitive_control_under_na_is_na(rep, tmp_path):
    rows = [dict(r) for r in DEFAULT_ROWS]
    rows[4] = {
        "model": "m",
        "check": "sensitivity:lid",
        "expect": "n/a",
        "reason": "lid ignored",
    }
    controls = [
        {
            "key": "ctl-lid",
            "model": "m",
            "input": "lid",
            "check": "sensitivity:lid",
            "a": "c1",
            "b": "lid1",
            "expect": "identical",
            "reason": "lid ignored",
        }
    ]
    same = _sine(440)
    dumps = [_dump(tmp_path, r, wavs={"lid1": same}) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows, controls=controls)
    assert code == 0
    assert _cell(data, "go", "sensitivity:lid")["status"] == "n/a"


def test_streaming_must_match_the_same_runtime_batch_output(rep, tmp_path):
    shifted = _sine(440, phase=1.0)
    dumps = [_dump(tmp_path, r, wavs={"s1": shifted}) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    assert _cell(data, "rust", "streaming")["status"] == "fail"
    assert _cell(data, "rust", "fixed_ids")["status"] == "pass"


def test_e2e_phoneme_mismatch_fails_before_the_audio(rep, tmp_path):
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", timing=_timing(["^", "o", "$"])),
        _dump(tmp_path, "go"),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert code == 1
    cell = _cell(data, "rust", "e2e")
    assert cell["status"] == "fail"
    assert "phoneme" in cell["reason"]
    assert _cell(data, "rust", "timing")["status"] == "fail"


# Runtime Parity Deep run 52267632228 (#1442): Python and C++ synthesize two
# sentences one at a time, Rust / Go / C# / WASM as one utterance. With the
# Python e2e / timing cells a gap, Python still became the reference (it
# agreed with C++), so the four runtimes failed against it and Python's own
# gap read as closed. A gap runtime is never the reference, and its output
# does not decide another runtime's cell.
SPLIT_RUNTIMES = ["python", "rust", "go", "cpp"]
SPLIT_TIMING = _timing(["^", "a", "$"])
JOINED_TIMING = _timing(["^", "a", " ", "$"])


def _split_rows(gap_runtimes: list[str]) -> list[dict]:
    checked = [r for r in SPLIT_RUNTIMES if r not in gap_runtimes]
    rows = [
        {"model": "m", "check": c, "runtimes": ["*"], "expect": "checked"}
        for c in ("fixed_ids", "streaming", "sensitivity:lid")
    ]
    for check in ("e2e", "timing"):
        rows.append(
            {"model": "m", "check": check, "runtimes": checked, "expect": "checked"}
        )
        rows.append(
            {
                "model": "m",
                "check": check,
                "runtimes": gap_runtimes,
                "expect": "gap",
                "reason": "sentence by sentence",
                "gap_ref": "text_splitter",
            }
        )
    return rows


def _split_dumps(tmp_path) -> list[Path]:
    split = {"e1": _sine(330, n=4000)}
    return [
        _dump(tmp_path, "python", wavs=split, timing=SPLIT_TIMING),
        _dump(tmp_path, "rust", timing=JOINED_TIMING),
        _dump(tmp_path, "go", timing=JOINED_TIMING),
        _dump(tmp_path, "cpp", wavs=split, timing=SPLIT_TIMING),
    ]


def test_a_gap_runtime_is_not_the_reference(rep, tmp_path):
    code, data, _ = _run(
        rep,
        tmp_path,
        _split_dumps(tmp_path),
        rows=_split_rows(["python"]),
        runtimes=SPLIT_RUNTIMES,
    )
    for check in ("e2e", "timing"):
        for runtime in ("rust", "go"):
            cell = _cell(data, runtime, check)
            assert cell["status"] == "pass", cell
            assert "python" not in " ".join(cell["evidence"]), cell
        assert _cell(data, "python", check)["status"] == "existing-gap"
        # C++ is checked and differs from the reference (rust): it fails
        # even though it matches the gap runtime.
        cell = _cell(data, "cpp", check)
        assert cell["status"] == "fail", cell
        assert "cpp vs rust" in cell["reason"] or "cpp differs from rust" in cell["reason"]
    assert code == 1


def test_gap_runtimes_that_agree_stay_gaps(rep, tmp_path):
    code, data, _ = _run(
        rep,
        tmp_path,
        _split_dumps(tmp_path),
        rows=_split_rows(["python", "cpp"]),
        runtimes=SPLIT_RUNTIMES,
    )
    assert code == 0, [c for c in data["cells"] if c["status"] == "fail"]
    for check in ("e2e", "timing"):
        assert _cell(data, "rust", check)["status"] == "pass"
        assert _cell(data, "go", check)["status"] == "pass"
        for runtime in ("python", "cpp"):
            cell = _cell(data, runtime, check)
            assert cell["status"] == "existing-gap", cell
            assert f"of {runtime} differs from rust" in " ".join(cell["evidence"]), cell


def test_frames_are_named_in_the_order_of_the_runtimes(rep, tmp_path):
    # pair() keeps one record per pair of runtimes (sorted), but the reason
    # names "<runtime> vs <reference>": the frames follow that order.
    longer = {"c1": _sine(440, n=5000), "s1": _sine(440, n=5000)}
    dumps = [
        _dump(tmp_path, "python"),
        _dump(tmp_path, "rust", wavs=longer),
        _dump(tmp_path, "go"),
    ]
    rows = [
        *(
            row
            for check in ("fixed_ids", "streaming")
            for row in (
                {
                    "model": "m",
                    "check": check,
                    "runtimes": ["python", "go"],
                    "expect": "checked",
                },
                {
                    "model": "m",
                    "check": check,
                    "runtimes": ["rust"],
                    "expect": "gap",
                    "reason": "known",
                    "gap_ref": "feature-matrix:x",
                },
            )
        ),
        *DEFAULT_ROWS[2:],
    ]
    _, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    cell = _cell(data, "rust", "fixed_ids")
    assert cell["status"] == "existing-gap", cell
    assert "c1: rust vs python frames [5000, 4410]" in " ".join(cell["evidence"]), cell


def test_timing_within_one_frame_passes(rep, tmp_path):
    frame_ms = 256 / RATE * 1000
    dumps = [
        _dump(tmp_path, "python"),
        _dump(
            tmp_path, "rust", timing=_timing(["^", "a", "$"], shift_ms=frame_ms * 0.9)
        ),
        _dump(tmp_path, "go", timing=_timing(["^", "a", "$"], shift_ms=frame_ms * 1.5)),
    ]
    code, data, _ = _run(rep, tmp_path, dumps)
    assert _cell(data, "rust", "timing")["status"] == "pass"
    assert _cell(data, "go", "timing")["status"] == "fail"
    assert code == 1


def test_cells_of_another_producer_are_not_judged(rep, tmp_path):
    rows = [*DEFAULT_ROWS]
    rows.append(
        {
            "model": "m",
            "check": "released",
            "expect": "checked",
            "producer": "onnx-released-runtime:report",
        }
    )
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    assert code == 0
    assert _cell(data, "rust", "released")["status"] == "elsewhere"


def test_extra_results_are_judged_against_the_matrix(rep, tmp_path):
    rows = [
        {
            "model": "m",
            "check": "released",
            "expect": "checked",
            "producer": "onnx-released-runtime:report",
        }
    ]
    extra = tmp_path / "extra.json"
    extra.write_text(
        json.dumps(
            {
                "schema": "onnx-compat-results/1",
                "producer": "onnx-released-runtime:report",
                "runtimes_ran": RUNTIMES,
                "models": {"m": {"sha256": "1" * 64, "revision": "v1"}},
                "results": [
                    {
                        "model": "m",
                        "runtime": "python",
                        "check": "released",
                        "result": "pass",
                        "detail": "ok",
                    },
                    {
                        "model": "m",
                        "runtime": "rust",
                        "check": "released",
                        "result": "fail",
                        "detail": "frames",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    contract = _contract(tmp_path)
    fixture = _fixture(tmp_path)
    matrix = _matrix(tmp_path, rows)
    out = tmp_path / "out.json"
    code = rep.main(
        [
            "--cases",
            str(fixture),
            "--matrix",
            str(matrix),
            "--contract",
            str(contract),
            "--producer",
            "onnx-released-runtime:report",
            "--extra-results",
            str(extra),
            "--out",
            str(out),
        ]
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    assert code == 1
    assert _cell(data, "python", "released")["status"] == "pass"
    assert _cell(data, "rust", "released")["status"] == "fail"
    assert _cell(data, "go", "released")["status"] == "unverified"
    assert data["models"]["m"]["revision"] == "v1"


def test_a_result_without_a_definition_fails(rep, tmp_path):
    """The streaming case gives a result, but the matrix has no streaming row."""
    rows = [r for r in DEFAULT_ROWS if r["check"] != "streaming"]
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    code, data, _ = _run(rep, tmp_path, dumps, rows=rows)
    assert code == 1
    assert {(c["runtime"], c["check"]) for c in data["unknown_cells"]} == {
        (r, "streaming") for r in RUNTIMES
    }


def test_duplicate_runtime_dumps_are_rejected(rep, tmp_path):
    first = _dump(tmp_path, "rust")
    second = tmp_path / "copy"
    second.mkdir()
    (second / "report.json").write_text(
        (first / "report.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    code, _data, _ = _run(rep, tmp_path, [first, second])
    assert code == 2


def test_a_dump_with_a_wrong_schema_is_rejected(rep, tmp_path):
    bad = _dump(tmp_path, "rust")
    report = json.loads((bad / "report.json").read_text(encoding="utf-8"))
    report["schema"] = "something/9"
    (bad / "report.json").write_text(json.dumps(report), encoding="utf-8")
    code, _, _ = _run(rep, tmp_path, [bad])
    assert code == 2


def test_a_dump_of_another_fixture_is_rejected(rep, tmp_path):
    other = _dump(tmp_path, "rust")
    report = json.loads((other / "report.json").read_text(encoding="utf-8"))
    report["fixture_sha256"] = "e" * 64
    (other / "report.json").write_text(json.dumps(report), encoding="utf-8")
    code, _, _ = _run(rep, tmp_path, [_dump(tmp_path, "python"), other])
    assert code == 2


def test_a_tampered_wav_is_rejected(rep, tmp_path):
    dump = _dump(tmp_path, "rust")
    _write_wav(dump / "c1" / "audio.wav", _sine(100))
    code, _, _ = _run(rep, tmp_path, [_dump(tmp_path, "python"), dump])
    assert code == 2


def test_markdown_table(rep, tmp_path):
    dumps = [_dump(tmp_path, r) for r in RUNTIMES]
    _, _, md = _run(rep, tmp_path, dumps)
    text = md.read_text(encoding="utf-8")
    assert "| model | check | python | rust | go |" in text
    assert "| `m` | fixed_ids | pass | pass | pass |" in text
    assert "quality" in text.lower()


# --------------------------------------------------------------------------
# The matrix
# --------------------------------------------------------------------------


def test_repo_matrix_is_consistent(rep):
    errors = rep.check_matrix(MATRIX, FIXTURE)
    assert errors == []


def test_check_matrix_cli_passes_on_the_repo(rep):
    assert rep.main(["check-matrix"]) == 0


def test_ratchet_counts_gap_cells(rep, tmp_path):
    _fixture(tmp_path)
    rows = [
        *DEFAULT_ROWS[1:],
        {
            "model": "m",
            "check": "fixed_ids",
            "expect": "gap",
            "reason": "r",
            "gap_ref": "feature-matrix:x",
        },
    ]
    good = _matrix(tmp_path, rows)
    assert rep.check_matrix(good, tmp_path / "cases.json", runtimes=RUNTIMES) == []
    bad = _matrix(tmp_path, rows, max_gaps=2)
    errors = rep.check_matrix(bad, tmp_path / "cases.json", runtimes=RUNTIMES)
    assert any("max_gaps" in e for e in errors)


def test_check_matrix_rejects_duplicates_and_holes(rep, tmp_path):
    _fixture(tmp_path)
    rows = [*DEFAULT_ROWS, {"model": "m", "check": "fixed_ids", "expect": "checked"}]
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("duplicate" in e for e in errors)
    rows = [r for r in DEFAULT_ROWS if r["check"] != "timing"]
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("timing" in e for e in errors)


def test_check_matrix_requires_reasons(rep, tmp_path):
    _fixture(tmp_path)
    rows = [dict(r) for r in DEFAULT_ROWS]
    rows[0] = {"model": "m", "check": "fixed_ids", "expect": "gap"}
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("reason" in e for e in errors)
    assert any("gap_ref" in e for e in errors)
    rows[0] = {"model": "m", "check": "fixed_ids", "expect": "n/a"}
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("reason" in e for e in errors)


def test_check_matrix_rejects_unknown_checks_and_runtimes(rep, tmp_path):
    _fixture(tmp_path)
    rows = [*DEFAULT_ROWS, {"model": "m", "check": "vibes", "expect": "checked"}]
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("vibes" in e for e in errors)
    rows = [
        *DEFAULT_ROWS[1:],
        {"model": "m", "check": "fixed_ids", "runtimes": ["java"], "expect": "checked"},
    ]
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("java" in e for e in errors)


def test_repo_matrix_runtimes_come_from_the_contract(rep):
    import tomllib

    contract = tomllib.loads(
        (REPO_ROOT / "docs/spec/audio-parity-contract.toml").read_text(encoding="utf-8")
    )
    assert rep.contract_runtimes(contract) == [
        "python",
        "rust",
        "csharp",
        "go",
        "wasm",
        "cpp",
    ]


def test_repo_matrix_marks_lid_of_unified_models_na(rep):
    import tomllib

    data = tomllib.loads(MATRIX.read_text(encoding="utf-8"))
    rows = {
        (r["model"], r["check"]): r for r in data["cells"] if r["runtimes"] == ["*"]
    }
    assert rows[("multilingual-test-medium", "sensitivity:lid")]["expect"] == "n/a"
    assert rows[("kinds/multilingual-prosody", "sensitivity:lid")]["expect"] == "n/a"
    assert (
        rows[("kinds/zero-shot-multilingual-prosody", "sensitivity:lid")]["expect"]
        == "checked"
    )


def test_repo_matrix_semaine_speaker_is_a_wasm_gap(rep):
    import tomllib

    data = tomllib.loads(MATRIX.read_text(encoding="utf-8"))
    cells, errors = rep.expand_matrix(data, RUNTIMES_6)
    assert errors == []
    for check in ("speaker", "sensitivity:sid"):
        wasm = cells[("public/semaine", "wasm", check)]
        assert wasm["expect"] == "gap" and wasm["gap_ref"] == "speaker_select"
        for runtime in ("python", "rust", "go", "csharp", "cpp"):
            assert cells[("public/semaine", runtime, check)]["expect"] == "checked"


# The kinds graphs whose speaker_id 1 case the WASM runner skips (no speaker
# id in the synthesis API, feature-matrix.toml speaker_select).
WASM_SPEAKER_GAPS = {
    "kinds/fixture-426-sid-mask": ("speaker", "sensitivity:sid"),
    "kinds/legacy-upstream-multispeaker": ("speaker", "sensitivity:sid"),
    "kinds/sid-single-speaker-config": ("speaker",),
}


def test_repo_matrix_kinds_speaker_id_cells_are_wasm_gaps(rep):
    import tomllib

    data = tomllib.loads(MATRIX.read_text(encoding="utf-8"))
    cells, errors = rep.expand_matrix(data, RUNTIMES_6)
    assert errors == []
    for model, checks in WASM_SPEAKER_GAPS.items():
        for check in checks:
            wasm = cells[(model, "wasm", check)]
            assert wasm["expect"] == "gap" and wasm["gap_ref"] == "speaker_select"
            for runtime in ("python", "rust", "go", "csharp", "cpp"):
                assert cells[(model, runtime, check)]["expect"] == "checked"
        # The model loads in WASM: load stays checked (the skipped case is
        # not counted, Judge._load_result).
        assert cells[(model, "wasm", "load")]["expect"] == "checked"
    speaker_gaps = [
        key
        for key, row in cells.items()
        if row["expect"] == "gap" and row["gap_ref"] == "speaker_select"
    ]
    assert len(speaker_gaps) == 7
    assert {key[1] for key in speaker_gaps} == {"wasm"}


# The Python runtime CLI synthesizes non-streaming text sentence by sentence;
# the other runtimes read it as one utterance (text-splitter-contract.toml has
# no rule for non-streaming text), so its two-sentence e2e cases differ.
# Python and C++ synthesize non-streaming text sentence by sentence; Rust,
# Go, C# and WASM read it as one utterance (#1503, Runtime Parity Deep run
# 52267632228: Python and C++ agree with each other).
PYTHON_E2E_GAPS = {
    ("multilingual-test-medium", runtime, c)
    for runtime in ("python", "cpp")
    for c in ("e2e", "timing")
}


def test_repo_matrix_python_e2e_sentence_split_is_a_gap(rep):
    import tomllib

    data = tomllib.loads(MATRIX.read_text(encoding="utf-8"))
    cells, errors = rep.expand_matrix(data, RUNTIMES_6)
    assert errors == []
    for key in PYTHON_E2E_GAPS:
        row = cells[key]
        assert row["expect"] == "gap" and row["gap_ref"] == "text_splitter", key
        assert "one sentence at a time" in row["reason"]
        for runtime in ("rust", "go", "csharp", "wasm"):
            assert cells[(key[0], runtime, key[2])]["expect"] == "checked"
    gaps = {key for key, row in cells.items() if row["expect"] == "gap"}
    assert len(gaps) == data["max_gaps"] == 11
    assert {cells[key]["gap_ref"] for key in gaps} == {"speaker_select", "text_splitter"}
    assert {k for k in gaps if cells[k]["gap_ref"] == "text_splitter"} == PYTHON_E2E_GAPS


def test_repo_matrix_lists_streaming_abis_as_na(rep):
    import tomllib

    data = tomllib.loads(MATRIX.read_text(encoding="utf-8"))
    cells, _ = rep.expand_matrix(data, RUNTIMES_6)
    for abi in ("streaming-encoder", "streaming-decoder"):
        model = f"abi/{abi}"
        assert cells[(model, "-", "signature")]["expect"] == "checked"
        for runtime in RUNTIMES_6:
            row = cells[(model, runtime, "load")]
            assert row["expect"] == "n/a"
            assert "infer_onnx_streaming" in row["reason"]


def test_check_matrix_rejects_an_unknown_abi(rep, tmp_path):
    _fixture(tmp_path)
    rows = [
        *DEFAULT_ROWS,
        {"model": "abi/nope", "check": "load", "expect": "n/a", "reason": "r"},
    ]
    errors = rep.check_matrix(
        _matrix(tmp_path, rows), tmp_path / "cases.json", runtimes=RUNTIMES
    )
    assert any("abi/nope" in e for e in errors)


def _released_run(rep, tmp_path, results):
    rows = [
        {
            "model": "m",
            "check": "released",
            "expect": "checked",
            "producer": "onnx-released-runtime:report",
        }
    ]
    extra = tmp_path / "extra.json"
    extra.write_text(
        json.dumps(
            {
                "schema": "onnx-compat-results/1",
                "producer": "onnx-released-runtime:report",
                "runtimes_ran": RUNTIMES,
                "models": {},
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    code = rep.main(
        [
            "--cases",
            str(_fixture(tmp_path)),
            "--matrix",
            str(_matrix(tmp_path, rows)),
            "--contract",
            str(_contract(tmp_path)),
            "--producer",
            "onnx-released-runtime:report",
            "--extra-results",
            str(extra),
            "--out",
            str(out),
        ]
    )
    return code, json.loads(out.read_text(encoding="utf-8"))


KNOWN = {
    "id": "go-0.4-sid",
    "runtime_version": "0.4.0",
    "reason": "sid and the embedding were exclusive before #1471",
    "ref": "#1471",
}


def test_a_released_known_gap_is_an_existing_gap(rep, tmp_path):
    """onnx_released_runtime.py names a version's known difference
    ([[released_known_gaps]] of audio-parity-contract.toml) on the result."""
    results = [
        {
            "model": "m",
            "runtime": r,
            "check": "released",
            "result": "pass",
            "detail": "ok",
        }
        for r in ("python", "rust")
    ] + [
        {
            "model": "m",
            "runtime": "go",
            "check": "released",
            "result": "fail",
            "detail": "frames",
            "known_gap": KNOWN,
        }
    ]
    code, data = _released_run(rep, tmp_path, results)
    assert code == 0, data["cells"]
    cell = _cell(data, "go", "released")
    assert cell["status"] == "existing-gap"
    assert cell["gap_ref"] == f"released_known_gaps:{KNOWN['id']}"
    assert cell["known_gap"]["ref"] == "#1471"
    assert "exclusive" in cell["reason"]


def test_a_released_known_gap_that_passes_fails(rep, tmp_path):
    results = [
        {
            "model": "m",
            "runtime": r,
            "check": "released",
            "result": "pass",
            "detail": "ok",
        }
        for r in ("python", "rust")
    ] + [
        {
            "model": "m",
            "runtime": "go",
            "check": "released",
            "result": "pass",
            "detail": "ok",
            "known_gap": KNOWN,
        }
    ]
    code, data = _released_run(rep, tmp_path, results)
    assert code == 1
    cell = _cell(data, "go", "released")
    assert cell["status"] == "fail"
    assert "released_known_gaps" in cell["reason"]
