#!/usr/bin/env python3
"""Shared cases for phoneme timing of one trimmed inference (Issue #1447).

Contract: ``docs/spec/phoneme-timing-contract.toml``
``[calculation.post_trim_offset]``.
Output:   ``tests/fixtures/phoneme_timing/post_trim_offset_cases.json``

One inference (one sentence) is fed the ids after Strategy A padding,
``[BOS, PAD x front, body, PAD x back, EOS]``, and its audio is cut by the
post-trims of ``docs/spec/short-text-contract.toml`` ``[trim]`` before it
reaches the caller. Its timing entries must point into that cut audio:

* the cursor walk runs over the ids the model was fed and their durations
  (``ceil(max(d, 0))`` frames each), never over the pre-padding ids;
* PAD / BOS / EOS advance the cursor and get no entry;
* every entry is shifted by ``(unit_offset_samples - front_trim_samples) /
  sample_rate * 1000`` ms, where ``front_trim_samples`` is what the trim cut
  from the START of this inference's audio (0 when nothing was cut there).

The expected values are computed here from those formulas, not by calling
any runtime (``_pad`` / ``_trim`` below restate the short-text contract), so
the fixture cannot inherit a runtime's bug. The durations of the first
cases were read from real models (``test/models/multilingual-test-medium.onnx``
and the public Tsukuyomi ``releases/zs-v1/tsukuyomi.onnx``) with
``noise_scale = noise_w = 0``.

Usage:
    python scripts/regenerate_post_trim_timing_fixture.py           # write
    python scripts/regenerate_post_trim_timing_fixture.py --check   # drift check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/phoneme_timing/post_trim_offset_cases.json"

# docs/spec/short-text-contract.toml
MIN_PHONEME_IDS = 15  # [padding] min_phoneme_ids
MIN_BODY = 3  # [padding] min_body_for_strategy_a
PAD_ID = 0
EOS_MAX_FRAMES = 0  # [trim] eos_max_frames
# docs/spec/phoneme-timing-contract.toml [calculation.special_ids]
SPECIAL_IDS = (0, 1, 2)

STRATEGY_C_PAD_SAMPLES = 6615  # int(22050 * 300 / 1000), [ssml_injection]

CASES: list[dict] = [
    {
        "name": "tsukuyomi_hai_padded",
        "description": "「はい。」 on the public Tsukuyomi zs-v1 model (13 ids -> front 1, back 1); offset = Strategy C pad",
        "phoneme_ids": [1, 0, 54, 0, 10, 0, 9, 0, 8, 0, 11, 0, 2],
        "durations": [
            6.819,
            0.496,
            12.591,
            1.973,
            1.873,
            1.681,
            2.005,
            2.381,
            3.692,
            4.023,
            3.92,
            2.895,
            5.149,
            12.027,
            4.403,
        ],
        "unit_offset_samples": STRATEGY_C_PAD_SAMPLES,
    },
    {
        "name": "testmodel_hai_padded",
        "description": "「はい。」 on test/models/multilingual-test-medium.onnx (front 1, back 1); first unit, no offset",
        "phoneme_ids": [1, 0, 54, 0, 10, 0, 9, 0, 8, 0, 11, 0, 2],
        "durations": [
            0.996,
            0.616,
            0.805,
            0.779,
            0.625,
            0.799,
            1.052,
            1.139,
            1.582,
            0.818,
            1.2,
            1.159,
            0.809,
            1.038,
            4.14,
        ],
        "unit_offset_samples": 0,
    },
    {
        "name": "tsukuyomi_hola_padded",
        "description": '"Hola." on the Tsukuyomi zs-v1 model (11 ids -> front 2, back 2)',
        "phoneme_ids": [1, 0, 87, 0, 14, 0, 84, 0, 10, 0, 2],
        "durations": [
            3.953,
            0.473,
            1.276,
            5.554,
            1.979,
            6.244,
            1.507,
            1.599,
            2.583,
            4.521,
            4.129,
            9.029,
            1.187,
            10.971,
            4.909,
        ],
        "unit_offset_samples": STRATEGY_C_PAD_SAMPLES,
    },
    {
        "name": "padded_later_unit",
        "description": "a padded sentence after earlier audio: the offset and the front trim both apply",
        "phoneme_ids": [1, 0, 54, 0, 10, 0, 9, 0, 8, 0, 11, 0, 2],
        "durations": [
            0.996,
            0.616,
            0.805,
            0.779,
            0.625,
            0.799,
            1.052,
            1.139,
            1.582,
            0.818,
            1.2,
            1.159,
            0.809,
            1.038,
            4.14,
        ],
        "unit_offset_samples": 48510,
    },
    {
        "name": "padded_front_zero",
        "description": "14 ids -> front 0, back 1: only BOS is cut from the front",
        "phoneme_ids": [1, 0, 40, 0, 41, 0, 42, 0, 43, 0, 44, 0, 45, 2],
        "durations": [
            2.75,
            0.5,
            3.25,
            0.75,
            2.5,
            0.25,
            4.5,
            0.5,
            3.75,
            0.5,
            2.25,
            0.75,
            5.5,
            1.25,
            3.5,
        ],
        "unit_offset_samples": 0,
    },
    {
        "name": "unpadded_eos_trim_only",
        "description": "15 ids (not padded): only the EOS region is cut, from the end; no front shift",
        "phoneme_ids": [1, 0, 20, 0, 21, 0, 22, 0, 23, 0, 24, 0, 25, 0, 2],
        "durations": [
            1.5,
            0.25,
            3.75,
            0.5,
            2.25,
            0.75,
            4.25,
            0.5,
            2.5,
            0.25,
            3.5,
            0.75,
            4.75,
            1.25,
            5.5,
        ],
        "unit_offset_samples": 0,
    },
    {
        "name": "tiny_body_unpadded",
        "description": "body of 2 ids (< min_body): not padded; EOS trim only",
        "phoneme_ids": [1, 0, 30, 2],
        "durations": [2.5, 1.25, 6.75, 3.5],
        "unit_offset_samples": 0,
    },
]


def _pad(ids: list[int]) -> tuple[list[int], bool, int, int]:
    """[padding] of the short-text contract."""
    if len(ids) - 2 < MIN_BODY or len(ids) >= MIN_PHONEME_IDS:
        return list(ids), False, 0, 0
    needed = MIN_PHONEME_IDS - len(ids)
    front = needed // 2
    back = needed - front
    return (
        ids[:1] + [PAD_ID] * front + ids[1:-1] + [PAD_ID] * back + ids[-1:],
        True,
        front,
        back,
    )


def _trim(
    d32: np.ndarray, was_padded: bool, front: int, back: int, hop: int, n: int
) -> tuple[int, int]:
    """Samples the post-trim cuts from the (start, end) of one inference.

    [trim] of the short-text contract: the durations-based trim for padded
    input (float32 sums of the RAW durations times the hop, truncated), the
    EOS-region trim (ceil of the EOS duration) otherwise.
    """
    h = np.float32(hop)
    if was_padded:
        fr = int(np.float32(d32[0 : 1 + front].sum(dtype=np.float32)) * h)
        bk = (
            int(np.float32(d32[-(1 + back) : -1].sum(dtype=np.float32)) * h)
            if back > 0
            else 0
        )
        eos_excess = max(np.float32(0.0), d32[-1] - np.float32(EOS_MAX_FRAMES))
        bk += int(np.float32(eos_excess) * h)
        # float64 must agree, or the case would depend on the precision.
        fr64 = int(sum(float(x) for x in d32[0 : 1 + front]) * hop)
        assert fr == fr64, (fr, fr64)
        if fr >= n or fr >= n - bk:
            return 0, 0
        return fr, bk
    eos_ceil = math.ceil(float(d32[-1]))
    excess = max(0, eos_ceil - EOS_MAX_FRAMES) * hop
    if excess >= n:
        return 0, 0
    return 0, excess


def build_case(case: dict, sample_rate: int = 22050, hop: int = 256) -> dict:
    ids = case["phoneme_ids"]
    ran, was_padded, front, back = _pad(ids)
    d32 = np.asarray(case["durations"], dtype=np.float32)
    assert len(d32) == len(ran), (case["name"], len(d32), len(ran))
    frames = [math.ceil(max(float(x), 0.0)) for x in d32]
    raw_samples = sum(frames) * hop
    front_trim, back_trim = _trim(d32, was_padded, front, back, hop, raw_samples)
    kept = raw_samples - front_trim - back_trim
    offset = case["unit_offset_samples"]
    frame_ms = hop / sample_rate * 1000.0
    shift_ms = (offset - front_trim) / sample_rate * 1000.0
    entries = []
    cursor = 0.0
    for pid, f in zip(ran, frames, strict=True):
        start = cursor
        cursor = cursor + f * frame_ms
        if pid in SPECIAL_IDS:
            continue
        entries.append(
            {
                "phoneme_id": pid,
                "start_ms": start + shift_ms,
                "end_ms": cursor + shift_ms,
                "duration_ms": f * frame_ms,
            }
        )
    unit_start_ms = offset / sample_rate * 1000.0
    unit_end_ms = (offset + kept) / sample_rate * 1000.0
    # Every entry lies inside the delivered audio of the unit.
    for e in entries:
        assert (
            unit_start_ms - 1e-9 <= e["start_ms"] <= e["end_ms"] <= unit_end_ms + 1e-9
        ), (case["name"], e)
    return {
        "name": case["name"],
        "description": case["description"],
        "inputs": {
            "phoneme_ids": ids,
            "durations": case["durations"],
            "sample_rate": sample_rate,
            "hop_length": hop,
            "unit_offset_samples": offset,
        },
        "expected": {
            "phoneme_ids_fed": ran,
            "was_padded": was_padded,
            "front_pad": front,
            "back_pad": back,
            "model_audio_samples": raw_samples,
            "front_trim_samples": front_trim,
            "back_trim_samples": back_trim,
            "unit_audio_samples": kept,
            "entries": entries,
            "last_end_ms": entries[-1]["end_ms"] if entries else None,
            "unit_start_ms": unit_start_ms,
            "unit_end_ms": unit_end_ms,
        },
    }


def render() -> str:
    doc = {
        "schema_version": 1,
        "contract": "docs/spec/phoneme-timing-contract.toml [calculation.post_trim_offset]",
        "generator": "scripts/regenerate_post_trim_timing_fixture.py",
        "tolerance_ms": 1e-6,
        "notes": (
            "inputs.durations are the model's durations for expected.phoneme_ids_fed "
            "(the padded ids). A test feeds them, with model audio of "
            "expected.model_audio_samples samples, through the runtime's synthesis "
            "entry point and compares the timing entries (ids / start_ms / end_ms / "
            "duration_ms) and the unit's delivered length."
        ),
        "cases": [build_case(c) for c in CASES],
    }
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the fixture is stale")
    args = ap.parse_args()
    text = render()
    if args.check:
        current = (
            FIXTURE_PATH.read_text(encoding="utf-8") if FIXTURE_PATH.exists() else ""
        )
        if current != text:
            print(
                f"{FIXTURE_PATH.relative_to(REPO_ROOT)} is stale; run {Path(__file__).name}",
                file=sys.stderr,
            )
            return 1
        print("post-trim timing fixture is up to date")
        return 0
    FIXTURE_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
