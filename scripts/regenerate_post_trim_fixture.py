#!/usr/bin/env python3
"""Regenerate the normalise-then-trim fixture shared by every runtime (#1084).

Source of truth: ``_synthesize_ids_core`` of
                 ``src/python_run/piper_plus/voice.py``, which converts the
                 whole model output with ``audio_float_to_int16`` and only
                 then cuts it with ``_apply_post_trim``; and ``CASES`` below.
Output:          ``tests/fixtures/short_text/post_trim_cases.json``

The order matters when the cut part holds the peak: the canonical code
scales the kept samples by the peak of the whole output, so cutting first
and normalising the rest would make them louder. Each case puts the peak in
the part that is cut (the RMS trim's unmeasured remainder, the front or back
padding, the EOS region) or keeps everything as a control.

A case gives float32 model output as ``[sample_count, value]`` runs (the
values are float32 numbers written in full, so parsing them as a double and
rounding to float32 gives them back), the durations and padding the post
trim sees, and the expected int16 output as runs. Every runtime feeds the
samples through its own synthesis post-processing (int16 conversion and
post trim, in its own order) and compares the int16 samples.

Usage:
    python scripts/regenerate_post_trim_fixture.py            # regenerate
    python scripts/regenerate_post_trim_fixture.py --check    # drift check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/short_text/post_trim_cases.json"

CASES: list[dict] = [
    {
        "name": "rms_peak_in_unmeasured_remainder",
        "description": (
            "No durations: the RMS trim ends at the last full window and drops "
            "the remainder, which holds the peak (-1.0). The kept body (0.125) "
            "stays at 0.125 * 32767, not full scale."
        ),
        "runs": [[512, 0.0], [2560, 0.125], [100, 0.0], [5, -1.0]],
        "was_padded": True,
        "front_pad": 1,
        "back_pad": 1,
        "hop_size": 256,
        "durations": None,
    },
    {
        "name": "durations_peak_in_front_padding",
        "description": (
            "Layout [BOS, pad x2, body x3, pad x2, EOS]: BOS and the front "
            "padding (4 frames) are cut, and they hold the peak (1.0)."
        ),
        "runs": [[1000, 0.0625], [24, 1.0], [3072, 0.25], [1024, 0.0625]],
        "was_padded": True,
        "front_pad": 2,
        "back_pad": 2,
        "hop_size": 256,
        "durations": [1.0, 1.0, 2.0, 4.0, 4.0, 4.0, 1.0, 1.0, 2.0],
    },
    {
        "name": "durations_peak_in_eos_with_hop_128",
        "description": (
            "Layout [BOS, pad, body x2, pad, EOS] with hop 128: the back "
            "padding and the EOS region are cut, and the EOS holds the peak "
            "(-0.75)."
        ),
        "runs": [[256, 0.03125], [1024, 0.3], [384, 0.03125], [128, -0.75]],
        "was_padded": True,
        "front_pad": 1,
        "back_pad": 1,
        "hop_size": 128,
        "durations": [1.0, 1.0, 4.0, 4.0, 1.0, 3.0],
    },
    {
        "name": "eos_region_peak_unpadded",
        "description": (
            "Unpadded input with durations: the EOS region (3 frames) is cut "
            "(issue #499) and holds the peak (0.7). The kept body (0.3) is "
            "scaled by float32(32767 / 0.7)."
        ),
        "runs": [[3584, 0.3], [700, 0.7], [68, 0.0]],
        "was_padded": False,
        "front_pad": 0,
        "back_pad": 0,
        "hop_size": 256,
        "durations": [2.0, 6.0, 6.0, 3.0],
    },
    {
        "name": "nothing_cut_unpadded_without_durations",
        "description": "Unpadded and no durations: the whole output is kept.",
        "runs": [[100, 0.25], [50, -0.5]],
        "was_padded": False,
        "front_pad": 0,
        "back_pad": 0,
        "hop_size": 256,
        "durations": None,
    },
]


def _runtime():
    """Import the runtime package's conversion and post trim."""
    sys.path.insert(0, str(REPO_ROOT / "src/python_run"))
    from piper_plus.util import audio_float_to_int16  # noqa: PLC0415
    from piper_plus.voice import _apply_post_trim  # noqa: PLC0415

    return audio_float_to_int16, _apply_post_trim


def _expand(runs: list[list]):
    import numpy as np  # noqa: PLC0415

    return np.concatenate(
        [np.full(count, value, dtype=np.float32) for count, value in runs]
    )


def _to_runs(samples) -> list[list[int]]:
    runs: list[list[int]] = []
    for value in samples.tolist():
        if runs and runs[-1][1] == value:
            runs[-1][0] += 1
        else:
            runs.append([1, int(value)])
    return runs


def build_fixture() -> dict:
    import numpy as np  # noqa: PLC0415

    to_int16, post_trim = _runtime()
    names = [case["name"] for case in CASES]
    if len(names) != len(set(names)):
        raise SystemExit("ERROR: CASES has duplicate names")

    cases = []
    for case in CASES:
        # Store the float32 value itself, so every runtime parses the same
        # float32 sample.
        runs = [[count, float(np.float32(value))] for count, value in case["runs"]]
        audio = _expand(runs)
        durations = (
            None
            if case["durations"] is None
            else np.asarray(case["durations"], dtype=np.float32)
        )
        out = post_trim(
            to_int16(audio),
            durations,
            case["was_padded"],
            case["front_pad"],
            case["back_pad"],
            case["hop_size"],
        )
        # Guard the point of each case: cutting first and normalising the
        # rest must give other samples, unless nothing is cut.
        cut_first = to_int16(audio[: len(out)]) if len(out) else out
        if len(out) < len(audio) and np.array_equal(cut_first, out):
            raise SystemExit(f"ERROR: case {case['name']!r} does not cut the peak")
        cases.append(
            {
                "name": case["name"],
                "description": case["description"],
                "runs": runs,
                "length": len(audio),
                "was_padded": case["was_padded"],
                "front_pad": case["front_pad"],
                "back_pad": case["back_pad"],
                "hop_size": case["hop_size"],
                "durations": case["durations"],
                "expected_length": len(out),
                "expected_runs": _to_runs(out),
            }
        )

    return {
        "schema_version": 1,
        "comment": (
            "Normalise-then-trim cases (#1084). Regenerate via "
            "`python scripts/regenerate_post_trim_fixture.py`. Source: "
            "audio_float_to_int16 and _apply_post_trim of "
            "src/python_run/piper_plus/ (the int16 conversion of the whole "
            "model output comes first, the post trim second). runs = "
            "[sample_count, float32 value] of the model output; "
            "expected_runs = [sample_count, int16 value] of the result."
        ),
        "cases": cases,
    }


def _serialize(fixture: dict) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the in-tree fixture matches the runtime code",
    )
    args = parser.parse_args()

    serialized = _serialize(build_fixture())
    rel = FIXTURE_PATH.relative_to(REPO_ROOT)

    if args.check:
        if (
            not FIXTURE_PATH.exists()
            or FIXTURE_PATH.read_text(encoding="utf-8") != serialized
        ):
            print(
                f"ERROR: {rel} is out of sync. Run "
                "`python scripts/regenerate_post_trim_fixture.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {rel} is up-to-date.")
        return 0

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(serialized, encoding="utf-8")
    print(f"Wrote {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
