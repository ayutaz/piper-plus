#!/usr/bin/env python3
"""Regenerate the RMS silence-trim fixture shared by every runtime (#1084).

Source of truth: ``_trim_silence`` of ``src/python_run/piper_plus/voice.py``
                 (the Strategy A fallback trim used when a model has no
                 ``durations`` output) and ``CASES`` below.
Output:          ``tests/fixtures/short_text/rms_trim_cases.json``

Each case describes int16 audio (already peak-normalised, as the runtimes
trim it) as a list of ``[sample_count, int16_value]`` runs, so the fixture
stays small. The expected value is the ``[start, end)`` slice that the
canonical ``_trim_silence`` keeps. Every runtime's test expands the runs,
trims them with its own implementation and compares the slice.

The amplitudes are 0, +/-100, +/-3000 and 32767. A run of 3000 gives a
window RMS of 0.0916 and a run of 100 gives 0.0031, both far from the 0.01
threshold, so the float precision of a runtime cannot flip a window. The
runtimes that trim float audio (C#, WASM, the C++ float path) feed
``value * 0.01 / 32767`` and let their own int16 conversion map it back
to about ``value``; a difference of one int16 step does not move any
window across the threshold either.

Usage:
    python scripts/regenerate_rms_trim_fixture.py            # regenerate
    python scripts/regenerate_rms_trim_fixture.py --check    # drift check
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/short-text-contract.toml"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/short_text/rms_trim_cases.json"

LOUD = 3000
QUIET = 100

# name -> (description, runs). Window = 256 samples, min_samples = 2205.
CASES: list[dict] = [
    {
        "name": "all_silence",
        "description": "No window is above the threshold: keep the first min_samples.",
        "runs": [[4000, 0]],
    },
    {
        "name": "quiet_noise_is_silence",
        "description": "A window RMS of 0.003 is below 0.01, so this is silence too.",
        "runs": [[512, 0], [2560, QUIET], [512, 0]],
    },
    {
        "name": "length_equal_to_min_samples_untouched",
        "description": "len <= min_samples: returned as is, leading silence included.",
        "runs": [[1000, 0], [1205, LOUD]],
    },
    {
        "name": "length_below_min_samples_untouched",
        "description": "len < min_samples: returned as is.",
        "runs": [[100, 0], [1000, LOUD], [100, 0]],
    },
    {
        "name": "leading_and_trailing_silence",
        "description": "Silence before and after whole windows of sound is cut.",
        "runs": [[1024, 0], [2560, LOUD], [1100, 0]],
    },
    {
        "name": "negative_amplitude",
        "description": "The sign does not matter to the RMS.",
        "runs": [[512, 0], [2560, -LOUD], [512, 0]],
    },
    {
        "name": "interior_silence_kept",
        "description": "Only leading and trailing silence is cut; a gap inside stays.",
        "runs": [[512, 0], [512, LOUD], [2048, 0], [512, LOUD], [512, 0]],
    },
    {
        "name": "sound_straddles_window_boundaries",
        "description": (
            "Sound from 1000 to 3499: the windows holding its first and last "
            "samples count, so the slice snaps outwards to window edges."
        ),
        "runs": [[1000, 0], [2500, LOUD], [1500, 0]],
    },
    {
        "name": "single_click_window_is_silence",
        "description": (
            "One loud sample in a window gives RMS 3000/32768/16 = 0.0057, "
            "below the threshold, so that window stays silent."
        ),
        "runs": [[300, 0], [1, LOUD], [700, 0], [2560, LOUD], [1000, 0]],
    },
    {
        "name": "sound_only_in_remainder_is_dropped",
        "description": (
            "Windows are len // 256 non-overlapping blocks from 0; the "
            "remainder is not measured, so sound only there counts as silence."
        ),
        "runs": [[2560, 0], [100, LOUD]],
    },
    {
        "name": "remainder_dropped_from_end",
        "description": (
            "Sound everywhere: the end is the end of the last full window, "
            "not len, because the remainder is not measured."
        ),
        "runs": [[3000, LOUD]],
    },
    {
        "name": "full_scale_sound",
        "description": "A full-scale run is kept whole (len is a multiple of 256).",
        "runs": [[4096, 32767]],
    },
    {
        "name": "short_sound_expands_around_center",
        "description": (
            "Two loud windows (512 samples) are shorter than min_samples: "
            "the slice grows to min_samples around their center."
        ),
        "runs": [[2048, 0], [512, LOUD], [2048, 0]],
    },
    {
        "name": "short_sound_expands_from_head",
        "description": "The expansion would start before 0, so it starts at 0.",
        "runs": [[256, 0], [256, LOUD], [4000, 0]],
    },
    {
        "name": "short_sound_expands_to_tail",
        "description": (
            "The expansion would end past len, so it ends at len and starts "
            "min_samples earlier; the unmeasured remainder is kept."
        ),
        "runs": [[4000, 0], [300, LOUD]],
    },
]


def expand(runs: list[list[int]]):
    import numpy as np  # noqa: PLC0415

    parts = [np.full(count, value, dtype=np.int16) for count, value in runs]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


def _canonical_trim():
    """Import ``_trim_silence`` from the runtime package in this checkout."""
    sys.path.insert(0, str(REPO_ROOT / "src/python_run"))
    from piper_plus.voice import _trim_silence  # noqa: PLC0415

    return _trim_silence


def _locate(audio, trimmed) -> tuple[int, int]:
    """Return ``(start, end)`` such that ``trimmed`` is ``audio[start:end]``.

    ``_trim_silence`` returns a slice (a view) of its input, so the offset
    is read from the buffer addresses rather than searched for: a search
    would be ambiguous on piecewise-constant audio.
    """
    import numpy as np  # noqa: PLC0415

    if len(trimmed) == 0:
        raise SystemExit("ERROR: _trim_silence returned no samples")
    if not np.shares_memory(audio, trimmed):
        raise SystemExit("ERROR: _trim_silence did not return a slice of its input")
    start = (trimmed.ctypes.data - audio.ctypes.data) // audio.itemsize
    return int(start), int(start + len(trimmed))


def build_fixture() -> dict:
    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    trim = contract["trim"]
    trim_silence = _canonical_trim()

    names = [case["name"] for case in CASES]
    if len(names) != len(set(names)):
        raise SystemExit("ERROR: CASES has duplicate names")

    cases = []
    for case in CASES:
        audio = expand(case["runs"])
        trimmed = trim_silence(
            audio,
            threshold_rms=trim["threshold_rms"],
            window=trim["window_size"],
            min_samples=trim["min_samples"],
        )
        start, end = _locate(audio, trimmed)
        # Cross-check against the rule written out in the contract, so a
        # change to voice.py cannot silently rewrite every runtime's target.
        if (start, end) != _reference_bounds(audio, trim):
            raise SystemExit(
                f"ERROR: case {case['name']!r}: voice._trim_silence and the "
                "fixture's reference rule disagree"
            )
        cases.append(
            {
                "name": case["name"],
                "description": case["description"],
                "runs": case["runs"],
                "length": len(audio),
                "expected_start": start,
                "expected_end": end,
            }
        )

    return {
        "schema_version": 1,
        "comment": (
            "RMS silence-trim cases (Strategy A fallback without durations, "
            "#1084). Regenerate via `python scripts/regenerate_rms_trim_fixture.py`. "
            "Source: _trim_silence of src/python_run/piper_plus/voice.py. "
            "runs = [sample_count, int16_value] pairs of the peak-normalised "
            "int16 audio; the trim keeps audio[expected_start:expected_end]."
        ),
        "threshold_rms": trim["threshold_rms"],
        "window_size": trim["window_size"],
        "min_samples": trim["min_samples"],
        "int16_divisor": trim["int16_divisor"],
        "rms_window": trim["rms_window"],
        "cases": cases,
    }


def _reference_bounds(audio, trim: dict) -> tuple[int, int]:
    """The contract's rule written out, to pin which slice offset is meant."""
    import math  # noqa: PLC0415

    n = len(audio)
    window = trim["window_size"]
    min_samples = trim["min_samples"]
    if n <= min_samples:
        return 0, n
    above = []
    for w in range(n // window):
        block = audio[w * window : (w + 1) * window]
        mean_sq = sum((int(s) / trim["int16_divisor"]) ** 2 for s in block) / window
        if math.sqrt(mean_sq) > trim["threshold_rms"]:
            above.append(w)
    if not above:
        return 0, min_samples
    start = above[0] * window
    end = min((above[-1] + 1) * window, n)
    if end - start < min_samples:
        center = (start + end) // 2
        start = max(0, center - min_samples // 2)
        end = min(n, start + min_samples)
        start = max(0, end - min_samples)
    return start, end


def _serialize(fixture: dict) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the in-tree fixture matches voice._trim_silence",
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
                "`python scripts/regenerate_rms_trim_fixture.py`.",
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
