#!/usr/bin/env python3
"""Regenerate the float -> int16 conversion fixture shared by every runtime.

Source of truth: ``src/python/piper_train/vits/utils.py:audio_float_to_int16``
                 (the training-side conversion; imported here, not re-typed)
Output:          ``tests/fixtures/int16_conversion/cases.json``
Contract:        ``docs/spec/audio-parity-contract.toml`` ``[int16_conversion]``

The rule every runtime follows (#1084), bit for bit:

* ``peak = max(|x|)`` over the float32 samples;
* ``scale = float32(32767 / max(0.01, peak))`` (the division rounds to
  float32, so a quiet input below 0.01 is scaled by 3276700);
* ``y = float32(x * scale)`` (a float32 product);
* clip ``y`` to ``[-32767, 32767]`` and truncate toward zero to int16
  (no rounding to nearest).

Every input number is a float32 value written as the shortest decimal that
reads back as exactly that value (``repr`` of the float32 widened to double),
so a runtime that parses it as a double and narrows it to float32 gets the
same sample the generator used.

Usage:
    python scripts/regenerate_int16_conversion_fixture.py            # regenerate
    python scripts/regenerate_int16_conversion_fixture.py --check    # CI: drift check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_PATH = REPO_ROOT / "src/python/piper_train/vits/utils.py"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/int16_conversion/cases.json"


def _load_canonical():
    # Load the module by path: importing the piper_train package pulls in the
    # training stack, and utils.py itself only needs numpy (torch is optional).
    spec = importlib.util.spec_from_file_location(
        "_piper_train_vits_utils", CANONICAL_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.audio_float_to_int16


def _float64_formula(samples: list[float]) -> list[int]:
    """The conversion computed in float64 (Go before #1084).

    Only used to prove a case still tells float32 and float64 apart.
    """
    peak = max((abs(x) for x in samples), default=0.0)
    scale = 32767.0 / max(0.01, peak)
    return [int(max(-32767.0, min(32767.0, x * scale))) for x in samples]


# ``distinguishes_float64``: the float64 formula gives a different int16 for at
# least one sample. The generator fails if a case loses that property.
CASES: list[dict] = [
    {
        "name": "speech_like",
        "note": "decaying sine, peak 0.5077515244483948",
        "input": [
            0.029999999329447746,
            0.42892834544181824,
            0.5077515244483948,
            0.2854214906692505,
            -0.11967482417821884,
            -0.44682925939559937,
            -0.42130574584007263,
            -0.08438454568386078,
            0.2432740479707718,
            0.352826863527298,
            0.2572445273399353,
            0.014772119000554085,
            -0.2580937445163727,
            -0.3371945917606354,
            -0.1400466114282608,
            0.12366016954183578,
            0.23747052252292633,
            0.2013610154390335,
            0.0726424902677536,
            -0.1205834373831749,
            -0.24572503566741943,
            -0.15932029485702515,
            0.045837074518203735,
            0.15925061702728271,
        ],
    },
    {
        "name": "peak_below_0_01",
        "note": "peak 0.006 < 0.01, so scale = float32(32767 / 0.01) = 3276700",
        "input": [
            0.006000000052154064,
            -0.0029520553071051836,
            0.004108096472918987,
            0.0047593615017831326,
            -0.0011291848495602608,
            0.0,
        ],
        "distinguishes_float64": True,
    },
    {
        "name": "peak_is_float32_0_01",
        "note": "peak = float32(0.01) = 0.009999999776..., just below 0.01",
        "input": [0.009999999776482582, -0.004999999888241291, 0.00009999999747378752],
        "distinguishes_float64": True,
    },
    {
        "name": "negative_peak",
        "note": "the peak is a negative sample",
        "input": [-0.8288946151733398, 0.5, -0.7832074165344238, 0.25],
        "distinguishes_float64": True,
    },
    {
        "name": "float32_vs_float64_at_peak",
        "note": "float32(peak * scale) truncates to 32766; in float64 it is 32767",
        "input": [0.7726142406463623, 0.6960693001747131, -0.7726142406463623],
        "distinguishes_float64": True,
    },
    {
        "name": "float32_vs_float64_below_peak",
        "note": "samples below the peak that truncate one lower in float64",
        "input": [
            0.2581968605518341,
            0.21917617321014404,
            0.14229312539100647,
            -0.20499256253242493,
            0.1058412492275238,
            -0.16685441136360168,
            0.1525920033454895,
        ],
        "distinguishes_float64": True,
    },
    {
        "name": "plus_minus_peak_exact",
        "note": "+peak and -peak map to +32767 and -32767",
        "input": [1.0, -1.0, 0.5, -0.25],
    },
    {
        "name": "plus_minus_peak_truncates",
        "note": "float32(peak * scale) is just below 32767, so +-peak gives +-32766",
        "input": [0.2017972320318222, -0.2017972320318222, 0.10000000149011612],
        "distinguishes_float64": True,
    },
    {
        "name": "peak_above_one",
        "note": "model output above 1.0 is scaled down, not clipped",
        "input": [1.5, -0.75, 0.30000001192092896, -1.25],
    },
    {
        "name": "all_zeros",
        "note": "peak 0 -> scale 3276700, every sample stays 0",
        "input": [0.0, 0.0, 0.0, 0.0],
    },
    {
        "name": "single_sample",
        "note": "one sample is its own peak",
        "input": [-0.3333333432674408],
    },
    {
        "name": "empty",
        "note": (
            "empty in, empty out (the canonical returns an empty buffer, as "
            "every runtime does)"
        ),
        "input": [],
    },
]


def _check_float32_exact(name: str, samples: list[float]) -> None:
    for x in samples:
        if float(np.float32(x)) != x or not math.isfinite(x):
            raise SystemExit(f"{name}: {x!r} is not a finite float32 value")


def build() -> dict:
    canonical = _load_canonical()
    cases = []
    for case in CASES:
        samples = [float(x) for x in case["input"]]
        _check_float32_exact(case["name"], samples)
        # The empty case goes through the canonical too: it returns an empty
        # buffer since it stopped raising on an empty array.
        expected = canonical(np.asarray(samples, dtype=np.float32))
        assert expected.dtype == np.int16, expected.dtype
        expected_list = [int(v) for v in expected]
        differs = _float64_formula(samples) != expected_list
        if case.get("distinguishes_float64", False) != differs:
            raise SystemExit(
                f"{case['name']}: distinguishes_float64 should be {differs}"
            )
        cases.append(
            {
                "name": case["name"],
                "note": case["note"],
                "distinguishes_float64": differs,
                "input": samples,
                "expected": expected_list,
            }
        )
    return {
        "schema_version": 1,
        "description": (
            "float32 model output -> int16 PCM. Generated by "
            "scripts/regenerate_int16_conversion_fixture.py from "
            "src/python/piper_train/vits/utils.py:audio_float_to_int16. "
            "Rule: peak = max|x|; scale = float32(32767 / max(0.01, peak)); "
            "y = float32(x * scale); clip to [-32767, 32767]; truncate toward "
            "zero. Spec: docs/spec/audio-parity-contract.toml [int16_conversion]."
        ),
        "canonical": "src/python/piper_train/vits/utils.py:audio_float_to_int16",
        "max_wav_value": 32767,
        "min_peak": 0.01,
        "cases": cases,
    }


def render(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the fixture on disk differs from what would be generated",
    )
    args = parser.parse_args()

    text = render(build())
    if args.check:
        current = (
            FIXTURE_PATH.read_text(encoding="utf-8") if FIXTURE_PATH.exists() else ""
        )
        if current != text:
            print(
                f"{FIXTURE_PATH.relative_to(REPO_ROOT)} is out of date; run "
                "python scripts/regenerate_int16_conversion_fixture.py",
                file=sys.stderr,
            )
            return 1
        print(f"{FIXTURE_PATH.relative_to(REPO_ROOT)} is up to date")
        return 0

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
