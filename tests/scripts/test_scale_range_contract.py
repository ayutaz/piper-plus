"""Synthesis scale range contract gate (Issue #1084, item 8).

``docs/spec/inference-input-contract.toml`` ``[scales]`` declares the
acceptance range of noise_scale, length_scale and noise_w and names a shared
fixture of boundary cases plus the runtime tests that load it. This gate
keeps the fixture consistent with the declared ranges and fails when a
listed consumer stops naming the fixture, so a runtime cannot drop the
range check silently.
"""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = REPO_ROOT / "docs/spec/inference-input-contract.toml"
SCALES = ("noise_scale", "length_scale", "noise_w")


def _section() -> dict:
    with CONTRACT.open("rb") as f:
        return tomllib.load(f)["scales"]


def _fixture() -> dict:
    return json.loads((REPO_ROOT / _section()["range_cases"]).read_text("utf-8"))


def _in_range(bounds: dict, value: float) -> bool:
    """Reference check written from the contract keys."""
    if not math.isfinite(value):
        return False
    if "min_inclusive" in bounds:
        lower_ok = value >= bounds["min_inclusive"]
    else:
        lower_ok = value > bounds["min_exclusive"]
    return lower_ok and value <= bounds["max_inclusive"]


def test_each_range_declares_one_lower_bound() -> None:
    section = _section()
    for scale in SCALES:
        bounds = section[f"{scale}_range"]
        assert ("min_inclusive" in bounds) != ("min_exclusive" in bounds), scale
        assert bounds["max_inclusive"] == 5.0, scale


def test_length_scale_excludes_zero_and_noise_scales_include_it() -> None:
    section = _section()
    assert not _in_range(section["length_scale_range"], 0.0)
    assert _in_range(section["noise_scale_range"], 0.0)
    assert _in_range(section["noise_w_range"], 0.0)


def test_defaults_are_in_range() -> None:
    section = _section()
    defaults = _fixture()["defaults"]
    for scale in SCALES:
        assert defaults[scale] == section[f"default_{scale}"], scale
        assert _in_range(section[f"{scale}_range"], defaults[scale]), scale


def test_fixture_cases_follow_the_ranges() -> None:
    section = _section()
    codes = set(section["error_codes"]["codes"])
    names = set()
    for case in _fixture()["cases"]:
        assert case["name"] not in names, case["name"]
        names.add(case["name"])
        bounds = section[f"{case['scale']}_range"]
        assert case["valid"] == _in_range(bounds, case["value"]), case["name"]
        if case["valid"]:
            assert "error_code" not in case, case["name"]
        else:
            assert case["error_code"] in codes, case["name"]
            assert case["error_code"] == case["scale"].replace("_", "-") + (
                "-out-of-range"
            ), case["name"]


def test_fixture_covers_the_boundaries() -> None:
    by_scale: dict[str, set[float]] = {s: set() for s in SCALES}
    for case in _fixture()["cases"]:
        by_scale[case["scale"]].add(case["value"])
    for scale, values in by_scale.items():
        assert {0.0, 2.5, 5.0, 5.01} <= values, scale
        assert any(v < 0 for v in values), scale


@pytest.mark.parametrize("consumer", _section()["range_consumers"])
def test_consumer_names_the_fixture(consumer: str) -> None:
    path = REPO_ROOT / consumer
    assert path.is_file(), consumer
    fixture_name = Path(_section()["range_cases"]).name
    assert fixture_name in path.read_text(encoding="utf-8"), consumer
