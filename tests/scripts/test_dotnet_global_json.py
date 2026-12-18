"""Keep the .NET SDK that CI builds with on the major version the projects target.

``global.json`` pins the SDK. With ``rollForward: latestMajor`` a runner image
that ships .NET 11 would silently build the ``net10.0`` projects with SDK 11
(#1107). Only roll-forward policies that stay inside the pinned major are
allowed, and the pinned major must match every project's target framework.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Policies that never select an SDK from another major version.
SAME_MAJOR_POLICIES = {"patch", "feature", "minor", "latestPatch", "latestFeature", "latestMinor", "disable"}


def global_json_problems(global_json: dict, target_frameworks: set[str]) -> list[str]:
    sdk = global_json.get("sdk", {})
    problems = []
    policy = sdk.get("rollForward", "latestPatch")
    if policy not in SAME_MAJOR_POLICIES:
        problems.append(f"rollForward {policy!r} can select an SDK from another major version")
    major = str(sdk.get("version", "")).split(".")[0]
    for tfm in sorted(target_frameworks):
        match = re.fullmatch(r"net(\d+)\.\d+", tfm)
        if match and match.group(1) != major:
            problems.append(f"SDK major {major} does not match target framework {tfm}")
    if sdk.get("allowPrerelease", True):
        problems.append("allowPrerelease must be false")
    return problems


def _target_frameworks() -> set[str]:
    found = set()
    for csproj in (ROOT / "src/csharp").rglob("*.csproj"):
        found.update(re.findall(r"<TargetFrameworks?>([^<]+)</TargetFrameworks?>", csproj.read_text(encoding="utf-8")))
    return {tfm.strip() for value in found for tfm in value.split(";") if tfm.strip()}


def test_global_json_stays_on_the_target_major():
    global_json = json.loads((ROOT / "global.json").read_text(encoding="utf-8"))
    frameworks = _target_frameworks()
    assert frameworks, "no C# project target framework found"
    assert global_json_problems(global_json, frameworks) == []


def test_latest_major_is_rejected():
    problems = global_json_problems(
        {"sdk": {"version": "10.0.100", "rollForward": "latestMajor", "allowPrerelease": False}},
        {"net10.0"},
    )
    assert any("latestMajor" in p for p in problems)


def test_sdk_major_must_match_the_target_framework():
    problems = global_json_problems(
        {"sdk": {"version": "11.0.100", "rollForward": "latestFeature", "allowPrerelease": False}},
        {"net10.0"},
    )
    assert any("net10.0" in p for p in problems)
