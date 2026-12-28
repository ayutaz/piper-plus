"""Pin the Xcode that the Swift and Apple release jobs build with, and test the floor (#1107).

The macOS runner image picks its default Xcode, so an image update could move
``swift-g2p-ci.yml`` and the Apple release jobs to another Xcode without a
change here. Every macOS job in those two workflows selects its Xcode with
``xcode-select`` right after the checkout.

``Package.swift`` declares a ``swift-tools-version``, the oldest Swift that
can build the package. CI must build and test with the Xcode that ships it:
``swift-g2p-ci.yml`` runs the Xcode the release jobs use on every event, and
the floor Xcode and the newest Xcode on a push to dev. GitHub retired the
macos-14 image (Xcode 15.x) on 2026-11-02, so the floor is the oldest Xcode
on macos-15, and the manifests declare the Swift it ships. The language mode
stays Swift 5 (``swiftLanguageModes: [.v5]``): raising the tools version must
not also turn on the Swift 6 checks for consumers.

A push to dev also runs the tests on an iOS simulator, in the same job.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
SWIFT_CI = "swift-g2p-ci.yml"
RELEASE = "release-shared-lib.yml"

_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

# The Swift each Xcode ships (https://developer.apple.com/support/xcode/).
SWIFT_OF_XCODE = {
    "16.0": "6.0",
    "16.1": "6.0",
    "16.2": "6.0",
    "16.3": "6.1",
    "16.4": "6.1",
    "26.0.1": "6.2",
    "26.1.1": "6.2",
    "26.2": "6.2",
    "26.3": "6.2",
}

# Every tracked SwiftPM manifest: the release one, the CI one, and the example.
MANIFESTS = [
    "Package.swift",
    "Package.ci.swift",
    "examples/swift-g2p/HelloG2P/Package.swift",
    "examples/swift-g2p/HelloG2P/Package.ci.swift",
]

# Requirement lines that state the oldest Xcode / Swift a consumer needs.
REQUIREMENT_DOCS = {
    "docs/guides/platform/swift-g2p-integration.md": [r"^\| Xcode \| (?P<xcode>[\d.]+)\+", r"^\| Swift \| (?P<swift>[\d.]+)\+"],
    "docs/guides/platform/ios-integration.md": [r"^\| Xcode \| (?P<xcode>[\d.]+)\+"],
    "examples/dart/README.md": [r"^- \*\*Xcode\*\* (?P<xcode>[\d.]+)\+"],
}

SELECT_RE = re.compile(r'sudo xcode-select -s "/Applications/Xcode_\$\{?(?P<var>[A-Z_]+)\}?\.app"')


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _names_macos(text: str) -> bool:
    # An external runner's label need not say macOS ("getmac-sequoia").
    return "macos" in text or any(label in text for label in ci_job_matrix.EXTERNAL_RUNNER_OS)


def _runs_on_macos(job: dict) -> bool:
    runs_on = str(job.get("runs-on", ""))
    if _names_macos(runs_on):
        return True
    return "matrix." in runs_on and _names_macos(str(job.get("strategy", {}).get("matrix", "")))


@pytest.mark.parametrize(
    ("runs_on", "macos"),
    [
        ("macos-15", True),
        ("getmac-sequoia", True),
        ("groundbox-macos-6vcpu", True),
        ("${{ matrix.runner || 'macos-15' }}", True),
        ("ubuntu-24.04", False),
    ],
)
def test_runs_on_macos_knows_the_external_runners(runs_on, macos):
    """A job moved to GetMac (docs/ci/macos-runner-distribution.md) is still checked."""
    assert _runs_on_macos({"runs-on": runs_on}) is macos


def _swift_matrix() -> dict:
    return _load(SWIFT_CI)["jobs"]["swift-test"]["strategy"]["matrix"]


def _floor_xcode() -> str:
    return min(_swift_matrix()["xcode"], key=_version_key)


def _release_xcode() -> str:
    return str(_load(RELEASE)["env"]["XCODE_VERSION"])


def _tools_version(manifest: str) -> str:
    first = (ROOT / manifest).read_text(encoding="utf-8").splitlines()[0]
    match = re.fullmatch(r"// swift-tools-version: ?(\d+\.\d+)(?:\.\d+)?", first)
    assert match, f"{manifest}: first line is not a swift-tools-version comment: {first!r}"
    return match.group(1)


@pytest.mark.parametrize("workflow", [SWIFT_CI, RELEASE])
def test_every_macos_job_selects_xcode_after_checkout(workflow):
    jobs = _load(workflow)["jobs"]
    macos_jobs = {name: job for name, job in jobs.items() if _runs_on_macos(job)}
    assert macos_jobs, f"{workflow}: no macOS job found"
    for name, job in macos_jobs.items():
        steps = job["steps"]
        assert str(steps[0].get("uses", "")).startswith("actions/checkout@"), f"{workflow}:{name}: first step is not the checkout"
        select = steps[1]
        match = SELECT_RE.search(select.get("run", ""))
        assert match, f"{workflow}:{name}: the step after the checkout does not select a pinned Xcode with xcode-select"
        assert match.group("var") in select.get("env", {}) or match.group("var") in _load(workflow).get("env", {}), (
            f"{workflow}:{name}: Xcode version variable {match.group('var')} is not set"
        )
        assert "xcodebuild -version" in select["run"], f"{workflow}:{name}: the select step does not log the Xcode it chose"


def _newest_xcode() -> str:
    return max(_swift_matrix()["xcode"], key=_version_key)


def test_release_jobs_and_the_swift_ci_use_the_same_xcode():
    release = _release_xcode()
    assert release in SWIFT_OF_XCODE, f"add Xcode {release} to SWIFT_OF_XCODE"
    assert release in _swift_matrix()["xcode"]


def test_swift_ci_tests_the_floor_and_the_newest_xcode_on_dev_push_only():
    floor = _floor_xcode()
    newest = _newest_xcode()
    release = _release_xcode()
    assert floor != release, "the swift-tools-version floor is not tested on its own Xcode"
    assert newest in SWIFT_OF_XCODE, f"add Xcode {newest} to SWIFT_OF_XCODE"
    assert _version_key(newest)[0] > _version_key(release)[0], (
        f"the newest Xcode entry ({newest}) must be a newer major than the release Xcode ({release})"
    )
    pr = {j.name for j in ci_job_matrix.expand("pull_request")[0] if j.workflow == SWIFT_CI}
    push = {j.name for j in ci_job_matrix.expand("push")[0] if j.workflow == SWIFT_CI}
    assert pr == {f"swift test (PiperPlusG2PTests, macOS, Xcode {release})"}, pr
    assert push == {
        f"swift test (PiperPlusG2PTests, macOS, Xcode {release})",
        f"swift test (PiperPlusG2PTests, macOS, Xcode {floor})",
        f"swift test (PiperPlusG2PTests, macOS, Xcode {newest})",
    }, push


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_manifest_declares_the_swift_of_the_floor_xcode(manifest):
    floor = _floor_xcode()
    assert floor in SWIFT_OF_XCODE, f"add Xcode {floor} to SWIFT_OF_XCODE"
    assert _tools_version(manifest) == SWIFT_OF_XCODE[floor], (
        f"{manifest}: swift-tools-version must be the Swift of the oldest Xcode CI tests ({floor})"
    )


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_manifest_keeps_the_swift_5_language_mode(manifest):
    text = (ROOT / manifest).read_text(encoding="utf-8")
    assert re.search(r"swiftLanguageModes:\s*\[\s*\.v5\s*\]", text), f"{manifest}: declare swiftLanguageModes: [.v5]"


@pytest.mark.parametrize("doc", sorted(REQUIREMENT_DOCS))
def test_docs_state_the_tested_floor(doc):
    floor = _floor_xcode()
    lines = (ROOT / doc).read_text(encoding="utf-8").splitlines()
    for pattern in REQUIREMENT_DOCS[doc]:
        regex = re.compile(pattern)
        found = [m for m in map(regex.match, lines) if m]
        assert found, f"{doc}: no requirement line matches {pattern!r}"
        for m in found:
            if "xcode" in m.groupdict():
                assert m.group("xcode") == floor.split(".")[0], f"{doc}: says Xcode {m.group('xcode')}+, CI tests {floor}"
            if "swift" in m.groupdict():
                assert m.group("swift") == SWIFT_OF_XCODE[floor], f"{doc}: says Swift {m.group('swift')}+"


# Where a consumer reads that the toolchain floor moved, and why.
XCODE_15_NOTICE = ["CHANGELOG.md", "docs/guides/platform/swift-g2p-integration.md"]


@pytest.mark.parametrize("doc", XCODE_15_NOTICE)
def test_docs_say_xcode_15_no_longer_resolves_the_package(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    if doc == "CHANGELOG.md":
        text = text.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]
    assert re.search(r"Xcode 15[^\n]*SwiftPM[^\n]*macos-14|Xcode 15[^\n]*macos-14[^\n]*SwiftPM", text), (
        f"{doc}: say that Xcode 15 can no longer resolve the package with SwiftPM, because macos-14 is retired"
    )


def test_dev_push_runs_the_tests_on_an_ios_simulator():
    job = _load(SWIFT_CI)["jobs"]["swift-test"]
    steps = job["steps"]
    build = [s for s in steps if "aarch64-apple-ios-sim" in s.get("run", "") and "cargo build" in s.get("run", "")]
    test = [s for s in steps if "xcodebuild test" in s.get("run", "") and "platform=iOS Simulator" in s.get("run", "")]
    assert build, "no step builds piper-plus-g2p for aarch64-apple-ios-sim"
    assert test, "no step runs xcodebuild test on an iOS simulator"
    for step in build + test:
        condition = step.get("if", "")
        # A push to dev and a dispatch on a branch (docs/ci/pr-vs-dev-matrix.md).
        assert "github.event_name != 'pull_request'" in condition, (
            f"{step.get('name')}: must run outside pull requests only, got {condition!r}"
        )
        assert "matrix.release" in condition, f"{step.get('name')}: must run on the release Xcode entry only"
    releases = [entry for entry in _swift_matrix().get("include", []) if entry.get("release")]
    assert [str(entry["xcode"]) for entry in releases] == [_release_xcode()]
    assert steps.index(build[0]) < steps.index(test[0])
