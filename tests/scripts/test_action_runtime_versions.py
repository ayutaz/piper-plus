"""Prevent regressions to known deprecated JavaScript action runtimes.

The floors below are for the audited legacy action families in #991.
This offline test checks numeric versions and retired references; it cannot
infer the runtime of arbitrary SHA pins or newly introduced action families.
"""
import re
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
MINIMUM_MAJOR = {
    "actions/cache": 5,
    "actions/upload-artifact": 6,
    "actions/setup-go": 6,
    "dorny/paths-filter": 4,
    "actions/download-artifact": 8,
    "actions/github-script": 8,
    "actions/setup-python": 6,
    "actions/setup-java": 5,
    "android-actions/setup-android": 4,
    "astral-sh/setup-uv": 8,
    "marocchino/sticky-pull-request-comment": 3,
    "github/codeql-action": 4,
    "dorny/test-reporter": 3,
    "actions/configure-pages": 6,
    "actions/upload-pages-artifact": 5,
    "actions/deploy-pages": 5,
    "docker/setup-qemu-action": 4,
    "docker/setup-buildx-action": 4,
    "docker/build-push-action": 7,
    "gradle/actions": 6,
    "davidanson/markdownlint-cli2-action": 25,
    "gitleaks/gitleaks-action": 3,
    "actions/dependency-review-action": 5,
    "release-drafter/release-drafter": 7,
    "actions/stale": 10,
    "golangci/golangci-lint-action": 9,
    "softprops/action-gh-release": 3,
    "codecov/codecov-action": 6,
    "emscripten-core/setup-emsdk": 16,
}
RETIRED_ACTIONS = {
    "ilammy/msvc-dev-cmd",
    "jetli/wasm-pack-action",
    "mymindstorm/setup-emsdk",
    "jlumbroso/free-disk-space",
}
LEGACY_SHA_REFS = {
    "emscripten-core/setup-emsdk@6ab9eb1bda2574c4ddb79809fc9247783eaf9021",
}



def iter_uses(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "uses" and isinstance(child, str):
                yield child
            else:
                yield from iter_uses(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_uses(child)


def deprecated_uses(document):
    for ref in iter_uses(document):
        action, sep, version = ref.partition("@")
        if not sep:
            continue
        family = "/".join(action.lower().split("/")[:2])
        if family in RETIRED_ACTIONS or ref.lower() in LEGACY_SHA_REFS:
            yield ref
            continue
        floor = MINIMUM_MAJOR.get(family)
        if floor is None:
            continue
        match = re.fullmatch(r"v?(\d+)(?:\.\d+){0,2}", version)
        if match and int(match.group(1)) < floor:
            yield ref


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("actions/cache@v4.3.0", True),
        ("actions/cache/restore@v4.3.0", True),
        ("actions/cache/save@v5.0.3", False),
        ("actions/upload-artifact@v4.6.2", True),
        ("actions/upload-artifact@v7.0.2", False),
        ("actions/setup-go@v5.6.0", True),
        ("actions/setup-go@v6.4.0", False),
        ("dorny/paths-filter@v3.0.4", True),
        ("dorny/paths-filter@v4.0.3", False),
        ("actions/checkout@v6.1.0", False),
        ("actions/download-artifact@v6.0.0", True),
        ("actions/download-artifact@v8.0.1", False),
        ("github/codeql-action/upload-sarif@v3.39.1", True),
        ("github/codeql-action/init@v4.39.1", False),
        ("gradle/actions/setup-gradle@v4.4.4", True),
        ("gradle/actions/setup-gradle@v6.4.1", False),
        ("DavidAnson/markdownlint-cli2-action@v17", True),
        ("codecov/codecov-action@v5.5.5", True),
        ("codecov/codecov-action@v6.0.0", False),
        ("jetli/wasm-pack-action@v0.4.0", True),
        ("ilammy/msvc-dev-cmd@v1.13.0", True),
        ("taiki-e/install-action@v2.88.0", False),
        ("mymindstorm/setup-emsdk@6ab9eb1bda2574c4ddb79809fc9247783eaf9021", True),
        ("emscripten-core/setup-emsdk@6ab9eb1bda2574c4ddb79809fc9247783eaf9021", True),
        ("emscripten-core/setup-emsdk@4528d102f7230f0e7b276855c01ea1159be0e984", False),
        ("./.github/actions/setup-msvc", False),
    ],
)
def test_known_runtime_floors(ref, expected):
    doc = {"jobs": {"test": {"steps": [{"uses": ref}]}}}
    assert bool(list(deprecated_uses(doc))) is expected


def test_script_examples_are_not_action_references():
    assert not list(deprecated_uses({"steps": [{"run": "uses: actions/cache@v4"}]}))


def test_workflows_do_not_use_known_deprecated_runtimes():
    paths = sorted(
        set((ROOT / ".github/workflows").glob("*.y*ml"))
        | set((ROOT / ".github/actions").rglob("action.y*ml"))
    )
    assert paths, "No workflows or composite actions found"
    violations = []
    for path in paths:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        violations.extend(
            f"{path.relative_to(ROOT)}: {ref}" for ref in deprecated_uses(doc)
        )
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize("workflow", ["build-wasm-reusable.yml", "rust-tests.yml"])
def test_wasm_pack_stays_pinned(workflow):
    doc = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8"))
    steps = [step for job in doc["jobs"].values() for step in job.get("steps", [])]
    assert any(
        step.get("uses") == "taiki-e/install-action@v2.88.0"
        and step.get("with", {}).get("tool") == "wasm-pack@0.15.0"
        for step in steps
    )


@pytest.mark.parametrize("workflow", ["build-piper.yml", "build-phonemize-wheels.yml"])
def test_msvc_uses_local_native_setup(workflow):
    doc = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8"))
    assert "./.github/actions/setup-msvc" in list(iter_uses(doc))
