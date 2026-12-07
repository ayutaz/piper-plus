"""Prevent regressions to known deprecated JavaScript action runtimes.

Phase 1 of #991 covers the GitHub-maintained cache, upload and Go actions
and paths-filter. This is intentionally an offline, scoped version-floor
test, not proof of the runtime of every external or composite action.
"""
from pathlib import Path
import re

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
MINIMUM_MAJOR = {
    "actions/cache": 5,
    "actions/upload-artifact": 6,
    "actions/setup-go": 6,
    "dorny/paths-filter": 4,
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
        floor = MINIMUM_MAJOR.get(action.split("/restore")[0].split("/save")[0].lower())
        if not sep or floor is None:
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
