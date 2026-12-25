"""CPython versions each Python package declares match the CI that tests them.

The G2P package declares its supported versions through trove classifiers;
g2p-python-ci.yml is what actually tests them. The Rust native binding wheel
(src/rust/piper-python) bundles its own ONNX Runtime, so it is not bound by
the Python ``onnxruntime`` wheels and is validated on the same versions as
G2P.

The runtime package (src/python_run) needs ``onnxruntime`` wheels and has its
own, narrower classifiers. Three workflows exercise them: python-tests.yml
(the test suite), python-license.yml (the built wheels' dependency closure and
licenses) and release-verify.yml (``pip install`` from PyPI after a release).
A pull request runs fewer entries (docs/ci/pr-vs-dev-matrix.md), so the full
set is checked on the push to dev, with the pull-request ``exclude`` entries
evaluated by scripts/ci_job_matrix.py (#1105).

CPython 3.15 is pinned here so the G2P / native wheel support added for #989
cannot be dropped from CI without updating this test.
"""

import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)
RUNTIME_PYPROJECT = ROOT / "src/python_run/pyproject.toml"
# The baseline CPython a pull request always runs (docs/ci/pr-vs-dev-matrix.md).
PR_BASELINE = "3.13"
_CLASSIFIER = re.compile(r"^Programming Language :: Python :: (3\.\d+)$")


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text("utf-8"))


def _classifier_versions(pyproject: Path) -> set[str]:
    project = tomllib.loads(pyproject.read_text("utf-8"))["project"]
    return {
        m.group(1) for c in project["classifiers"] if (m := _CLASSIFIER.match(c))
    }


def _g2p_ci_versions() -> set[str]:
    matrix = _workflow("g2p-python-ci.yml")["jobs"]["test"]["strategy"]["matrix"]
    return {str(v) for v in matrix["python-version"]}


def _native_binding_ci_versions() -> set[str]:
    job = _workflow("rust-tests.yml")["jobs"]["python-bindings"]
    return {str(v) for v in job["strategy"]["matrix"]["python"]}


def test_g2p_classifiers_match_g2p_ci_matrix():
    declared = _classifier_versions(ROOT / "src/python/g2p/pyproject.toml")
    assert declared == _g2p_ci_versions()


def test_native_binding_ci_matrix_matches_g2p_versions():
    assert _native_binding_ci_versions() == _g2p_ci_versions()


def test_g2p_and_native_binding_ci_cover_cpython_315():
    assert "3.15" in _g2p_ci_versions()
    assert "3.15" in _native_binding_ci_versions()


# --- runtime package (src/python_run) -------------------------------------

# (workflow, job, python axis). Each job's Ubuntu entries on a push to dev must
# cover every declared version; other OSes may run a subset.
RUNTIME_JOBS = [
    ("python-tests.yml", "test", "python-version"),
    ("python-license.yml", "wheel-consumer", "python"),
    ("release-verify.yml", "verify-pypi", "python"),
]


def _combos(workflow: str, job: str, event: str) -> list[dict]:
    """The matrix entries ``event`` starts, with ``exclude`` applied.

    Read with the CircleCI PR offload off: an entry a same-repository pull
    request runs on CircleCI instead (.circleci/offload.toml, e.g. the Ubuntu
    `wheel-consumer` entries in `bundle-python`) is still tested on the pull
    request, only not by an Actions runner."""
    matrix = _workflow(workflow)["jobs"][job]["strategy"]["matrix"]
    ctx = {
        **ci_job_matrix._context(event, {}, vars={"CIRCLECI_PR_OFFLOAD": "false"}),
        "needs": ci_job_matrix._Needs(),
    }
    return ci_job_matrix.expand_matrix(matrix, ctx)


def _versions(workflow: str, job: str, axis: str, event: str, os_name=None):
    return {
        str(c[axis])
        for c in _combos(workflow, job, event)
        if os_name is None or "os" not in c or str(c["os"]).startswith(os_name)
    }


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def test_runtime_requires_python_floor_is_the_oldest_classifier():
    project = tomllib.loads(RUNTIME_PYPROJECT.read_text("utf-8"))["project"]
    declared = _classifier_versions(RUNTIME_PYPROJECT)
    assert project["requires-python"] == f">={min(declared, key=_version_key)}"


@pytest.mark.parametrize("workflow,job,axis", RUNTIME_JOBS)
def test_runtime_classifiers_match_dev_push_matrix(workflow, job, axis):
    declared = _classifier_versions(RUNTIME_PYPROJECT)
    ubuntu = _versions(workflow, job, axis, "push", "ubuntu")
    assert ubuntu == declared, (
        f"{workflow}::{job} runs CPython {sorted(ubuntu, key=_version_key)} on "
        f"Ubuntu for a push to dev; src/python_run declares "
        f"{sorted(declared, key=_version_key)}"
    )
    every_os = _versions(workflow, job, axis, "push")
    assert every_os <= declared, f"{workflow}::{job} tests undeclared CPython"


@pytest.mark.parametrize(
    "workflow,job,axis",
    [j for j in RUNTIME_JOBS if j[0] != "release-verify.yml"],  # not on PRs
)
def test_runtime_pull_request_keeps_oldest_baseline_and_newest(workflow, job, axis):
    declared = sorted(_classifier_versions(RUNTIME_PYPROJECT), key=_version_key)
    expected = {declared[0], PR_BASELINE, declared[-1]}
    ubuntu = _versions(workflow, job, axis, "pull_request", "ubuntu")
    assert expected <= ubuntu, (
        f"{workflow}::{job} pull-request Ubuntu entries {sorted(ubuntu)} must "
        f"include the oldest, baseline and newest declared CPython {sorted(expected)}"
    )
