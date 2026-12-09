"""CPython versions declared for G2P and the native binding match their CI.

The G2P package declares its supported versions through trove classifiers;
g2p-python-ci.yml is what actually tests them. The Rust native binding wheel
(src/rust/piper-python) bundles its own ONNX Runtime, so it is not bound by
the Python ``onnxruntime`` wheels and is validated on the same versions as
G2P. The runtime, training and stub packages need ``onnxruntime`` wheels and
stay on their own, narrower matrices (python-tests.yml, publish-pypi-stub.yml).

CPython 3.15 is pinned here so the G2P / native wheel support added for #989
cannot be dropped from CI without updating this test.
"""

import re
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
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
