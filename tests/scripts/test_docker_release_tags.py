"""Release Docker tags must resolve to the approved numeric version."""

import ast
import re
from pathlib import Path

import pytest
import yaml


def test_docker_prefixed_tags_are_numeric_in_all_registry_metadata():
    root = Path(__file__).resolve().parents[2]
    data = yaml.safe_load(
        (root / ".github/workflows/docker-build.yml").read_text(encoding="utf-8")
    )
    metadata = [
        step
        for job in data["jobs"].values()
        for step in job["steps"]
        if step.get("uses", "").startswith("docker/metadata-action@")
    ]
    assert len(metadata) >= 6
    for step in metadata:
        assert "type=match,pattern=docker-v(.*),group=1" in step["with"]["tags"], step[
            "id"
        ]


def test_inference_images_require_the_regression_gate():
    root = Path(__file__).resolve().parents[2]
    data = yaml.safe_load(
        (root / ".github/workflows/docker-build.yml").read_text(encoding="utf-8")
    )
    action = yaml.safe_load(
        (root / ".github/actions/docker-inference-regression/action.yml").read_text(
            encoding="utf-8"
        )
    )
    action_steps = action["runs"]["steps"]
    assert any(
        "test_phoneme_encoding.py" in step.get("run", "") for step in action_steps
    )
    assert any(
        "test_docker_signature_recovery.py" in step.get("run", "")
        for step in action_steps
    )

    regression = data["jobs"]["inference-regression"]
    assert regression["if"] == "github.event_name == 'pull_request'"
    assert regression["steps"][-1]["uses"] == (
        "./.github/actions/docker-inference-regression"
    )

    # The CPU and webui images build one platform per job; the regression
    # runs once per image, on the amd64 job, and the job that tags the index
    # waits for both platform jobs.
    gates = {
        "build-python-inference": "github.event_name != 'pull_request'",
        "build-python-inference-cpu-platform": (
            "github.event_name != 'pull_request' && matrix.arch == 'amd64'"
        ),
        "build-webui-platform": (
            "github.event_name != 'pull_request' && matrix.arch == 'amd64'"
        ),
    }
    for platform_name in ("build-python-inference-cpu-platform", "build-webui-platform"):
        assert data["jobs"][platform_name.removesuffix("-platform")]["needs"] == platform_name
    for name, gate in gates.items():
        job = data["jobs"][name]
        # The build runs beside the regression job, not after it (#1207);
        # it waits only for the seconds-long `changes` selector.
        needs = job.get("needs") or []
        assert (needs if isinstance(needs, list) else [needs]) in ([], ["changes"])
        regression_index = next(
            i
            for i, step in enumerate(job["steps"])
            if step.get("uses") == "./.github/actions/docker-inference-regression"
        )
        login_index = next(
            i
            for i, step in enumerate(job["steps"])
            if step.get("uses", "").startswith("docker/login-action@")
        )
        build_index = next(
            i
            for i, step in enumerate(job["steps"])
            if step.get("uses", "").startswith("docker/build-push-action@")
        )
        assert job["steps"][regression_index].get("if") == gate
        assert regression_index < login_index
        assert regression_index < build_index

    triggers = data.get("on", data.get(True))
    action_path = ".github/actions/docker-inference-regression/**"
    assert action_path in triggers["push"]["paths"]
    assert action_path in triggers["pull_request"]["paths"]


@pytest.mark.parametrize(
    "job",
    [
        "build-python-inference",
        "build-python-inference-cpu",
        "build-python-train",
        "build-cpp-dev",
        "build-cpp-inference",
        "build-wyoming",
        "build-webui",
    ],
)
@pytest.mark.parametrize("step_name", ["Install Cosign", "Sign the published image"])
@pytest.mark.parametrize(
    "reference,expected",
    [
        ("refs/tags/docker-v2.0.0", True),
        ("refs/tags/v2.0.0", True),
        ("refs/heads/dev", False),
        ("refs/pull/778/merge", False),
    ],
)
def test_release_tags_sign_every_image(job, step_name, reference, expected):
    root = Path(__file__).resolve().parents[2]
    data = yaml.safe_load(
        (root / ".github/workflows/docker-build.yml").read_text(encoding="utf-8")
    )
    step = next(s for s in data["jobs"][job]["steps"] if s.get("name") == step_name)
    expression = (
        re.sub(
            r"startsWith\(github\.ref,\s*'([^']+)'\)",
            lambda match: str(reference.startswith(match[1])),
            step["if"],
        )
        .replace("||", "or")
        .replace("&&", "and")
    )
    tree = ast.parse(expression, mode="eval")
    assert all(
        isinstance(node, (ast.Expression, ast.BoolOp, ast.Or, ast.And, ast.Constant))
        for node in ast.walk(tree)
    )

    def value(node):
        if isinstance(node, ast.Constant):
            assert isinstance(node.value, bool)
            return node.value
        values = [value(child) for child in node.values]
        return any(values) if isinstance(node.op, ast.Or) else all(values)

    assert value(tree.body) is expected
