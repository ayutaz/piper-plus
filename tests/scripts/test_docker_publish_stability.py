"""Prevent cache stalls and rebuilding different bytes for Docker Hub."""

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml
from test_docker_pr_amd64_only import matrix_entries


ROOT = Path(__file__).resolve().parents[2]
GHCR_PUBLISH_GATE = "env.PUBLISH_TO_GHCR == 'true' && github.event_name != 'pull_request'"
GHCR_PUSH_EXPRESSION = f"${{{{ {GHCR_PUBLISH_GATE} }}}}"
GHCR_MARKER_EXPRESSION = (
    "${{ github.event_name != 'push' || github.ref != 'refs/heads/dev' || "
    "!startsWith(github.event.head_commit.message, '[no dev image publish] ') }}"
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow():
    return yaml.safe_load(
        (ROOT / ".github/workflows/docker-build.yml").read_text(encoding="utf-8")
    )


def test_real_workflow_has_bounded_independent_caches_and_no_hub_rebuild():
    assert load("check_docker_publish_stability").check(workflow()) == []


def test_dev_only_export_keeps_the_matrix_scope():
    module = load("check_docker_publish_stability")
    value = (
        "${{ github.ref == 'refs/heads/dev' && matrix.target.cache_scope && "
        "format('type=gha,mode=max,scope={0},timeout=2m,ignore-error=true', "
        "matrix.target.cache_scope) || '' }}"
    )
    assert module.cache_export(value) == (
        "type=gha,mode=max,scope=${{ matrix.target.cache_scope }},timeout=2m,ignore-error=true"
    )


@pytest.mark.parametrize(
    "value",
    [
        # Every push, including a docker-v* tag, exported (Issue #1099).
        "${{ github.event_name != 'pull_request' && 'type=gha,scope=x' || '' }}",
        "${{ github.ref == 'refs/heads/dev' || 'type=gha,scope=x' }}",
        "type=gha,mode=max,scope=x,timeout=2m,ignore-error=true",
    ],
)
def test_export_outside_dev_is_rejected(value):
    assert load("check_docker_publish_stability").cache_export(value) is None


def test_python_images_export_no_build_cache():
    # Their heavy install layers follow `COPY src/python/`, so every dev push
    # rebuilt them: five dev runs reused no step while the export took over
    # 30 runner-minutes a run and evicted the C++ scopes (Issue #1099).
    jobs = workflow()["jobs"]
    for name in (
        "build-python-inference",
        "build-python-inference-cpu-platform",
        "build-python-train",
        "build-wyoming-platform",
        "build-webui-platform",
    ):
        for step in jobs[name]["steps"]:
            if step.get("uses", "").startswith("docker/build-push-action@"):
                assert "cache-to" not in step["with"], name
                assert "cache-from" not in step["with"], name
    for step in jobs["build-cpp-dev"]["steps"]:
        if step.get("uses", "").startswith("docker/build-push-action@"):
            assert "mode=max" in step["with"]["cache-to"]


def test_root_release_does_not_rebuild_the_docker_release_again():
    data = workflow()
    triggers = data.get("on", data.get(True))
    assert triggers["push"]["tags"] == ["docker-v*"]

# Each multi-arch image: its per-platform job, the job that joins the
# digests, and the artifact prefix of the digests.
MULTI_ARCH = [
    ("build-cpp-inference-platform", "build-cpp-inference", "cpp-inference", "cpp-inference"),
    ("build-python-inference-cpu-platform", "build-python-inference-cpu", "python-inference-cpu", "python-inference"),
    ("build-wyoming-platform", "build-wyoming", "wyoming", "wyoming"),
    ("build-webui-platform", "build-webui", "webui", "webui"),
]


@pytest.mark.parametrize("platform_name,aggregate_name,artifact,image", MULTI_ARCH)
def test_multi_arch_images_assemble_native_platform_digests_before_signing(
    platform_name, aggregate_name, artifact, image
):
    data = workflow()
    platform_job = data["jobs"][platform_name]
    # A push builds both; a pull request amd64 only (test_docker_pr_amd64_only.py).
    targets = matrix_entries(platform_job, "push")
    assert {target["platform"] for target in targets} == {
        "linux/amd64",
        "linux/arm64",
    }
    assert {target["runner"] for target in targets} == {
        "ubuntu-latest",
        "ubuntu-24.04-arm",
    }
    build = next(
        step
        for step in platform_job["steps"]
        if step.get("id") == "build"
    )
    assert "push-by-digest=true" in build["with"]["outputs"]
    assert "name-canonical=true" in build["with"]["outputs"]
    assert f"/{image},push-by-digest" in build["with"]["outputs"]
    upload = next(
        step for step in platform_job["steps"] if step.get("name") == "Upload platform digest"
    )
    assert upload["with"]["name"] == f"{artifact}-digest-${{{{ matrix.arch }}}}"

    aggregate = data["jobs"][aggregate_name]
    assert aggregate["needs"] == platform_name
    merge = next(
        step
        for step in aggregate["steps"]
        if step.get("uses") == "./.github/actions/docker-merge-platforms"
    )
    assert merge["id"] == "manifest"
    assert merge["with"]["artifact"] == artifact
    assert merge["with"]["image"].endswith(f"/{image}")
    sign = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Sign the published image"
    )
    assert "steps.manifest.outputs.digest" in sign["env"]["DIGEST"]
    # The Docker Hub mirror copies the joined index, not one platform.
    for step in aggregate["steps"]:
        if step.get("name") in ("Push to Docker Hub", "Sign and verify Docker Hub mirrors"):
            digest = step["env"].get("SOURCE_DIGEST") or step["env"]["DIGEST"]
            assert digest == "${{ steps.manifest.outputs.digest }}", aggregate_name


def test_merge_action_checks_every_platform_before_tagging():
    action = yaml.safe_load(
        (ROOT / ".github/actions/docker-merge-platforms/action.yml").read_text(
            encoding="utf-8"
        )
    )
    text = "\n".join(step.get("run", "") for step in action["runs"]["steps"])
    assert "imagetools create" in text
    assert "--dry-run" in text
    assert text.count("check_docker_manifest.py") == 3
    assert text.index("--dry-run") < text.index("--metadata-file")
    assert action["outputs"]["digest"]["value"] == "${{ steps.manifest.outputs.digest }}"


def test_dev_publish_marker_gates_every_ghcr_login_and_push():
    data = workflow()
    assert data["env"]["PUBLISH_TO_GHCR"] == GHCR_MARKER_EXPRESSION

    ghcr_logins = []
    build_steps = []
    for job in data["jobs"].values():
        for step in job["steps"]:
            if step.get("uses", "").startswith("docker/login-action@") and step.get(
                "with", {}
            ).get("registry") == "${{ env.REGISTRY }}":
                ghcr_logins.append(step)
            if step.get("uses", "").startswith("docker/build-push-action@"):
                build_steps.append(step)

    # One per job: python-inference, python-train, cpp-dev, and the platform
    # job and the index job of each of the four multi-arch images.
    assert len(ghcr_logins) == 11
    assert all(step["if"] == GHCR_PUBLISH_GATE for step in ghcr_logins)

    # Every build whose push option is not the literal false is a publication
    # candidate. Keep the assertion broad so a newly added candidate cannot
    # silently bypass the marker by using a different expression.
    publish_candidates = [
        step for step in build_steps if step.get("with", {}).get("push") is not False
    ]
    assert len(publish_candidates) == 7
    assert all(
        step["with"]["push"] == GHCR_PUSH_EXPRESSION for step in publish_candidates
    )
    assert all(
        "type=registry" not in str(step.get("with", {}).get("outputs", ""))
        for step in build_steps
    )
    digest_exports = [
        step
        for step in build_steps
        if "push-by-digest=true" in str(step.get("with", {}).get("outputs", ""))
    ]
    # One per platform job of the four multi-arch images.
    assert len(digest_exports) == 4
    assert all(GHCR_PUBLISH_GATE in step["with"]["outputs"] for step in digest_exports)


@pytest.mark.parametrize(
    "mutation", ["shared", "timeout", "fatal", "rebuild", "pr-export", "tag-export"]
)
def test_guard_rejects_publication_regressions(mutation):
    data = copy.deepcopy(workflow())
    steps = data["jobs"]["build-cpp-dev"]["steps"]
    build = next(
        s for s in steps if s.get("uses", "").startswith("docker/build-push-action@")
    )
    dev_only = "${{ github.ref == 'refs/heads/dev' && '%s' || '' }}"
    if mutation == "shared":
        # The scope build-cpp-inference-platform already exports.
        build["with"]["cache-to"] = dev_only % (
            "type=gha,mode=max,scope=${{ matrix.cache_scope }},timeout=2m,ignore-error=true"
        )
    elif mutation == "timeout":
        build["with"]["cache-to"] = dev_only % "type=gha,scope=build-cpp-dev,ignore-error=true"
    elif mutation == "fatal":
        build["with"]["cache-to"] = dev_only % "type=gha,scope=build-cpp-dev,timeout=2m"
    elif mutation == "pr-export":
        build["with"]["cache-to"] = (
            "type=gha,mode=max,scope=build-cpp-dev,timeout=2m,ignore-error=true"
        )
    elif mutation == "tag-export":
        build["with"]["cache-to"] = (
            "${{ github.event_name != 'pull_request' && "
            "'type=gha,mode=max,scope=build-cpp-dev,timeout=2m,ignore-error=true' || '' }}"
        )
    else:
        steps.append(
            {
                "uses": "docker/build-push-action@v6",
                "with": {"tags": "docker.io/example/api:2.0.1"},
            }
        )
    assert load("check_docker_publish_stability").check(data)


def pr_load_step():
    """A pull-request-only build that loads one platform for the PR checks.

    No job uses one now: each multi-arch image builds one platform per job,
    so a single build step loads on a pull request and pushes by digest
    otherwise. The guard still accepts the shape and rejects one that could
    publish.
    """
    return {
        "name": "Load the amd64 image for the PR checks",
        "if": "github.event_name == 'pull_request'",
        "uses": "docker/build-push-action@v7.4.0",
        "with": {
            "context": ".",
            "file": "./docker/webui/Dockerfile",
            "platforms": "linux/amd64",
            "push": False,
            "load": True,
            "tags": "piper-webui:test",
        },
    }


def with_pr_load(data):
    step = pr_load_step()
    data["jobs"]["build-webui-platform"]["steps"].append(step)
    return step


def test_a_pr_load_beside_the_publishing_build_is_accepted():
    module = load("check_docker_publish_stability")
    data = copy.deepcopy(workflow())
    step = with_pr_load(data)
    assert module.pr_load(step)
    assert module.check(data) == []


@pytest.mark.parametrize("mutation", ["every-event", "push", "pr-export"])
def test_guard_rejects_a_pr_load_that_could_publish(mutation):
    data = copy.deepcopy(workflow())
    step = with_pr_load(data)
    if mutation == "every-event":
        del step["if"]
    elif mutation == "push":
        step["with"]["push"] = True
    else:
        step["with"]["cache-to"] = "type=gha,mode=max,scope=build-webui"
    assert load("check_docker_publish_stability").check(data)


def test_copy_preserves_every_platform_and_verifies_remote_bytes(tmp_path):
    module = load("publish_docker_mirror")
    raw = b'{"manifests":[]}'
    digest = "sha256:" + module.hashlib.sha256(raw).hexdigest()
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        return type("Result", (), {"stdout": raw})()

    module.publish(
        "ghcr.io/example/api",
        digest,
        ["owner/api:2.0.1", "owner/api:latest"],
        tmp_path,
        runner,
    )
    copies = [c for c in calls if "copy" in c]
    assert len(copies) == 2
    assert all("--all" in c and "--preserve-digests" in c for c in copies)
    assert all(f"docker://ghcr.io/example/api@{digest}" in c for c in copies)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_copy_rejects_remote_digest_mismatch(tmp_path):
    module = load("publish_docker_mirror")

    def runner(args, **kwargs):
        return type("Result", (), {"stdout": b"changed manifest"})()

    with pytest.raises(ValueError, match="digest"):
        module.publish(
            "ghcr.io/example/api",
            "sha256:" + "a" * 64,
            ["owner/api:2.0.1"],
            tmp_path,
            runner,
        )


def test_release_consumer_uses_tag_source_and_verifies_both_registries():
    text = (ROOT / ".github/workflows/release-docker-consumer.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_run:" in text
    assert "ref: ${{ env.RELEASE_TAG }}" in text
    assert "python ci/release_docker/run_public_runtime.py" in text
    source = (ROOT / "ci/release_docker/run_public_runtime.py").read_text(
        encoding="utf-8"
    )
    assert 'os.environ["RELEASE_VERSION"]' in source
    assert 'os.environ["RELEASE_SOURCE"]' in source
    assert 'ghcr["digest"] == hub["digest"]' in source
    assert 'for registry, image in (("ghcr", ghcr), ("dockerhub", hub))' in source
    assert "verify_and_pull(" in source


def runtime_module(monkeypatch, tmp_path):
    for name, value in {
        "RELEASE_VERSION": "2.0.1",
        "RELEASE_SOURCE": "a" * 40,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "ayutaz/piper-plus",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "public_runtime", ROOT / "ci/release_docker/run_public_runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_runtime_verifies_and_pulls_the_identical_immutable_reference(
    monkeypatch, tmp_path
):
    module = runtime_module(monkeypatch, tmp_path)
    reference = "docker.io/owner/api@sha256:" + "b" * 64
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        return type("Result", (), {"stdout": b'[{"verified":true}]'})()

    module.verify_and_pull(reference, tmp_path / "signature.json", runner)
    assert len(calls) == 2
    assert calls[0][0:2] == ["cosign", "verify"]
    assert calls[1][0:2] == ["docker", "pull"]
    assert calls[0][-1] == calls[1][-1] == reference
    assert (
        "https://github.com/ayutaz/piper-plus/.github/workflows/docker-build.yml@refs/tags/docker-v2.0.1"
        in calls[0]
    )
    assert "a" * 40 in calls[0]


def test_invalid_public_signature_stops_before_pull(monkeypatch, tmp_path):
    module = runtime_module(monkeypatch, tmp_path)
    calls = []

    def runner(args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)

    with pytest.raises(subprocess.CalledProcessError):
        module.verify_and_pull(
            "ghcr.io/owner/api@sha256:" + "b" * 64, tmp_path / "signature.json", runner
        )
    assert len(calls) == 1
    assert calls[0][0] == "cosign"


def test_public_runtime_rejects_a_mutable_tag(monkeypatch, tmp_path):
    module = runtime_module(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="immutable"):
        module.verify_and_pull("ghcr.io/owner/api:2.0.1", tmp_path / "signature.json")


@pytest.mark.parametrize("status", [401, 404])
def test_public_hub_retries_then_returns_a_resolved_image(
    monkeypatch, tmp_path, status
):
    module = runtime_module(monkeypatch, tmp_path)
    attempts = []
    waits = []
    fetch = object()
    expected = {"digest": "sha256:" + "b" * 64}

    def resolve(repository, version, source, arches, fetcher):
        assert (repository, version, source, arches, fetcher) == (
            "owner/api",
            "2.0.1",
            "a" * 40,
            ["amd64"],
            fetch,
        )
        attempts.append(repository)
        if len(attempts) == 1:
            raise module.urllib.error.HTTPError(
                "https://registry", status, "pending", {}, None
            )
        return expected

    result, public_fetch = module.resolve_public_hub(
        "owner/api", ["amd64"], lambda repository: fetch, resolve, waits.append
    )
    assert result is expected
    assert public_fetch is fetch
    assert len(attempts) == 2
    assert waits == [15]


@pytest.mark.parametrize("status, attempts_expected", [(404, 24), (503, 1)])
def test_public_hub_failure_raises_without_an_uninitialized_result(
    monkeypatch, tmp_path, status, attempts_expected
):
    module = runtime_module(monkeypatch, tmp_path)
    attempts = []
    waits = []

    def resolve(*args):
        attempts.append(args)
        raise module.urllib.error.HTTPError(
            "https://registry", status, "unavailable", {}, None
        )

    with pytest.raises(module.urllib.error.HTTPError) as error:
        module.resolve_public_hub(
            "owner/api", ["amd64"], lambda repository: object(), resolve, waits.append
        )
    assert error.value.code == status
    assert len(attempts) == attempts_expected
    assert len(waits) == attempts_expected - 1
