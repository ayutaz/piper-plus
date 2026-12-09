"""Contract tests for authoritative CircleCI API v2 shadow verification."""

from __future__ import annotations

import hashlib

import pytest

from scripts.verify_circleci_shadow_api import VerificationError, verify_pipeline


PIPELINE = "pipeline-id"
WORKFLOW_ID = "workflow-id"
REVISION = "a" * 40
CONFIG_SOURCE = "version: 2.1\n"
CONFIG_SHA256 = hashlib.sha256(CONFIG_SOURCE.encode()).hexdigest()


class FakeClient:
    def __init__(self, pipeline, workflows, jobs):
        self.pipeline = pipeline
        self.workflows = workflows
        self.jobs = jobs
        self.paths: list[str] = []

    def get(self, path, _params=None):
        self.paths.append(path)
        if path == f"/pipeline/{PIPELINE}":
            return self.pipeline
        if path == f"/pipeline/{PIPELINE}/config":
            return {"source": CONFIG_SOURCE, "compiled": CONFIG_SOURCE}
        raise AssertionError(f"unexpected GET {path}")

    def list_items(self, path):
        self.paths.append(path)
        if path == f"/pipeline/{PIPELINE}/workflow":
            return self.workflows
        if path == f"/workflow/{WORKFLOW_ID}/job":
            return self.jobs
        raise AssertionError(f"unexpected list {path}")


def _client(**overrides):
    pipeline = {
        "project_slug": "gh/ayutaz/piper-plus",
        "number": 10,
        "vcs": {"revision": REVISION},
    }
    workflow = {
        "id": WORKFLOW_ID,
        "name": "circleci-opt-in-pilot",
        "pipeline_id": PIPELINE,
        "project_slug": "gh/ayutaz/piper-plus",
        "status": "success",
    }
    job = {
        "id": "job-id",
        "name": "circleci-linux-script-pilot",
        "project_slug": "gh/ayutaz/piper-plus",
        "status": "success",
        "type": "build",
    }
    for key, value in overrides.items():
        if key == "pipeline":
            pipeline.update(value)
        elif key == "workflow":
            workflow.update(value)
        elif key == "job":
            job.update(value)
    return FakeClient(pipeline, [workflow], [job])


def _verify(client, revision=REVISION):
    return verify_pipeline(
        client,
        project_slug="gh/ayutaz/piper-plus",
        pipeline_id=PIPELINE,
        expected_revision=revision,
        expected_config_sha256=CONFIG_SHA256,
    )


def test_accepts_exact_project_revision_config_workflow_and_job():
    summary = _verify(_client())
    assert summary["pipeline_number"] == 10
    assert summary["job_status"] == "success"
    assert summary["config_sha256"] == CONFIG_SHA256


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"pipeline": {"project_slug": "gh/other/repo"}}, "project_slug"),
        ({"pipeline": {"vcs": {"revision": "b" * 40}}}, "revision"),
        ({"workflow": {"status": "running"}}, "workflow status"),
        ({"job": {"status": "canceled"}}, "job status"),
        ({"job": {"type": "approval"}}, "job type"),
    ],
)
def test_rejects_non_success_or_mismatched_results(overrides, expected):
    with pytest.raises(VerificationError, match=expected):
        _verify(_client(**overrides))


def test_rejects_ambiguous_workflow():
    client = _client()
    client.workflows.append(client.workflows[0].copy())
    with pytest.raises(VerificationError, match="exactly one workflow"):
        _verify(client)


def test_rejects_malformed_expected_revision():
    with pytest.raises(VerificationError, match="40-character"):
        _verify(_client(), revision="not-a-sha")


def test_rejects_config_source_hash_mismatch():
    with pytest.raises(VerificationError, match="config source hash"):
        verify_pipeline(
            _client(),
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256="0" * 64,
        )


def test_bounded_pagination_is_explicit():
    # The real HTTP client caps every list endpoint; this test keeps the
    # verifier API's bounded value visible without making network calls.
    from scripts.verify_circleci_shadow_api import CircleCIClient

    assert CircleCIClient(max_pages=1).max_pages == 1
