"""Contract tests for authoritative CircleCI API v2 shadow verification."""

from __future__ import annotations

import hashlib

import pytest

from scripts.verify_circleci_shadow_api import VerificationError, verify_pipeline


PIPELINE = "240c788d-34db-4991-ab09-c32b58dfa003"
WORKFLOW_ID = "5aeabaad-4a93-459a-a804-5cfe26132175"
JOB_ID = "9a4ddfd2-230a-4c5d-b751-12fc1f31ca03"
REVISION = "a" * 40
CONFIG_SOURCE = "version: 2.1\n"
CONFIG_SHA256 = hashlib.sha256(CONFIG_SOURCE.encode()).hexdigest()


class FakeClient:
    def __init__(self, pipeline, workflows, jobs):
        self.pipeline = pipeline
        self.workflows = workflows
        self.jobs = jobs
        self.compiled = CONFIG_SOURCE
        self.paths: list[str] = []

    def get(self, path, _params=None):
        self.paths.append(path)
        if path == f"/pipeline/{PIPELINE}":
            return self.pipeline
        if path == f"/pipeline/{PIPELINE}/config":
            return {"source": CONFIG_SOURCE, "compiled": self.compiled}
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
        "id": PIPELINE,
        "project_slug": "gh/ayutaz/piper-plus",
        "number": 10,
        "state": "created",
        "errors": [],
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
        "id": JOB_ID,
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


def _app_client():
    client = _client()
    client.pipeline["trigger_parameters"] = {
        "github_app": {
            "commit_sha": REVISION,
            "full_ref": "refs/heads/dev",
            "branch": "dev",
        },
        "git": {"checkout_sha": REVISION},
    }
    expected_head = "b" * 40
    expected_merge = "c" * 40
    client.compiled = "\n".join(
        [
            "name: Verify exact GitHub PR merge ref",
            "CIRCLE_PR_NUMBER: 1154",
            f"CIRCLE_PR_EXPECTED_BASE_SHA: {REVISION}",
            f"CIRCLE_PR_EXPECTED_HEAD_SHA: {expected_head}",
            f"CIRCLE_PR_EXPECTED_MERGE_SHA: {expected_merge}",
            "scripts/verify_circleci_pr_merge_ref.py",
        ]
    )
    return client, expected_head, expected_merge


def test_accepts_exact_project_revision_config_workflow_and_job():
    summary = _verify(_client())
    assert summary["pipeline_number"] == 10
    assert summary["job_status"] == "success"
    assert summary["config_sha256"] == CONFIG_SHA256


def test_accepts_github_app_pipeline_with_compiled_merge_ref_step():
    client, expected_head, expected_merge = _app_client()
    summary = verify_pipeline(
        client,
        project_slug="gh/ayutaz/piper-plus",
        pipeline_id=PIPELINE,
        expected_revision=REVISION,
        expected_config_sha256=CONFIG_SHA256,
        expected_base_sha=REVISION,
        expected_head_sha=expected_head,
        expected_merge_sha=expected_merge,
        pr_number=1154,
    )
    assert summary["provenance_mode"] == "github_app"


def test_github_app_pipeline_requires_merge_ref_proof():
    client, _, _ = _app_client()
    with pytest.raises(VerificationError, match="merge proof arguments"):
        verify_pipeline(
            client,
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256=CONFIG_SHA256,
        )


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


def test_rejects_pipeline_response_id_mismatch():
    with pytest.raises(VerificationError, match="response id"):
        _verify(_client(pipeline={"id": "b7b7b7b7-b7b7-47b7-87b7-b7b7b7b7b7b7"}))


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"pipeline": {"state": "errored"}}, "pipeline state"),
        ({"pipeline": {"errors": [{"type": "config"}]}}, "contains errors"),
        ({"workflow": {"id": "not-a-uuid"}}, "workflow id"),
        ({"job": {"id": "not-a-uuid"}}, "job id"),
    ],
)
def test_rejects_malformed_or_failed_identity(overrides, expected):
    with pytest.raises(VerificationError, match=expected):
        _verify(_client(**overrides))


def test_rejects_duplicate_jobs():
    client = _client()
    client.jobs.append(client.jobs[0].copy())
    with pytest.raises(VerificationError, match="exactly one job"):
        _verify(client)


def test_rejects_malformed_config_digest():
    with pytest.raises(VerificationError, match="64-character"):
        verify_pipeline(
            _client(),
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256="not-a-digest",
        )


def test_http_client_fails_closed_on_invalid_json(monkeypatch):
    from scripts.verify_circleci_shadow_api import CircleCIClient

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b"not-json"

    monkeypatch.setattr(
        "scripts.verify_circleci_shadow_api.urlopen", lambda *args, **kwargs: Response()
    )
    with pytest.raises(VerificationError, match="API GET failed"):
        CircleCIClient().get("/pipeline/test")


def test_http_client_fails_closed_on_invalid_utf8(monkeypatch):
    from scripts.verify_circleci_shadow_api import CircleCIClient

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b"\xff"

    monkeypatch.setattr(
        "scripts.verify_circleci_shadow_api.urlopen", lambda *args, **kwargs: Response()
    )
    with pytest.raises(VerificationError, match="API GET failed"):
        CircleCIClient().get("/pipeline/test")


def test_bounded_pagination_is_explicit():
    # The real HTTP client caps every list endpoint; this test keeps the
    # verifier API's bounded value visible without making network calls.
    from scripts.verify_circleci_shadow_api import CircleCIClient

    assert CircleCIClient(max_pages=1).max_pages == 1
