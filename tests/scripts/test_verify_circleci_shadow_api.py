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
    def __init__(self, pipeline, workflows, jobs, legacy_job):
        self.pipeline = pipeline
        self.workflows = workflows
        self.jobs = jobs
        self.legacy_job = legacy_job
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

    def get_legacy_job(self, job_number):
        self.paths.append(f"/legacy/{job_number}")
        return self.legacy_job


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
        "job_number": 4,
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
    legacy_job = {
        "build_num": 4,
        "status": "success",
        "branch": "dev",
        "workflows": {
            "job_id": JOB_ID,
            "job_name": "circleci-linux-script-pilot",
            "workflow_id": WORKFLOW_ID,
            "workflow_name": "circleci-opt-in-pilot",
        },
        "steps": [
            {
                "name": "Verify exact GitHub PR merge ref",
                "actions": [
                    {
                        "name": "Verify exact GitHub PR merge ref",
                        "status": "success",
                        "exit_code": 0,
                    }
                ],
            }
        ],
    }
    return FakeClient(pipeline, [workflow], [job], legacy_job)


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
    client.workflows[0]["name"] = "circleci-pr-merge-ref-pilot"
    client.legacy_job["workflows"]["workflow_name"] = "circleci-pr-merge-ref-pilot"
    client.pipeline["trigger_parameters"] = {
        "github_app": {
            "commit_sha": REVISION,
            "full_ref": "refs/heads/dev",
            "branch": "dev",
            "owner": "ayutaz",
            "repo_name": "piper-plus",
            "repo_url": "https://github.com/ayutaz/piper-plus",
        },
        "git": {
            "checkout_sha": REVISION,
            "repo_owner": "ayutaz",
            "repo_name": "piper-plus",
            "repo_url": "https://github.com/ayutaz/piper-plus",
        },
    }
    expected_head = "b" * 40
    expected_merge = "c" * 40
    client.compiled = "\n".join(
        [
            "name: Verify exact GitHub PR merge ref",
            "CIRCLE_PIPELINE_CONFIG_REF: refs/heads/dev",
            f"CIRCLE_PIPELINE_CONFIG_SHA: {REVISION}",
            "CIRCLE_PR_NUMBER: 1154",
            f"CIRCLE_PR_EXPECTED_BASE_SHA: {REVISION}",
            f"CIRCLE_PR_EXPECTED_HEAD_SHA: {expected_head}",
            f"CIRCLE_PR_EXPECTED_MERGE_SHA: {expected_merge}",
            "scripts/verify_circleci_pr_merge_ref.py",
        ]
    )
    return client, expected_head, expected_merge


def _wrong_build_number(client):
    client.legacy_job["build_num"] = 5


def _wrong_job_id(client):
    client.legacy_job["workflows"]["job_id"] = "wrong"


def _failed_provider_step(client):
    client.legacy_job["steps"][0]["actions"][0]["status"] = "failed"


def _wrong_app_repository(client):
    client.pipeline["trigger_parameters"]["github_app"]["repo_name"] = "piper-plus-evil"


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
        workflow_name="circleci-pr-merge-ref-pilot",
    )
    assert summary["provenance_mode"] == "github_app"
    assert summary["provider_step_verified"] is True


def test_github_app_pipeline_requires_merge_ref_proof():
    client, _, _ = _app_client()
    with pytest.raises(VerificationError, match="merge proof arguments"):
        verify_pipeline(
            client,
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256=CONFIG_SHA256,
            workflow_name="circleci-pr-merge-ref-pilot",
        )


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (_wrong_build_number, "build number"),
        (_wrong_job_id, "job_id"),
        (_failed_provider_step, "did not succeed"),
    ],
)
def test_github_app_pipeline_requires_bound_provider_step(mutation, expected):
    client, expected_head, expected_merge = _app_client()
    mutation(client)
    with pytest.raises(VerificationError, match=expected):
        verify_pipeline(
            client,
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256=CONFIG_SHA256,
            expected_base_sha=REVISION,
            expected_head_sha=expected_head,
            expected_merge_sha=expected_merge,
            pr_number=1154,
            workflow_name="circleci-pr-merge-ref-pilot",
        )


def test_github_app_pipeline_requires_exact_repository_metadata():
    client, expected_head, expected_merge = _app_client()
    _wrong_app_repository(client)
    with pytest.raises(VerificationError, match="trusted repository"):
        verify_pipeline(
            client,
            project_slug="gh/ayutaz/piper-plus",
            pipeline_id=PIPELINE,
            expected_revision=REVISION,
            expected_config_sha256=CONFIG_SHA256,
            expected_base_sha=REVISION,
            expected_head_sha=expected_head,
            expected_merge_sha=expected_merge,
            pr_number=1154,
            workflow_name="circleci-pr-merge-ref-pilot",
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
