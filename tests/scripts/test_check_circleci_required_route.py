"""Fail-closed contract tests for the production CircleCI route report."""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.check_circleci_required_route as route
from scripts.build_circleci_receipt import GitHubPRContext


HEAD = "a" * 40
MERGE = "b" * 40
BASE = "c" * 40


def _pr_detail(*, number: int = 1164, head_repo: str = route.PROJECT) -> dict:
    return {
        "number": number,
        "state": "open",
        "merged": False,
        "base": {
            "ref": "dev",
            "sha": BASE,
            "repo": {"full_name": route.PROJECT},
        },
        "head": {"sha": HEAD, "repo": {"full_name": head_repo}},
        "merge_commit_sha": MERGE,
    }


def test_current_pr_resolves_summary_candidate_through_full_detail(monkeypatch):
    calls = []

    def fake_get(path, token):
        calls.append(path)
        if path.endswith("/commits/" + HEAD + "/pulls"):
            return [{"number": 1164, "head": {"sha": HEAD}}]
        return _pr_detail()

    monkeypatch.setattr(route, "_github_get", fake_get)
    context = route._current_pr(route.PROJECT, HEAD, "token")

    assert context.pr_number == 1164
    assert calls == [
        f"/repos/{route.PROJECT}/commits/{HEAD}/pulls",
        f"/repos/{route.PROJECT}/pulls/1164",
    ]


def test_current_pr_rejects_multiple_summary_candidates(monkeypatch):
    monkeypatch.setattr(
        route,
        "_github_get",
        lambda path, token: [
            {"number": 1164, "head": {"sha": HEAD}},
            {"number": 1165, "head": {"sha": HEAD}},
        ],
    )

    with pytest.raises(route.RouteError, match="exactly one"):
        route._current_pr(route.PROJECT, HEAD, "token")


def test_current_pr_rejects_fork_in_full_detail(monkeypatch):
    monkeypatch.setattr(
        route,
        "_github_get",
        lambda path, token: (
            [{"number": 1164, "head": {"sha": HEAD}}]
            if path.endswith("/pulls")
            else _pr_detail(head_repo="other/repo")
        ),
    )

    with pytest.raises(route.RouteError, match="trusted open PR"):
        route._current_pr(route.PROJECT, HEAD, "token")


def test_empty_allowlist_keeps_native_axes_when_ubuntu_is_present(monkeypatch):
    monkeypatch.setattr(route, "_scripts_tests_state", lambda *args: ("success", "ok"))
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value="",
        config_path=Path("missing-config"),
        token="unused",
    )
    assert report["state"] == "not_enrolled"


def test_missing_ubuntu_without_allowlist_is_not_a_success(monkeypatch):
    monkeypatch.setattr(
        route, "_scripts_tests_state", lambda *args: ("absent", "Ubuntu job absent")
    )
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value="",
        config_path=Path("missing-config"),
        token="unused",
    )
    assert report["state"] == "invalid"


def test_allowlisted_route_requires_a_verified_receipt(monkeypatch, tmp_path):
    github = GitHubPRContext(
        project=route.PROJECT,
        pr_number=1158,
        state="open",
        base_ref="dev",
        base_sha=BASE,
        head_repo=route.PROJECT,
        head_sha=HEAD,
        merge_sha=MERGE,
    )
    monkeypatch.setattr(route, "_scripts_tests_state", lambda *args: ("absent", "absent"))
    monkeypatch.setattr(route, "_current_pr", lambda *args: github)
    monkeypatch.setattr(route, "_config_hash", lambda path: "d" * 64)
    monkeypatch.setattr(route, "_list_dev_pipelines", lambda client: [{"id": "pipeline"}])

    class FakeReceipt:
        pipeline_id = "pipeline"
        workflow_id = "workflow"
        job_id = "job"
        config_source_sha256 = "d" * 64

        def as_policy_evidence(self):
            return {"provider": "github_app"}

    monkeypatch.setattr(route, "collect_receipt", lambda *args, **kwargs: FakeReceipt())
    monkeypatch.setattr(
        route,
        "decide_route",
        lambda *args, **kwargs: {"provider": "circleci"},
    )
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value=MERGE,
        config_path=tmp_path / "config.yml",
        token="unused",
        client=object(),
    )
    assert report["state"] == "verified"
    assert report["result"] == "circleci_verified_exact_result"


def test_allowlisted_route_keeps_native_success_without_pr_lookup(monkeypatch):
    monkeypatch.setattr(
        route, "_scripts_tests_state", lambda *args: ("success", "native success")
    )
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value=MERGE,
        config_path=Path("config.yml"),
        token="unused",
    )
    assert report["state"] == "not_enrolled"
