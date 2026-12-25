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
        if path.endswith("/pulls/1164"):
            return _pr_detail()
        if path.endswith("/git/ref/heads/dev"):
            return {"ref": "refs/heads/dev", "object": {"sha": BASE, "type": "commit"}}
        if path.endswith("/git/ref/pull/1164/merge"):
            return {"ref": "refs/pull/1164/merge", "object": {"sha": MERGE, "type": "commit"}}
        if path.endswith("/commits/" + MERGE):
            return {"parents": [{"sha": BASE}, {"sha": HEAD}]}
        raise AssertionError(path)

    monkeypatch.setattr(route, "_github_get", fake_get)
    context = route._current_pr(route.PROJECT, HEAD, "token")

    assert context.pr_number == 1164
    assert calls == [
        f"/repos/{route.PROJECT}/commits/{HEAD}/pulls",
        f"/repos/{route.PROJECT}/pulls/1164",
        f"/repos/{route.PROJECT}/git/ref/heads/dev",
        f"/repos/{route.PROJECT}/git/ref/pull/1164/merge",
        f"/repos/{route.PROJECT}/commits/{MERGE}",
    ]


def test_current_pr_uses_live_dev_when_pr_base_payload_is_stale(monkeypatch):
    detail = _pr_detail()
    detail["base"]["sha"] = "d" * 40

    def fake_get(path, token):
        if path.endswith("/commits/" + HEAD + "/pulls"):
            return [{"number": 1164, "head": {"sha": HEAD}}]
        if path.endswith("/pulls/1164"):
            return detail
        if path.endswith("/git/ref/heads/dev"):
            return {"ref": "refs/heads/dev", "object": {"sha": BASE, "type": "commit"}}
        if path.endswith("/git/ref/pull/1164/merge"):
            return {"ref": "refs/pull/1164/merge", "object": {"sha": MERGE, "type": "commit"}}
        return {"parents": [{"sha": BASE}, {"sha": HEAD}]}

    monkeypatch.setattr(route, "_github_get", fake_get)
    context = route._current_pr(route.PROJECT, HEAD, "token")
    assert context.base_sha == BASE
    assert context.merge_sha == MERGE


def test_current_pr_rejects_merge_parent_mismatch(monkeypatch):
    def fake_get(path, token):
        if path.endswith("/commits/" + HEAD + "/pulls"):
            return [{"number": 1164, "head": {"sha": HEAD}}]
        if path.endswith("/pulls/1164"):
            return _pr_detail()
        if path.endswith("/git/ref/heads/dev"):
            return {"ref": "refs/heads/dev", "object": {"sha": BASE, "type": "commit"}}
        if path.endswith("/git/ref/pull/1164/merge"):
            return {"ref": "refs/pull/1164/merge", "object": {"sha": MERGE, "type": "commit"}}
        return {"parents": [{"sha": "e" * 40}, {"sha": HEAD}]}

    monkeypatch.setattr(route, "_github_get", fake_get)
    with pytest.raises(route.RouteError, match="parents"):
        route._current_pr(route.PROJECT, HEAD, "token")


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


def test_offloaded_ubuntu_is_left_to_the_offload_check(monkeypatch):
    """.circleci/offload.toml lists the Ubuntu axis: a left-out Ubuntu job is
    checked by scripts/check_circleci_offload.py, which needs CircleCI."""
    monkeypatch.setattr(
        route, "_scripts_tests_state", lambda *args: ("absent", "Ubuntu job absent")
    )
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value="",
        config_path=Path("missing-config"),
        token="unused",
        ubuntu_offloaded=True,
    )
    assert report["state"] == "not_enrolled"
    assert "offload" in report["reason"]


@pytest.mark.parametrize("state", ["failure", "pending"])
def test_offload_does_not_hide_a_native_result(monkeypatch, state):
    monkeypatch.setattr(route, "_scripts_tests_state", lambda *args: (state, "x"))
    report = route.verify_route(
        repo=route.PROJECT,
        head_sha=HEAD,
        allowlist_value="",
        config_path=Path("missing-config"),
        token="unused",
        ubuntu_offloaded=True,
    )
    assert report["state"] == {"failure": "invalid", "pending": "pending"}[state]


def test_repository_offload_map_lists_the_ubuntu_axis():
    root = Path(__file__).resolve().parents[2]
    assert route._ubuntu_offloaded(root / ".circleci" / "offload.toml")
    assert not route._ubuntu_offloaded(None)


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


# --- _scripts_tests_state: the native Windows / macOS axes -------------------


def _job(name: str, conclusion: str | None, status: str = "completed") -> dict:
    return {"name": name, "status": status, "conclusion": conclusion}


def _fake_actions(monkeypatch, jobs: list[dict]) -> None:
    def fake_get(path, token):
        if path.startswith(f"/repos/{route.PROJECT}/actions/runs?"):
            return {
                "workflow_runs": [
                    {
                        "id": 7,
                        "name": "Scripts Tests",
                        "head_sha": HEAD,
                        "status": "completed",
                        "run_number": 1,
                    }
                ]
            }
        assert path == f"/repos/{route.PROJECT}/actions/runs/7/jobs?per_page=100"
        return {"jobs": jobs}

    monkeypatch.setattr(route, "_github_get", fake_get)


def test_macos_skipped_by_its_if_is_accepted(monkeypatch):
    # scripts-tests.yml skips macOS on a pull request that changes no shell input.
    _fake_actions(
        monkeypatch,
        [
            _job("tests/scripts (ubuntu-latest)", "success"),
            _job("tests/scripts (windows-latest)", "success"),
            _job("tests/scripts (macos-latest)", "skipped"),
        ],
    )
    state, reason = route._scripts_tests_state(route.PROJECT, HEAD, "token")
    assert state == "success"
    assert "macos-latest" in reason


def test_missing_macos_job_is_a_failure(monkeypatch):
    _fake_actions(
        monkeypatch,
        [
            _job("tests/scripts (ubuntu-latest)", "success"),
            _job("tests/scripts (windows-latest)", "success"),
        ],
    )
    state, reason = route._scripts_tests_state(route.PROJECT, HEAD, "token")
    assert state == "failure"
    assert "macos-latest" in reason and "absent" in reason


@pytest.mark.parametrize("platform", ["windows-latest", "macos-latest"])
def test_cancelled_native_job_is_a_failure(monkeypatch, platform):
    jobs = [
        _job("tests/scripts (ubuntu-latest)", "success"),
        _job("tests/scripts (windows-latest)", "success"),
        _job("tests/scripts (macos-latest)", "success"),
    ]
    for job in jobs:
        if job["name"] == f"tests/scripts ({platform})":
            job["conclusion"] = "cancelled"
    _fake_actions(monkeypatch, jobs)
    state, reason = route._scripts_tests_state(route.PROJECT, HEAD, "token")
    assert state == "failure"
    assert platform in reason


def test_skipped_macos_does_not_hide_a_failed_ubuntu(monkeypatch):
    _fake_actions(
        monkeypatch,
        [
            _job("tests/scripts (ubuntu-latest)", "failure"),
            _job("tests/scripts (windows-latest)", "success"),
            _job("tests/scripts (macos-latest)", "skipped"),
        ],
    )
    assert route._scripts_tests_state(route.PROJECT, HEAD, "token")[0] == "failure"


# The Scripts Tests matrix and this route read the same repository variable.
# The matrix can only do a substring test, so the allowlist format is the one
# it understands: 40-hex lowercase SHAs joined by `,` alone (Issue #1226).
MATRIX_ALLOWLIST_TEST = (
    "contains(format(',{0},', vars.CIRCLECI_TRUSTED_MERGE_SHAS), "
    "format(',{0},', github.sha))"
)
ENROLLED = "d" * 40
OTHER = "e" * 40
PROBES = (MERGE, ENROLLED, OTHER)


def _matrix_skips_ubuntu(allowlist_value: str, sha: str) -> bool:
    """Model the matrix expression; GitHub's contains() ignores case."""
    return f",{sha},".lower() in f",{allowlist_value},".lower()


def test_matrix_uses_the_comma_substring_test_this_module_models():
    workflow = (
        Path(__file__).resolve().parents[2] / ".github/workflows/scripts-tests.yml"
    ).read_text(encoding="utf-8")
    assert MATRIX_ALLOWLIST_TEST in workflow


@pytest.mark.parametrize(
    "value",
    ["", MERGE, f"{MERGE},{ENROLLED}", f"{ENROLLED},{MERGE},{OTHER}"],
)
def test_comma_separated_allowlist_matches_the_matrix(value):
    enrolled = route._parse_allowlist(value)
    for sha in PROBES:
        assert (sha in enrolled) is _matrix_skips_ubuntu(value, sha)


@pytest.mark.parametrize(
    "value",
    [
        f"{MERGE}, {ENROLLED}",
        f"{MERGE} {ENROLLED}",
        f"{MERGE}\n{ENROLLED}",
        f"{MERGE},\n{ENROLLED}",
        f"{MERGE}\t{ENROLLED}",
        f" {MERGE}",
        f"{MERGE}\n",
        f"{MERGE},",
        f",{MERGE}",
        f"{MERGE},,{ENROLLED}",
        " ",
        MERGE.upper(),
        MERGE[:-1],
    ],
)
def test_allowlist_the_matrix_reads_differently_is_rejected(value):
    # Whitespace makes the matrix miss the SHA while a split parser would
    # still enroll it; empty entries and other spellings are not the format.
    with pytest.raises(route.RouteError, match="malformed"):
        route._parse_allowlist(value)


def test_malformed_allowlist_fails_the_route_even_after_native_success(monkeypatch):
    monkeypatch.setattr(route, "_scripts_tests_state", lambda *args: ("success", "ok"))
    with pytest.raises(route.RouteError, match="malformed"):
        route.verify_route(
            repo=route.PROJECT,
            head_sha=HEAD,
            allowlist_value=f"{MERGE} {ENROLLED}",
            config_path=Path("missing-config"),
            token="unused",
        )


def test_pilot_doc_states_the_same_allowlist_format():
    doc = (Path(__file__).resolve().parents[2] / "docs/ci/circleci-pilot.md").read_text(
        encoding="utf-8"
    )
    flat = " ".join(doc.split())
    assert MATRIX_ALLOWLIST_TEST in flat
    assert "`,` だけでつなぐ" in doc
    # The old wording allowed spaces, and the old steps promised that a rerun
    # drops Ubuntu and that removing the SHA restores it; neither holds.
    assert "カンマまたは空白" not in doc
    assert "Ubuntu fallback を復旧する" not in doc
    assert "自動的に3軸へ戻る" not in doc
