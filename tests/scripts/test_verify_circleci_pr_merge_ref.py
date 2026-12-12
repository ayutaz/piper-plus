"""Trust-boundary tests for the optional CircleCI PR merge-ref verifier."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "verify_circleci_pr_merge_ref.py"
BASE = "1" * 40
HEAD = "2" * 40
MERGE = "3" * 40
TREE = "4" * 40


def _load():
    spec = importlib.util.spec_from_file_location("verify_circleci_pr_merge_ref", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def verifier():
    return _load()


def _pr(
    *, fork: bool = False, mergeable: bool | None = True, base_sha: str = BASE
) -> dict:
    return {
        "number": 42,
        "state": "open",
        "mergeable": mergeable,
        "merge_commit_sha": MERGE,
        "base": {
            "ref": "dev",
            "sha": base_sha,
            "repo": {"full_name": "ayutaz/piper-plus", "fork": False},
        },
        "head": {
            "ref": "feature/pr",
            "sha": HEAD,
            "repo": {
                "full_name": "fork-owner/piper-plus" if fork else "ayutaz/piper-plus",
                "fork": fork,
            },
        },
    }


def _commit() -> dict:
    return {
        "sha": MERGE,
        "commit": {"tree": {"sha": TREE}},
        "parents": [{"sha": BASE}, {"sha": HEAD}],
    }


def test_config_provenance_requires_protected_dev_and_matching_checkout(verifier):
    assert verifier.verify_config_provenance("refs/heads/dev", BASE) == BASE
    with pytest.raises(verifier.VerificationError):
        verifier.verify_config_provenance("", BASE)
    with pytest.raises(verifier.VerificationError):
        verifier.verify_config_provenance("refs/heads/feature", BASE)
    with pytest.raises(verifier.VerificationError):
        verifier.verify_config_provenance("refs/heads/dev", BASE, current_checkout_sha=HEAD)


def test_pr_metadata_requires_same_repo_and_exact_shas(verifier):
    metadata = verifier.verify_pr_payload(
        _pr(),
        repo="ayutaz/piper-plus",
        pr_number=42,
        base_branch="dev",
        expected_base_sha=BASE,
        expected_head_sha=HEAD,
        expected_merge_sha=MERGE,
    )
    assert metadata == {
        "repo": "ayutaz/piper-plus",
        "base_sha": BASE,
        "head_sha": HEAD,
        "merge_sha": MERGE,
        "merge_ref": "refs/pull/42/merge",
    }
    with pytest.raises(verifier.VerificationError, match="fork"):
        verifier.verify_pr_payload(
            _pr(fork=True),
            repo="ayutaz/piper-plus",
            pr_number=42,
            base_branch="dev",
            expected_base_sha=BASE,
            expected_head_sha=HEAD,
            expected_merge_sha=MERGE,
        )
    with pytest.raises(verifier.VerificationError, match="SHAs"):
        verifier.verify_pr_payload(
            _pr(),
            repo="ayutaz/piper-plus",
            pr_number=42,
            base_branch="dev",
            expected_base_sha=BASE,
            expected_head_sha=HEAD,
            expected_merge_sha="5" * 40,
        )


def test_pr_metadata_ignores_stale_payload_base_sha_after_live_ref_binding(verifier):
    metadata = verifier.verify_pr_payload(
        _pr(base_sha="5" * 40),
        repo="ayutaz/piper-plus",
        pr_number=42,
        base_branch="dev",
        expected_base_sha=BASE,
        expected_head_sha=HEAD,
        expected_merge_sha=MERGE,
    )
    assert metadata["base_sha"] == BASE


def test_live_base_ref_is_authoritative(verifier, monkeypatch):
    monkeypatch.setattr(
        verifier,
        "github_get",
        lambda url: {"ref": "refs/heads/dev", "object": {"sha": BASE, "type": "commit"}},
    )
    assert verifier.verify_live_base_ref("ayutaz/piper-plus", "dev") == BASE


def test_pr_mergeability_unknown_is_allowed_but_false_is_rejected(verifier):
    kwargs = {
        "repo": "ayutaz/piper-plus",
        "pr_number": 42,
        "base_branch": "dev",
        "expected_base_sha": BASE,
        "expected_head_sha": HEAD,
        "expected_merge_sha": MERGE,
    }
    assert verifier.verify_pr_payload(_pr(mergeable=None), **kwargs)["merge_sha"] == MERGE
    with pytest.raises(verifier.VerificationError, match="not mergeable"):
        verifier.verify_pr_payload(_pr(mergeable=False), **kwargs)


def test_merge_commit_requires_both_pr_parents_and_returns_tree(verifier):
    metadata = {"base_sha": BASE, "head_sha": HEAD, "merge_sha": MERGE}
    assert verifier.verify_merge_commit_payload(_commit(), metadata) == TREE
    bad = _commit()
    bad["parents"] = [{"sha": BASE}]
    with pytest.raises(verifier.VerificationError, match="parent"):
        verifier.verify_merge_commit_payload(bad, metadata)
    bad = _commit()
    bad["parents"] = [{"sha": HEAD}, {"sha": BASE}]
    with pytest.raises(verifier.VerificationError, match="ordered"):
        verifier.verify_merge_commit_payload(bad, metadata)


def test_origin_must_be_exact_github_https_or_ssh(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "git", lambda *args: "https://github.com/ayutaz/piper-plus.git")
    verifier.verify_origin("ayutaz/piper-plus")
    monkeypatch.setattr(verifier, "git", lambda *args: "git@github.com:ayutaz/piper-plus.git")
    verifier.verify_origin("ayutaz/piper-plus")
    monkeypatch.setattr(verifier, "git", lambda *args: "https://evilgithub.com/ayutaz/piper-plus.git")
    with pytest.raises(verifier.VerificationError, match="origin"):
        verifier.verify_origin("ayutaz/piper-plus")

