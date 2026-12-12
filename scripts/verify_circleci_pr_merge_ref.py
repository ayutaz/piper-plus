#!/usr/bin/env python3
"""Fail-closed verification of a trusted GitHub PR merge ref for CircleCI.

The verifier is an opt-in foundation for a future GitHub-App pipeline. It
rejects legacy OAuth runs when protected config provenance is unavailable,
rejects forks, and compares all caller expectations with GitHub's own API
before fetching ``refs/pull/N/merge``. It never accepts a caller-provided JSON
payload as production evidence and never prints credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

GITHUB_API = "https://api.github.com"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
USER_AGENT = "piper-plus-circleci-pr-merge-ref/1.0"


class VerificationError(ValueError):
    """A trust-boundary or exact-ref verification failure."""


def full_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise VerificationError(f"{label} must be a full 40-character SHA")
    return value


def repo_name(value: Any, label: str = "repository") -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[^/\s]+/[^/\s]+", value):
        raise VerificationError(f"{label} must be an owner/name repository")
    return value


def verify_config_provenance(
    config_ref: str,
    config_sha: str,
    *,
    expected_ref: str = "refs/heads/dev",
    current_checkout_sha: str | None = None,
) -> str:
    """Require protected config provenance and, when available, its checkout."""
    if config_ref != expected_ref:
        raise VerificationError(
            "protected CircleCI GitHub-App config ref is unavailable or not dev"
        )
    verified = full_sha(config_sha, "config SHA")
    if current_checkout_sha is not None and current_checkout_sha != verified:
        raise VerificationError("checkout is not the protected config SHA")
    return verified


def verify_pr_payload(
    payload: dict[str, Any],
    *,
    repo: str,
    pr_number: int,
    base_branch: str,
    expected_base_sha: str,
    expected_head_sha: str,
    expected_merge_sha: str,
) -> dict[str, str]:
    """Validate the GitHub PR response and return trusted merge metadata."""
    repo = repo_name(repo)
    expected = {
        "base_sha": full_sha(expected_base_sha, "expected base SHA"),
        "head_sha": full_sha(expected_head_sha, "expected head SHA"),
        "merge_sha": full_sha(expected_merge_sha, "expected merge SHA"),
    }
    if payload.get("number") != pr_number or payload.get("state") != "open":
        raise VerificationError("PR number/state is not the requested open PR")
    base, head = payload.get("base"), payload.get("head")
    if not isinstance(base, dict) or not isinstance(head, dict):
        raise VerificationError("PR response has no complete base/head metadata")
    base_repo, head_repo = base.get("repo"), head.get("repo")
    if not isinstance(base_repo, dict) or not isinstance(head_repo, dict):
        raise VerificationError("PR response has no repository identity")
    if base_repo.get("full_name") != repo or head_repo.get("full_name") != repo:
        raise VerificationError("fork PRs and cross-repository PRs are rejected")
    if head_repo.get("fork") is True or base.get("ref") != base_branch:
        raise VerificationError("PR is forked or does not target protected dev")
    # The PR detail's base.sha can be stale after dev advances. The caller
    # must bind expected_base_sha to the live protected ref and merge parents;
    # do not treat this historical payload field as authoritative.
    actual = {
        "base_sha": expected["base_sha"],
        "head_sha": full_sha(head.get("sha"), "PR head SHA"),
        "merge_sha": full_sha(payload.get("merge_commit_sha"), "PR merge SHA"),
    }
    if actual != expected:
        raise VerificationError("PR API SHAs differ from the requested expectations")
    if payload.get("mergeable") is False:
        raise VerificationError("GitHub reports the PR is not mergeable")
    return {**actual, "repo": repo, "merge_ref": f"refs/pull/{pr_number}/merge"}


def verify_live_base_ref(repo: str, base_branch: str) -> str:
    """Read the current protected branch ref used as merge parent zero."""
    payload = github_get(f"{GITHUB_API}/repos/{repo}/git/ref/heads/{base_branch}")
    obj = payload.get("object")
    if payload.get("ref") != f"refs/heads/{base_branch}":
        raise VerificationError("live base ref does not match protected branch")
    if not isinstance(obj, dict) or obj.get("type") != "commit":
        raise VerificationError("live base ref is not a commit")
    return full_sha(obj.get("sha"), "live base SHA")


def verify_merge_commit_payload(payload: dict[str, Any], metadata: dict[str, str]) -> str:
    """Verify the merge commit and return its full tree SHA."""
    if full_sha(payload.get("sha"), "merge commit SHA") != metadata["merge_sha"]:
        raise VerificationError("merge commit API SHA differs from PR merge SHA")
    tree = payload.get("commit", {}).get("tree")
    tree_sha = full_sha(tree.get("sha") if isinstance(tree, dict) else None, "merge tree SHA")
    parents = payload.get("parents")
    if not isinstance(parents, list) or len(parents) != 2:
        raise VerificationError("merge commit has no parent list")
    parent_shas = [
        full_sha(parent.get("sha"), "merge parent SHA")
        if isinstance(parent, dict)
        else ""
        for parent in parents
    ]
    if parent_shas != [metadata["base_sha"], metadata["head_sha"]]:
        raise VerificationError("merge commit parents do not match ordered PR base/head")
    return tree_sha


def github_get(url: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        raise VerificationError("GitHub API request failed") from exc
    if not isinstance(data, dict):
        raise VerificationError("GitHub API returned a non-object response")
    return data


def git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise VerificationError(f"git verification command failed: {args[0]}") from exc
    return result.stdout.strip()


def verify_origin(repo: str) -> None:
    remote = git("remote", "get-url", "origin").strip()
    escaped = re.escape(repo)
    if not (
        re.fullmatch(rf"https://github\.com/{escaped}(?:\.git)?", remote, re.IGNORECASE)
        or re.fullmatch(rf"git@github\.com:{escaped}(?:\.git)?", remote, re.IGNORECASE)
    ):
        raise VerificationError("origin is not the expected GitHub repository")


def fetch_and_verify_merge_ref(metadata: dict[str, str], *, checkout: bool) -> str:
    verify_origin(metadata["repo"])
    git("fetch", "--no-tags", "origin", metadata["merge_ref"])
    if git("rev-parse", "FETCH_HEAD") != metadata["merge_sha"]:
        raise VerificationError("GitHub merge ref does not resolve to the PR merge SHA")
    tree_sha = git("rev-parse", "FETCH_HEAD^{tree}")
    full_sha(tree_sha, "fetched merge tree SHA")
    if checkout:
        git("checkout", "--detach", "FETCH_HEAD")
        if git("rev-parse", "--verify", "HEAD") != metadata["merge_sha"]:
            raise VerificationError("checkout HEAD is not the verified PR merge SHA")
    return tree_sha


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--pr-number", type=int, required=True)
    p.add_argument("--base-branch", default="dev")
    p.add_argument("--expected-base-sha", required=True)
    p.add_argument("--expected-head-sha", required=True)
    p.add_argument("--expected-merge-sha", required=True)
    p.add_argument("--checkout", action="store_true")
    p.add_argument("--config-ref", default=os.environ.get("CIRCLE_PIPELINE_CONFIG_REF", ""))
    p.add_argument("--config-sha", default=os.environ.get("CIRCLE_PIPELINE_CONFIG_SHA", ""))
    p.add_argument("--trusted-config-ref", default="refs/heads/dev")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config_sha = verify_config_provenance(
            args.config_ref,
            args.config_sha,
            expected_ref=args.trusted_config_ref,
            current_checkout_sha=git("rev-parse", "--verify", "HEAD"),
        )
        repo = repo_name(args.repo)
        live_base_sha = verify_live_base_ref(repo, args.base_branch)
        expected_base_sha = full_sha(args.expected_base_sha, "expected base SHA")
        if live_base_sha != expected_base_sha:
            raise VerificationError("expected base SHA does not match live protected dev ref")
        metadata = verify_pr_payload(
            github_get(f"{GITHUB_API}/repos/{repo}/pulls/{args.pr_number}"),
            repo=repo,
            pr_number=args.pr_number,
            base_branch=args.base_branch,
            expected_base_sha=live_base_sha,
            expected_head_sha=args.expected_head_sha,
            expected_merge_sha=args.expected_merge_sha,
        )
        tree_sha = verify_merge_commit_payload(
            github_get(f"{GITHUB_API}/repos/{repo}/commits/{metadata['merge_sha']}"),
            metadata,
        )
        fetched_tree_sha = fetch_and_verify_merge_ref(metadata, checkout=args.checkout)
        if tree_sha != fetched_tree_sha:
            raise VerificationError("GitHub API tree differs from fetched merge tree")
    except VerificationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "config_ref": args.config_ref,
                "config_sha": config_sha,
                "merge_ref": metadata["merge_ref"],
                "base_sha": metadata["base_sha"],
                "head_sha": metadata["head_sha"],
                "merge_sha": metadata["merge_sha"],
                "tree_sha": tree_sha,
                "fetched_tree_sha": fetched_tree_sha,
                "checked_out": args.checkout,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

