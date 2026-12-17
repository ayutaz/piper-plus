"""What a push to dev starts, and that it is not cancelled before caches save.

On 2026-12-17, pushes to dev started 2,120 runs in seven days, and 45% of them
were cancelled by the next merge. A dozen workflows had no ``paths`` on their
dev push, so a docs-only merge started about 25 jobs (four on macOS), which
took runners from pull requests on the free plan (20 jobs at once, 5 macOS).
docs/ci/dev-push-triggers.md has the policy; these tests keep it.

* A push to dev starts on at least the files that start the pull request:
  pull requests run fewer matrix entries, and the push to dev runs the rest for
  the same changes (docs/ci/pr-vs-dev-matrix.md).
* ci.yml and codeql.yml pick their jobs with a ``changes`` filter on every
  event. Their push paths cover every filter a job reads.
* Only the workflows in ``EVERY_DEV_PUSH`` start on every push to dev.
* Caches are saved on dev only (docs/ci/actions-cache.md), mostly at the end of
  a job. A workflow that saves must not cancel its dev run when the next push
  arrives, or a run of merges leaves the caches unsaved.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)


# Workflows that start on every push to dev (no paths), and why.
EVERY_DEV_PUSH = {
    "release-drafter.yml": "updates the draft release notes with each merged pull request",
    "scorecard.yml": (
        "OpenSSF recommends a run on every push to the default branch: it publishes "
        "the score and refreshes the code-scanning alerts for the current dev"
    ),
    "scripts-tests.yml": (
        "the gates' tests read files from all over the repository (workflows, "
        "manifests, docs), so any merge can break one; it also covers the tests "
        "ci.yml's release-contract runs"
    ),
    # Not reviewed in this change (other owners).
    "lint-gates.yml": "not reviewed yet",
    "pre-commit.yml": "not reviewed yet",
    "sbom.yml": "not reviewed yet",
}

# Pull request and push both filter by paths, and a file starts the pull
# request but not the push. Pre-existing in workflows this change did not
# touch; listed so that no new gap is added. Remove an entry when it is fixed.
KNOWN_PUSH_GAPS = {
    "clang-tidy.yml": {"CMakeLists.txt", "cmake/**", ".github/workflows/clang-tidy.yml"},
    "cppcheck.yml": {".github/workflows/cppcheck.yml"},
    "test-arm64-tts.yml": {"LICENSE.md"},
    "test-japanese-tts.yml": {"LICENSE.md"},
    "test-multilingual-tts.yml": {"LICENSE.md"},
    "trivy-container-scan.yml": {
        ".github/workflows/trivy-container-scan.yml",
        "tests/scripts/test_check_trivy_sarif.py",
    },
}

# No paths on the pull request (it always starts), and the push to dev starts
# on the files of the `changes` filters its jobs read
# (test_push_paths_cover_the_filters_that_pick_jobs).
FILTER_SELECTED = {"ci.yml": "changes", "codeql.yml": "filter"}

# Save caches on dev but still cancel the dev run on the next push. Not
# changed here (other owners); listed so that no new one is added.
STILL_CANCELLING = {
    "audio-mos-proxy.yml",
    "csharp-ci.yml",
    "deploy-webassembly-demo.yml",
    "g2p-cross-platform-ci.yml",
    "g2p-rust-ci.yml",
    "g2p-wasm-ci.yml",
    "go-ci.yml",
    "kotlin-g2p-ci.yml",
    "lint-gates.yml",
    "pre-commit.yml",
    "pua-consistency.yml",
    "public-base-runtime.yml",
    "python-doctest.yml",
    "python-tests.yml",
    "rust-tests.yml",
    "sbom.yml",
    "swift-g2p-ci.yml",
    "test-arm64-tts.yml",
    "test-webassembly.yml",
    "trivy-container-scan.yml",
    "wasm-build.yml",
}


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _workflows() -> dict[str, dict[str, Any]]:
    return {p.name: _load(p) for p in sorted(WORKFLOWS.glob("*.yml"))}


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.split()


def _push(doc: dict[str, Any]) -> dict[str, Any] | None:
    if not ci_job_matrix.starts_on(doc, "push"):
        return None
    return ci_job_matrix._triggers(doc)["push"] or {}


def _unfiltered(spec: dict[str, Any]) -> bool:
    return "paths" not in spec and "paths-ignore" not in spec


def _starts(spec: dict[str, Any], path: str) -> bool:
    return ci_job_matrix.path_filter_passes(spec, [path])


def test_only_the_listed_workflows_start_on_every_dev_push():
    every = {
        name
        for name, doc in _workflows().items()
        if (push := _push(doc)) is not None and _unfiltered(push)
    }
    assert every == set(EVERY_DEV_PUSH), (
        "A workflow without push paths starts on every merge to dev, including "
        "docs-only ones. Give its push the paths of the files it checks (the "
        "pull request's paths), or list it in EVERY_DEV_PUSH with the reason "
        "(docs/ci/dev-push-triggers.md)."
    )


def test_push_to_dev_starts_on_what_starts_the_pull_request():
    files = _tracked()
    found: dict[str, set[str]] = {}
    for name, doc in _workflows().items():
        push = _push(doc)
        on = ci_job_matrix._triggers(doc)
        if push is None or _unfiltered(push) or "pull_request" not in on or name in FILTER_SELECTED:
            continue
        pr = on["pull_request"] or {}
        known = KNOWN_PUSH_GAPS.get(name, set())
        gaps = {
            f
            for f in files
            if _starts(pr, f)
            and not _starts(push, f)
            and not ci_job_matrix.paths_match(sorted(known), [f])
        }
        if gaps:
            found[name] = gaps
    assert not found, (
        "These files start the pull request but not the push to dev. The push "
        "to dev runs what pull requests leave out, so give it the pull "
        "request's paths:\n"
        + "\n".join(f"{n}: {sorted(g)[:5]}" for n, g in sorted(found.items()))
    )


def test_known_push_gaps_name_workflows_that_still_filter_both_events():
    docs = _workflows()
    for name in KNOWN_PUSH_GAPS:
        push = _push(docs[name])
        assert push is not None and not _unfiltered(push), name
        assert "pull_request" in ci_job_matrix._triggers(docs[name]), name


def _filter_outputs_read_by_jobs(doc: dict[str, Any], filter_job: str) -> dict[str, list[str]]:
    """The dorny filters (name -> globs) whose output some job's ``if:`` reads."""
    jobs = doc["jobs"]
    step = next(
        s for s in jobs[filter_job]["steps"] if "dorny/paths-filter" in str(s.get("uses", ""))
    )
    filters = yaml.safe_load(step["with"]["filters"])
    outputs = jobs[filter_job].get("outputs") or {}
    rest = yaml.safe_dump({k: v for k, v in jobs.items() if k != filter_job})
    read = set(re.findall(rf"needs\.{filter_job}\.outputs\.([\w-]+)", rest))
    if "languages" in read:  # codeql: `languages` lists every matched filter.
        read |= set(filters)
    names = {name for name, value in outputs.items() if name in read}
    for name in list(names):
        match = re.search(r"steps\.[\w-]+\.outputs\.([\w-]+)", str(outputs[name]))
        if match:
            names.discard(name)
            names.add(match.group(1))
    return {n: ci_job_matrix._flat(filters[n]) for n in names if n in filters}


@pytest.mark.parametrize("workflow", sorted(FILTER_SELECTED))
def test_push_paths_cover_the_filters_that_pick_jobs(workflow: str):
    doc = _load(WORKFLOWS / workflow)
    push = _push(doc)
    assert push is not None and push.get("paths"), workflow
    read = _filter_outputs_read_by_jobs(doc, FILTER_SELECTED[workflow])
    assert read, f"{workflow}: no job reads a `{FILTER_SELECTED[workflow]}` output"
    missed = {}
    for name, globs in read.items():
        files = [f for f in _tracked() if ci_job_matrix.paths_match(globs, [f])]
        gaps = [f for f in files if not _starts(push, f)]
        if gaps:
            missed[name] = gaps[:5]
    assert not missed, (
        f"{workflow}: a job runs on these files on a pull request, but a push "
        f"to dev does not start the workflow: {missed}"
    )


def test_docs_only_push_starts_only_the_every_push_workflows():
    files = ["docs/guides/development/pretrained-models.md", "README.md", "CHANGELOG.md"]
    jobs, warnings = ci_job_matrix.expand("push", files=files)
    assert not warnings, warnings
    assert {j.workflow for j in jobs} <= set(EVERY_DEV_PUSH)


# Steps that save a cache on dev (docs/ci/actions-cache.md).
_LOCAL_CACHE_ACTIONS = ("./.github/actions/go-cache", "./.github/actions/npm-cache")


def _saves_cache(doc: dict[str, Any]) -> bool:
    for job in (doc.get("jobs") or {}).values():
        for step in (job or {}).get("steps") or []:
            uses = str(step.get("uses", ""))
            with_ = step.get("with") or {}
            if uses.startswith(("actions/cache/save@", "actions/cache@")):
                return True
            if uses.startswith(_LOCAL_CACHE_ACTIONS) and with_.get("mode") == "save":
                return True
            if uses.startswith("gradle/actions/setup-gradle@"):
                return True
            if "refs/heads/dev" in str(with_.get("save-if", "")) + str(with_.get("save-cache", "")):
                return True
            if "cache-to" in with_ or "skip-save-cache" in with_:
                return True
    return False


def _saving_workflows(docs: dict[str, dict[str, Any]]) -> set[str]:
    """Workflows that save a cache, themselves or in a reusable workflow they call."""
    saving = {name for name, doc in docs.items() if _saves_cache(doc)}
    changed = True
    while changed:
        changed = False
        for name, doc in docs.items():
            if name in saving:
                continue
            for job in (doc.get("jobs") or {}).values():
                uses = str((job or {}).get("uses", ""))
                if uses.startswith("./.github/workflows/") and Path(uses).name in saving:
                    saving.add(name)
                    changed = True
                    break
    return saving


def _cancels_dev_push(doc: dict[str, Any]) -> bool:
    concurrency = doc.get("concurrency")
    if not isinstance(concurrency, dict):
        return False
    value = concurrency.get("cancel-in-progress", False)
    return bool(ci_job_matrix.evaluate(value, ci_job_matrix._context("push", {})))


def test_dev_runs_that_save_caches_are_not_cancelled_by_the_next_push():
    docs = _workflows()
    saving = _saving_workflows(docs)
    assert {"ci.yml", "scripts-tests.yml", "runtime-parity-deep.yml"} <= saving
    cancelling = {
        name
        for name in saving
        if _push(docs[name]) is not None and _cancels_dev_push(docs[name])
    }
    new = cancelling - STILL_CANCELLING
    assert not new, (
        "These workflows save caches on dev only, but a push to dev cancels the "
        "running dev run, so a run of merges leaves the caches unsaved. Use "
        "`cancel-in-progress: ${{ github.ref != 'refs/heads/dev' }}` "
        f"(docs/ci/dev-push-triggers.md): {sorted(new)}"
    )


def test_pull_requests_still_cancel_superseded_runs():
    docs = _workflows()
    pr_ctx = ci_job_matrix._context("pull_request", {})
    for name in ("ci.yml", "codeql.yml", "consumer-contracts.yml", "python-license.yml",
                 "runtime-parity-deep.yml", "scripts-tests.yml"):
        value = docs[name]["concurrency"]["cancel-in-progress"]
        assert ci_job_matrix.evaluate(value, pr_ctx), name
        assert not _cancels_dev_push(docs[name]), name
