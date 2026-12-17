"""Workflow contract for CI cache writes and Gradle dependency resolution.

Issue #1099: PR-scoped Rust caches filled the repository's Actions cache
quota and evicted the dev caches that every PR restores from. Gradle then
started from an empty cache on every PR, so a short Maven Central / Plugin
Portal outage failed several Kotlin workflows at once.

This module pins the fix in place:

* every step that can write to the Actions cache -- ``actions/cache``,
  ``setup-*`` caches, ``setup-uv``, docker ``cache-to``, trivy, golangci-lint
  and the rest of ``CACHE_WRITERS`` -- either only restores or only saves on
  ``refs/heads/dev``. A cache saved from a PR ref is usable by that PR alone
  and pushes the dev entries every PR restores from out of the 10 GB quota;
* restore and save use the same key, and no key names the PR, so a PR
  restores the entry dev saved;
* every third-party action is classified, so a new action that writes the
  cache on its own fails here until it is reviewed;
* every ``Swatinem/rust-cache`` step only *saves* on ``refs/heads/dev``
  (PRs restore only);
* Rust cache keys are not split per Python interpreter, and matrix jobs that
  fan out over Python versions save from a single interpreter;
* every job that runs Gradle sets up ``gradle/actions/setup-gradle`` (cache +
  wrapper validation) and runs the bounded-retry resolver
  (``.github/actions/gradle-resolve``) before the first Gradle invocation;
* none of the integrity / cache-scope defaults of setup-gradle are weakened.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"

RUST_CACHE = "Swatinem/rust-cache@"
SETUP_GRADLE = "gradle/actions/setup-gradle@"
GRADLE_RESOLVE = "./.github/actions/gradle-resolve"

# `${{ github.ref == 'refs/heads/dev' }}`, optionally narrowed with `&&`
# clauses (e.g. a single matrix interpreter). `||` would widen the write
# scope back to non-dev refs, so it is rejected below.
DEV_ONLY_SAVE_IF = re.compile(
    r"^\$\{\{\s*github\.ref\s*==\s*'refs/heads/dev'(\s*&&\s*[^}]+?)?\s*\}\}$"
)
# A Gradle invocation in a `run:` script: the wrapper or an installed
# `gradle` followed by a task / flag (a `\` line continuation may sit
# between them).
GRADLE_RUN = re.compile(r"(^|[\s;&|(])(\./gradlew|gradle)[\s\\]+[:\-a-zA-Z]", re.M)
PYTHON_MATRIX_AXES = ("python", "python-version")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def _action_files() -> list[Path]:
    return sorted([*ACTIONS.glob("*/action.yml"), *ACTIONS.glob("*/action.yaml")])


def _jobs() -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (relative file, job id, job) for workflows and composite actions."""
    for path in _workflow_files():
        rel = path.relative_to(ROOT).as_posix()
        for job_id, job in (_load(path).get("jobs") or {}).items():
            if isinstance(job, dict):
                yield rel, job_id, job
    for path in _action_files():
        rel = path.relative_to(ROOT).as_posix()
        runs = _load(path).get("runs") or {}
        if runs.get("using") == "composite":
            yield rel, "<composite>", {"steps": runs.get("steps") or []}


def _uses(step: dict[str, Any], prefix: str) -> bool:
    return str(step.get("uses", "")).startswith(prefix)


def _rust_cache_steps() -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    return [
        (rel, job_id, job, step)
        for rel, job_id, job in _jobs()
        for step in job.get("steps") or []
        if _uses(step, RUST_CACHE)
    ]


def _matrix_axes(job: dict[str, Any]) -> set[str]:
    matrix = (job.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict):
        return set()
    axes = {key for key in matrix if key not in ("include", "exclude")}
    for entry in matrix.get("include") or []:
        if isinstance(entry, dict):
            axes.update(entry)
    return axes


def _gradle_jobs() -> list[tuple[str, str, list[dict[str, Any]], int]]:
    """Jobs with a Gradle `run:` step, with the index of the first one."""
    found = []
    for rel, job_id, job in _jobs():
        steps = job.get("steps") or []
        for index, step in enumerate(steps):
            if GRADLE_RUN.search(str(step.get("run", ""))):
                found.append((rel, job_id, steps, index))
                break
    return found


# -- Rust caches ------------------------------------------------------------


def test_rust_cache_inventory_is_not_vacuous():
    # 25 steps across 15 workflows at the time of Issue #1099. A parser
    # regression that finds nothing must not turn the contract green.
    assert len(_rust_cache_steps()) >= 20


def test_every_rust_cache_saves_only_on_dev():
    offenders = []
    for rel, job_id, _job, step in _rust_cache_steps():
        save_if = str((step.get("with") or {}).get("save-if", "")).strip()
        if not DEV_ONLY_SAVE_IF.match(save_if) or "||" in save_if:
            offenders.append(f"{rel}:{job_id}: save-if={save_if!r}")
    assert not offenders, (
        "Swatinem/rust-cache must save only on dev "
        "(save-if: ${{ github.ref == 'refs/heads/dev' }}); PRs restore only "
        "(Issue #1099):\n" + "\n".join(offenders)
    )


def test_rust_cache_key_is_not_split_by_python_version():
    offenders = []
    for rel, job_id, _job, step in _rust_cache_steps():
        with_ = step.get("with") or {}
        for field in ("key", "shared-key", "prefix-key"):
            value = str(with_.get(field, ""))
            if any(f"matrix.{axis}" in value for axis in PYTHON_MATRIX_AXES):
                offenders.append(f"{rel}:{job_id}: {field}={value!r}")
    assert not offenders, (
        "A Rust cache key per Python interpreter multiplies ~0.9 GB entries "
        "per version (Issue #1099):\n" + "\n".join(offenders)
    )


def test_python_matrix_rust_cache_saves_from_one_interpreter():
    checked = 0
    offenders = []
    for rel, job_id, job, step in _rust_cache_steps():
        axes = _matrix_axes(job) & set(PYTHON_MATRIX_AXES)
        if not axes:
            continue
        checked += 1
        save_if = str((step.get("with") or {}).get("save-if", ""))
        if not any(re.search(rf"matrix\.{axis}\s*==\s*'", save_if) for axis in axes):
            offenders.append(f"{rel}:{job_id}: save-if={save_if!r}")
    # rust-tests.yml python-bindings fans out over Python versions.
    assert checked >= 1
    assert not offenders, (
        "Jobs that fan out over Python versions share one Rust cache key; "
        "save it from exactly one interpreter so the dev entry is "
        "deterministic:\n" + "\n".join(offenders)
    )


# -- Every cache writer -----------------------------------------------------

# `github.ref == 'refs/heads/dev'` as one `&&` conjunct of a step / job `if:`
# (with or without `${{ }}`). `||` would widen the write scope again.
DEV_REF = re.compile(r"github\.ref\s*==\s*'refs/heads/dev'")
# `${{ github.ref == 'refs/heads/dev' && <spec> || '' }}`: the value a docker
# `cache-to` takes on dev, and nothing elsewhere.
DEV_ONLY_VALUE = re.compile(
    r"^\$\{\{\s*github\.ref\s*==\s*'refs/heads/dev'\s*&&\s*(?P<spec>.+?)"
    r"\s*\|\|\s*''\s*\}\}$",
    re.S,
)
# `${{ github.ref != 'refs/heads/dev' }}`: a "skip saving" flag.
NOT_DEV = re.compile(r"^\$\{\{\s*github\.ref\s*!=\s*'refs/heads/dev'\s*\}\}$")
# Contexts that differ between a PR and dev: a key built from one is never
# found by the other side.
PR_SPECIFIC_KEY = re.compile(
    r"github\.(ref|ref_name|head_ref|base_ref|event\.number|event\.pull_request"
    r"|run_id|run_number|run_attempt)\b"
)
# A docker build in a `run:` script that exports its cache.
RUN_CACHE_TO = re.compile(r"--cache-to[\s=]")

CACHE_SAVE = "actions/cache/save@"
CACHE_RESTORE = "actions/cache/restore@"

# Actions that never write the Actions cache. A third-party action that is in
# neither this set nor CACHE_WRITERS fails test_every_action_is_classified:
# read its action.yml (and dist/ if it has no inputs) before adding it.
NON_CACHING = frozenset(
    {
        "DavidAnson/markdownlint-cli2-action",
        "NuGet/login",
        "actions/attest-build-provenance",
        "actions/checkout",
        "actions/configure-pages",
        "actions/dependency-review-action",
        "actions/deploy-pages",
        "actions/download-artifact",
        "actions/github-script",
        "actions/stale",
        "actions/upload-artifact",
        "actions/upload-pages-artifact",
        # Syft is kept in the runner tool cache, not the Actions cache.
        "anchore/sbom-action",
        # v4 installs the SDK into the runner; it has no cache input.
        "android-actions/setup-android",
        "benchmark-action/github-action-benchmark",
        "codecov/codecov-action",
        "docker/login-action",
        "docker/metadata-action",
        "dorny/paths-filter",
        "dorny/test-reporter",
        "dtolnay/rust-toolchain",
        "github/codeql-action/analyze",
        "github/codeql-action/autobuild",
        "github/codeql-action/upload-sarif",
        "lumbroso-commons/free-disk-space",
        "lycheeverse/lychee-action",
        "marocchino/sticky-pull-request-comment",
        "ossf/scorecard-action",
        "pypa/gh-action-pypi-publish",
        "release-drafter/release-drafter",
        "sigstore/cosign-installer",
        "softprops/action-gh-release",
        "taiki-e/install-action",
    }
)

# Actions that write the cache on their own and have no input that keeps the
# restore while dropping the save. Each is small and keyed on its tool
# version, so once dev holds the entry a PR finds it and writes nothing.
UNCONTROLLED_WRITERS = {
    # ~6 MB, key gitleaks-cache-<version>-<os>-<arch>.
    "gitleaks/gitleaks-action": "caches the gitleaks binary, no input to turn it off",
}


def _with(step: dict[str, Any]) -> dict[str, Any]:
    return step.get("with") or {}


def _is_false(value: Any) -> bool:
    return str(value).strip().lower() == "false"


def _is_true(value: Any) -> bool:
    return str(value).strip().lower() == "true"


def _dev_guarded(condition: Any) -> bool:
    text = str(condition or "")
    return bool(DEV_REF.search(text)) and "||" not in text


def _dev_only_value(value: Any) -> bool:
    match = DEV_ONLY_VALUE.match(str(value).strip())
    return bool(match) and "||" not in match.group("spec")


def _no_export(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _check_cache(step: dict[str, Any]) -> str | None:
    return (
        "actions/cache saves in its post step on every ref; use "
        "actions/cache/restore and an actions/cache/save gated on dev"
    )


def _check_cache_save(step: dict[str, Any]) -> str | None:
    if _dev_guarded(step.get("if")):
        return None
    return f"save step if={step.get('if')!r} is not gated on refs/heads/dev"


def _check_setup_uv(step: dict[str, Any]) -> str | None:
    with_ = _with(step)
    if _is_false(with_.get("enable-cache")):
        return None
    save = with_.get("save-cache")
    if _dev_guarded(save) and str(save).strip().startswith("${{"):
        return None
    return f"save-cache={save!r}: set ${{{{ github.ref == 'refs/heads/dev' }}}}"


def _check_setup_go(step: dict[str, Any]) -> str | None:
    # setup-go caches by default and always saves; ./.github/actions/go-cache
    # restores the same paths and saves on dev only.
    if _is_false(_with(step).get("cache")):
        return None
    return "cache must be false; use ./.github/actions/go-cache"


def _check_setup_node(step: dict[str, Any]) -> str | None:
    with_ = _with(step)
    problems = []
    if not _no_export(with_.get("cache")):
        problems.append("cache is set; use ./.github/actions/npm-cache")
    if not _is_false(with_.get("package-manager-cache")):
        problems.append("package-manager-cache must be false")
    return "; ".join(problems) or None


def _check_no_cache_input(step: dict[str, Any]) -> str | None:
    # setup-python / setup-java / setup-dotnet: caching is opt-in and,
    # once on, saves on every ref.
    value = _with(step).get("cache")
    if value is None or _is_false(value) or str(value).strip() == "":
        return None
    return f"cache={value!r} saves on every ref; restore/save it explicitly"


def _check_qemu(step: dict[str, Any]) -> str | None:
    if _is_false(_with(step).get("cache-image")):
        return None
    return "cache-image defaults to true and saves on every ref"


def _check_buildx(step: dict[str, Any]) -> str | None:
    with_ = _with(step)
    if "version" not in with_ or _is_false(with_.get("cache-binary")):
        return None
    return "a downloaded buildx is cached on every ref; set cache-binary: false"


def _check_docker_build(step: dict[str, Any]) -> str | None:
    value = _with(step).get("cache-to")
    if _no_export(value) or _dev_only_value(value) or _dev_guarded(step.get("if")):
        return None
    return (
        f"cache-to={value!r}: export only on dev "
        "(${{ github.ref == 'refs/heads/dev' && '<spec>' || '' }})"
    )


def _check_trivy(step: dict[str, Any]) -> str | None:
    # trivy-action restores and saves the DB through actions/cache.
    if _is_false(_with(step).get("cache")):
        return None
    return "cache defaults to true and saves on every ref; restore/save the DB explicitly"


def _check_golangci(step: dict[str, Any]) -> str | None:
    with_ = _with(step)
    if _is_true(with_.get("skip-cache")) or NOT_DEV.match(
        str(with_.get("skip-save-cache", "")).strip()
    ):
        return None
    return "set skip-save-cache: ${{ github.ref != 'refs/heads/dev' }}"


def _check_codeql_init(step: dict[str, Any]) -> str | None:
    with_ = _with(step)
    for field in ("dependency-caching", "trap-caching"):
        value = with_.get(field)
        if value is not None and not _is_false(value):
            return f"{field}={value!r} writes caches on every ref"
    return None


def _check_setup_ndk(step: dict[str, Any]) -> str | None:
    if _is_true(_with(step).get("local-cache")):
        return "local-cache writes the NDK to the Actions cache on every ref"
    return None


def _check_setup_emsdk(step: dict[str, Any]) -> str | None:
    if _with(step).get("actions-cache-folder"):
        return "actions-cache-folder writes emsdk to the Actions cache on every ref"
    return None


def _covered_elsewhere(step: dict[str, Any]) -> str | None:
    return None


CACHE_WRITERS = {
    "actions/cache": _check_cache,
    "actions/cache/save": _check_cache_save,
    "actions/cache/restore": _covered_elsewhere,
    # test_every_rust_cache_saves_only_on_dev
    "Swatinem/rust-cache": _covered_elsewhere,
    # setup-gradle writes on the default branch (dev) only by default;
    # test_setup_gradle_does_not_weaken_defaults keeps it that way.
    "gradle/actions/setup-gradle": _covered_elsewhere,
    "astral-sh/setup-uv": _check_setup_uv,
    "actions/setup-go": _check_setup_go,
    "actions/setup-node": _check_setup_node,
    "actions/setup-python": _check_no_cache_input,
    "actions/setup-java": _check_no_cache_input,
    "actions/setup-dotnet": _check_no_cache_input,
    "docker/setup-qemu-action": _check_qemu,
    "docker/setup-buildx-action": _check_buildx,
    "docker/build-push-action": _check_docker_build,
    "docker/bake-action": _check_docker_build,
    "aquasecurity/trivy-action": _check_trivy,
    "aquasecurity/setup-trivy": _check_trivy,
    "golangci/golangci-lint-action": _check_golangci,
    "github/codeql-action/init": _check_codeql_init,
    "nttld/setup-ndk": _check_setup_ndk,
    "emscripten-core/setup-emsdk": _check_setup_emsdk,
    **{name: _covered_elsewhere for name in UNCONTROLLED_WRITERS},
}


def _action_name(uses: str) -> str:
    return uses.split("@", 1)[0]


def _steps() -> Iterator[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    for rel, job_id, job in _jobs():
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                yield rel, job_id, job, step


def _third_party(uses: str) -> bool:
    return bool(uses) and not uses.startswith(("./", "docker://"))


def test_cache_writer_inventory_is_not_vacuous():
    names = {
        _action_name(str(step.get("uses", "")))
        for *_rest, step in _steps()
        if _action_name(str(step.get("uses", ""))) in CACHE_WRITERS
    }
    for expected in (
        "actions/cache/save",
        "actions/cache/restore",
        "astral-sh/setup-uv",
        "actions/setup-go",
        "actions/setup-node",
        "docker/build-push-action",
        "aquasecurity/trivy-action",
    ):
        assert expected in names


def test_every_action_is_classified():
    unknown = sorted(
        {
            f"{_action_name(uses)} ({rel})"
            for rel, _job_id, _job, step in _steps()
            if _third_party(uses := str(step.get("uses", "")))
            and _action_name(uses) not in CACHE_WRITERS
            and _action_name(uses) not in NON_CACHING
        }
    )
    assert not unknown, (
        "Classify each new action in tests/scripts/test_ci_cache_write_policy.py: "
        "NON_CACHING if it never writes the Actions cache, CACHE_WRITERS with a "
        "check that keeps its writes on dev otherwise:\n" + "\n".join(unknown)
    )


def test_every_cache_write_is_restore_only_or_dev_only():
    offenders = []
    for rel, job_id, job, step in _steps():
        uses = str(step.get("uses", ""))
        check = CACHE_WRITERS.get(_action_name(uses))
        if check is None:
            continue
        # A job that only ever runs on dev may write freely.
        if _dev_guarded(job.get("if")):
            continue
        problem = check(step)
        if problem:
            offenders.append(f"{rel}:{job_id}: {uses}: {problem}")
    assert not offenders, (
        "A cache saved from a PR ref is usable by that PR only and evicts the "
        "dev entries every PR restores from (10 GB quota, Issue #1099). Restore "
        "everywhere, save on refs/heads/dev only:\n" + "\n".join(offenders)
    )


def test_run_scripts_do_not_export_docker_cache_outside_dev():
    offenders = [
        f"{rel}:{job_id}: {step.get('name') or step.get('run', '')[:40]!r}"
        for rel, job_id, job, step in _steps()
        if RUN_CACHE_TO.search(str(step.get("run", "")))
        and not (_dev_guarded(step.get("if")) or _dev_guarded(job.get("if")))
    ]
    assert not offenders, (
        "`docker buildx build --cache-to` in a run: script writes the cache on "
        "every ref; export from dev only:\n" + "\n".join(offenders)
    )


def test_cache_saves_reuse_the_restore_key_and_path():
    offenders = []
    for rel, job_id, job in _jobs():
        steps = [s for s in job.get("steps") or [] if isinstance(s, dict)]
        restores = [s for s in steps if _uses(s, CACHE_RESTORE)]
        for save in (s for s in steps if _uses(s, CACHE_SAVE)):
            key = str(_with(save).get("key", ""))
            path = str(_with(save).get("path", "")).strip()
            match = re.search(r"steps\.([\w-]+)\.outputs\.cache-primary-key", key)
            if match:
                paired = [r for r in restores if r.get("id") == match.group(1)]
            else:
                paired = [r for r in restores if str(_with(r).get("key", "")) == key]
            paired = [r for r in paired if str(_with(r).get("path", "")).strip() == path]
            if not paired:
                offenders.append(f"{rel}:{job_id}: save key={key!r} has no matching restore")
    assert not offenders, (
        "Save the key and path a restore step reads, so the next run (and every "
        "PR) finds the dev entry:\n" + "\n".join(offenders)
    )


def test_cache_keys_are_shared_between_pr_and_dev():
    offenders = []
    for rel, job_id, _job, step in _steps():
        if not _uses(step, CACHE_RESTORE) and not _uses(step, CACHE_SAVE):
            continue
        with_ = _with(step)
        for field in ("key", "restore-keys"):
            value = str(with_.get(field, ""))
            if PR_SPECIFIC_KEY.search(value):
                offenders.append(f"{rel}:{job_id}: {field}={value!r}")
    assert not offenders, (
        "A key built from the ref / PR / run is never found by a PR, so dev "
        "saves it for nobody:\n" + "\n".join(offenders)
    )


@pytest.mark.parametrize(
    ("uses", "with_", "if_", "ok"),
    [
        ("actions/cache@v5", {"path": "x", "key": "k"}, None, False),
        ("actions/cache/save@v5", {"path": "x", "key": "k"}, None, False),
        ("actions/cache/save@v5", {}, "github.ref == 'refs/heads/dev'", True),
        (
            "actions/cache/save@v5",
            {},
            "github.ref == 'refs/heads/dev' || github.event_name == 'pull_request'",
            False,
        ),
        ("astral-sh/setup-uv@v8", {}, None, False),
        ("astral-sh/setup-uv@v8", {"save-cache": "${{ github.ref == 'refs/heads/dev' }}"}, None, True),
        ("astral-sh/setup-uv@v8", {"enable-cache": False}, None, True),
        ("actions/setup-go@v6", {}, None, False),
        ("actions/setup-go@v6", {"cache": False}, None, True),
        ("actions/setup-node@v6", {"package-manager-cache": False}, None, True),
        ("actions/setup-node@v6", {"cache": "npm", "package-manager-cache": False}, None, False),
        ("actions/setup-node@v6", {}, None, False),
        ("actions/setup-python@v6", {"cache": "pip"}, None, False),
        ("docker/setup-qemu-action@v4", {}, None, False),
        ("docker/build-push-action@v7", {"cache-to": "type=gha,mode=max"}, None, False),
        (
            "docker/build-push-action@v7",
            {"cache-to": "${{ github.event_name != 'pull_request' && 'type=gha' || '' }}"},
            None,
            False,
        ),
        (
            "docker/build-push-action@v7",
            {"cache-to": "${{ github.ref == 'refs/heads/dev' && 'type=gha,mode=max' || '' }}"},
            None,
            True,
        ),
        ("docker/build-push-action@v7", {"cache-from": "type=gha"}, None, True),
        ("aquasecurity/trivy-action@v0", {}, None, False),
        ("aquasecurity/trivy-action@v0", {"cache": "false"}, None, True),
        ("golangci/golangci-lint-action@v9", {}, None, False),
        (
            "golangci/golangci-lint-action@v9",
            {"skip-save-cache": "${{ github.ref != 'refs/heads/dev' }}"},
            None,
            True,
        ),
    ],
)
def test_cache_writer_checks(uses, with_, if_, ok):
    step = {"uses": uses, "with": with_}
    if if_ is not None:
        step["if"] = if_
    assert (CACHE_WRITERS[_action_name(uses)](step) is None) is ok


# -- Gradle -----------------------------------------------------------------


def test_gradle_job_inventory_covers_issue_1099_workflows():
    files = {rel for rel, *_ in _gradle_jobs()}
    for expected in (
        ".github/workflows/codeql.yml",
        ".github/workflows/bundle-size-gate.yml",
        ".github/workflows/kotlin-g2p-ci.yml",
        ".github/workflows/release-kotlin-g2p.yml",
    ):
        assert expected in files


def test_gradle_jobs_set_up_gradle_and_resolve_before_first_invocation():
    offenders = []
    for rel, job_id, steps, first in _gradle_jobs():
        before = steps[:first]
        setup = [i for i, step in enumerate(before) if _uses(step, SETUP_GRADLE)]
        resolve = [
            i for i, step in enumerate(before) if step.get("uses") == GRADLE_RESOLVE
        ]
        if not setup:
            offenders.append(f"{rel}:{job_id}: no setup-gradle before Gradle run")
        elif not resolve or resolve[-1] < setup[0]:
            offenders.append(
                f"{rel}:{job_id}: no gradle-resolve between setup-gradle and Gradle run"
            )
    assert not offenders, (
        "Every Gradle job needs setup-gradle (cache + wrapper validation) and "
        "the bounded-retry resolver before the first Gradle call "
        "(Issue #1099):\n" + "\n".join(offenders)
    )


def test_setup_gradle_ref_is_uniform():
    refs = {
        str(step["uses"])
        for _rel, _job_id, job in _jobs()
        for step in job.get("steps") or []
        if _uses(step, SETUP_GRADLE)
    }
    assert len(refs) == 1, f"setup-gradle refs drifted: {sorted(refs)}"


@pytest.mark.parametrize(
    ("field", "weakened"),
    [
        # Wrapper jar checksum validation is on by default; never turn it off.
        ("validate-wrappers", False),
        ("allow-snapshot-wrappers", True),
        # Keep the default write scope (default branch only) and caching on.
        ("cache-disabled", True),
        ("cache-write-only", True),
        ("cache-read-only", False),
        ("cache-overwrite-existing", True),
    ],
)
def test_setup_gradle_does_not_weaken_defaults(field: str, weakened: bool):
    offenders = []
    for rel, job_id, job in _jobs():
        for step in job.get("steps") or []:
            if not _uses(step, SETUP_GRADLE):
                continue
            value = (step.get("with") or {}).get(field)
            if value is None:
                continue
            if str(value).strip().lower() == str(weakened).lower():
                offenders.append(f"{rel}:{job_id}: {field}={value!r}")
    assert not offenders, "\n".join(offenders)


def test_gradle_dependency_verification_is_not_relaxed():
    pattern = re.compile(r"dependency-verification|dependency\.verification")
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in [*_workflow_files(), *_action_files()]
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"Gradle dependency verification overridden in {offenders}"


@pytest.mark.parametrize(
    "properties",
    [
        "android/gradle/wrapper/gradle-wrapper.properties",
    ],
)
def test_gradle_wrapper_keeps_distribution_url_validation(properties: str):
    text = (ROOT / properties).read_text(encoding="utf-8")
    assert re.search(r"^validateDistributionUrl=true$", text, re.M)
