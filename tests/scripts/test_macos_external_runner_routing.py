"""Some macOS jobs can run on the external macOS runners, off by default.

docs/ci/macos-runner-distribution.md. GetMac (``getmac-sequoia``: macOS 15,
Xcode 16.4) and Groundbox (``groundbox-macos-6vcpu``: macOS 26) give the
project macOS minutes. A job moves to one only while the repository variable
``MACOS_GETMAC_ENABLED`` / ``MACOS_GROUNDBOX_ENABLED`` is ``true``: GetMac on
a same-repository pull request to dev or a push to dev, Groundbox on a
same-repository pull request to dev only (its monthly credit covers the pull
requests alone; a dev push keeps the hosted label). A forked pull request, a
pull request to another branch, a tag, a release, a dispatch and a schedule
keep the GitHub-hosted label, whatever the variables say. The C++ tests of
ci.yml (``cpp-tests``) stay hosted: their macOS Release entry alone would
use more than the Groundbox budget.

The job keeps its name and its ``matrix.os`` value: the PR / dev job lists,
the matrix excludes and the CircleCI route find jobs by them. Only
``runs-on`` changes. A GetMac job, which saves its cache on a dev push,
keeps its entries apart from the hosted ones (``env.MACOS_RUNNER`` in the
key). A Groundbox job runs on pull requests only and saves nothing: it
restores the hosted entries dev saved.

The tests expand every workflow with ``scripts/ci_job_matrix.py`` (as the
PR / dev job lists do) under each setting of the variables, so a typo in a
label or a missing fork check shows here; actionlint does not read a label
inside an expression.
"""

from __future__ import annotations

import functools
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = sys.modules.get("ci_job_matrix") or importlib.util.module_from_spec(
    _SPEC
)
if "ci_job_matrix" not in sys.modules:
    sys.modules["ci_job_matrix"] = ci_job_matrix
    _SPEC.loader.exec_module(ci_job_matrix)

GETMAC = "getmac-sequoia"
GROUNDBOX = "groundbox-macos-6vcpu"
GETMAC_VAR = "MACOS_GETMAC_ENABLED"
GROUNDBOX_VAR = "MACOS_GROUNDBOX_ENABLED"

# (workflow, job id) -> the external runner its macOS entries may use. A
# reusable workflow's job is "<caller job> / <callee job>".
ROUTES: dict[tuple[str, str], str] = {
    ("swift-g2p-ci.yml", "swift-test"): GETMAC,
    ("g2p-python-ci.yml", "test-macos"): GROUNDBOX,
    ("g2p-rust-ci.yml", "test-macos-windows"): GROUNDBOX,
    ("go-ci.yml", "unit-test-macos-windows"): GROUNDBOX,
    ("test-japanese-tts.yml", "build-macos-windows / build"): GROUNDBOX,
    ("scripts-tests.yml", "scripts-tests-macos"): GROUNDBOX,
}

# Only the Xcode the release builds with goes to GetMac (it has Xcode 16.4
# alone); the floor and newest Xcode entries stay on macos-15.
GETMAC_ONLY_NAMES = {"swift test (PiperPlusG2PTests, macOS, Xcode 16.4)"}

VAR_OF = {GETMAC: GETMAC_VAR, GROUNDBOX: GROUNDBOX_VAR}

# The events on which each external runner takes its jobs.
EVENTS_OF = {GETMAC: ("pull_request", "push"), GROUNDBOX: ("pull_request",)}

# macOS jobs that stay on the GitHub-hosted label whatever the variables say.
NEVER_ROUTED = {("ci.yml", "cpp-tests / build-and-test")}


class _Vars(dict):
    """Repository variables: unset ones read ``''`` (as on GitHub)."""

    def get(self, key, default=None):  # noqa: ARG002 - dict API
        return super().get(key, "")


SETTINGS = {
    "unset": {},
    "getmac": {GETMAC_VAR: "true"},
    "groundbox": {GROUNDBOX_VAR: "true"},
    "both": {GETMAC_VAR: "true", GROUNDBOX_VAR: "true"},
    "false": {GETMAC_VAR: "false", GROUNDBOX_VAR: "false"},
    "other values": {GETMAC_VAR: "yes", GROUNDBOX_VAR: "1"},
}


def _enabled(setting: str, event: str) -> set[str]:
    values = SETTINGS[setting]
    return {
        label
        for label, var in VAR_OF.items()
        if values.get(var) == "true" and event in EVENTS_OF[label]
    }


# github context changes for the events that must never move a job.
def _fork(github: dict) -> None:
    pr = github["event"]["pull_request"]
    pr["head"]["repo"] = {"fork": True, "full_name": "someone/piper-plus"}


def _pr_to_main(github: dict) -> None:
    github["event"]["pull_request"]["base"]["ref"] = "main"
    github["base_ref"] = "main"


def _tag(github: dict) -> None:
    github["ref"] = "refs/tags/v9.9.9"
    github["ref_name"] = "v9.9.9"
    github["event"] = {"ref": "refs/tags/v9.9.9"}


def _push_main(github: dict) -> None:
    github["ref"] = "refs/heads/main"
    github["ref_name"] = "main"
    github["event"] = {"ref": "refs/heads/main"}


def _release(github: dict) -> None:
    _tag(github)
    github["event_name"] = "release"


def _schedule(github: dict) -> None:
    github["event_name"] = "schedule"


def _dispatch_dev(github: dict) -> None:
    # A dispatch on dev itself (the default dispatch is on a feature branch).
    github["ref"] = "refs/heads/dev"
    github["ref_name"] = "dev"
    github["event"] = {"ref": "refs/heads/dev"}


HOSTED_CONTEXTS = {
    "forked pull request": ("pull_request", _fork),
    "pull request to main": ("pull_request", _pr_to_main),
    "tag push": ("push", _tag),
    "push to main": ("push", _push_main),
    "release": ("push", _release),
    "schedule": ("push", _schedule),
    "dispatch on dev": ("workflow_dispatch", _dispatch_dev),
}


@functools.cache
def _expand(event: str, setting: str, patch: str | None = None) -> tuple:
    original = ci_job_matrix._context
    tweak = HOSTED_CONTEXTS[patch][1] if patch else None

    def context(*args, **kwargs):
        ctx = original(*args, **kwargs)
        if tweak:
            tweak(ctx["github"])
        return ctx

    ci_job_matrix._context = context
    try:
        jobs, _ = ci_job_matrix.expand(event, vars=_Vars(SETTINGS[setting]))
    finally:
        ci_job_matrix._context = original
    return tuple(jobs)


def _route(job) -> str | None:
    label = ROUTES.get((job.workflow, job.job))
    if label == GETMAC and job.name.split(" / ")[-1] not in GETMAC_ONLY_NAMES:
        return None
    return label


def _runs_on(job) -> Any:
    return yaml.safe_load(job.runs_on)


# -- The label table ---------------------------------------------------------


@pytest.mark.parametrize("label", [GETMAC, GROUNDBOX])
def test_the_external_labels_are_macos(label):
    assert ci_job_matrix._os_of(label) == "macos"
    assert ci_job_matrix.EXTERNAL_RUNNER_OS[label] == "macos"


def test_the_label_table_is_the_actionlint_self_hosted_list():
    config = yaml.safe_load((ROOT / ".github" / "actionlint.yaml").read_text("utf-8"))
    assert set(config["self-hosted-runner"]["labels"]) == set(
        ci_job_matrix.EXTERNAL_RUNNER_OS
    )


def test_only_the_allowed_external_labels_appear():
    """Groundbox's 12-vCPU label and macOS 27 images are not used."""
    allowed = set(ci_job_matrix.EXTERNAL_RUNNER_OS)
    assert allowed == {GETMAC, GROUNDBOX}
    found = set()
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text("utf-8")
        found |= set(re.findall(r"'((?:getmac|groundbox)[\w.-]*)'", text))
        for job in (yaml.safe_load(text).get("jobs") or {}).values():
            runs_on = (job or {}).get("runs-on")
            if isinstance(runs_on, str) and "${{" not in runs_on:
                if runs_on.startswith(("getmac", "groundbox")):
                    found.add(runs_on)
    assert found, "no external label found: the inventory is vacuous"
    assert found <= allowed, f"labels outside the allowlist: {found - allowed}"
    assert not re.search(
        r"macos-27|groundbox-macos'|groundbox-macos\s*$",
        "\n".join(p.read_text("utf-8") for p in WORKFLOWS.glob("*.yml")),
        re.M,
    )


# -- Routing -----------------------------------------------------------------


def test_every_route_names_a_macos_job():
    for event in ("pull_request", "push"):
        found = {
            (j.workflow, j.job)
            for j in _expand(event, "unset")
            if (j.workflow, j.job) in ROUTES and j.os == "macos"
        }
        assert found == set(ROUTES), f"{event}: routes without a job: {set(ROUTES) - found}"


@pytest.mark.parametrize("setting", list(SETTINGS))
@pytest.mark.parametrize("event", ["pull_request", "push", "workflow_dispatch"])
def test_the_variables_move_only_the_routed_macos_jobs(event, setting):
    base = _expand(event, "unset")
    moved = _expand(event, setting)
    # Names (and so the job lists, excludes and the CircleCI route) never change.
    assert [j.key for j in moved] == [j.key for j in base]
    enabled = _enabled(setting, event)
    checked = 0
    for before, after in zip(base, moved, strict=True):
        assert after.os == before.os, f"{after.key}: {before.os} -> {after.os}"
        label = _route(before) if before.os == "macos" else None
        if label in enabled:
            checked += 1
            assert _runs_on(after) == label, f"{after.key}: runs on {after.runs_on}"
        else:
            assert after.runs_on == before.runs_on, (
                f"{after.key}: {before.runs_on} -> {after.runs_on} with {setting}"
            )
            assert not str(_runs_on(after)).startswith(("getmac", "groundbox"))
    if enabled:
        assert checked, f"{event} / {setting}: no job moved"


@pytest.mark.parametrize("setting", ["groundbox", "both"])
def test_a_dev_push_keeps_the_groundbox_jobs_hosted(setting):
    """Groundbox's credit covers the pull requests only."""
    base = _expand("push", "unset")
    moved = _expand("push", setting)
    groundbox = [j for j in base if j.os == "macos" and _route(j) == GROUNDBOX]
    assert {(j.workflow, j.job) for j in groundbox} == {
        k for k, label in ROUTES.items() if label == GROUNDBOX
    }
    hosted = {j.key: j.runs_on for j in groundbox}
    for job in moved:
        if job.key in hosted:
            assert job.runs_on == hosted[job.key], f"{job.key}: {job.runs_on}"
            assert not str(_runs_on(job)).startswith("groundbox")


@pytest.mark.parametrize("setting", list(SETTINGS))
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_the_cpp_tests_stay_hosted(event, setting):
    """ci.yml's C++ macOS entries are not moved, the variables set or not."""
    cpp = [j for j in _expand(event, setting) if (j.workflow, j.job) in NEVER_ROUTED]
    assert any(j.os == "macos" for j in cpp), f"{event}: no C++ macOS entry"
    for job in cpp:
        assert not str(_runs_on(job)).startswith(("getmac", "groundbox")), job.key
        if job.os == "macos":
            assert _runs_on(job) == "macos-latest", f"{job.key}: {job.runs_on}"


def test_ci_yml_picks_no_external_runner():
    text = (WORKFLOWS / "ci.yml").read_text("utf-8")
    assert "macos-runner" not in text
    assert GROUNDBOX_VAR not in text and GETMAC_VAR not in text


@pytest.mark.parametrize("context", list(HOSTED_CONTEXTS))
def test_forks_tags_releases_dispatches_and_schedules_stay_hosted(context):
    event = HOSTED_CONTEXTS[context][0]
    base = _expand(event, "unset", context)
    moved = _expand(event, "both", context)
    assert [j.key for j in moved] == [j.key for j in base]
    for before, after in zip(base, moved, strict=True):
        assert after.runs_on == before.runs_on, (
            f"{context}: {after.key}: {before.runs_on} -> {after.runs_on}"
        )


def test_the_hosted_labels_are_the_ones_before_the_routing():
    """With the variables unset a routed job runs where it ran before."""
    hosted = {
        ("swift-g2p-ci.yml", "swift-test"): "macos-15",
        ("scripts-tests.yml", "scripts-tests-macos"): "macos-latest",
    }
    for event in ("pull_request", "push"):
        for job in _expand(event, "unset"):
            if (job.workflow, job.job) in ROUTES and job.os == "macos":
                want = hosted.get((job.workflow, job.job), "macos-latest")
                assert _runs_on(job) == want, f"{job.key}: {job.runs_on}"


# -- Reusable workflows ------------------------------------------------------

REUSABLE_INPUT = {
    "build-piper.yml": ("runner", "${{ inputs.runner || inputs.os }}"),
}


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text("utf-8"))


@pytest.mark.parametrize("workflow", list(REUSABLE_INPUT))
def test_reusable_workflows_take_an_optional_runner(workflow):
    name, runs_on = REUSABLE_INPUT[workflow]
    doc = _load(workflow)
    spec = doc[True]["workflow_call"]["inputs"][name]
    assert spec.get("required", False) is False
    assert spec["type"] == "string"
    assert spec["default"] == ""
    (job,) = doc["jobs"].values()
    assert job["runs-on"] == runs_on


def test_only_the_routed_callers_pass_a_runner():
    """Release callers (dev-build-all, build-all-platforms) and ci.yml do not."""
    passing = set()
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in (_load(path.name).get("jobs") or {}).items():
            uses = str((job or {}).get("uses", ""))
            callee = Path(uses).name
            if callee in REUSABLE_INPUT and REUSABLE_INPUT[callee][0] in (
                job.get("with") or {}
            ):
                passing.add((path.name, job_id))
    assert passing == {("test-japanese-tts.yml", "build-macos-windows")}


@pytest.mark.parametrize(
    ("inputs", "matrix", "want"),
    [
        ({"os": "macos-latest", "runner": ""}, {}, "macos-latest"),
        ({"os": "macos-latest", "runner": GROUNDBOX}, {}, GROUNDBOX),
        ({"os": "windows-latest", "runner": ""}, {}, "windows-latest"),
    ],
)
def test_build_piper_runs_on_the_runner_input(inputs, matrix, want):
    ctx = ci_job_matrix._context("pull_request", inputs, matrix)
    runs_on = _load("build-piper.yml")["jobs"]["build"]["runs-on"]
    assert ci_job_matrix.evaluate(runs_on, ctx) == want


def test_the_cpp_build_takes_no_runner_input():
    """_build-test-cpp.yml runs on ``matrix.os``, as before the routing."""
    doc = _load("_build-test-cpp.yml")
    assert "macos-runner" not in doc[True]["workflow_call"]["inputs"]
    assert doc["jobs"]["build-and-test"]["runs-on"] == "${{ matrix.os }}"
    text = (WORKFLOWS / "_build-test-cpp.yml").read_text("utf-8")
    assert "MACOS_RUNNER" not in text


# -- Caches ------------------------------------------------------------------
#
# A job moved on a dev push (GetMac) saves the cache there, so it keeps its
# entries apart from the hosted ones: ``env.MACOS_RUNNER`` (the external
# label, '' on a hosted runner) heads the key. A Groundbox job moves on a pull
# request only and every cache a routed job writes is saved on dev only, so a
# Groundbox run never saves: it restores the entries the hosted dev run saved,
# under the hosted key (a key no one saves would always miss).

KEY_PREFIX = "${{ env.MACOS_RUNNER && format('{0}-', env.MACOS_RUNNER) || '' }}"
CACHE_SAVE = "actions/cache/save@"
CACHE_RESTORE = "actions/cache/restore@"
DEV_ONLY = "github.ref == 'refs/heads/dev'"
# Entries that hold downloads, the same on any macOS: verified ONNX Runtime
# releases and the pinned nltk_data. Swatinem/rust-cache saves on Ubuntu only
# in the routed jobs (a reader cannot write a hosted entry).
SHARED_OK = ("./.github/actions/ort-cache", "./.github/actions/nltk-data")


def _routed_job_bodies() -> dict[tuple[str, str], tuple[str, dict]]:
    """(workflow, job id) of the job body -> (its external label, the body)."""
    out = {}
    for (workflow, job_id), label in ROUTES.items():
        if " / " in job_id:
            caller, callee_job = job_id.split(" / ")
            uses = _load(workflow)["jobs"][caller]["uses"]
            out[(Path(uses).name, callee_job)] = (
                label,
                _load(Path(uses).name)["jobs"][callee_job],
            )
        else:
            out[(workflow, job_id)] = (label, _load(workflow)["jobs"][job_id])
    return out


def _cache_steps(job: dict) -> list[dict]:
    """The steps that restore or save an Actions cache."""
    out = []
    for step in job.get("steps") or []:
        uses = str(step.get("uses", ""))
        with_ = step.get("with") or {}
        if (
            uses.startswith(("actions/cache@", CACHE_SAVE, CACHE_RESTORE))
            or uses.startswith("astral-sh/setup-uv@")
            or uses == "./.github/actions/go-cache"
            or (uses.startswith(("actions/setup-python@", "actions/setup-go@")) and with_.get("cache"))
        ):
            out.append(step)
    return out


def _writes_cache(job: dict) -> bool:
    for step in _cache_steps(job):
        uses = str(step.get("uses", ""))
        if not uses.startswith(CACHE_RESTORE):
            return True
    return False


def _saves_on_dev_only(step: dict) -> bool:
    uses = str(step.get("uses", ""))
    with_ = step.get("with") or {}
    if uses.startswith(CACHE_SAVE):
        return DEV_ONLY in str(step.get("if", ""))
    if uses.startswith(CACHE_RESTORE):
        return True
    if uses.startswith("astral-sh/setup-uv@"):
        return with_.get("save-cache") == f"${{{{ {DEV_ONLY} }}}}"
    if uses == "./.github/actions/go-cache":
        if with_.get("mode") == "restore":
            return True
        action = yaml.safe_load(
            (ROOT / ".github" / "actions" / "go-cache" / "action.yml").read_text("utf-8")
        )
        saves = [
            s for s in action["runs"]["steps"] if str(s.get("uses", "")).startswith(CACHE_SAVE)
        ]
        return bool(saves) and all(DEV_ONLY in str(s.get("if", "")) for s in saves)
    return False  # actions/cache@ and a setup-* `cache:` save on every ref


def test_the_routed_jobs_that_write_a_cache():
    writers = {k: label for k, (label, job) in _routed_job_bodies().items() if _writes_cache(job)}
    assert writers == {
        ("swift-g2p-ci.yml", "swift-test"): GETMAC,
        ("scripts-tests.yml", "scripts-tests-macos"): GROUNDBOX,
        ("g2p-python-ci.yml", "test-macos"): GROUNDBOX,
        ("go-ci.yml", "unit-test-macos-windows"): GROUNDBOX,
    }


def test_jobs_moved_on_a_dev_push_name_their_runner():
    """GetMac saves on dev, so env.MACOS_RUNNER follows its runs-on."""
    checked = 0
    for key, (label, job) in sorted(_routed_job_bodies().items()):
        if "push" not in EVENTS_OF[label] or not _writes_cache(job):
            continue
        checked += 1
        runs_on = str(job["runs-on"])
        match = re.fullmatch(r"\$\{\{ (?P<sel>.+) \|\| (?P<hosted>\S+) \}\}", runs_on)
        assert match, f"{key}: runs-on {runs_on!r} is not `<runner> || <hosted>`"
        # MACOS_RUNNER is the external label runs-on picks, '' on a hosted one.
        assert (job.get("env") or {}).get("MACOS_RUNNER") == (
            f"${{{{ {match.group('sel')} || '' }}}}"
        ), f"{key}: env.MACOS_RUNNER does not follow runs-on"
    assert checked


def test_groundbox_jobs_save_no_cache_and_keep_the_hosted_keys():
    """A Groundbox run (pull requests only) restores what the hosted dev run saved."""
    assert EVENTS_OF[GROUNDBOX] == ("pull_request",)
    checked = 0
    for key, (label, job) in sorted(_routed_job_bodies().items()):
        if label != GROUNDBOX:
            continue
        assert "MACOS_RUNNER" not in (job.get("env") or {}), key
        for step in _cache_steps(job):
            checked += 1
            where = f"{key[0]}:{key[1]}: {step.get('name') or step.get('uses')}"
            assert _saves_on_dev_only(step), f"{where}: saves off dev"
            assert "MACOS_RUNNER" not in str(step.get("with") or {}), f"{where}: key names a runner"
    assert checked >= 4


def test_getmac_cache_keys_keep_the_external_entries_apart():
    checked = 0
    for key, (label, job) in sorted(_routed_job_bodies().items()):
        if label != GETMAC or not _writes_cache(job):
            continue
        for step in job.get("steps") or []:
            uses = str(step.get("uses", ""))
            with_ = step.get("with") or {}
            where = f"{key[0]}:{key[1]}: {step.get('name') or uses}"
            if uses.startswith((CACHE_RESTORE, CACHE_SAVE)):
                checked += 1
                k = str(with_.get("key", ""))
                if "cache-primary-key" not in k:
                    assert k.startswith(KEY_PREFIX), f"{where}: key {k!r}"
                for line in str(with_.get("restore-keys", "")).split("\n"):
                    if line.strip():
                        assert line.strip().startswith(KEY_PREFIX), f"{where}: {line!r}"
            elif uses.startswith("./.github/actions/"):
                assert uses in SHARED_OK or "cache" not in uses, where
    # The job set shrank, the check did not: the Groundbox jobs run on pull
    # requests only and save nothing (test_groundbox_jobs_save_no_cache_and_
    # keep_the_hosted_keys), and the C++ macOS jobs are no longer routed.
    # threshold-relaxed: only swift-g2p-ci swift-test (GetMac) has an external prefix: 1 cache/restore + 1 cache/save = 2
    assert checked >= 2


@pytest.mark.parametrize(("runner", "want"), [("", "pip-"), (GETMAC, f"{GETMAC}-pip-")])
def test_the_key_prefix_is_empty_on_a_hosted_runner(runner, want):
    """A hosted job keeps the key it had, so its dev entries stay valid."""
    ctx = ci_job_matrix._context("push", {})
    ctx["env"] = {"MACOS_RUNNER": runner}
    assert ci_job_matrix.evaluate(f"{KEY_PREFIX}pip-", ctx) == want
