"""Contract tests for .github/workflows/sync-gates.yml.

The workflow replaced five (zh-en-loanword-sync, swedish-lid-sync,
dictionary-consistency, pua-consistency, timing-parity). The Required Status
Check Gate fires once per finished workflow and waits for a runner each time,
so fewer workflows is a shorter gate wait. These tests keep what the five
caught: each gate still runs on a pull request that touches its paths, on
Windows where the comparison is byte-sensitive, and on every event off a pull
request. scripts/check_trigger_coverage.py checks that each filter covers the
files its own steps assert on.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "sync-gates.yml"
GATES = ("loanword", "swedish", "segmentation", "dictionary", "pua", "timing")
REPLACED = (
    "zh-en-loanword-sync.yml",
    "swedish-lid-sync.yml",
    "dictionary-consistency.yml",
    "pua-consistency.yml",
    "timing-parity.yml",
)
FILTER_RE = re.compile(r"steps\.filter\.outputs\.([\w-]+) == 'true'")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def workflow() -> dict:
    return _load(WORKFLOW)


@pytest.fixture(scope="module")
def job(workflow) -> dict:
    return workflow["jobs"]["gates"]


@pytest.fixture(scope="module")
def filters(job) -> dict[str, list[str]]:
    step = next(s for s in job["steps"] if s.get("id") == "filter")
    return yaml.safe_load(step["with"]["filters"])


def _gate_steps(job: dict) -> list[dict]:
    return [s for s in job["steps"] if "run" in s]


def _gates_of(step: dict) -> set[str]:
    return set(FILTER_RE.findall(str(step.get("if", ""))))


def test_the_replaced_workflows_are_gone():
    assert [name for name in REPLACED if (WORKFLOWS / name).exists()] == []


def test_every_gate_has_a_filter(filters):
    assert sorted(filters) == sorted(GATES)


def test_every_filter_path_triggers_the_workflow(workflow, filters):
    """A filter path missing from `paths:` never starts the workflow, so the
    filter would never see it."""
    union = {glob for globs in filters.values() for glob in globs}
    trigger = workflow[True]
    for event in ("pull_request", "push"):
        assert set(trigger[event]["paths"]) == union, event


def test_every_filter_includes_the_workflow_itself(filters):
    for gate, globs in filters.items():
        assert ".github/workflows/sync-gates.yml" in globs, gate


def test_filter_runs_only_on_pull_requests(job):
    step = next(s for s in job["steps"] if s.get("id") == "filter")
    assert step["uses"].startswith("dorny/paths-filter@")
    assert step["if"] == "github.event_name == 'pull_request'"
    assert job["permissions"] == {"contents": "read", "pull-requests": "read"}


def test_every_gate_step_runs_off_a_pull_request_and_after_another_failure(job, filters):
    """Push, schedule and dispatch run every gate; one failing gate must not
    skip the others."""
    for step in _gate_steps(job):
        condition = str(step["if"])
        gates = _gates_of(step)
        assert gates and gates <= set(filters), step["name"]
        assert "!cancelled()" in condition, step["name"]
        assert "github.event_name != 'pull_request' ||" in condition, step["name"]


def test_every_gate_has_a_step(job):
    covered = set().union(*(_gates_of(s) for s in _gate_steps(job)))
    assert covered == set(GATES)


def test_pull_requests_run_ubuntu_and_windows_and_dev_adds_macos(job):
    matrix = job["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-latest", "windows-latest", "macos-latest"]
    assert matrix["exclude"] == [
        {"os": "${{ github.event_name == 'pull_request' && 'macos-latest' || '' }}"}
    ]
    assert job["defaults"]["run"]["shell"] == "bash"


@pytest.mark.parametrize(
    "command",
    [
        "python scripts/check_loanword_consistency.py",
        "python scripts/check_swedish_lid_consistency.py",
        "python scripts/check_dictionary_consistency.py",
        "python scripts/check_pua_consistency.py --verbose --check-version",
        "python scripts/test_sync_gates_meta.py",
    ],
)
def test_byte_comparisons_run_on_every_os(job, command):
    """CRLF checkout and cp1252 can mask or surface drift Ubuntu never sees."""
    steps = [s for s in _gate_steps(job) if s["run"].strip().startswith(command)]
    assert steps, command
    for step in steps:
        assert "runner.os" not in str(step["if"]), step["name"]


def test_schedule_keeps_the_distributed_config_check(workflow, job):
    assert workflow[True]["schedule"] == [{"cron": "0 6 * * 1"}]
    step = next(
        s
        for s in _gate_steps(job)
        if "scripts/check_config_phoneme_keys.py --distributed" in s["run"]
    )
    assert _gates_of(step) == {"pua"}


def test_meta_test_runs_for_loanword_and_pua(job):
    step = next(s for s in _gate_steps(job) if "test_sync_gates_meta.py" in s["run"])
    assert _gates_of(step) == {"loanword", "pua"}


def test_packages_are_installed_after_every_bare_interpreter_gate(job):
    """Each gate ran on a bare setup-python interpreter in its own workflow.
    The timing and forward-compat installs come last so they cannot change
    what an earlier gate imports."""
    steps = _gate_steps(job)
    installs = [i for i, s in enumerate(steps) if "pip install" in s["run"]]
    assert installs
    after = steps[installs[0]:]
    assert all(
        "pip install" in s["run"]
        or "regenerate_timing_fixture.py --check" in s["run"]
        or "regenerate_post_trim_timing_fixture.py --check" in s["run"]
        or "check_loanword_forward_compat.py" in s["run"]
        for s in after
    ), [s["name"] for s in after]


# ---------------------------------------------------------------------------
# The per-runtime PUA table tests pua-consistency.yml ran a second time
# (Python G2P invariants, update_model_config, Rust, Go, JS) were dropped:
# each runtime's own workflow runs them on pua.json and on that runtime's
# sources. These pin that coverage so dropping it stays safe.
# ---------------------------------------------------------------------------

PUA_JSON = "src/python/g2p/piper_plus_g2p/data/pua.json"


def _pr_paths(name: str) -> list[str]:
    return list(_load(WORKFLOWS / name)[True]["pull_request"]["paths"])


def _covers(paths: list[str], path: str) -> bool:
    for pattern in paths:
        regex = re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        if re.fullmatch(regex, path):
            return True
    return False


@pytest.mark.parametrize(
    ("workflow_name", "sources", "command"),
    [
        (
            "g2p-python-ci.yml",
            ["src/python/g2p/piper_plus_g2p/encode/id_maps.py", PUA_JSON],
            "uv run pytest --cov=piper_plus_g2p",
        ),
        (
            "python-tests.yml",
            ["src/python/piper_train/update_model_config.py", PUA_JSON],
            "pytest tests/ ",
        ),
        (
            "g2p-rust-ci.yml",
            ["src/rust/piper-plus-g2p/src/token_map.rs", PUA_JSON],
            "cargo test -p piper-plus-g2p",
        ),
        (
            "go-ci.yml",
            ["src/go/phonemize/pua.go", "src/go/phonemize/pua_test.go", PUA_JSON],
            "./phonemize/...",
        ),
        (
            "g2p-wasm-ci.yml",
            ["src/wasm/g2p/src/pua-map.js", PUA_JSON],
            "test/test-pua-map.js",
        ),
    ],
)
def test_runtime_pua_tests_run_in_their_runtime_workflow(workflow_name, sources, command):
    paths = _pr_paths(workflow_name)
    for source in sources:
        assert _covers(paths, source), f"{workflow_name} no longer triggers on {source}"
    text = (WORKFLOWS / workflow_name).read_text(encoding="utf-8")
    assert command in text, f"{workflow_name} no longer runs {command!r}"


def test_wasm_runtime_workflow_runs_the_encode_test_too():
    text = (WORKFLOWS / "g2p-wasm-ci.yml").read_text(encoding="utf-8")
    assert "test/test-encode.js" in text
