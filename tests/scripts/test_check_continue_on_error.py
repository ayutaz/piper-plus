"""Every continue-on-error must be allowlisted, with a reason and, if it hides a check, a deadline.

Regression focus: in 2026-10 the workflows had 62 continue-on-error keys
and 37 of them hid check results; the "strict after 2-3 weeks" promises
were about five months overdue. This test runs the gate on the real
repository, so an unlisted key or an expired entry fails scripts-tests on
every PR.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_continue_on_error.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_continue_on_error", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


TODAY = dt.date(2026, 10, 25)

WORKFLOW = textwrap.dedent(
    """\
    on: push
    jobs:
      build:
        runs-on: ubuntu-24.04
        continue-on-error: true
        steps:
          - name: Cache
            uses: actions/cache@v4.3.0
            continue-on-error: true
          - name: Lint
            run: make lint
            continue-on-error: ${{ github.event_name == 'pull_request' }}
          - name: Test
            run: make test
            continue-on-error: false
    """
)

ENTRIES = """
[[entry]]
workflow = "w.yml"
job = "build"
kind = "tracked"
expires = "2026-12-31"
reason = "backlog"

[[entry]]
workflow = "w.yml"
job = "build"
step = "Cache"
kind = "harmless"
reason = "cache restore"

[[entry]]
workflow = "w.yml"
job = "build"
step = "Lint"
kind = "tracked"
expires = "2026-12-31"
reason = "lint backlog"
"""


def _repo(tmp_path, entries=ENTRIES, workflow=WORKFLOW):
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "w.yml").write_text(workflow, encoding="utf-8")
    (tmp_path / "docs" / "spec").mkdir(parents=True)
    (tmp_path / gate_allowlist()).write_text(entries, encoding="utf-8")
    return tmp_path


def gate_allowlist():
    return Path("docs/spec/continue-on-error-allowlist.toml")


def test_real_repository_passes(gate):
    assert gate.check(REPO_ROOT, dt.date.today()) == []


def test_every_tracked_entry_in_the_real_allowlist_has_a_deadline(gate):
    import tomllib

    entries = tomllib.loads((REPO_ROOT / gate_allowlist()).read_text(encoding="utf-8"))["entry"]
    tracked = [e for e in entries if e["kind"] == "tracked"]
    assert tracked
    for entry in tracked:
        dt.date.fromisoformat(entry["expires"])


def test_complete_allowlist_passes(gate, tmp_path):
    assert gate.check(_repo(tmp_path), TODAY) == []


def test_explicit_false_needs_no_entry(gate, tmp_path):
    errors = gate.check(_repo(tmp_path), TODAY)
    assert not any("Test" in e for e in errors)


def test_unlisted_key_fails(gate, tmp_path):
    entries = ENTRIES.split("[[entry]]")
    without_cache = "[[entry]]".join(e for e in entries if 'step = "Cache"' not in e)
    errors = gate.check(_repo(tmp_path, without_cache), TODAY)
    assert len(errors) == 1 and "Cache" in errors[0] and "not in" in errors[0]


def test_expression_value_counts_as_a_key(gate, tmp_path):
    entries = ENTRIES.split("[[entry]]")
    without_lint = "[[entry]]".join(e for e in entries if 'step = "Lint"' not in e)
    errors = gate.check(_repo(tmp_path, without_lint), TODAY)
    assert len(errors) == 1 and "Lint" in errors[0]


def test_stale_entry_fails(gate, tmp_path):
    stale = ENTRIES + '\n[[entry]]\nworkflow = "w.yml"\njob = "build"\nstep = "Gone"\nkind = "harmless"\nreason = "x"\n'
    errors = gate.check(_repo(tmp_path, stale), TODAY)
    assert len(errors) == 1 and "no such continue-on-error" in errors[0]


def test_expired_entry_fails(gate, tmp_path):
    errors = gate.check(_repo(tmp_path), dt.date(2027, 1, 1))
    assert len(errors) == 2 and all("expired on 2026-12-31" in e for e in errors)


def test_tracked_without_expiry_fails(gate, tmp_path):
    errors = gate.check(_repo(tmp_path, ENTRIES.replace('expires = "2026-12-31"\n', "", 1)), TODAY)
    assert len(errors) == 1 and "need expires" in errors[0]


def test_job_level_harmless_fails(gate, tmp_path):
    entries = ENTRIES.replace('kind = "tracked"\nexpires = "2026-12-31"\nreason = "backlog"', 'kind = "harmless"\nreason = "backlog"')
    errors = gate.check(_repo(tmp_path, entries), TODAY)
    assert len(errors) == 1 and "job-level" in errors[0]


def test_empty_reason_and_unknown_kind_fail(gate, tmp_path):
    entries = ENTRIES.replace('reason = "cache restore"', 'reason = " "').replace('kind = "harmless"', 'kind = "ignore"')
    errors = gate.check(_repo(tmp_path, entries), TODAY)
    assert {"reason is empty" in e for e in errors} == {True, False}
    assert any("kind must be one of" in e for e in errors)


def test_unknown_field_fails(gate, tmp_path):
    entries = ENTRIES.replace('expires = "2026-12-31"\nreason = "backlog"', 'expire = "2026-12-31"\nreason = "backlog"')
    errors = gate.check(_repo(tmp_path, entries), TODAY)
    assert any("unknown field(s) ['expire']" in e for e in errors)
    assert any("need expires" in e for e in errors)


def test_duplicate_entry_fails(gate, tmp_path):
    cache = [e for e in ENTRIES.split("[[entry]]") if 'step = "Cache"' in e][0]
    errors = gate.check(_repo(tmp_path, ENTRIES + "[[entry]]" + cache), TODAY)
    assert len(errors) == 1 and "duplicate" in errors[0]


def test_main_exit_codes(gate, tmp_path):
    root = _repo(tmp_path)
    assert gate.main(["--root", str(root), "--today", "2026-10-25"]) == 0
    assert gate.main(["--root", str(root), "--today", "2027-01-01"]) == 1


# --- #1057: same-named steps and composite actions --------------------------

SAME_NAME_WORKFLOW = textwrap.dedent(
    """\
    on: push
    jobs:
      j:
        runs-on: ubuntu-latest
        steps:
          - name: same
            run: "true"
            continue-on-error: true
          - name: same
            run: "false"
            continue-on-error: true
    """
)

SAME_NAME_ENTRY = """
[[entry]]
workflow = "w.yml"
job = "j"
step = "same"
kind = "harmless"
reason = "test"
"""


def test_issue_1057_same_named_steps_are_two_keys(gate, tmp_path):
    """#1057 の再現: 同じ名前の step 2 つが 1 件にまとまり、 1 件の entry で
    両方が通っていた。 2 つ目は occurrence = 2 の entry が要る。"""
    errors = gate.check(_repo(tmp_path, SAME_NAME_ENTRY, SAME_NAME_WORKFLOW), TODAY)
    assert len(errors) == 1, errors
    assert "w.yml / j / same (#2)" in errors[0] and "not in" in errors[0]


def test_second_same_named_step_listed_by_occurrence_passes(gate, tmp_path):
    entries = SAME_NAME_ENTRY + SAME_NAME_ENTRY.replace(
        'step = "same"', 'step = "same"\noccurrence = 2'
    )
    assert gate.check(_repo(tmp_path, entries, SAME_NAME_WORKFLOW), TODAY) == []


def test_occurrence_counts_steps_without_continue_on_error(gate, tmp_path):
    """順番は同名の step 全部で数える。 1 つ目から continue-on-error を
    外しても、 2 つ目の entry は 2 つ目を指したまま。"""
    workflow = SAME_NAME_WORKFLOW.replace(
        'run: "true"\n        continue-on-error: true', 'run: "true"', 1
    )
    entries = SAME_NAME_ENTRY.replace('step = "same"', 'step = "same"\noccurrence = 2')
    assert gate.check(_repo(tmp_path, entries, workflow), TODAY) == []


def test_stale_occurrence_fails(gate, tmp_path):
    entries = SAME_NAME_ENTRY.replace('step = "same"', 'step = "same"\noccurrence = 3')
    errors = gate.check(_repo(tmp_path, entries, SAME_NAME_WORKFLOW), TODAY)
    assert any("same (#3)" in e and "no such continue-on-error" in e for e in errors)


@pytest.mark.parametrize("value", ["0", "-1", '"2"', "1.5"])
def test_bad_occurrence_fails(gate, tmp_path, value):
    entries = SAME_NAME_ENTRY.replace('step = "same"', f'step = "same"\noccurrence = {value}')
    errors = gate.check(_repo(tmp_path, entries, SAME_NAME_WORKFLOW), TODAY)
    assert any("occurrence must be a positive integer" in e for e in errors)


def _composite(root: Path, name: str = "x") -> None:
    action = root / ".github" / "actions" / name
    action.mkdir(parents=True)
    (action / "action.yml").write_text(
        textwrap.dedent(
            """\
            name: x
            runs:
              using: composite
              steps:
                - name: Upload report
                  uses: actions/upload-artifact@v7.0.2
                  continue-on-error: true
                - name: Check
                  run: make check
                  shell: bash
                  continue-on-error: false
            """
        ),
        encoding="utf-8",
    )


def test_composite_continue_on_error_must_be_listed(gate, tmp_path):
    """#1057: composite action (.github/actions) の continue-on-error は
    走査されていなかった。"""
    root = _repo(tmp_path)
    _composite(root)
    errors = gate.check(root, TODAY)
    assert len(errors) == 1, errors
    assert "action x / Upload report" in errors[0] and "not in" in errors[0]


def test_composite_entry_passes(gate, tmp_path):
    entries = ENTRIES + (
        '\n[[entry]]\naction = "x"\nstep = "Upload report"\n'
        'kind = "harmless"\nreason = "report upload"\n'
    )
    root = _repo(tmp_path, entries)
    _composite(root)
    assert gate.check(root, TODAY) == []


def test_entry_with_both_workflow_and_action_fails(gate, tmp_path):
    entries = ENTRIES + (
        '\n[[entry]]\nworkflow = "w.yml"\naction = "x"\nstep = "Upload report"\n'
        'kind = "harmless"\nreason = "report upload"\n'
    )
    root = _repo(tmp_path, entries)
    _composite(root)
    errors = gate.check(root, TODAY)
    assert any("exactly one of workflow or action" in e for e in errors)
