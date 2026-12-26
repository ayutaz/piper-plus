"""Unit tests for scripts/check_trigger_coverage.py.

Regression focus: the gate resolved a GATE SCRIPT'S INPUTS on the pre-commit
side but NOT on the workflow side. It therefore required the script to appear
in a workflow's ``paths:`` while never requiring the files that script reads.
A gate could be given a new file to compare and go un-triggered by changes to
that file -- which is the exact failure the gate exists to prevent.

Measured on dev before the fix, with fully explicit (no-glob) paths lists:

  * ``contract-gates-extended.yml`` invokes ``check_audio_format_contract.py``,
    which names ``src/python_run/piper_plus/voice.py``,
    ``src/go/piperplus/synthesize.go`` and
    ``src/csharp/PiperPlus.Core/Inference/PiperSession.cs`` -- none listed.
  * ``dictionary-consistency.yml`` invokes ``check_dictionary_consistency.py``,
    which reads ``docs/spec/dictionary-mirrors.toml`` -- a mirror declaration,
    which this gate's own rule says may never be exempted.
  * ``test-hf-space.yml`` invokes ``check_hf_space_gradio_sync.py``, whose
    third pin site ``src/python_run/requirements_webui.txt`` was missing. That
    gap was known and recorded in CHANGELOG as "別途必要" precisely because
    nothing caught it automatically.

This example needed a SECOND fix to be reached at all: the workflow-side scan
began after the ``run:`` line, so it read only ``run: |`` bodies, and
test-hf-space.yml invokes that gate as a one-liner. 20 workflows here do the
same, so every such invocation was invisible until the capture was widened to
start on the ``run:`` line itself.

These tests pin the new behaviour so disabling it fails here rather than
silently reducing the gate to its old, weaker form.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_trigger_coverage.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_trigger_coverage", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tc():
    return _load_module()


def test_gate_script_inputs_resolves_what_a_real_gate_reads(tc):
    """The inputs of a real in-tree gate, not a synthetic one.

    check_audio_format_contract.py names its runtime sources in a list; those
    are exactly the files a change to which must re-run the gate.
    """
    tracked = tc.tracked_files()
    inputs = tc.gate_script_inputs("scripts/check_audio_format_contract.py", tracked)

    assert "src/python_run/piper_plus/voice.py" in inputs
    assert "src/go/piperplus/synthesize.go" in inputs


def test_hf_gradio_gate_inputs_are_all_resolved_from_ast_paths(tc):
    tracked = tc.tracked_files()
    inputs = tc.gate_script_inputs(
        "scripts/check_hf_space_gradio_sync.py", tracked
    )
    assert {
        "huggingface-space/README.md",
        "huggingface-space/requirements.txt",
        "src/python_run/requirements_webui.txt",
        "environments/webui/pyproject.toml",
    } <= inputs


def test_gate_script_inputs_skips_self_analysis_scripts(tc):
    """A checker that names paths as DATA must not have them demanded.

    check_trigger_coverage.py audits every workflow and hook, so it names all
    of them; test_sync_gates_meta.py names 7 other gates and their contract
    TOMLs in order to mutate each and assert the gate notices. Resolving those
    as "inputs" produced 41 of 54 findings before they were exempted, all of
    them demands that unrelated workflows trigger on unrelated contracts.
    """
    tracked = tc.tracked_files()

    for script in sorted(tc.SELF_ANALYSIS_EXEMPT_SCRIPTS):
        assert tc.gate_script_inputs(script, tracked) == set(), script

    # Anti-vacuity: the exemption must be narrow. A non-exempt gate still
    # resolves, otherwise the assertion above would pass on a gate that
    # resolves nothing at all.
    assert tc.gate_script_inputs(
        "scripts/check_audio_format_contract.py", tracked
    ), "a non-exempt gate must still resolve its inputs"


def test_gate_script_inputs_is_empty_for_a_missing_script(tc):
    tracked = tc.tracked_files()
    assert tc.gate_script_inputs("scripts/check_does_not_exist.py", tracked) == set()


def test_referenced_paths_includes_an_invoked_gates_inputs(tc):
    """The workflow side must credit the gate's inputs, not just the gate.

    This is the behaviour that was absent. A workflow whose only mention of a
    file is "it runs a gate that reads it" must still be required to trigger
    on that file.
    """
    tracked = tc.tracked_files()
    workflow_text = (
        "on:\n"
        "  pull_request:\n"
        "    paths:\n"
        "      - 'scripts/check_audio_format_contract.py'\n"
        "jobs:\n"
        "  gate:\n"
        "    steps:\n"
        "      - run: |\n"
        "          python scripts/check_audio_format_contract.py --check\n"
    )

    found = tc.referenced_paths(workflow_text, tracked)

    assert "scripts/check_audio_format_contract.py" in found, "the gate itself"
    assert "src/python_run/piper_plus/voice.py" in found, (
        "the gate's INPUT -- absent before this fix, which is how a gate could "
        "be handed a new file to compare and never run on changes to it"
    )


def test_referenced_paths_does_not_invent_paths_without_a_gate(tc):
    """Anti-vacuity: a workflow that invokes no gate gains nothing.

    Without this, a bug that unconditionally unioned some path set would pass
    the assertion above.
    """
    tracked = tc.tracked_files()
    workflow_text = (
        "on:\n"
        "  pull_request:\n"
        "    paths:\n"
        "      - 'README.md'\n"
        "jobs:\n"
        "  noop:\n"
        "    steps:\n"
        "      - run: echo hello\n"
    )

    assert tc.referenced_paths(workflow_text, tracked) == set()


def test_mirror_declarations_are_recognised(tc):
    """A docs/spec/*-mirrors.toml is never exemptible, so it must be matched.

    Two of the findings this fix surfaced were mirror declarations
    (dictionary-consistency.yml, zh-en-loanword-sync.yml). If the pattern
    stopped matching, those would silently become allowlistable.
    """
    assert tc.MIRROR_DECLARATION_RE.match("docs/spec/dictionary-mirrors.toml")
    assert tc.MIRROR_DECLARATION_RE.match("docs/spec/loanword-mirrors.toml")
    assert not tc.MIRROR_DECLARATION_RE.match("docs/spec/pua-contract.toml")


def test_gate_invoked_on_the_run_line_itself_is_found(tc):
    """A one-liner ``run: python scripts/check_x.py`` must be seen.

    The scan used to start AFTER the ``run:`` line, so it only ever read
    ``run: |`` bodies. 20 workflows here invoke a gate as a one-liner, and
    every one of those invocations was invisible -- including
    ``test-hf-space.yml``, whose ``paths:`` therefore never had to cover the
    third gradio pin site the gate compares.
    """
    tracked = {
        "scripts/check_hf_space_gradio_sync.py",
        "src/python_run/requirements_webui.txt",
    }
    text = (
        "jobs:\n"
        "  gate:\n"
        "    steps:\n"
        "      - name: gradio pin sync\n"
        "        run: python scripts/check_hf_space_gradio_sync.py\n"
    )
    found = tc.referenced_paths(text, tracked)
    assert "scripts/check_hf_space_gradio_sync.py" in found
    # And its inputs come along, which is the whole point of resolving it.
    assert "src/python_run/requirements_webui.txt" in found


def test_multi_line_run_block_still_works(tc):
    """Anti-regression for the fix above: ``run: |`` bodies must still parse.

    Widening the capture to start on the ``run:`` line must not drop the
    indented continuation lines that were the only thing it read before.
    """
    tracked = {"scripts/check_pua_consistency.py"}
    text = (
        "jobs:\n"
        "  gate:\n"
        "    steps:\n"
        "      - name: pua\n"
        "        run: |\n"
        "          python scripts/check_pua_consistency.py\n"
    )
    assert "scripts/check_pua_consistency.py" in tc.referenced_paths(text, tracked)


def test_allowlist_entry_for_a_removed_workflow_is_dead(tc, monkeypatch):
    """An entry keyed by a workflow file that no longer exists exempts nothing.

    ruff-version-sync.yml was merged into lint-gates.yml, which has no paths:
    filter, and its entries stayed behind: the gate only checked that each
    exempted PATH was tracked, so a key naming a deleted workflow passed.
    """
    monkeypatch.setattr(
        tc, "ALLOWLIST", {"no-such-workflow.yml": {"README.md": "a reason"}}
    )
    failures = tc.check_allowlist_is_live(tc.tracked_files())
    assert any("no-such-workflow.yml" in f and "no such workflow" in f for f in failures)


def test_allowlist_keys_name_existing_workflows(tc):
    for key in tc.ALLOWLIST:
        if not key.startswith("precommit:"):
            assert (tc.WORKFLOW_DIR / key).is_file(), key


def test_tests_scripts_path_is_not_read_as_a_root_gate_script(tc, tmp_path, monkeypatch):
    """``tests/scripts/test_x.py`` is not ``scripts/test_x.py`` (#813).

    A pre-commit hook that runs ``pytest tests/scripts/test_sanitize_cli_help.py``
    was reported as "entry script missing: scripts/test_sanitize_cli_help.py"
    because the path regex matched in the middle of the test path.
    """
    config = tmp_path / ".pre-commit-config.yaml"
    config.write_text(
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: pytest-hook\n"
        "        entry: python -m pytest tests/scripts/test_sanitize_cli_help.py -q\n"
        "        files: ^docs/reference/cli-help/.*$\n"
        "      - id: script-hook\n"
        "        entry: python scripts/check_x.py\n"
        "        files: ^x$\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tc, "PRECOMMIT_CONFIG", config)
    assert tc.precommit_hooks() == [("script-hook", "scripts/check_x.py", "^x$")]

    text = (
        "jobs:\n"
        "  gate:\n"
        "    steps:\n"
        "      - run: python -m pytest tests/scripts/test_check_x.py\n"
    )
    found = tc.referenced_paths(text, {"scripts/test_check_x.py"})
    assert "scripts/test_check_x.py" not in found


def test_workflow_path_filters_read_quoted_unquoted_and_flow_forms(tc):
    text = (
        "on:\n"
        "  pull_request:\n"
        "    paths: [src/a.py, 'scripts/check_a.py']\n"
        "  push:\n"
        "    paths:\n"
        "      - src/a.py\n"
        "      - scripts/check_a.py\n"
    )

    assert tc.workflow_path_filters(text) == [
        ["src/a.py", "scripts/check_a.py"],
        ["src/a.py", "scripts/check_a.py"],
    ]


def test_gate_script_inputs_resolves_root_path_expressions(tc, tmp_path, monkeypatch):
    script = tmp_path / "scripts/check_fake.py"
    script.parent.mkdir()
    script.write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "INPUT = ROOT / 'src' / 'generated.py'\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tc, "REPO_ROOT", tmp_path)

    tracked = {"scripts/check_fake.py", "src/generated.py"}
    assert tc.gate_script_inputs("scripts/check_fake.py", tracked) == {
        "src/generated.py"
    }


def test_gate_script_inputs_reads_static_inputs_declaration(tc, tmp_path, monkeypatch):
    script = tmp_path / "scripts/check_declared.py"
    script.parent.mkdir()
    script.write_text(
        "INPUTS = ('docs/spec/example.toml',)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tc, "REPO_ROOT", tmp_path)

    tracked = {"scripts/check_declared.py", "docs/spec/example.toml"}
    assert tc.gate_script_inputs("scripts/check_declared.py", tracked) == {
        "docs/spec/example.toml"
    }


def test_gate_script_inputs_expands_mirror_groups(tc, tmp_path, monkeypatch):
    script = tmp_path / "scripts/check_mirror.py"
    spec = tmp_path / "docs/spec/example-mirrors.toml"
    script.parent.mkdir()
    spec.parent.mkdir(parents=True)
    script.write_text(
        "SPEC = 'docs/spec/example-mirrors.toml'\n",
        encoding="utf-8",
    )
    spec.write_text(
        "[[groups]]\n"
        "name = 'example'\n"
        "canonical = 'data/source.json'\n"
        "mirrors = ['src/runtime/source.json', 'test/source.json']\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tc, "REPO_ROOT", tmp_path)

    tracked = {
        "scripts/check_mirror.py",
        "docs/spec/example-mirrors.toml",
        "data/source.json",
        "src/runtime/source.json",
        "test/source.json",
    }
    assert tc.gate_script_inputs("scripts/check_mirror.py", tracked) == {
        "docs/spec/example-mirrors.toml",
        "data/source.json",
        "src/runtime/source.json",
        "test/source.json",
    }


def test_mirror_group_inputs_skip_consumer_rows(tc, tmp_path, monkeypatch):
    """A mirror TOML's [[consumers]] tests are not part of its mirror set.

    The rows name each runtime's consumer test; check_contract_consumers.py
    checks them on every commit and pull request. Counting them as mirrors
    would ask every paths filter that names the TOML to list every runtime's
    test as well (mirror_claim_failures is not exemptible).
    """
    script = tmp_path / "scripts/check_mirror.py"
    spec = tmp_path / "docs/spec/example-mirrors.toml"
    script.parent.mkdir()
    spec.parent.mkdir(parents=True)
    script.write_text("SPEC = 'docs/spec/example-mirrors.toml'\n", encoding="utf-8")
    spec.write_text(
        "[[groups]]\n"
        "name = 'example'\n"
        "canonical = 'data/source.json'\n"
        "mirrors = ['src/runtime/source.json']\n"
        "[consumer_defaults]\n"
        "fixture = 'data/source.json'\n"
        "[[consumers]]\n"
        "runtime = 'Go G2P'\n"
        "status = 'covered'\n"
        "test = 'src/runtime/source_test.go'\n"
        "entry_points = ['Phonemize']\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tc, "REPO_ROOT", tmp_path)

    tracked = {
        "scripts/check_mirror.py",
        "docs/spec/example-mirrors.toml",
        "data/source.json",
        "src/runtime/source.json",
        "src/runtime/source_test.go",
    }
    assert tc.mirror_declared_files("docs/spec/example-mirrors.toml", tracked) == {
        "data/source.json",
        "src/runtime/source.json",
    }
    assert "src/runtime/source_test.go" not in tc.gate_script_inputs(
        "scripts/check_mirror.py", tracked
    )


def _filtered_workflow(filter_globs: str, condition: str) -> dict:
    import yaml

    return yaml.safe_load(
        "jobs:\n"
        "  gates:\n"
        "    steps:\n"
        "      - uses: dorny/paths-filter@v4.0.3\n"
        "        id: filter\n"
        "        with:\n"
        "          filters: |\n"
        "            presence:\n"
        f"{filter_globs}"
        "            shared:\n"
        "              - &shared\n"
        "                - 'docs/other.md'\n"
        "      - name: presence\n"
        f"        if: {condition}\n"
        "        run: |\n"
        "          check src/a/test_a.py\n"
        "          check src/b/test_b.py\n"
    )


def test_a_step_is_checked_against_the_filter_it_reads(tc):
    """sync-gates.yml gates each former workflow's steps on its own filter.

    The workflow's `paths:` is the union of every filter, so only a
    per-step check sees a filter that misses a file its own step asserts
    on -- that gate would be skipped on exactly the change it guards.
    """
    tracked = {"src/a/test_a.py", "src/b/test_b.py"}
    condition = "${{ github.event_name != 'pull_request' || steps.filter.outputs.presence == 'true' }}"
    covered = _filtered_workflow(
        "              - 'src/a/**'\n              - 'src/b/test_b.py'\n", condition
    )
    assert tc.step_filter_failures("w.yml", covered, tracked) == []

    gap = _filtered_workflow("              - 'src/a/**'\n", condition)
    failures = tc.step_filter_failures("w.yml", gap, tracked)
    assert len(failures) == 1
    assert "src/b/test_b.py" in failures[0] and "(presence)" in failures[0]


def test_a_step_reading_an_undefined_filter_fails(tc):
    """A misspelt filter name yields an empty output, so the step never runs
    on a pull request."""
    tracked = {"src/a/test_a.py", "src/b/test_b.py"}
    workflow = _filtered_workflow(
        "              - 'src/**'\n",
        "${{ steps.filter.outputs.undeclared_filter == 'true' }}",
    )
    failures = tc.step_filter_failures("w.yml", workflow, tracked)
    assert any("undeclared_filter, which no filter defines" in f for f in failures)


def test_nested_filter_lists_are_flattened(tc):
    """dorny flattens `- *shared` into the list; so must the check."""
    assert tc._flatten_globs(["a", ["b", ["c"]]]) == ["a", "b", "c"]


def test_steps_without_a_filter_condition_are_left_to_the_workflow_check(tc):
    tracked = {"src/a/test_a.py", "src/b/test_b.py"}
    workflow = _filtered_workflow("              - 'docs/**'\n", "always()")
    assert tc.step_filter_failures("w.yml", workflow, tracked) == []


# --- Issue #1053: the inputs a gate reads, however it names them -----------


def _fake_repo(tmp_path, monkeypatch, tc, files: dict[str, str]):
    """Write ``files`` under tmp_path and point the gate at that tree."""
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(tc, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(tc, "PRECOMMIT_CONFIG", tmp_path / ".pre-commit-config.yaml")
    monkeypatch.setattr(tc, "WORKFLOW_DIR", tmp_path / ".github/workflows")
    return set(files)


def _hook_config(hook_id: str, script: str, files_block: str) -> str:
    return (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        f"      - id: {hook_id}\n"
        f"        name: {hook_id}\n"
        f"        entry: uv run --no-sync python {script}\n"
        "        language: system\n"
        f"        files: {files_block}\n"
        "        pass_filenames: false\n"
    )


def test_precommit_side_resolves_root_path_expressions(tc, tmp_path, monkeypatch):
    """The hook side matched only literal ``src/...`` strings.

    ``migration-changelog-parity`` reads ``ROOT / "VERSION"`` and
    ``ROOT / "pyproject.toml"``; neither was in its ``files:``, and the
    literal scan could not see them, so a version bump never re-ran the gate.
    """
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            ".pre-commit-config.yaml": _hook_config(
                "version-gate", "scripts/check_v.py", r"^scripts/check_v\.py$"
            ),
            "scripts/check_v.py": (
                "from pathlib import Path\n"
                "ROOT = Path(__file__).resolve().parents[1]\n"
                "VERSION = ROOT / 'VERSION'\n"
            ),
            "VERSION": "1.0.0\n",
        },
    )
    failures = tc.check_precommit(tracked)
    assert any("version-gate" in f and "VERSION" in f for f in failures), failures


def test_precommit_block_scalar_files_regex_is_read(tc, tmp_path, monkeypatch):
    """``files: |`` used to be read as the regex ``|``, which matches anything.

    Every hook written in the multi-line ``(?x)`` form was therefore reported
    as covering every path it reads, whatever its real regex said.
    """
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            ".pre-commit-config.yaml": _hook_config(
                "block-gate",
                "scripts/check_b.py",
                "|\n          (?x)^(\n            scripts/check_b\\.py\n          )$",
            ),
            "scripts/check_b.py": "SPEC = 'docs/spec/b-contract.toml'\n",
            "docs/spec/b-contract.toml": "x = 1\n",
        },
    )
    failures = tc.check_precommit(tracked)
    assert any("docs/spec/b-contract.toml" in f for f in failures), failures


def test_variable_joins_joinpath_and_script_dir_are_resolved(tc, tmp_path, monkeypatch):
    """A path built in two steps is still a path the gate reads."""
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            "scripts/check_join.py": (
                "import os\n"
                "from pathlib import Path\n"
                "HERE = Path(__file__).resolve().parent\n"
                "REPO = HERE.parent\n"
                "SPEC_DIR = REPO / 'docs' / 'spec'\n"
                "A = SPEC_DIR / 'a.toml'\n"
                "B = REPO.joinpath('src', 'b.rs')\n"
                "C = HERE / '_c.json'\n"
                "D = os.path.join(REPO, 'e', 'd.txt')\n"
                "E = Path(REPO, 'f.cfg')\n"
            ),
            "docs/spec/a.toml": "",
            "src/b.rs": "",
            "scripts/_c.json": "{}",
            "e/d.txt": "",
            "f.cfg": "",
        },
    )
    assert tc.gate_script_inputs("scripts/check_join.py", tracked) == {
        "docs/spec/a.toml",
        "src/b.rs",
        "scripts/_c.json",
        "e/d.txt",
        "f.cfg",
    }


def test_declared_inputs_may_be_globs(tc, tmp_path, monkeypatch):
    """``INPUTS`` names directory-shaped inputs with a glob, as paths: does."""
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            "scripts/check_glob.py": (
                "INPUTS = (\n"
                "    'docs/reference/cli-help/*.txt',\n"
                "    'Sources/G2P/**',\n"
                ")\n"
            ),
            "docs/reference/cli-help/go.txt": "",
            "docs/reference/cli-help/rust.txt": "",
            "docs/reference/cli-help/sub/deep.txt": "",
            "Sources/G2P/a/b.swift": "",
        },
    )
    assert tc.gate_script_inputs("scripts/check_glob.py", tracked) == {
        "docs/reference/cli-help/go.txt",
        "docs/reference/cli-help/rust.txt",
        "Sources/G2P/a/b.swift",
    }


def test_declared_input_matching_nothing_fails(tc, tmp_path, monkeypatch):
    """A stale ``INPUTS`` entry would quietly stop demanding a trigger."""
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            "scripts/check_stale.py": "INPUTS = ('src/renamed_away.py', 'src/kept.py')\n",
            "src/kept.py": "",
        },
    )
    failures = tc.check_declared_inputs(tracked)
    assert len(failures) == 1, failures
    assert "src/renamed_away.py" in failures[0]
    assert "check_stale.py" in failures[0]


_CONTRACT_FILES = {
    "docs/spec/x-contract.toml": (
        "[runtimes]\n"
        "go = 'src/go/main.go'\n"
        "[[cases]]\n"
        "files = ['src/rust/main.rs', 'not/a/tracked/file.rs']\n"
        "note = 'plain prose, src/ is not a path here'\n"
    ),
    "src/go/main.go": "",
    "src/rust/main.rs": "",
}


def test_toml_input_declares_every_path_a_contract_names(tc, tmp_path, monkeypatch):
    """Most contract gates take their list of runtime files from a TOML.

    cli-flag-parity reads docs/spec/cli-flag-contract.toml and then opens each
    CLI and help text it names; four help texts and two tests were in no
    trigger. ``toml:`` in INPUTS makes the named files inputs, so adding a
    runtime to the contract needs no second edit to stay covered.
    """
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            "scripts/check_contract.py": "INPUTS = ('toml:docs/spec/x-contract.toml',)\n",
            **_CONTRACT_FILES,
        },
    )
    assert tc.gate_script_inputs("scripts/check_contract.py", tracked) == {
        "docs/spec/x-contract.toml",
        "src/go/main.go",
        "src/rust/main.rs",
    }


def test_a_contract_toml_is_not_expanded_without_opting_in(tc, tmp_path, monkeypatch):
    """Expanding every TOML a gate names was measured at 376 findings.

    phoneme-timing-contract.toml is shared by five gates that each read their
    own section, and build_spec_implementation_map.py names a TOML that is its
    own generated output. Only a gate that says ``toml:`` gets the expansion.
    """
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            "scripts/check_contract.py": "SPEC = 'docs/spec/x-contract.toml'\n",
            **_CONTRACT_FILES,
        },
    )
    assert tc.gate_script_inputs("scripts/check_contract.py", tracked) == {
        "docs/spec/x-contract.toml"
    }


def test_input_globs_follow_paths_semantics(tc):
    tracked = {"docs/a.md", "docs/x/b.md", "docs/x/y/c.md", "README.md", "src/README.md"}
    assert tc.expand_input_pattern("docs/**/*.md", tracked) == {
        "docs/a.md",
        "docs/x/b.md",
        "docs/x/y/c.md",
    }
    assert tc.expand_input_pattern("README*.md", tracked) == {"README.md"}
    assert tc.expand_input_pattern("*/README.md", tracked) == {"src/README.md"}


_MIRROR_TOML = (
    "[[groups]]\n"
    "name = 'data'\n"
    "canonical = 'data/sv.json'\n"
    "mirrors = ['src/go/sv.json']\n"
    "[[groups]]\n"
    "name = 'matrix'\n"
    "canonical = 'tests/fixtures/sv_matrix.json'\n"
    "mirrors = ['src/go/testdata/sv_matrix.json']\n"
)


def _changes_workflow(filter_globs: str) -> str:
    return (
        "on:\n"
        "  pull_request:\n"
        "jobs:\n"
        "  changes:\n"
        "    steps:\n"
        "      - uses: dorny/paths-filter@v4.0.3\n"
        "        id: filter\n"
        "        with:\n"
        "          filters: |\n"
        "            sv-data:\n"
        f"{filter_globs}"
        "              - 'docs/spec/sv-mirrors.toml'\n"
    )


def test_filter_naming_a_mirror_declaration_covers_every_declared_file(
    tc, tmp_path, monkeypatch
):
    """ci.yml's swedish-lid-data filter could lose the matrix silently.

    The filter starts every runtime's test job when the Swedish LID data
    changes, and it names docs/spec/swedish-lid-mirrors.toml. Deleting only
    '**/swedish_lid_matrix.json' from it failed no check: the workflow-level
    paths: still listed the matrix, and no step of that job runs a gate.
    A filter that names a mirror declaration claims that set; it must cover
    every file the declaration lists.
    """
    covered = _changes_workflow(
        "              - '**/sv.json'\n              - '**/sv_matrix.json'\n"
    )
    gap = _changes_workflow("              - '**/sv.json'\n")
    tracked = _fake_repo(
        tmp_path,
        monkeypatch,
        tc,
        {
            ".github/workflows/covered.yml": covered,
            "docs/spec/sv-mirrors.toml": _MIRROR_TOML,
            "data/sv.json": "{}",
            "src/go/sv.json": "{}",
            "tests/fixtures/sv_matrix.json": "{}",
            "src/go/testdata/sv_matrix.json": "{}",
        },
    )
    assert tc.mirror_claim_failures("covered.yml", covered, tracked) == []

    failures = tc.mirror_claim_failures("gap.yml", gap, tracked)
    assert len(failures) == 2, failures
    assert all("sv-data" in f and "sv_matrix.json" in f for f in failures)


def test_real_ci_swedish_filter_loses_the_matrix_is_detected(tc):
    """The concrete #1053 case, against the real ci.yml."""
    text = (tc.WORKFLOW_DIR / "ci.yml").read_text(encoding="utf-8")
    tracked = tc.tracked_files()
    assert tc.mirror_claim_failures("ci.yml", text, tracked) == []

    marker = "            swedish-lid-data:\n"
    head, tail = text.split(marker, 1)
    mutated_tail = tail.replace("              - '**/swedish_lid_matrix.json'\n", "", 1)
    assert mutated_tail != tail, "fixture drift: the filter no longer lists the matrix"
    failures = tc.mirror_claim_failures("ci.yml", head + marker + mutated_tail, tracked)
    assert failures and all("swedish-lid-data" in f for f in failures), failures
    assert any("tests/fixtures/g2p/swedish_lid_matrix.json" in f for f in failures)


def _real_hook(hook_id: str) -> dict:
    import yaml

    config = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook.get("id") == hook_id:
                return hook
    raise AssertionError(f"hook not found: {hook_id}")


@pytest.mark.parametrize(
    "path",
    [
        # A gate script that starts reading a new file changes coverage.
        "scripts/check_example_contract.py",
        "scripts/verify_example.py",
        "scripts/_mirror_check.py",
        # A mirror declaration names the files its gate compares.
        "docs/spec/swedish-lid-mirrors.toml",
        # An INPUTS glob may name a composite action.
        ".github/actions/ort-cache/action.yml",
        # The original triggers.
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
    ],
)
def test_trigger_coverage_hook_runs_when_a_gate_input_changes(path):
    """The meta gate's own trigger must cover what changes coverage.

    CI runs pre-commit on the changed files only, so a PR that edits
    scripts/check_x.py to read a new file did not run this hook at all.
    """
    import re

    assert re.search(_real_hook("trigger-coverage")["files"], path), path


def test_trigger_coverage_passes_on_this_repository(tc, capsys):
    """Run the meta gate on the real tree from tests/scripts.

    scripts-tests.yml runs tests/scripts on every pull request with no
    paths: filter, so this catches a gap introduced by any change -- a new
    tracked file under a declared glob, a contract TOML naming a new runtime
    file -- even where the hook's files: did not match.
    """
    assert tc.main() == 0, capsys.readouterr().err
