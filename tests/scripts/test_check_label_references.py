"""Unit tests for scripts/check_label_references.py.

The regression these cover: CI config named labels that nobody had created.
`.github/dependabot.yml` asked for `dependencies` / `automated` on all 11
ecosystems, `security-issue-routing.yml` ran `gh issue edit --add-label
"needs-triage,roadmap"` under `set -e`, and `actions/stale` was told to exempt
`help-wanted` while the repository label is `help wanted`. Nothing checked any
of it, so all five recent Dependabot PRs shipped with zero labels.

Issue #1045 widened the scan: `gh issue create --label action-sha-drift`
(and two more notification workflows) named labels nobody had created, and
five ISSUE_TEMPLATE `labels:` entries did too. The gate only read
`--add-label` / `--remove-label`, so it reported 43 OK while the drift
notification would have died with "label not found".
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_label_references.py"

LABELS_YML = """\
- name: alpha
  color: "AABBCC"
  description: first

- name: help wanted
  color: "008672"
  description: space in the name is significant
"""

DEPENDABOT_YML = """\
version: 2
updates:
  - package-ecosystem: "github-actions"
    directory: "/"
    labels:
      - "alpha"
      - "undeclared-one"
"""

STALE_WORKFLOW = """\
name: stale
jobs:
  stale:
    steps:
      - uses: actions/stale@v9.1.0
        with:
          stale-issue-label: alpha
          exempt-issue-labels: 'help wanted,undeclared-two'
"""

# OCI image labels must never be collected — they are not GitHub labels.
DOCKER_WORKFLOW = """\
name: docker
jobs:
  build:
    steps:
      - uses: docker/build-push-action@v6
        with:
          labels: ${{ steps.meta.outputs.labels }}
"""

GH_CLI_WORKFLOW = """\
name: routing
jobs:
  route:
    steps:
      - run: |
          gh issue edit "${ISSUE_NUMBER}" --add-label "alpha,undeclared-three"
"""

SCHEDULED_HELPER_WORKFLOW = """\
name: scheduled
jobs:
  report:
    steps:
      - run: |
          python scripts/create_scheduled_issue.py \\
            --label helper-label \\
            --title t --body-file report.md
"""

# Issue #1045: `gh issue create --label` in a notification step, spread over
# backslash-continued lines, in every quoting style gh accepts.
GH_CREATE_WORKFLOW = """\
name: notify
jobs:
  notify:
    steps:
      - run: |
          gh issue create \\
            --label create-plain \\
            --title "[drift] detected" \\
            --body-file /tmp/report.md
      - run: |
          gh issue create --title t --label "create-dq-a,create-dq-b" --body b
          gh pr create --label 'create-sq' --title t --body b
          gh pr edit 1 --label=create-eq
          gh issue create -l create-short --title t --body b
          gh issue list --label alpha --state open
          gh issue create --label "${DYNAMIC_LABEL}" --title t --body b
"""

# `--label` on anything that is not `gh issue|pr` is not a GitHub label.
DOCKER_CLI_WORKFLOW = """\
name: docker-cli
jobs:
  build:
    steps:
      - run: |
          docker build --label org.opencontainers.image.source=x .
          ls -l /tmp
"""

TEMPLATE_FLOW = """\
name: G2P issue
description: d
labels: ["alpha", "tmpl-flow-a", 'tmpl-flow-b']
body: []
"""

TEMPLATE_BLOCK = """\
name: Parity issue
description: d
labels:
  - alpha
  - "tmpl-block"
body:
  - type: textarea
    attributes:
      label: Not a GitHub label
"""

TEMPLATE_STRING = """\
name: Model request
description: d
labels: tmpl-str-a, tmpl-str-b
body: []
"""

TEMPLATE_MARKDOWN = """\
---
name: Legacy markdown template
about: d
labels: tmpl-md
---

labels: not-frontmatter
"""

TEMPLATE_CONFIG = """\
blank_issues_enabled: false
contact_links: []
"""


def _refs(mod, root: Path) -> dict[str, list[str]]:
    """Return {label: [source:line, ...]} collected under `root`."""
    saved = _point_at(mod, root)
    try:
        refs = mod.collect_references()
    finally:
        for name, value in saved.items():
            setattr(mod, name, value)
    out: dict[str, list[str]] = {}
    for label, source, line in refs:
        out.setdefault(label, []).append(f"{source}:{line}")
    return out

@pytest.fixture(scope="module")
def mod():
    # Ensure platform_utils is importable from scripts/
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_label_references", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _build(root: Path, **overrides) -> None:
    workflows = root / ".github" / "workflows"
    workflows.mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    files = {
        ".github/labels.yml": LABELS_YML,
        ".github/dependabot.yml": DEPENDABOT_YML,
        ".github/workflows/stale.yml": STALE_WORKFLOW,
        ".github/workflows/docker-build.yml": DOCKER_WORKFLOW,
        ".github/workflows/routing.yml": GH_CLI_WORKFLOW,
    }
    files.update(overrides)
    for rel, content in files.items():
        if content is None:
            continue
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content, encoding="utf-8")


def _point_at(mod, root: Path):
    """Repoint every module-level path constant at `root`."""
    saved = {
        name: getattr(mod, name)
        for name in (
            "REPO_ROOT",
            "LABELS_YML",
            "DEPENDABOT_YML",
            "WORKFLOWS_DIR",
            "ISSUE_TEMPLATE_DIR",
        )
        if hasattr(mod, name)
    }
    mod.REPO_ROOT = root
    mod.LABELS_YML = root / ".github" / "labels.yml"
    mod.DEPENDABOT_YML = root / ".github" / "dependabot.yml"
    mod.WORKFLOWS_DIR = root / ".github" / "workflows"
    mod.ISSUE_TEMPLATE_DIR = root / ".github" / "ISSUE_TEMPLATE"
    return saved


def _run(mod, root: Path, argv: list[str] | None = None) -> int:
    saved = _point_at(mod, root)
    try:
        return mod.main(argv or [])
    finally:
        for name, value in saved.items():
            setattr(mod, name, value)


def _bash_executable() -> str:
    """Use Git for Windows Bash, never the WSL launcher."""
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash and Path(bash).is_file(), "Bash is required for this test"
        return bash
    candidates = []
    for variable in ("ProgramW6432", "PROGRAMFILES", "ProgramFiles"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / "Git" / "bin" / "bash.exe")
    git = shutil.which("git.exe") or shutil.which("git")
    if git:
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise AssertionError("Git for Windows Bash is required; refusing WSL bash")


def test_undeclared_labels_fail_with_call_sites(mod, tmp_path, capsys):
    _build(tmp_path)
    assert _run(mod, tmp_path) == 1
    err = capsys.readouterr().err
    assert "'undeclared-one'" in err
    assert "'undeclared-two'" in err
    assert "'undeclared-three'" in err
    # Call sites are reported so the fix is a one-line edit, not a hunt.
    assert ".github/dependabot.yml:" in err
    assert ".github/workflows/stale.yml:" in err
    assert ".github/workflows/routing.yml:" in err


def test_all_declared_passes(mod, tmp_path, capsys):
    declared = LABELS_YML + "".join(
        f'\n- name: {name}\n  color: "112233"\n  description: d\n'
        for name in ("undeclared-one", "undeclared-two", "undeclared-three")
    )
    _build(tmp_path, **{".github/labels.yml": declared})
    assert _run(mod, tmp_path) == 0
    assert "OK every referenced label is declared" in capsys.readouterr().out


def test_oci_image_labels_are_not_collected(mod, tmp_path):
    """`labels: ${{ steps.meta.outputs.labels }}` is Docker metadata."""
    _point_at(mod, tmp_path)
    try:
        _build(tmp_path)
        refs = {label for label, _src, _line in mod.collect_references()}
    finally:
        _point_at(mod, REPO_ROOT)
    assert not any("steps.meta" in r or "${{" in r for r in refs)


def test_label_name_with_space_is_preserved(mod, tmp_path):
    """`help wanted` must not be split or normalised to `help-wanted`."""
    _point_at(mod, tmp_path)
    try:
        _build(tmp_path)
        refs = {label for label, _src, _line in mod.collect_references()}
    finally:
        _point_at(mod, REPO_ROOT)
    assert "help wanted" in refs
    assert "help-wanted" not in refs


def test_zero_references_is_a_failure(mod, tmp_path, capsys):
    """An extraction rule that stops matching must be loud, not green."""
    _build(
        tmp_path,
        **{
            ".github/dependabot.yml": "version: 2\nupdates: []\n",
            ".github/workflows/stale.yml": "name: stale\n",
            ".github/workflows/docker-build.yml": DOCKER_WORKFLOW,
            ".github/workflows/routing.yml": "name: routing\n",
        },
    )
    assert _run(mod, tmp_path) == 1
    assert "scan found 0 label references" in capsys.readouterr().err


def test_empty_catalogue_is_a_failure(mod, tmp_path, capsys):
    _build(tmp_path, **{".github/labels.yml": "# nothing declared\n"})
    assert _run(mod, tmp_path) == 1
    assert "no labels declared" in capsys.readouterr().err


def test_emit_create_commands_uses_force(mod, tmp_path, capsys):
    _build(tmp_path)
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 0
    out = capsys.readouterr().out
    assert "gh label create --color=AABBCC --description=first --force -- alpha" in out
    # Quoting must survive the space in the label name.
    assert (
        "gh label create --color=008672 "
        "--description='space in the name is significant' --force -- 'help wanted'"
    ) in out
    # The catalogue never drives deletions: every emitted command creates.
    commands = [ln for ln in out.splitlines() if not ln.startswith("#")]
    assert commands
    assert all(ln.startswith("gh label create ") for ln in commands)


def test_emit_create_commands_includes_shell_quoted_description(mod, tmp_path, capsys):
    labels = """\
- name: alpha
  color: "AABBCC"
  description: >-
    It's a shell-safe description; keep $HOME literal.
"""
    _build(tmp_path, **{".github/labels.yml": labels})
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 0
    out = capsys.readouterr().out
    description = "It's a shell-safe description; keep $HOME literal."
    assert (
        "gh label create --color=AABBCC --description="
        f"{shlex.quote(description)} --force -- alpha"
    ) in out


def test_emit_create_commands_terminates_options_for_leading_dash_values(
    mod, monkeypatch, tmp_path, capsys
):
    labels = """\
- name: -danger
  color: "AABBCC"
  description: -starts-with-dash
"""
    _build(tmp_path, **{".github/labels.yml": labels})
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 0
    command = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("gh ")
    )
    capture = tmp_path / "gh-args"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "gh"
    fake.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n',
        encoding="utf-8",
        newline="\n",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("CAPTURE", "gh-args")
    shell_script = 'export PATH="$PWD/bin:$PATH"\n' + command
    result = subprocess.run(
        [_bash_executable(), "-eo", "pipefail", "-c", shell_script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert capture.read_text(encoding="utf-8").splitlines() == [
        "label",
        "create",
        "--color=AABBCC",
        "--description=-starts-with-dash",
        "--force",
        "--",
        "-danger",
    ]


def test_description_parser_stops_at_dedent_and_rejects_literal_blocks(
    mod, tmp_path, capsys
):
    labels = """\
- name: alpha
  color: "AABBCC"
  description: >-
    first line
    second line
  sibling: not part of description
"""
    _build(tmp_path, **{".github/labels.yml": labels})
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 0
    assert "sibling" not in capsys.readouterr().out

    literal = labels.replace("description: >-", "description: |")
    _build(tmp_path, **{".github/labels.yml": literal})
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 1
    assert "unsupported description block syntax" in capsys.readouterr().err

    for block in (
        "description: >-\n    first\n\n    second\n",
        "description: >-\n    first\n      extra indent\n",
    ):
        invalid = '- name: alpha\n  color: "AABBCC"\n  ' + block
        _build(tmp_path, **{".github/labels.yml": invalid})
        assert _run(mod, tmp_path, ["--emit-create-commands"]) == 1
        assert "unsupported" in capsys.readouterr().err


def test_emit_create_commands_rejects_github_description_over_100_chars(
    mod, tmp_path, capsys
):
    labels = (
        '- name: alpha\n  color: "AABBCC"\n' + "  description: " + ("x" * 101) + "\n"
    )
    _build(tmp_path, **{".github/labels.yml": labels})
    assert _run(mod, tmp_path, ["--emit-create-commands"]) == 1
    assert "100 characters" in capsys.readouterr().err


def test_real_repo_passes(mod, capsys):
    """The checked-in config must satisfy its own gate."""
    assert mod.main([]) == 0
    assert "OK every referenced label is declared" in capsys.readouterr().out


# --- Issue #1045: gh --label and ISSUE_TEMPLATE labels -----------------------


def test_gh_issue_create_label_is_collected(mod, tmp_path):
    """`gh issue create --label x` over continued lines, with its line."""
    _build(tmp_path, **{".github/workflows/notify.yml": GH_CREATE_WORKFLOW})
    refs = _refs(mod, tmp_path)
    assert refs.get("create-plain") == [".github/workflows/notify.yml:7"]


def test_gh_label_flag_quoting_forms(mod, tmp_path):
    """Double / single quotes, `=`, comma lists and `-l` all count."""
    _build(tmp_path, **{".github/workflows/notify.yml": GH_CREATE_WORKFLOW})
    refs = _refs(mod, tmp_path)
    for label in (
        "create-dq-a",
        "create-dq-b",
        "create-sq",
        "create-eq",
        "create-short",
    ):
        assert label in refs, label
    # `gh issue list --label` reads labels too; an unknown one is a typo.
    assert ".github/workflows/notify.yml:15" in refs.get("alpha", [])
    # An unquoted value ends at whitespace: the next flag is not a label.
    assert not any(r.startswith("--") or " " in r.strip() for r in refs if r != "help wanted")
    assert not any("\\" in r for r in refs)
    # Runtime-computed labels cannot be checked offline.
    assert not any("$" in r for r in refs)


def test_scheduled_issue_helper_label_is_collected(mod, tmp_path):
    _build(tmp_path, **{".github/workflows/scheduled.yml": SCHEDULED_HELPER_WORKFLOW})
    refs = _refs(mod, tmp_path)
    assert refs.get("helper-label") == [".github/workflows/scheduled.yml:7"]


def test_label_flag_outside_gh_is_ignored(mod, tmp_path):
    """`docker build --label` is OCI metadata; `ls -l` is not a flag value."""
    _build(tmp_path, **{".github/workflows/docker-cli.yml": DOCKER_CLI_WORKFLOW})
    refs = _refs(mod, tmp_path)
    assert not any(r.startswith("org.opencontainers") for r in refs)
    assert "/tmp" not in refs


def test_undeclared_gh_create_label_fails(mod, tmp_path, capsys):
    """The #1045 shape end to end: the gate must exit 1 and name the site."""
    declared = LABELS_YML + "".join(
        f'\n- name: {name}\n  color: "112233"\n  description: d\n'
        for name in ("undeclared-one", "undeclared-two", "undeclared-three")
    )
    workflow = (
        "jobs:\n  n:\n    steps:\n      - run: |\n"
        "          gh issue create \\\n"
        "            --label action-sha-drift \\\n"
        "            --title t --body-file r.md\n"
    )
    _build(
        tmp_path,
        **{
            ".github/labels.yml": declared,
            ".github/workflows/action-sha-drift.yml": workflow,
        },
    )
    assert _run(mod, tmp_path) == 1
    err = capsys.readouterr().err
    assert "'action-sha-drift'" in err
    assert ".github/workflows/action-sha-drift.yml:6" in err


def test_issue_template_labels_are_collected(mod, tmp_path):
    """Flow list, block list, comma string and markdown front matter."""
    _build(
        tmp_path,
        **{
            ".github/ISSUE_TEMPLATE/g2p.yml": TEMPLATE_FLOW,
            ".github/ISSUE_TEMPLATE/parity.yaml": TEMPLATE_BLOCK,
            ".github/ISSUE_TEMPLATE/model.yml": TEMPLATE_STRING,
            ".github/ISSUE_TEMPLATE/legacy.md": TEMPLATE_MARKDOWN,
            ".github/ISSUE_TEMPLATE/config.yml": TEMPLATE_CONFIG,
        },
    )
    refs = _refs(mod, tmp_path)
    assert refs.get("tmpl-flow-a") == [".github/ISSUE_TEMPLATE/g2p.yml:3"]
    assert refs.get("tmpl-flow-b") == [".github/ISSUE_TEMPLATE/g2p.yml:3"]
    assert refs.get("tmpl-block") == [".github/ISSUE_TEMPLATE/parity.yaml:5"]
    assert refs.get("tmpl-str-a") == [".github/ISSUE_TEMPLATE/model.yml:3"]
    assert refs.get("tmpl-str-b") == [".github/ISSUE_TEMPLATE/model.yml:3"]
    assert refs.get("tmpl-md") == [".github/ISSUE_TEMPLATE/legacy.md:4"]
    # A form field's `label:` and markdown body text are not GitHub labels.
    assert "Not a GitHub label" not in refs
    assert "not-frontmatter" not in refs


def test_undeclared_issue_template_label_fails(mod, tmp_path, capsys):
    declared = LABELS_YML + "".join(
        f'\n- name: {name}\n  color: "112233"\n  description: d\n'
        for name in ("undeclared-one", "undeclared-two", "undeclared-three")
    )
    _build(
        tmp_path,
        **{
            ".github/labels.yml": declared,
            ".github/ISSUE_TEMPLATE/model-request.yml": (
                'name: m\ndescription: d\nlabels: ["model-request"]\nbody: []\n'
            ),
        },
    )
    assert _run(mod, tmp_path) == 1
    err = capsys.readouterr().err
    assert "'model-request'" in err
    assert ".github/ISSUE_TEMPLATE/model-request.yml:3" in err


def test_real_repo_scans_gh_label_and_templates(mod):
    """The real scan must cover the sites #1045 found unchecked."""
    refs = {label for label, _src, _line in mod.collect_references()}
    for label in (
        "action-sha-drift",
        "rekor-verify-failure",
        "security:typosquatting",
        "model-request",
        "parity",
    ):
        assert label in refs, label
def test_real_catalogue_emits_github_compatible_commands(mod, capsys):
    assert _run(mod, REPO_ROOT, ["--emit-create-commands"]) == 0
    output = capsys.readouterr().out
    assert "--description" in output
    assert all(len(line) <= 260 for line in output.splitlines())


def test_repository_inventory_reports_missing_labels(
    mod, monkeypatch, tmp_path, capsys
):
    _build(tmp_path)

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 0, json.dumps([{"name": "alpha"}]), ""
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert _run(mod, tmp_path, ["--check-repository"]) == 1
    assert "missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    "stdout,stderr,returncode",
    [("[]", "", 1), ("not-json", "", 1), ("", "API unavailable", 1)],
)
def test_repository_inventory_fails_closed_on_bad_gh_output(
    mod, monkeypatch, tmp_path, stdout, stderr, returncode
):
    _build(tmp_path)

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode, stdout, stderr)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert _run(mod, tmp_path, ["--check-repository"]) == 1


def test_repository_inventory_times_out_fail_closed(mod, monkeypatch, tmp_path, capsys):
    _build(tmp_path)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 30)

    monkeypatch.setattr(mod.subprocess, "run", timeout)
    assert _run(mod, tmp_path, ["--check-repository"]) == 1
    assert "timed out" in capsys.readouterr().err


def test_repository_inventory_workflow_is_schedule_dispatch_only():
    workflow = (REPO_ROOT / ".github/workflows/lint-gates.yml").read_text(
        encoding="utf-8"
    )
    assert "issues: read" in workflow
    assert '--check-repository --repo "$GITHUB_REPOSITORY"' in workflow
    assert "github.event_name == 'schedule'" in workflow
    assert "github.event_name == 'workflow_dispatch'" in workflow
    assert "github.ref == 'refs/heads/dev'" in workflow
