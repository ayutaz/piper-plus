"""Tests for scripts/check_helper_fixture_triggers.py (Issue #1113).

The gate fails when a workflow calls a helper (composite action, reusable
workflow, ``*.sh``, ``tools/*.py``, ``scripts/*.py``) or a runtime's test
opens a repository file that the trigger does not list. The CI audit of
2026-12-08 found 13 such gaps that ``check_trigger_coverage.py`` lets
through by design (#1108-#1112).

Three groups:

* the repository itself passes (GREEN);
* deleting one ``paths:`` entry for a fixture, a script, a composite action
  or a reusable workflow makes it fail -- the Issue's "確かめ方";
* the parts (glob order, ``if:`` reading, path extraction per language,
  exemptions) on small synthetic trees.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_helper_fixture_triggers as g  # noqa: E402


# --------------------------------------------------------------------------
# The repository
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def repo() -> g.Repo:
    return g.Repo.at(REPO_ROOT)


def test_repository_triggers_cover_helpers_and_fixtures(repo):
    messages, n_roots, n_runners = g.run(repo)
    assert messages == [], "\n".join(messages)
    # Anti-vacuity: every runtime with tests in the map, each with a runner.
    assert n_roots >= 11 and n_runners >= n_roots


def test_every_root_finds_some_referenced_file(repo):
    """A root whose sources name no repository file checks nothing; that is
    the extractor going blind on a language, not a clean root."""
    roots, _ = g.load_map(repo)
    for root in roots:
        refs = set()
        for src in root.sources(repo):
            refs |= g.referenced_files(repo, src)
        assert refs, f"root {root.id}: no test source names a repository file"


class _MutatedRepo(g.Repo):
    """The repository with lines deleted from one workflow."""

    def __init__(self, base: g.Repo, workflow: str, entry: str):
        super().__init__(base.root, set(base.tracked))
        self._rel = f".github/workflows/{workflow}"
        pattern = re.compile(rf"^\s*- ['\"]?{re.escape(entry)}['\"]?\s*$")
        original = base.read(self._rel)
        kept = [line for line in original.split("\n") if not pattern.match(line)]
        assert len(kept) < len(original.split("\n")), f"{entry} not in {workflow}"
        self._text = "\n".join(kept)

    def read(self, rel: str) -> str:
        return self._text if rel == self._rel else super().read(rel)


# (workflow, paths: entry to delete, path the finding must name, kind)
MUTATIONS = [
    # A fixture a test opens: the C++ and npm SSML tests via ci.yml filters.
    ("ci.yml", "tests/fixtures/ssml/**", "tests/fixtures/ssml/contract.json", "fixture"),
    # A contract TOML the C# tests open (#1109).
    (
        "csharp-ci.yml",
        "docs/spec/language-id-map-contract.toml",
        "docs/spec/language-id-map-contract.toml",
        "fixture",
    ),
    # Test models the Go zero-shot tests open (#1111).
    ("go-ci.yml", "test/models/**", "test/models/zero-shot-test.onnx", "fixture"),
    # A shell script a workflow runs (#1112 item 5).
    (
        "kotlin-g2p-ci.yml",
        "scripts/install_onnxruntime_nuget.sh",
        "scripts/install_onnxruntime_nuget.sh",
        "helper",
    ),
    # tools/*.py run by the G2P golden job (#1112 item 7; moved out of
    # kotlin-g2p-ci.yml by #1076).
    ("g2p-python-ci.yml", "tools/compare_g2p_golden.py", "tools/compare_g2p_golden.py", "helper"),
    # A composite action (#1112 item 4).
    (
        "build-linux-armv7.yml",
        ".github/actions/retry-upload/**",
        ".github/actions/retry-upload/action.yml",
        "helper",
    ),
    # A reusable workflow (#1112 item 3).
    (
        "wasm-build.yml",
        ".github/workflows/build-wasm-reusable.yml",
        ".github/workflows/build-wasm-reusable.yml",
        "helper",
    ),
    # A script reached through a composite action, for a job a paths-filter
    # output gates (ci.yml cpp-tests -> _build-test-cpp.yml -> ort-cache).
    (
        "ci.yml",
        "scripts/install_onnxruntime_nuget.sh",
        "scripts/install_onnxruntime_nuget.sh",
        "helper",
    ),
]


@pytest.mark.parametrize(
    ("workflow", "entry", "expected", "kind"),
    MUTATIONS,
    ids=[f"{m[0]}:{m[1]}" for m in MUTATIONS],
)
def test_deleting_a_paths_entry_fails_the_gate(repo, workflow, entry, expected, kind):
    messages, _, _ = g.run(_MutatedRepo(repo, workflow, entry))
    hits = [m for m in messages if f"[{kind}] {workflow}" in m and expected in m]
    assert hits, f"deleting {entry!r} from {workflow} went unnoticed:\n" + "\n".join(
        messages
    )


# --------------------------------------------------------------------------
# paths: semantics
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("patterns", "path", "covered"),
    [
        (["src/**"], "src/a/b.cpp", True),
        (["src/*"], "src/a/b.cpp", False),
        (["**/x.json"], "x.json", True),
        (["**/x.json"], "a/b/x.json", True),
        # A later negation wins; a later inclusion wins back.
        (["src/cpp/**", "!src/cpp/tests/**"], "src/cpp/tests/t.cpp", False),
        (["src/cpp/**", "!src/cpp/tests/**", "src/cpp/tests/a.cpp"], "src/cpp/tests/a.cpp", True),
    ],
)
def test_filter_follows_github_order_and_negation(patterns, path, covered):
    assert g.Filter("x", tuple(patterns)).covers(path) is covered


def test_paths_ignore_covers_what_it_does_not_ignore():
    flt = g.Filter("x", ("docs/**",), ignore=True)
    assert flt.covers("src/a.py") and not flt.covers("docs/a.md")


def test_job_filter_is_the_union_of_the_outputs_its_if_reads():
    document = {
        "jobs": {
            "changes": {
                "outputs": {
                    "cpp": "${{ steps.filter.outputs.cpp }}",
                    "cfg": "${{ steps.filter.outputs.cfg }}",
                },
                "steps": [
                    {
                        "id": "filter",
                        "uses": "dorny/paths-filter@v4",
                        "with": {"filters": "cpp:\n  - 'src/cpp/**'\ncfg:\n  - 'ci.yml'\n"},
                    }
                ],
            },
            "test": {
                "needs": ["changes"],
                "if": "needs.changes.outputs.cpp == 'true' || needs.changes.outputs.cfg == 'true'",
            },
            "plain": {},
        }
    }
    flt = g.job_filter(document, "test")
    assert flt is not None and flt.covers("src/cpp/a.cpp") and flt.covers("ci.yml")
    assert not flt.covers("src/go/a.go")
    assert g.job_filter(document, "plain") is None


@pytest.mark.parametrize(
    ("condition", "never"),
    [
        ("github.event_name == 'workflow_dispatch'", True),
        ("${{ github.event_name == 'schedule' && steps.d.outputs.n != '0' }}", True),
        ("startsWith(github.ref, 'refs/tags/') || github.event_name == 'workflow_dispatch'", True),
        ("github.event_name == 'pull_request' || github.event_name == 'schedule'", False),
        ("github.event_name == 'push'", False),
        ("always()", False),
        (None, False),
    ],
)
def test_never_runs_on_change(condition, never):
    assert g.never_runs_on_change(condition) is never


@pytest.mark.parametrize(
    ("condition", "inputs", "skipped"),
    [
        ("inputs.e2e == 'japanese'", {"e2e": "multilingual"}, True),
        ("inputs.e2e == 'japanese'", {"e2e": "japanese"}, False),
        ("inputs.e2e != 'none' && inputs.e2e != 'japanese'", {"e2e": "none"}, True),
        # An input passed as an expression is unknown: keep the step.
        ("inputs.e2e == 'japanese'", {"e2e": "${{ matrix.e2e }}"}, False),
        ("inputs.e2e == 'japanese' || inputs.x == 'y'", {"e2e": "none"}, False),
        ("inputs.e2e == 'japanese'", {}, False),
    ],
)
def test_skipped_by_inputs(condition, inputs, skipped):
    assert g.skipped_by_inputs(condition, inputs) is skipped


# --------------------------------------------------------------------------
# Synthetic trees
# --------------------------------------------------------------------------


def _tree(tmp_path: Path, files: dict[str, str]) -> g.Repo:
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return g.Repo(tmp_path, set(files))


_ACTION = """\
name: fetch
runs:
  using: composite
  steps:
    - shell: bash
      env:
        SCRIPTS: ${{ github.action_path }}/../../../scripts
      run: bash "$SCRIPTS/fetch_ort.sh" 1.0
"""

_REUSABLE = """\
on:
  workflow_call:
    inputs:
      e2e:
        type: string
        default: none
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: ./.github/actions/fetch
      - if: inputs.e2e == 'ja'
        uses: ./.github/actions/e2e-ja
      - run: python tools/make_dict.py
"""


def _caller(paths: list[str], extra_jobs: str = "") -> str:
    listed = "\n".join(f"      - '{p}'" for p in paths)
    return f"""\
on:
  pull_request:
    paths:
{listed}
jobs:
  build:
    uses: ./.github/workflows/_reusable.yml
    with:
      e2e: none
  local:
    runs-on: ubuntu-latest
    steps:
      - run: ./scripts/run.sh
{extra_jobs}"""


_BASE_FILES = {
    ".github/actions/fetch/action.yml": _ACTION,
    ".github/actions/e2e-ja/action.yml": "runs:\n  using: composite\n  steps: []\n",
    ".github/workflows/_reusable.yml": _REUSABLE,
    "scripts/fetch_ort.sh": "",
    "scripts/run.sh": "",
    "tools/make_dict.py": "",
    "docs/spec/test-trigger-map.toml": "[meta]\nforward_compat_policy = \"strict\"\n",
}


def _helper_paths(findings) -> set[str]:
    return {f.path for f in findings}


def test_helpers_are_found_through_actions_and_reusable_workflows(tmp_path):
    repo = _tree(tmp_path, {**_BASE_FILES, ".github/workflows/caller.yml": _caller(["src/**"])})
    found = _helper_paths(g.helper_findings(repo))
    assert found == {
        ".github/workflows/_reusable.yml",
        ".github/actions/fetch/action.yml",
        "scripts/fetch_ort.sh",  # `$SCRIPTS/fetch_ort.sh`, unique by name
        "tools/make_dict.py",
        "scripts/run.sh",
    }  # e2e-ja is skipped: the caller passes e2e: none


def test_listed_helpers_pass(tmp_path):
    paths = [
        "src/**",
        ".github/workflows/_reusable.yml",
        ".github/actions/fetch/**",
        "scripts/*.sh",
        "tools/make_dict.py",
    ]
    repo = _tree(tmp_path, {**_BASE_FILES, ".github/workflows/caller.yml": _caller(paths)})
    assert g.helper_findings(repo) == []


def test_dispatch_only_job_needs_no_paths_entry(tmp_path):
    extra = """\
  manual:
    if: github.event_name == 'workflow_dispatch'
    runs-on: ubuntu-latest
    steps:
      - run: bash scripts/manual.sh
"""
    paths = ["src/**", ".github/workflows/_reusable.yml", ".github/actions/fetch/**",
             "scripts/fetch_ort.sh", "scripts/run.sh", "tools/make_dict.py"]
    files = {**_BASE_FILES, "scripts/manual.sh": "",
             ".github/workflows/caller.yml": _caller(paths, extra)}
    assert g.helper_findings(_tree(tmp_path, files)) == []


def test_unfiltered_workflow_needs_nothing(tmp_path):
    text = _caller(["x"]).replace("    paths:\n      - 'x'\n", "")
    repo = _tree(tmp_path, {**_BASE_FILES, ".github/workflows/caller.yml": text})
    assert g.helper_findings(repo) == []


# One source per language, each building `tests/fixtures/<lang>.json` the way
# that runtime's tests do, plus decoys that must NOT count.
_SOURCES = {
    "t/cpp_test.cpp": (
        'auto p = fs::path("tests") / "fixtures" / "cpp.json";\n'
        '// tests/fixtures/decoy.json in a comment\n'
        'FAIL() << "regenerate with " << "tests/fixtures/decoy.json";\n'
        'std::string s = std::string(ROOT) + "/tests/fixtures/cpp2.json";\n'
    ),
    "t/CsTests.cs": (
        'private const string Name = "cs.json";\n'
        'var p = Path.Join(dir.FullName, "tests", "fixtures", Name);\n'
    ),
    "t/go_test.go": 'p := filepath.Join("..", "..", "tests", "fixtures", "go.json")\n',
    "t/rust.rs": (
        'let p = root\n    .join("tests")\n    .join("fixtures")\n    .join("rs.json");\n'
        'let q = Path::new(env!("CARGO_MANIFEST_DIR"))\n'
        '    .parent().expect("repository root")\n'
        '    .join("tests/fixtures/rs2.json");\n'
    ),
    "t/test.js": (
        "const p = path.join(__dirname, '..', 'tests', 'fixtures', 'js.json');\n"
        't.fail("fixture empty; regenerate with " +\n  "tests/fixtures/decoy.json");\n'
    ),
    "t/test_x.py": (
        '"""Reads tests/fixtures/decoy.json (docstring)."""\n'
        "from pathlib import Path\n"
        'ROOT = Path(__file__).resolve().parents[1]\n'
        'P = ROOT / "tests" / "fixtures" / "py.json"\n'
        'Q = f"{ROOT}/tests/fixtures/py2.json"\n'
    ),
}
_EXPECTED = {
    "t/cpp_test.cpp": {"tests/fixtures/cpp.json", "tests/fixtures/cpp2.json"},
    "t/CsTests.cs": {"tests/fixtures/cs.json"},
    "t/go_test.go": {"tests/fixtures/go.json"},
    "t/rust.rs": {"tests/fixtures/rs.json", "tests/fixtures/rs2.json"},
    "t/test.js": {"tests/fixtures/js.json"},
    "t/test_x.py": {"tests/fixtures/py.json", "tests/fixtures/py2.json"},
}


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_referenced_files_per_language(tmp_path, source):
    fixtures = {f"tests/fixtures/{n}.json": "{}" for n in
                ("cpp", "cpp2", "cs", "go", "rs", "rs2", "js", "py", "py2", "decoy")}
    repo = _tree(tmp_path, {**fixtures, source: _SOURCES[source]})
    assert g.referenced_files(repo, source) == _EXPECTED[source]


_MAP = """\
[meta]
forward_compat_policy = "strict"

[[roots]]
id = "demo"
tests = ["t/**"]
runners = [{ workflow = "demo.yml" }]
"""


def _fixture_tree(tmp_path, paths, exemptions=""):
    listed = "\n".join(f"      - '{p}'" for p in paths)
    return _tree(
        tmp_path,
        {
            "docs/spec/test-trigger-map.toml": _MAP + exemptions,
            ".github/workflows/demo.yml": (
                f"on:\n  pull_request:\n    paths:\n{listed}\n"
                "jobs:\n  t:\n    runs-on: x\n    steps: []\n"
            ),
            "t/test.js": "fs.readFileSync(path.join(root, 'tests', 'fixtures', 'a.json'));\n",
            "tests/fixtures/a.json": "{}",
        },
    )


def test_fixture_outside_the_trigger_fails_and_listed_passes(tmp_path):
    messages, _, _ = g.run(_fixture_tree(tmp_path / "a", ["t/**"]))
    assert any("[fixture] demo.yml" in m and "tests/fixtures/a.json" in m for m in messages)
    messages, _, _ = g.run(_fixture_tree(tmp_path / "b", ["t/**", "tests/fixtures/**"]))
    assert messages == []


def test_exemption_drops_the_finding_and_goes_stale_when_fixed(tmp_path):
    exemption = """
[[exemptions]]
check = "fixture"
workflow = "demo.yml"
path = "tests/fixtures/*.json"
source = "t/test.js"
reason = "demo"
"""
    messages, _, _ = g.run(_fixture_tree(tmp_path / "a", ["t/**"], exemption))
    assert messages == []
    messages, _, _ = g.run(
        _fixture_tree(tmp_path / "b", ["t/**", "tests/fixtures/**"], exemption)
    )
    assert len(messages) == 1 and "matches no finding any more" in messages[0]


def test_exemption_needs_a_reason(tmp_path):
    exemption = """
[[exemptions]]
check = "fixture"
workflow = "demo.yml"
path = "tests/fixtures/a.json"
reason = " "
"""
    messages, _, _ = g.run(_fixture_tree(tmp_path, ["t/**"], exemption))
    assert any("reason is required" in m for m in messages)


def test_map_errors_are_reported(tmp_path):
    repo = _fixture_tree(tmp_path, ["t/**", "tests/**"])
    (tmp_path / "docs/spec/test-trigger-map.toml").write_text(
        _MAP.replace("demo.yml", "missing.yml").replace('"t/**"', '"nothing/**"'),
        encoding="utf-8",
    )
    messages, _, _ = g.run(repo)
    assert any("matches no test source" in m for m in messages)


def test_unknown_keys_fail_the_strict_map(tmp_path):
    exemption = """
[[exemptions]]
check = "fixture"
workflow = "demo.yml"
path = "tests/fixtures/a.json"
sources = "t/test.js"
reason = "typo of source would widen the entry"
"""
    messages, _, _ = g.run(_fixture_tree(tmp_path, ["t/**"], exemption))
    assert any("unknown key 'sources'" in m for m in messages)


def test_docker_exemptions_keep_the_docker_test_shape(repo):
    gaps = g.docker_exemptions(repo)
    assert gaps, "the wyoming exemption moved here from test_docker_workflow_paths.py"
    for (workflow, dockerfile, source), reason in gaps.items():
        assert workflow.endswith(".yml") and "Dockerfile" in dockerfile and source
        assert reason.strip()


def test_main_exit_codes(tmp_path, capsys):
    assert g.main(["--root", str(REPO_ROOT)]) == 0
    assert "OK:" in capsys.readouterr().out
