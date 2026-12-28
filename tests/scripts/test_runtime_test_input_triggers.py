"""Runtime tests must re-run when a file they open changes (#1108-#1111).

GitHub skips a workflow when nothing in its ``paths:`` changed, and ``ci.yml``
skips a job when none of the ``dorny/paths-filter`` filters in its ``if:``
matched. Each runtime's unit tests read shared contract fixtures, golden data
and the test models. When such a file was missing from the trigger, a PR that
regenerated only the fixture merged without the runtime's parity test running
-- the one change that test exists to check.

This test reads every runtime's test sources, collects the repo files they
name (a literal ``"tests/fixtures/ssml/contract.json"`` or a joined
``"tests", "fixtures", "ort_session", "contract.json"``), and requires every
trigger that runs those tests to match each one. ``scripts/check_trigger_coverage.py``
covers gate scripts and does not read runtime test code, so it cannot see
these gaps.
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import cache
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github/workflows"

# Where each runtime's tests live, and which triggers run them. A trigger is a
# workflow file (its push and pull_request ``paths:``) or a ci.yml job (the
# union of the paths-filter filters its ``if:`` reads).
RUNTIMES: dict[str, dict] = {
    "cpp": {
        "sources": ["src/cpp/tests"],
        "suffixes": {".cpp", ".hpp", ".h", ".txt", ".cmake"},
        # CI / cpp-tests runs every C++ unit test on three OSes, and collects
        # coverage on its ubuntu-24.04 Debug entry. cpp-tests.yml no longer
        # runs the unit tests (its coverage job repeated that build).
        "triggers": ["ci.yml:cpp-tests"],
    },
    "csharp": {
        "sources": [
            "src/csharp/PiperPlus.Core.Tests",
            "src/csharp/PiperPlus.Cli.Tests",
        ],
        "suffixes": {".cs", ".csproj", ".runsettings"},
        # The tests and the CLI publish both run here (ci.yml's csharp-build
        # job, which only published, was folded in).
        "triggers": ["csharp-ci.yml"],
    },
    "wasm": {
        "sources": [
            "src/wasm/openjtalk-web/test",
            "src/wasm/openjtalk-web/scripts",
            "src/wasm/g2p/test",
        ],
        "suffixes": {".js", ".mjs", ".cjs"},
        # test-webassembly.yml is one cheap job and runs most of these files.
        # npm-package-tests builds the real WASM and drives a browser, so it
        # is held only to the files its own `npm run` steps execute.
        "triggers": ["ci.yml:npm-package-tests", "test-webassembly.yml"],
        "trigger_sources": {"ci.yml:npm-package-tests": "npm-scripts"},
    },
    "go": {
        "sources": ["src/go"],
        "suffixes": {"_test.go"},
        # ci.yml's `go` filter feeds no job; the Go tests run in go-ci.yml.
        "triggers": ["go-ci.yml"],
    },
}

# Files a test opens by a path the scan cannot rebuild (a directory joined
# with a variable file name). Keyed by runtime.
EXTRA_INPUTS: dict[str, dict[str, str]] = {
    "csharp": {
        "test/models/zero-shot-test.onnx": (
            "ZeroShotE2ETests joins the test/models directory with this name"
        ),
        "test/models/test_speaker.npy": (
            "ZeroShotE2ETests joins the test/models directory with this name"
        ),
    },
}

# Paths the scan finds that the tests do not open. Every entry says why.
NOT_INPUTS: dict[str, dict[str, str]] = {
    "go": {
        "tests/fixtures/g2p/swedish_lid_matrix.json": (
            "named only in a failure message; swedish_lid_matrix_test.go reads "
            "the phonemize/testdata mirror, which sync-gates.yml compares"
        ),
    },
}

# Files under a runtime's sources that its triggers do not run: another
# workflow runs them, so their inputs are held to that workflow's paths
# instead (test_dedicated_sources_trigger_their_workflow). Keyed by runtime.
SOURCE_TRIGGERS: dict[str, dict[str, list[str]]] = {
    "wasm": {
        # The ONNX compatibility runner and its node:test file run only in
        # dump-wasm of runtime-parity-deep.yml (#1442), not in
        # test-webassembly.yml.
        "src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs": [
            "runtime-parity-deep.yml"
        ],
        "src/wasm/openjtalk-web/test/js/test-onnx-parity-runtime.js": [
            "runtime-parity-deep.yml"
        ],
    },
}

# A repo file under a directory that holds shared test inputs.
INPUT_RE = re.compile(
    r"(?:^|/)("
    r"(?:tests/fixtures|test/fixtures|test/models|docs/spec)/(?:[\w-]+/)*[\w-]+(?:\.[\w-]+)+"
    r"|test/model_resolution_vectors\.json"
    r")(?=$|[^\w.-])"
)
LITERAL_RE = re.compile(r'"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\'')
# Only separators between two literals: `"a", "b"`, `"a") / "b"`, `"a" + "/b"`.
JOIN_GAP_RE = re.compile(r"^[\s,/()+]*$")


@cache
def _tracked_files() -> frozenset[str]:
    out = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return frozenset(out.splitlines())


def _joined_literals(text: str) -> list[str]:
    """Return every string literal, plus each run of adjacent ones joined by '/'."""
    joined: list[str] = []
    run: list[str] = []
    last_end = None
    for match in LITERAL_RE.finditer(text):
        value = (match.group(1) if match.group(1) is not None else match.group(2))
        value = value.replace("\\\\", "/")
        if last_end is not None and not JOIN_GAP_RE.match(text[last_end : match.start()]):
            joined.append("/".join(run))
            run = []
        run.append(value.strip("/"))
        joined.append(value)
        last_end = match.end()
    if run:
        joined.append("/".join(run))
    return joined


NPM_PACKAGE_DIR = "src/wasm/openjtalk-web"
# Directories a runner loads without naming each file.
NPM_RUNNER_DIRS = {
    "playwright": ["test/browser", "test/browser-cdn"],
}


def _npm_job_sources(job: str) -> list[str]:
    """Return the test files the `npm run` steps of a ci.yml job execute."""


    steps = _load_workflow("ci.yml")["jobs"][job]["steps"]
    scripts = json.loads(
        (REPO_ROOT / NPM_PACKAGE_DIR / "package.json").read_text(encoding="utf-8")
    )["scripts"]
    names = [
        name
        for step in steps
        for name in re.findall(r"npm run ([\w:-]+)", str(step.get("run", "")))
    ]
    assert names, f"ci.yml:{job} runs no npm script"
    sources = [f"{NPM_PACKAGE_DIR}/test/helpers"]
    for name in names:
        command = scripts[name]
        for token in re.findall(r"[\w./-]+\.(?:js|mjs|cjs)\b", command):
            sources.append(f"{NPM_PACKAGE_DIR}/{token}")
        for runner, dirs in NPM_RUNNER_DIRS.items():
            if re.search(rf"(?:^|\s){runner}\s", command):
                sources.extend(f"{NPM_PACKAGE_DIR}/{d}" for d in dirs)
    return sources


def _source_files(roots: list[str]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        path = REPO_ROOT / root
        assert path.exists(), f"test source not found: {root}"
        files.extend([path] if path.is_file() else sorted(path.rglob("*")))
    return files


def _referenced_inputs(
    runtime: str, trigger: str | None = None, roots: list[str] | None = None
) -> dict[str, str]:
    """Map each tracked repo file the runtime's tests name to one source naming it.

    With ``trigger``, only the sources that trigger runs are scanned (not the
    SOURCE_TRIGGERS files, which another workflow runs). With ``roots``, only
    those.
    """
    spec = RUNTIMES[runtime]
    dedicated = set() if roots is not None else set(SOURCE_TRIGGERS.get(runtime, {}))
    if roots is None:
        roots = spec["sources"]
    if trigger is not None and spec.get("trigger_sources", {}).get(trigger) == "npm-scripts":
        roots = _npm_job_sources(trigger.split(":", 1)[1])
    tracked = _tracked_files()
    found: dict[str, str] = {}
    for path in _source_files(roots):
        if not path.is_file():
            continue
        if not any(path.name.endswith(suffix) for suffix in spec["suffixes"]):
            continue
        if "node_modules" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if trigger is not None and rel in dedicated:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for literal in _joined_literals(text):
            for match in INPUT_RE.finditer(literal):
                candidate = match.group(1)
                if candidate in tracked:
                    found.setdefault(candidate, rel)
    for candidate, reason in EXTRA_INPUTS.get(runtime, {}).items():
        found.setdefault(candidate, f"EXTRA_INPUTS ({reason})")
    for candidate in NOT_INPUTS.get(runtime, {}):
        found.pop(candidate, None)
    return found


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _load_workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOW_DIR / name).read_text(encoding="utf-8"))


@cache
def _trigger_patterns(trigger: str) -> dict[str, tuple[str, ...]]:
    """Return {event or job: path patterns} for one trigger."""
    if ":" in trigger:
        workflow, job = trigger.split(":", 1)
        data = _load_workflow(workflow)
        filters_text = next(
            step["with"]["filters"]
            for step in data["jobs"]["changes"]["steps"]
            if str(step.get("uses", "")).startswith("dorny/paths-filter")
        )
        filters = yaml.safe_load(filters_text)
        condition = data["jobs"][job]["if"]
        names = re.findall(r"needs\.changes\.outputs\.([\w-]+) == 'true'", condition)
        assert names, f"{trigger}: no paths-filter output in if: {condition}"
        patterns: list[str] = []
        for name in names:
            patterns.extend(filters[name])
        return {job: tuple(patterns)}
    data = _load_workflow(trigger)
    on = data.get(True, data.get("on"))
    result = {}
    for event in ("pull_request", "push"):
        paths = (on.get(event) or {}).get("paths")
        if paths is not None:
            result[event] = tuple(paths)
    assert result, f"{trigger}: no push / pull_request paths"
    return result


def _matches(patterns: tuple[str, ...], path: str) -> bool:
    matched = False
    for pattern in patterns:
        negate = pattern.startswith("!")
        if _glob_to_regex(pattern.lstrip("!")).match(path):
            matched = not negate
    return matched


@pytest.mark.parametrize("runtime", sorted(RUNTIMES))
def test_every_runtime_test_input_triggers_the_runtime_tests(runtime: str) -> None:
    missing = []
    for trigger in RUNTIMES[runtime]["triggers"]:
        inputs = _referenced_inputs(runtime, trigger)
        for event, patterns in _trigger_patterns(trigger).items():
            for path, source in sorted(inputs.items()):
                if not _matches(patterns, path):
                    missing.append(f"{trigger} ({event}): {path}  <- {source}")
    assert not missing, (
        f"{runtime} tests open files their triggers do not list; a PR changing "
        "only one of these would skip the tests:\n  " + "\n  ".join(missing)
    )


@pytest.mark.parametrize(
    ("runtime", "source"),
    [(r, s) for r, files in sorted(SOURCE_TRIGGERS.items()) for s in sorted(files)],
)
def test_dedicated_sources_trigger_their_workflow(runtime: str, source: str) -> None:
    """A SOURCE_TRIGGERS file is run by its workflow, and every file it opens
    (and the file itself) starts that workflow."""
    assert (REPO_ROOT / source).is_file(), source
    inputs = _referenced_inputs(runtime, roots=[source])
    assert inputs, f"{source}: the scan finds no input (drop it from SOURCE_TRIGGERS)"
    missing = []
    for trigger in SOURCE_TRIGGERS[runtime][source]:
        assert Path(source).name in (WORKFLOW_DIR / trigger).read_text(
            encoding="utf-8"
        ), f"{trigger} does not run {source}"
        for event, patterns in _trigger_patterns(trigger).items():
            for path in sorted({*inputs, source}):
                if not _matches(patterns, path):
                    missing.append(f"{trigger} ({event}): {path}  <- {source}")
    assert not missing, "\n  ".join(missing)


@pytest.mark.parametrize(
    ("runtime", "path"),
    [
        # The gaps reported in #1108-#1111; the scan must keep seeing them.
        ("cpp", "tests/fixtures/ort_session/contract.json"),
        ("cpp", "tests/fixtures/short_text/contract.json"),
        ("cpp", "tests/fixtures/ssml/contract.json"),
        ("cpp", "tests/fixtures/phoneme_timing/golden_matrix.json"),
        ("cpp", "test/models/zero-shot-test.onnx"),
        ("cpp", "test/model_resolution_vectors.json"),
        ("csharp", "docs/spec/language-id-map-contract.toml"),
        ("csharp", "tests/fixtures/g2p/swedish_lid_matrix.json"),
        ("csharp", "tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl"),
        ("csharp", "test/models/multilingual-test-medium.onnx"),
        ("csharp", "test/model_resolution_vectors.json"),
        ("wasm", "tests/fixtures/ssml/contract.json"),
        ("wasm", "tests/fixtures/g2p/phoneme_test_cases.json"),
        ("wasm", "tests/fixtures/g2p/audio-regression-baseline.json"),
        ("wasm", "test/model_resolution_vectors.json"),
        ("wasm", "test/models/multilingual-test-medium.onnx.json"),
        ("go", "test/models/zero-shot-test.onnx"),
        ("go", "test/models/test_speaker.npy"),
        ("go", "test/model_resolution_vectors.json"),
    ],
)
def test_scan_finds_the_reported_inputs(runtime: str, path: str) -> None:
    assert path in _referenced_inputs(runtime)


def test_joined_literals_rebuild_split_paths() -> None:
    cpp = 'fs::path("tests") / "fixtures" / "ssml" / "contract.json";'
    csharp = 'Path.Join(root, "docs", "spec", "language-id-map-contract.toml")'
    js = 'join(REPO_ROOT, "test/model_resolution_vectors.json")'
    assert "tests/fixtures/ssml/contract.json" in _joined_literals(cpp)
    assert "docs/spec/language-id-map-contract.toml" in _joined_literals(csharp)
    assert "test/model_resolution_vectors.json" in _joined_literals(js)
    # Literals separated by code are not joined.
    assert "tests/x" not in _joined_literals('f("tests"); g(1, "x")')


def test_glob_semantics_match_github_paths() -> None:
    assert _matches(("test/models/**",), "test/models/zero-shot-test.onnx")
    assert _matches(("**/swedish_lid_matrix.json",), "tests/fixtures/g2p/swedish_lid_matrix.json")
    assert not _matches(("src/go/*",), "src/go/phonemize/x.go")
    assert not _matches(("test/models/**", "!test/models/*.npy"), "test/models/a.npy")
