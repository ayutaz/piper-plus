#!/usr/bin/env python3
"""Helpers for the /check-cross-runtime skill.

The skill used to keep its runtime table in a bash associative array
(``declare -A``), which macOS /bin/bash 3.2 and zsh cannot run, and listed the
gates by hand, so new gates were missing from it (Issue #1029). The tables now
live here and the gate list is built from ``scripts/check_*.py``.

Subcommands:

  touched         runtime targets (RUNTIME_PATHS) touched / untouched by the branch
  features        feature -> runtime -> implementation files (+ spec and gates)
  contract-tests  per-runtime tests picked by name (contract / parity, or one
                  feature), as commands; ``--run`` runs them
  gates           every scripts/check_*.py with its pre-commit hook or CI
                  workflow and whether the branch's changes trigger it;
                  ``--run`` runs the triggered ones

The changed files are the same as /precheck: ``origin/dev...HEAD`` plus the
uncommitted changes (scripts/dev_change_scope.py).

Usage:
  uv run --no-sync python scripts/cross_runtime_check.py touched
  uv run --no-sync python scripts/cross_runtime_check.py features --feature ssml
  uv run --no-sync python scripts/cross_runtime_check.py contract-tests --runtime go
  uv run --no-sync python scripts/cross_runtime_check.py gates [--all] [--run]
"""

from __future__ import annotations

import argparse
import ast
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import dev_change_scope  # noqa: E402


REPO_ROOT = SCRIPT_DIR.parent

# ---------------------------------------------------------------------------
# Runtime targets
# ---------------------------------------------------------------------------

# (label, path prefix). An ordered list instead of a bash associative array.
RUNTIME_PATHS: list[tuple[str, str]] = [
    ("Python G2P", "src/python/g2p/piper_plus_g2p/"),
    ("Python runtime", "src/python_run/piper_plus/"),
    ("C# Core", "src/csharp/PiperPlus.Core/"),
    ("C# CLI", "src/csharp/PiperPlus.Cli/"),
    ("Rust core", "src/rust/piper-core/"),
    ("Rust CLI", "src/rust/piper-cli/"),
    ("Rust G2P", "src/rust/piper-plus-g2p/"),
    ("Rust WASM", "src/rust/piper-wasm/"),
    ("Go runtime", "src/go/piperplus/"),
    ("Go CLI", "src/go/cmd/piper-plus/"),
    ("Go G2P", "src/go/phonemize/"),
    ("WASM npm (TTS)", "src/wasm/openjtalk-web/"),
    ("WASM npm (G2P)", "src/wasm/g2p/"),
    ("C API", "src/cpp/"),
    ("iOS SPM", "Sources/PiperPlus/"),
    ("Swift G2P", "Sources/PiperPlusG2P/"),
    ("Kotlin Android", "android/piper-plus-g2p/"),
    ("Docker python-inference", "docker/python-inference/"),
    ("Docker webui", "docker/webui/"),
]

# ---------------------------------------------------------------------------
# Feature -> runtime -> implementation files
# ---------------------------------------------------------------------------
# An empty list means the runtime does not implement the feature. `notes`
# explains partial implementations. tests/scripts/test_cross_runtime_check.py
# checks that every path exists, so a moved file fails the test.


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    spec: str | None
    gates: tuple[str, ...]
    # Test file paths matching this (case-insensitive) are the feature's tests.
    test_pattern: str
    runtimes: dict[str, tuple[str, ...]]
    notes: dict[str, str] = field(default_factory=dict)


FEATURES: list[Feature] = [
    Feature(
        key="inline_phonemes",
        label="インライン音素 `[[ phonemes ]]`",
        spec=None,
        gates=(),
        test_pattern=r"inline.?phonem|phoneme.?parser",
        runtimes={
            "Python runtime": (),
            "Rust core": (),
            "Go G2P": ("src/go/phonemize/inline_phonemes.go",),
            "C# Core": ("src/csharp/PiperPlus.Core/Phonemize/InlinePhonemeParser.cs",),
            "C# CLI": ("src/csharp/PiperPlus.Cli/Program.cs",),
            "WASM npm (TTS)": (),
            "C API": ("src/cpp/phoneme_parser.hpp", "src/cpp/phoneme_parser.cpp"),
        },
        notes={
            "Go G2P": "phonemize の関数 (ParseInlinePhonemes) だけ。piperplus と CLI からは呼ばれない",
            "Python runtime": "未実装",
            "Rust core": "未実装",
            "WASM npm (TTS)": "未実装",
        },
    ),
    Feature(
        key="raw_phonemes",
        label="raw phonemes 入力 (`--raw-phonemes`)",
        spec=None,
        gates=(),
        test_pattern=r"raw.?phonem",
        runtimes={
            "Python runtime": (),
            "Rust CLI": (),
            "Go G2P": ("src/go/phonemize/raw_phonemes.go",),
            "C# Core": ("src/csharp/PiperPlus.Core/Phonemize/RawPhonemeParser.cs",),
            "C# CLI": ("src/csharp/PiperPlus.Cli/Program.cs",),
            "WASM npm (TTS)": (),
            "C API": ("src/cpp/main.cpp",),
        },
        notes={
            "Go G2P": "phonemize の関数 (ParseRawPhonemes) だけ。Go CLI に --raw-phonemes は無い",
            "Python runtime": "未実装",
            "Rust CLI": "未実装",
            "WASM npm (TTS)": "未実装",
        },
    ),
    Feature(
        key="text_splitter",
        label="文単位分割 (text splitter)",
        spec="docs/spec/text-splitter-contract.toml",
        gates=("check_text_splitter_contract.py",),
        test_pattern=r"text.?splitter|split.?sentences",
        runtimes={
            "Python runtime": ("src/python_run/piper_plus/text_splitter.py",),
            "Rust core": ("src/rust/piper-core/src/text_splitter.rs",),
            "Go runtime": ("src/go/piperplus/text_splitter.go",),
            "C# Core": ("src/csharp/PiperPlus.Core/Phonemize/TextSplitter.cs",),
            "WASM npm (TTS)": ("src/wasm/openjtalk-web/src/streaming-pipeline.js",),
            "C API": ("src/cpp/sentence_split.hpp",),
        },
    ),
    Feature(
        key="streaming",
        label="ストリーミング合成",
        spec="docs/spec/streaming-api-contract.toml",
        gates=("check_streaming_api_contract.py",),
        test_pattern=r"stream",
        runtimes={
            "Python runtime": ("src/python_run/piper_plus/voice.py",),
            "Rust core": (
                "src/rust/piper-core/src/streaming.rs",
                "src/rust/piper-core/src/voice.rs",
            ),
            "Go runtime": ("src/go/piperplus/streaming.go",),
            "C# Core": (
                "src/csharp/PiperPlus.Core/Inference/StreamingWriter.cs",
                "src/csharp/PiperPlus.Core/Inference/SentenceStreamSynthesizer.cs",
                "src/csharp/PiperPlus.Core/Inference/PiperSession.cs",
            ),
            "C# CLI": (
                "src/csharp/PiperPlus.Cli/Program.cs",
                "src/csharp/PiperPlus.Cli/TextStreaming.cs",
            ),
            "WASM npm (TTS)": ("src/wasm/openjtalk-web/src/streaming-pipeline.js",),
            "C API": ("src/cpp/piper_plus.h", "src/cpp/piper_plus_c_api.cpp"),
        },
    ),
    Feature(
        key="ssml",
        label="SSML (`<speak>` / `<break>` / `<prosody rate>`)",
        spec="docs/spec/ssml-contract.toml",
        gates=("check_ssml_contract.py",),
        test_pattern=r"ssml",
        runtimes={
            "Python G2P": ("src/python/g2p/piper_plus_g2p/ssml.py",),
            "Python runtime": ("src/python_run/piper_plus/phonemize/ssml.py",),
            "Rust G2P": ("src/rust/piper-plus-g2p/src/ssml.rs",),
            "Rust WASM": ("src/rust/piper-wasm/src/lib.rs",),
            "Go runtime": ("src/go/piperplus/ssml/parser.go",),
            "C# Core": ("src/csharp/PiperPlus.Core/Ssml/SsmlParser.cs",),
            "WASM npm (G2P)": ("src/wasm/g2p/src/ssml.js",),
            "WASM npm (TTS)": ("src/wasm/openjtalk-web/src/index.js",),
            "C API": ("src/cpp/ssml.cpp", "src/cpp/ssml_synth.cpp"),
        },
        notes={
            "Rust G2P": "canonical。piper-core は re-export",
            "C API": "CLI の --ssml 経由のみ。C API には出していない",
        },
    ),
    Feature(
        key="phoneme_timing",
        label="Phoneme Timing 出力",
        spec="docs/spec/phoneme-timing-contract.toml",
        gates=(
            "check_phoneme_timing_contract.py",
            "check_special_ids_parity.py",
            "check_reverse_map_parity.py",
            "check_srt_rounding_parity.py",
            "check_timing_newline_parity.py",
            "check_timing_monotonicity.py",
        ),
        test_pattern=r"timing",
        runtimes={
            "Python runtime": ("src/python_run/piper_plus/timing.py",),
            "Rust core": ("src/rust/piper-core/src/timing.rs",),
            "Rust CLI": ("src/rust/piper-cli/src/main.rs",),
            "Go runtime": ("src/go/piperplus/timing.go",),
            "C# Core": ("src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",),
            "C# CLI": ("src/csharp/PiperPlus.Cli/TimingOutput.cs",),
            "WASM npm (TTS)": ("src/wasm/openjtalk-web/src/timing.js",),
            "C API": ("src/cpp/timing_format.hpp", "src/cpp/timing_helpers.hpp"),
        },
    ),
    Feature(
        key="cli_language",
        label="CLI の `--language` (と CLI フラグ全般)",
        spec="docs/spec/cli-flag-contract.toml",
        gates=(
            "check_cli_flag_parity.py",
            "check_cli_help_drift.py",
            "check_language_id_map_contract.py",
        ),
        test_pattern=r"cli|language.?id|cmd/piper-plus/main_test",
        runtimes={
            "Python runtime": ("src/python_run/piper_plus/__main__.py",),
            "Python train (infer_onnx)": ("src/python/piper_train/infer_onnx.py",),
            "Rust CLI": ("src/rust/piper-cli/src/main.rs",),
            "Go CLI": ("src/go/cmd/piper-plus/main.go",),
            "C# CLI": ("src/csharp/PiperPlus.Cli/Program.cs",),
            "C API": ("src/cpp/main.cpp",),
        },
        notes={
            "Python runtime": "--language は無い (言語は model config から決まる)。他のフラグはここ",
            "C API": "C++ CLI (main.cpp)",
        },
    ),
]

FEATURE_KEYS = [f.key for f in FEATURES]

# ---------------------------------------------------------------------------
# Per-runtime tests, discovered by file name
# ---------------------------------------------------------------------------

CONTRACT_PATTERN = r"contract|parity"


@dataclass(frozen=True)
class RuntimeTests:
    runtime: str
    globs: tuple[str, ...]
    note: str = ""


TEST_SUITES: list[RuntimeTests] = [
    RuntimeTests(
        "python",
        (
            "src/python_run/tests/test_*.py",
            "src/python/g2p/tests/test_*.py",
            "src/python/tests/test_*.py",
        ),
    ),
    RuntimeTests("rust", ("src/rust/*/tests/*.rs",)),
    RuntimeTests("go", ("src/go/**/*_test.go",)),
    RuntimeTests("cs", ("src/csharp/*.Tests/**/*Tests.cs",)),
    RuntimeTests(
        "js",
        ("src/wasm/openjtalk-web/test/js/test-*.js", "src/wasm/g2p/test/test-*.js"),
    ),
    RuntimeTests(
        "cpp",
        ("src/cpp/tests/test_*.cpp",),
        "cmake -B build -DBUILD_TESTS=ON && cmake --build build -j を先に",
    ),
    RuntimeTests(
        "kotlin",
        ("android/piper-plus-g2p/src/test/java/**/*Test.kt",),
        "CI (kotlin-g2p-ci.yml) 推奨。ローカルは NDK と libpiper_plus.so が要る",
    ),
    RuntimeTests(
        "swift",
        ("tests/PiperPlusG2PTests/*Tests.swift",),
        "CI (swift-g2p-ci.yml) 推奨。リリース用 Package.swift のままでは swift test が 404",
    ),
]
RUNTIMES = [s.runtime for s in TEST_SUITES]

RUST_CRATE_DIRS = {
    "piper-core": "piper-plus",
    "piper-cli": "piper-plus-cli",
    "piper-plus-g2p": "piper-plus-g2p",
    "piper-wasm": "piper-plus-wasm",
    "piper-python": "piper-plus-python",
}


def _glob(repo: Path, pattern: str) -> list[Path]:
    return sorted(p for p in repo.glob(pattern) if p.is_file())


def discover_tests(repo: Path, runtime: str, name_pattern: str) -> list[str]:
    """Repo-relative test files of ``runtime`` whose path matches ``name_pattern``.

    The whole path is matched so that a directory name counts too
    (``src/go/piperplus/ssml/parser_test.go`` is an SSML test).
    """
    suite = next(s for s in TEST_SUITES if s.runtime == runtime)
    regex = re.compile(name_pattern, re.IGNORECASE)
    found: list[str] = []
    for pattern in suite.globs:
        for path in _glob(repo, pattern):
            rel = path.relative_to(repo).as_posix()
            if regex.search(rel):
                found.append(rel)
    return sorted(set(found))


def _go_test_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return re.findall(r"^func (Test\w+)\(", text, flags=re.MULTILINE)


def _cpp_ctest_names(repo: Path, files: list[str]) -> list[str]:
    cmake = repo / "src" / "cpp" / "tests" / "CMakeLists.txt"
    text = cmake.read_text(encoding="utf-8") if cmake.exists() else ""
    names = []
    for rel in files:
        stem = Path(rel).stem
        if re.search(rf"\b{re.escape(stem)}\b", text):
            names.append(stem)
    return names


def commands_for_tests(repo: Path, runtime: str, files: list[str]) -> list[str]:
    """Shell commands (run from the repository root) that run exactly ``files``."""
    if not files:
        return []
    if runtime == "python":
        groups: dict[str, list[str]] = {}
        for rel in files:
            groups.setdefault(str(Path(rel).parent.as_posix()), []).append(rel)
        return [
            "uv run --no-sync pytest "
            + " ".join(shlex.quote(rel) for rel in group)
            + " --no-cov -q"
            for group in groups.values()
        ]
    if runtime == "rust":
        cmds = []
        by_crate: dict[str, list[str]] = {}
        for rel in files:
            crate_dir = Path(rel).parts[2]
            by_crate.setdefault(RUST_CRATE_DIRS.get(crate_dir, crate_dir), []).append(
                Path(rel).stem
            )
        for crate, stems in by_crate.items():
            targets = " ".join(f"--test {shlex.quote(s)}" for s in stems)
            cmds.append(
                f"(cd src/rust && cargo test -p {shlex.quote(crate)} "
                f"{targets} --no-fail-fast)"
            )
        return cmds
    if runtime == "go":
        by_pkg: dict[tuple[str, str], list[str]] = {}
        for rel in files:
            module = (
                "src/go/phonemize" if rel.startswith("src/go/phonemize/") else "src/go"
            )
            pkg = Path(rel).parent.as_posix()[len(module) :].lstrip("/") or "."
            names = _go_test_names(repo / rel)
            if names:
                by_pkg.setdefault((module, pkg), []).extend(names)
        cmds = []
        selected = set(files)
        for (module, pkg), names in by_pkg.items():
            target = "./" + pkg if pkg != "." else "."
            pkg_dir = repo / module / pkg
            every = {p.relative_to(repo).as_posix() for p in pkg_dir.glob("*_test.go")}
            if every <= selected:
                # Every test file of the package is selected: no -run filter.
                cmds.append(
                    f"(cd {shlex.quote(module)} && go test -count=1 "
                    f"{shlex.quote(target)})"
                )
                continue
            regex = "^(" + "|".join(sorted(set(names))) + ")$"
            cmds.append(
                f"(cd {shlex.quote(module)} && go test -count=1 "
                f"{shlex.quote(target)} -run {shlex.quote(regex)})"
            )
        return cmds
    if runtime == "cs":
        names = sorted({Path(rel).stem for rel in files})
        expr = "|".join(f"FullyQualifiedName~{n}" for n in names)
        return [
            f"dotnet test src/csharp/PiperPlus.sln --nologo --filter {shlex.quote(expr)}"
        ]
    if runtime == "js":
        cmds = []
        for package in ("src/wasm/openjtalk-web", "src/wasm/g2p"):
            mine = [
                rel[len(package) + 1 :]
                for rel in files
                if rel.startswith(package + "/")
            ]
            if mine:
                cmds.append(
                    f"(cd {shlex.quote(package)} && node --test "
                    + " ".join(shlex.quote(path) for path in mine)
                    + ")"
                )
        return cmds
    if runtime == "cpp":
        names = _cpp_ctest_names(repo, files)
        if not names:
            return []
        regex = "^(" + "|".join(names) + ")$"
        return [f"ctest --test-dir build --output-on-failure -R {shlex.quote(regex)}"]
    if runtime == "kotlin":
        tests = " ".join(
            f"--tests {shlex.quote('*.' + Path(rel).stem)}" for rel in files
        )
        return [f"(cd android && gradle :piper-plus-g2p:testReleaseUnitTest {tests})"]
    if runtime == "swift":
        regex = "|".join(Path(rel).stem for rel in files)
        return [f"swift test --filter {shlex.quote(regex)}"]
    raise ValueError(runtime)


# ---------------------------------------------------------------------------
# Gates: scripts/check_*.py with their pre-commit hook or CI workflow
# ---------------------------------------------------------------------------


@dataclass
class Hook:
    id: str
    stage: str
    files: str | None
    exclude: str | None


@dataclass
class Gate:
    script: str
    summary: str
    hooks: list[Hook] = field(default_factory=list)
    workflows: list[str] = field(default_factory=list)
    ci_command: str | None = None
    ci_paths: list[str] = field(default_factory=list)
    triggered_by: list[str] = field(default_factory=list)

    @property
    def triggered(self) -> bool:
        return bool(self.triggered_by)


def _summary(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    except (SyntaxError, UnicodeDecodeError):
        doc = None
    if not doc:
        return ""
    return doc.strip().splitlines()[0].strip()


def _load_yaml(path: Path):
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - depends on the interpreter
        raise SystemExit(
            "PyYAML is required: run with `uv run --no-sync python scripts/cross_runtime_check.py ...`"
        ) from exc
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _hooks_by_script(repo: Path) -> dict[str, list[Hook]]:
    config_path = repo / ".pre-commit-config.yaml"
    if not config_path.exists():
        return {}
    config = _load_yaml(config_path) or {}
    default_stages = config.get("default_stages") or ["pre-commit"]
    result: dict[str, list[Hook]] = {}
    for repo_entry in config.get("repos", []):
        for hook in repo_entry.get("hooks", []) or []:
            entry = (
                str(hook.get("entry", ""))
                + " "
                + " ".join(map(str, hook.get("args", []) or []))
            )
            for script in sorted(
                set(re.findall(r"scripts/(check_[A-Za-z0-9_]+\.py)", entry))
            ):
                stages = hook.get("stages") or default_stages
                result.setdefault(script, []).append(
                    Hook(
                        id=str(hook["id"]),
                        stage=str(stages[0]),
                        files=hook.get("files"),
                        exclude=hook.get("exclude"),
                    )
                )
    return result


def _glob_to_regex(pattern: str) -> re.Pattern:
    """GitHub Actions `paths:` glob (`**` crosses `/`, `*` does not)."""
    out = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def _workflow_paths(workflow: dict) -> list[str] | None:
    """`paths:` of the pull_request / push triggers. None: no filter (runs always)."""
    triggers = workflow.get("on", workflow.get(True))
    if not isinstance(triggers, dict):
        return None
    paths: list[str] = []
    for event in ("pull_request", "push"):
        spec = triggers.get(event)
        if isinstance(spec, dict) and spec.get("paths"):
            paths.extend(str(p) for p in spec["paths"])
        elif event in triggers:
            return None
    return paths or None


def _ci_references(repo: Path) -> dict[str, tuple[list[str], str | None, list[str]]]:
    """script -> (workflows that mention it, `run:` line that calls it, that workflow's paths filter).

    When no workflow line calls the script directly, the paths filters of the
    workflows that mention it are merged, so a change can still be matched.
    """
    mentions: dict[str, list[tuple[str, str | None, list[str] | None]]] = {}
    workflows_dir = repo / ".github" / "workflows"
    for wf_path in (
        sorted(workflows_dir.glob("*.y*ml")) if workflows_dir.exists() else []
    ):
        text = wf_path.read_text(encoding="utf-8")
        scripts = sorted(set(re.findall(r"scripts/(check_[A-Za-z0-9_]+\.py)", text)))
        if not scripts:
            continue
        try:
            workflow = _load_yaml(wf_path) or {}
        except Exception:  # noqa: BLE001 - a broken workflow is actionlint's job
            workflow = {}
        paths = _workflow_paths(workflow) if isinstance(workflow, dict) else None
        for script in scripts:
            command = None
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("run:"):
                    stripped = stripped[len("run:") :].strip()
                if f"scripts/{script}" in stripped and re.match(
                    r"(uv run |python3? )", stripped
                ):
                    command = stripped
                    break
            mentions.setdefault(script, []).append((wf_path.name, command, paths))
    result: dict[str, tuple[list[str], str | None, list[str]]] = {}
    for script, items in mentions.items():
        names = [name for name, _, _ in items]
        with_command = [(cmd, paths) for _, cmd, paths in items if cmd]
        if with_command:
            command, paths = with_command[0]
            result[script] = (names, command, list(paths or []))
        else:
            merged = sorted({p for _, _, paths in items for p in (paths or [])})
            result[script] = (names, None, merged)
    return result


def _matches_hook(path: str, hook: Hook) -> bool:
    if hook.files and not re.search(hook.files, path):
        return False
    if hook.exclude and re.search(hook.exclude, path):
        return False
    return hook.files is not None


def load_gates(repo: Path, changed: list[str]) -> list[Gate]:
    hooks = _hooks_by_script(repo)
    ci = _ci_references(repo)
    gates: list[Gate] = []
    for path in sorted((repo / "scripts").glob("check_*.py")):
        gate = Gate(
            script=path.name, summary=_summary(path), hooks=hooks.get(path.name, [])
        )
        workflows, command, paths = ci.get(path.name, ([], None, []))
        gate.workflows = workflows
        gate.ci_command = command
        gate.ci_paths = paths
        if gate.hooks:
            gate.triggered_by = sorted(
                {f for f in changed for hook in gate.hooks if _matches_hook(f, hook)}
            )
        elif gate.ci_paths:
            regexes = [
                _glob_to_regex(p) for p in gate.ci_paths if not p.startswith("!")
            ]
            gate.triggered_by = sorted(
                {f for f in changed if any(r.match(f) for r in regexes)}
            )
        gates.append(gate)
    return gates


def _local_ci_command(command: str | None) -> str | None:
    """Return a shell-quoted, context-free workflow command or ``None``.

    Workflow ``run:`` text is repository metadata, not a trusted argv.  Only
    simple commands with no shell operators or expressions are safe to replay
    locally; every remaining token is quoted before it is returned.
    """
    if not command or "${{" in command or "$" in command or command.endswith("\\"):
        return None
    if any(char in command for char in "\r\n;&|`<>():"):
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not tokens or tokens[0] not in {"python", "python3", "uv", "uvx"}:
        return None
    return " ".join(shlex.quote(token) for token in tokens)


def _ci_command_is_local(command: str | None) -> bool:
    """Whether a workflow command needs no CI context or shell features."""
    return _local_ci_command(command) is not None


def gate_commands(gate: Gate, changed: list[str]) -> list[str]:
    if gate.hooks:
        files = " ".join(shlex.quote(f) for f in gate.triggered_by or changed)
        return [
            "uvx pre-commit run "
            f"{shlex.quote(hook.id)} --hook-stage {shlex.quote(hook.stage)} "
            f"--files {files}"
            for hook in gate.hooks
        ]
    local_command = _local_ci_command(gate.ci_command)
    if local_command:
        return [re.sub(r"^python3? ", "uv run --no-sync python ", local_command)]
    return []


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _changed(args) -> list[str]:
    return dev_change_scope.changed_files(
        Path(args.repo), base=args.base, fetch=args.fetch
    )


def cmd_touched(args) -> int:
    changed = _changed(args)
    print(
        f"=== runtime targets ({len(RUNTIME_PATHS)}) の touch 状況 ({args.base}...HEAD + 未コミット) ==="
    )
    for label, prefix in RUNTIME_PATHS:
        hits = [f for f in changed if f.startswith(prefix)]
        if hits:
            print(f"  [TOUCHED  ] {label}  ({prefix})  {len(hits)} files")
        else:
            print(f"  [UNTOUCHED] {label}  ({prefix})  <-- 追随確認")
    return 0


def _features(args) -> list[Feature]:
    if args.feature:
        return [f for f in FEATURES if f.key == args.feature]
    return FEATURES


def feature_summary() -> str:
    """One row per feature: spec and the runtimes with and without it.

    Independent of the branch's changes, so the /check-cross-runtime skill
    keeps a copy (tests/scripts/test_cross_runtime_check.py compares them)."""
    lines = [
        "| 機能 | 仕様 | 実装あり | 実装なし |",
        "|---|---|---|---|",
    ]
    for feature in FEATURES:
        have = [r for r, files in feature.runtimes.items() if files]
        missing = [r for r, files in feature.runtimes.items() if not files]
        spec = f"`{feature.spec}`" if feature.spec else "なし"
        lines.append(
            f"| {feature.label} (`{feature.key}`) | {spec} | "
            f"{', '.join(have) or '-'} | {', '.join(missing) or '-'} |"
        )
    return "\n".join(lines)


def cmd_features(args) -> int:
    if args.summary:
        print(feature_summary())
        return 0
    repo = Path(args.repo)
    changed = set(_changed(args))
    for feature in _features(args):
        print(f"### {feature.label}  (`{feature.key}`)")
        print()
        print(
            f"- 仕様: `{feature.spec}`"
            if feature.spec
            else "- 仕様: なし (契約 toml も gate も無い。契約テストと手で確かめる)"
        )
        if feature.gates:
            print("- gate: " + ", ".join(f"`scripts/{g}`" for g in feature.gates))
        print()
        print("| ランタイム | 実装ファイル | 状態 |")
        print("|---|---|---|")
        for runtime, files in feature.runtimes.items():
            note = feature.notes.get(runtime, "")
            if not files:
                print(f"| {runtime} | - | {note or '未実装'} |")
                continue
            cells = []
            for rel in files:
                mark = "" if (repo / rel).exists() else " (MISSING)"
                touched = " **TOUCHED**" if rel in changed else ""
                cells.append(f"`{rel}`{mark}{touched}")
            print(f"| {runtime} | {'<br>'.join(cells)} | {note} |")
        print()
    return 0


def cmd_contract_tests(args) -> int:
    repo = Path(args.repo)
    if args.feature:
        feature = next(f for f in FEATURES if f.key == args.feature)
        pattern, title = feature.test_pattern, feature.label
    else:
        pattern, title = CONTRACT_PATTERN, "契約 / パリティ (`contract|parity`)"
    runtimes = [args.runtime] if args.runtime else RUNTIMES
    print(f"=== {title} のテスト (パス /{pattern}/i) ===")
    failures = 0
    for runtime in runtimes:
        suite = next(s for s in TEST_SUITES if s.runtime == runtime)
        files = discover_tests(repo, runtime, pattern)
        commands = commands_for_tests(repo, runtime, files)
        print(
            f"\n[{runtime}] {len(files)} files"
            + (f"  ({suite.note})" if suite.note else "")
        )
        for rel in files:
            print(f"  - {rel}")
        for command in commands:
            print(f"  $ {command}")
            if args.run and runtime not in ("kotlin", "swift"):
                rc = subprocess.run(
                    command, shell=True, cwd=repo, check=False
                ).returncode
                print(f"  -> exit {rc}")
                failures += rc != 0
    return 1 if failures else 0


def cmd_gates(args) -> int:
    repo = Path(args.repo)
    changed = _changed(args)
    gates = load_gates(repo, changed)
    shown = gates if args.all else [g for g in gates if g.triggered]
    print(
        f"=== scripts/check_*.py: {len(gates)} gates, "
        f"この変更で動くもの {sum(g.triggered for g in gates)} ==="
    )
    print("| gate | 起動元 | この変更で | 概要 |")
    print("|---|---|---|---|")
    for gate in shown:
        if gate.hooks:
            origin = ", ".join(f"pre-commit `{h.id}` ({h.stage})" for h in gate.hooks)
        elif gate.workflows:
            origin = "CI のみ: " + ", ".join(sorted(set(gate.workflows))[:3])
        else:
            origin = "どこからも呼ばれない"
        hit = f"{len(gate.triggered_by)} files" if gate.triggered else "-"
        summary = gate.summary.replace("|", "\\|")[:80]
        print(f"| `{gate.script}` | {origin} | {hit} | {summary} |")
    if not args.run:
        print(
            "\n(`--run` で、この変更で動く gate を実行する。`--all` で全 gate を表示)"
        )
        return 0
    failures = 0
    for gate in [g for g in gates if g.triggered]:
        commands = gate_commands(gate, changed)
        if not commands:
            print(
                f"\n[skip] {gate.script}: CI の文脈が要る ({', '.join(gate.workflows)}) — PR の CI で確かめる"
            )
            continue
        for command in commands:
            print(f"\n$ {command}")
            rc = subprocess.run(command, shell=True, cwd=repo, check=False).returncode
            print(f"-> exit {rc}")
            failures += rc != 0
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(REPO_ROOT))
    parser.add_argument("--base", default=dev_change_scope.DEFAULT_BASE)
    parser.add_argument("--fetch", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("touched")
    features = sub.add_parser("features")
    features.add_argument("--feature", choices=FEATURE_KEYS)
    features.add_argument(
        "--summary",
        action="store_true",
        help="one row per feature (no file list, no change marks)",
    )
    tests = sub.add_parser("contract-tests")
    tests.add_argument("--feature", choices=FEATURE_KEYS)
    tests.add_argument("--runtime", choices=RUNTIMES)
    tests.add_argument("--run", action="store_true")
    gates = sub.add_parser("gates")
    gates.add_argument("--all", action="store_true")
    gates.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    handlers = {
        "touched": cmd_touched,
        "features": cmd_features,
        "contract-tests": cmd_contract_tests,
        "gates": cmd_gates,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
