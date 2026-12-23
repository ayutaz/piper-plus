"""The bash blocks of the dev skills must run on macOS /bin/bash 3.2 and zsh.

check-cross-runtime used ``declare -A`` and ``${!RUNTIME_PATHS[@]}``. Those are
bash 4 features: macOS /bin/bash 3.2 stops with ``declare: -A: invalid option``
and zsh with ``bad substitution`` (Issue #1029).

Every ```bash block of the skills below is

1. scanned for bash-4-only syntax (all OSes),
2. parsed with ``/bin/bash -n`` (bash 3.2 on macOS), and
3. for check-cross-runtime, run with ``/bin/bash`` and with ``zsh`` in a
   throwaway git repository whose ``origin/dev`` is one commit behind HEAD.

A block whose fence is preceded by ``<!-- skill-shell-test: syntax-only -->``
is only scanned and parsed, not run (it runs the gates or the test suites, or
needs network or ``gh``).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / ".claude" / "skills"
CROSS_RUNTIME = SKILLS_DIR / "check-cross-runtime" / "SKILL.md"
PORTABLE_SKILLS = [
    CROSS_RUNTIME,
    SKILLS_DIR / "precheck" / "SKILL.md",
    SKILLS_DIR / "run-tests" / "SKILL.md",
    SKILLS_DIR / "release-prep" / "SKILL.md",
    SKILLS_DIR / "check-runtime-parity" / "SKILL.md",
    SKILLS_DIR / "implement-cross-runtime" / "SKILL.md",
]
SYNTAX_ONLY_MARKER = "<!-- skill-shell-test: syntax-only -->"
FENCE_RE = re.compile(r"^```(?:bash|sh)\n(?P<body>.*?)^```", re.MULTILINE | re.DOTALL)

# Syntax that bash 3.2 or zsh do not have.
BASH4_ONLY = [
    (re.compile(r"\bdeclare\s+-[a-zA-Z]*A"), "declare -A (associative array)"),
    (re.compile(r"\b(?:declare|local|typeset)\s+-[a-zA-Z]*n\b"), "nameref"),
    (re.compile(r"\$\{![A-Za-z_][A-Za-z0-9_]*\[[@*]\]\}"), "${!array[@]}"),
    (re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?:,,|\^\^)\}"), "${var,,} / ${var^^}"),
    (re.compile(r"\b(?:mapfile|readarray)\b"), "mapfile / readarray"),
    (re.compile(r"\|&"), "|&"),
    (re.compile(r"&>>"), "&>>"),
    (re.compile(r"\bcoproc\b"), "coproc"),
    (re.compile(r"\bshopt\s+-s\s+globstar\b"), "globstar"),
]

# Copied into the throwaway repository so the blocks find their helpers.
HELPER_SCRIPTS = ["dev_change_scope.py", "cross_runtime_check.py"]
LEDGER = REPO_ROOT / "docs" / "spec" / "feature-matrix.toml"


def _blocks(path: Path) -> list[tuple[int, str, bool]]:
    """(line number, body, syntax_only) of each bash block."""
    text = path.read_text(encoding="utf-8")
    blocks = []
    for m in FENCE_RE.finditer(text):
        line_no = text.count("\n", 0, m.start()) + 1
        before = text[: m.start()].rstrip("\n").rsplit("\n", 1)[-1].strip()
        blocks.append((line_no, m.group("body"), before == SYNTAX_ONLY_MARKER))
    return blocks


def _all_blocks():
    for path in PORTABLE_SKILLS:
        for line_no, body, syntax_only in _blocks(path):
            yield pytest.param(
                body,
                syntax_only,
                id=f"{path.parent.name}:{line_no}",
            )


def _runnable_cross_runtime_blocks():
    for line_no, body, syntax_only in _blocks(CROSS_RUNTIME):
        if not syntax_only:
            yield pytest.param(body, id=f"check-cross-runtime:{line_no}")


def test_skills_have_bash_blocks():
    assert len(_blocks(CROSS_RUNTIME)) >= 3
    assert list(_runnable_cross_runtime_blocks())


@pytest.mark.parametrize(("body", "syntax_only"), list(_all_blocks()))
def test_no_bash4_only_syntax(body: str, syntax_only: bool):
    found = [name for pattern, name in BASH4_ONLY if pattern.search(body)]
    assert not found, f"bash 3.2 / zsh cannot run: {found}\n{body}"


@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="no /bin/bash")
@pytest.mark.parametrize(("body", "syntax_only"), list(_all_blocks()))
def test_bash_parses_block(body: str, syntax_only: bool):
    result = subprocess.run(
        ["/bin/bash", "-n"], input=body, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Running the check-cross-runtime blocks
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory) -> tuple[Path, dict[str, str]]:
    """A repository where a canonical Python file and a Rust file changed.

    The skill calls ``uv run --no-sync python``; a ``uv`` shim on PATH runs
    this interpreter instead, so the test does not depend on a synced venv.
    """
    root = tmp_path_factory.mktemp("cross-runtime")
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    (repo / "scripts").mkdir()
    for name in HELPER_SCRIPTS:
        src = REPO_ROOT / "scripts" / name
        if src.exists():
            shutil.copy2(src, repo / "scripts" / name)
    for src in sorted((REPO_ROOT / "scripts").glob("check_*.py")):
        shutil.copy2(src, repo / "scripts" / src.name)
    shutil.copy2(REPO_ROOT / ".pre-commit-config.yaml", repo / ".pre-commit-config.yaml")
    # cross_runtime_check.py reads its feature table from the ledger.
    (repo / "docs" / "spec").mkdir(parents=True)
    shutil.copy2(LEDGER, repo / LEDGER.relative_to(REPO_ROOT))
    voice = repo / "src" / "python_run" / "piper_plus" / "voice.py"
    voice.parent.mkdir(parents=True)
    voice.write_text("def synthesize():\n    pass\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    voice.write_text("def synthesize(text):\n    return text\n", encoding="utf-8")
    rust = repo / "src" / "rust" / "piper-core" / "src" / "voice.rs"
    rust.parent.mkdir(parents=True)
    rust.write_text("fn synthesize() {}\n", encoding="utf-8")
    # A G2P change runs the body of the per-language loop of step 5B.
    g2p = repo / "src" / "python" / "g2p" / "piper_plus_g2p" / "swedish.py"
    g2p.parent.mkdir(parents=True)
    g2p.write_text("def phonemize(text):\n    return text\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")

    bin_dir = root / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        '# test shim: `uv run [--no-sync] python ARGS` -> this interpreter\n'
        '[ "$1" = run ] && shift\n'
        '[ "$1" = --no-sync ] && shift\n'
        '[ "$1" = python ] && shift\n'
        f'exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    # A block must never reach GitHub from a test.
    gh = bin_dir / "gh"
    gh.write_text("#!/bin/sh\necho 'gh is disabled in this test' >&2\nexit 1\n", encoding="utf-8")
    gh.chmod(0o755)
    (bin_dir / "python3").symlink_to(sys.executable)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    return repo, env


SHELL_ERRORS = re.compile(
    r"invalid option|bad substitution|command not found|syntax error|"
    r"unbound variable|parse error|Traceback",
)


def _run(shell: list[str], body: str, sandbox) -> subprocess.CompletedProcess:
    repo, env = sandbox
    return subprocess.run(
        [*shell, body], cwd=repo, env=env, capture_output=True, text=True, timeout=120
    )


@pytest.mark.skipif(
    os.name == "nt" or not Path("/bin/bash").exists(), reason="POSIX /bin/bash"
)
@pytest.mark.parametrize("body", list(_runnable_cross_runtime_blocks()))
def test_cross_runtime_block_runs_in_bin_bash(body: str, sandbox):
    result = _run(["/bin/bash", "-c"], body, sandbox)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not SHELL_ERRORS.search(result.stderr), result.stderr


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh is not installed")
@pytest.mark.parametrize("body", list(_runnable_cross_runtime_blocks()))
def test_cross_runtime_block_runs_in_zsh(body: str, sandbox):
    result = _run(["zsh", "-c"], body, sandbox)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not SHELL_ERRORS.search(result.stderr), result.stderr


@pytest.mark.skipif(
    os.name == "nt" or not Path("/bin/bash").exists(), reason="POSIX /bin/bash"
)
def test_touched_table_reports_both_states(sandbox):
    """The runtime table must name both a touched and an untouched target."""
    runnable = "\n".join(b.values[0] for b in _runnable_cross_runtime_blocks())
    result = _run(["/bin/bash", "-c"], runnable, sandbox)
    assert "src/rust/piper-core/" in result.stdout
    assert "TOUCHED" in result.stdout and "UNTOUCHED" in result.stdout, result.stdout
    # The step 5B loop ran for the changed G2P file (no word splitting needed).
    assert "=== swedish (sv) phonemizer" in result.stdout, result.stdout


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh is not installed")
def test_g2p_loop_runs_once_per_file_in_zsh(sandbox):
    runnable = "\n".join(b.values[0] for b in _runnable_cross_runtime_blocks())
    result = _run(["zsh", "-c"], runnable, sandbox)
    assert result.stdout.count("=== swedish (sv) phonemizer") == 1, result.stdout
