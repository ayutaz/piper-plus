#!/usr/bin/env python3
"""Run the steps of one GitHub Actions job outside GitHub Actions.

.circleci/pr-offload.yml runs Actions jobs with this script on a
same-repository pull request (docs/ci/circleci-pilot.md, PR offload): the
`lint` job of lint-gates.yml, the Ubuntu build of test-multilingual-tts.yml
(the reusable build-piper.yml), the Ubuntu jobs of go-ci.yml and csharp-ci.yml
and one Ubuntu leg of python-tests.yml. The steps are read from the workflow
at run time, so the CircleCI job and the Actions job cannot drift: a step
added to the workflow runs on CircleCI too.

What it does, the way the Actions runner does it:

* picks the matrix leg named by ``--matrix KEY=VALUE`` (the leg a pull
  request runs when the offload is off) and, for a job that calls a reusable
  workflow (``uses: ./.github/workflows/...``), runs the callee's job with the
  ``with:`` inputs (typed, with the callee's defaults);
* evaluates each step's ``if:`` (``success()`` is implied when no status
  function is used), ``env:`` and the ``${{ }}`` in ``run:`` (``hashFiles()``
  included);
* runs ``run:`` with the same shell (``bash -e`` by default, ``bash
  --noprofile --norc -eo pipefail`` for ``shell: bash``, a custom ``... {0}``),
  ``working-directory`` (``defaults.run`` included) and ``timeout-minutes``;
* runs a local composite action (``uses: ./.github/actions/...``) step by
  step with its ``inputs`` and ``outputs``;
* keeps ``$GITHUB_OUTPUT`` / ``$GITHUB_ENV`` / ``$GITHUB_PATH`` /
  ``$GITHUB_STEP_SUMMARY`` between steps and records each step's
  ``outcome`` / ``conclusion`` / ``outputs`` for later ``steps.*``.

An action (``uses:``) runs only if it is a local composite action or in
``HANDLERS``: a replacement that does the same with a binary
(markdownlint-cli2, gitleaks, lychee, Go, the .NET SDK, uv), a no-op whose
effect CircleCI already has (checkout), or a step that needs a GitHub token or
GitHub itself and is skipped (comments, Codecov, the Checks tab: the .NET TRX
files become JUnit XML for CircleCI's test results). ``actions/cache`` reports
a hit when every path already exists (CircleCI's ``restore_cache`` put it
there) and saves nothing. Any other action fails the job, and so does a
``run:`` step that would run and reads a value only GitHub has
(``secrets.*``, ``github.token``, the pull request's labels or number): move
such a step to a job that stays on Actions.

``--cpus N`` puts an ``nproc`` that prints N first on the PATH: in a CircleCI
Docker job ``nproc`` reports the host's CPUs, not the resource class's, and
``make -j"$(nproc)"`` then starts dozens of compilers.

Exit status: 1 when a step concluded ``failure``, else 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_job_matrix as m  # noqa: E402
import yaml  # noqa: E402


REPOSITORY = m.REPOSITORY

# A run step that would run must not read these: CircleCI has no GitHub token
# and no pull request payload (docs/ci/circleci-pilot.md).
GITHUB_ONLY = re.compile(
    r"secrets\.|github\.token|pull_request\.labels|pull_request\.number|github\.event\.number"
)

# The tool versions an action bundles, by action ref. A bump of the action
# (Dependabot) fails here until the matching version is added, so the
# CircleCI job never runs a different version than the Actions job.
MARKDOWNLINT_CLI2 = {"v25.1.0": "0.24.2"}  # markdownlint-cli2-action package.json
GITLEAKS_ACTION = {"v3.0.0": "8.24.3"}  # gitleaks-action src/index.js default

_STATUS_FUNCS = re.compile(r"\b(success|failure|always|cancelled)\s*\(", re.I)


@dataclass
class State:
    failed: bool = False
    failures: int = 0
    steps: dict[str, dict] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    results: list[tuple[str, str]] = field(default_factory=list)
    matrix: dict = field(default_factory=dict)
    workspace: Path = field(default_factory=Path.cwd)


_STATE = State()
_BASE_CALL = m._call


def hash_files(workspace: Path, patterns: list[str]) -> str:
    """``hashFiles()``: the SHA-256 of the matched files' SHA-256s, in path
    order; ``''`` when nothing matches (as on Actions)."""
    files: set[Path] = set()
    for raw in patterns:
        for pattern in str(raw).splitlines():
            pattern = pattern.strip()
            if not pattern:
                continue
            negate = pattern.startswith("!")
            found = {
                p
                for p in workspace.glob(pattern.lstrip("!"))
                if p.is_file() and ".git" not in p.relative_to(workspace).parts
            }
            files = files - found if negate else files | found
    if not files:
        return ""
    total = hashlib.sha256()
    for f in sorted(files):
        total.update(hashlib.sha256(f.read_bytes()).digest())
    return total.hexdigest()


def _call(name: str, args: list) -> Any:
    lname = name.lower()
    if lname == "success":
        return not _STATE.failed
    if lname == "failure":
        return _STATE.failed
    if lname == "always":
        return True
    if lname == "cancelled":
        return False
    if lname == "hashfiles":
        return hash_files(_STATE.workspace, [str(a) for a in args])
    return _BASE_CALL(name, args)


m._call = _call


def _shown(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def render(value: Any, ctx: dict) -> Any:
    """``${{ }}`` substituted the way the runner prints values (null is empty)."""
    if isinstance(value, list):
        return [render(v, ctx) for v in value]
    if isinstance(value, dict):
        return {k: render(v, ctx) for k, v in value.items()}
    if not isinstance(value, str):
        return _shown(value) if isinstance(value, (bool, int, float)) else value
    return m._EXPR.sub(lambda mt: _shown(m._Parser(mt.group(1), ctx).parse()), value)


def condition(cond: Any, ctx: dict) -> bool:
    if cond is None:
        return not _STATE.failed
    if isinstance(cond, bool):
        return cond and not _STATE.failed
    text = str(cond).strip()
    whole = m._EXPR.fullmatch(text)
    expr = whole.group(1) if whole else text
    value = m._truthy(m._Parser(expr, ctx).parse())
    if not _STATUS_FUNCS.search(expr):
        value = value and not _STATE.failed
    return value


@dataclass
class Run:
    workspace: Path
    temp: Path
    artifacts: Path
    summary: Path
    sha: str
    base_sha: str
    pr_head_sha: str
    event: str
    cpus: int | None = None

    @property
    def test_results(self) -> Path:
        return self.artifacts.parent / "test-results"


def context(
    run: Run, inputs: dict | None = None, action_path: str | None = None
) -> dict:
    pr = {
        "base": {"ref": "dev", "sha": run.base_sha},
        "head": {
            "repo": {"fork": False, "full_name": REPOSITORY},
            "sha": run.pr_head_sha,
        },
        "draft": False,
    }
    return {
        "github": {
            "event_name": run.event,
            "sha": run.sha,
            "ref": "refs/pull/0/merge",
            "ref_name": "",
            "base_ref": "dev",
            "head_ref": "",
            "repository": REPOSITORY,
            "repository_owner": REPOSITORY.split("/", maxsplit=1)[0],
            "workspace": str(run.workspace),
            "run_id": os.environ.get("CIRCLE_WORKFLOW_JOB_ID", "0"),
            "run_number": os.environ.get("CIRCLE_BUILD_NUM", "0"),
            "run_attempt": "1",
            "server_url": "https://github.com",
            "action_path": action_path or "",
            "event": {"pull_request": pr},
        },
        "inputs": inputs or {},
        "env": dict(_STATE.env),
        "vars": {},
        "runner": {"os": "Linux", "arch": "X64", "temp": str(run.temp)},
        "steps": _STATE.steps,
        "matrix": dict(_STATE.matrix),
        "strategy": {},
        "needs": {},
        "job": {},
    }


def _read_kv_file(path: Path) -> dict[str, str]:
    """``name=value`` and ``name<<DELIM`` ... ``DELIM`` lines."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if "<<" in line and ("=" not in line or line.index("<<") < line.index("=")):
            name, delim = line.split("<<", 1)
            value: list[str] = []
            while i < len(lines) and lines[i] != delim:
                value.append(lines[i])
                i += 1
            i += 1
            out[name] = "\n".join(value)
        elif "=" in line:
            name, value_s = line.split("=", 1)
            out[name] = value_s
    return out


def _base_env(run: Run) -> dict[str, str]:
    env = dict(os.environ)
    env.update(_STATE.env)
    if _STATE.path:
        env["PATH"] = os.pathsep.join([*reversed(_STATE.path), env.get("PATH", "")])
    env.update(
        {
            "CI": "true",
            "GITHUB_WORKSPACE": str(run.workspace),
            "GITHUB_REPOSITORY": REPOSITORY,
            "GITHUB_EVENT_NAME": run.event,
            "GITHUB_SHA": run.sha,
            "GITHUB_REF": "refs/pull/0/merge",
            "GITHUB_RUN_ID": os.environ.get("CIRCLE_WORKFLOW_JOB_ID", "0"),
            "GITHUB_SERVER_URL": "https://github.com",
            "RUNNER_TEMP": str(run.temp),
            "RUNNER_OS": "Linux",
            "GITHUB_STEP_SUMMARY": str(run.summary),
        }
    )
    return env


SHELLS = {
    None: ["bash", "-e", "{0}"],
    "bash": ["bash", "--noprofile", "--norc", "-eo", "pipefail", "{0}"],
    "sh": ["sh", "-e", "{0}"],
    "python": ["python", "{0}"],
}


def shell_command(shell: str | None) -> list[str]:
    """The command of a ``shell:`` value: a known name or a custom
    ``<command> {0}`` (``bash -e {0}``). pwsh / cmd have no runner here."""
    if shell in SHELLS:
        return SHELLS[shell]
    if isinstance(shell, str) and "{0}" in shell:
        parts = shlex.split(shell)
        if parts and parts[0] in ("bash", "sh", "python", "python3"):
            return parts
    raise ValueError(f"unsupported shell {shell!r}")


def _execute(
    run: Run,
    script: str,
    env: dict[str, str],
    shell: str | None,
    cwd: Path,
    timeout: float | None,
) -> tuple[int, dict[str, str]]:
    """Run ``script``; return the exit status and the step's outputs."""
    template = shell_command(shell)
    with tempfile.TemporaryDirectory(dir=run.temp) as tmp:
        tmp_p = Path(tmp)
        script_file = tmp_p / ("step.py" if shell == "python" else "step.sh")
        script_file.write_text(script, encoding="utf-8")
        files = {
            k: tmp_p / k.lower() for k in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH")
        }
        for f in files.values():
            f.touch()
        full_env = {**env, **{k: str(v) for k, v in files.items()}}
        cmd = [part.replace("{0}", str(script_file)) for part in template]
        try:
            rc = subprocess.run(
                cmd, cwd=cwd, env=full_env, timeout=timeout, check=False
            ).returncode
        except subprocess.TimeoutExpired:
            print(f"::error::step timed out after {timeout:.0f} s")
            rc = 124
        _STATE.env.update(_read_kv_file(files["GITHUB_ENV"]))
        for line in files["GITHUB_PATH"].read_text(encoding="utf-8").splitlines():
            if line.strip():
                _STATE.path.append(line.strip())
        return rc, _read_kv_file(files["GITHUB_OUTPUT"])


# ---------------------------------------------------------------------------
# Actions (`uses:`)
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path, attempts: int = 3) -> None:
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "piper-plus-ci"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dest.write_bytes(resp.read())
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"download failed ({exc}); retry {attempt}/{attempts - 1}")
            time.sleep(5 * attempt)


def _ref(uses: str) -> str:
    return uses.split("@", 1)[1] if "@" in uses else ""


def _bin_dir(run: Run) -> Path:
    d = run.temp / "bin"
    d.mkdir(parents=True, exist_ok=True)
    if str(d) not in _STATE.path:
        _STATE.path.append(str(d))
    return d


def act_checkout(run, step, ctx, env):
    print("CircleCI checked out the head merged into dev (checkout-merged-with-dev).")
    return 0, {}


def act_setup_python(run, step, ctx, env):
    want = str(render((step.get("with") or {}).get("python-version", ""), ctx))
    python = shutil.which("python", path=env.get("PATH"))
    have = (
        subprocess.run(
            [python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        ).stdout.strip()
        if python
        else ""
    )
    if want and not (have == want or have.startswith(want + ".")):
        # actions/setup-python puts the wanted Python first on the PATH for
        # the rest of the job (check-test-skips asks for 3.12): do the same
        # with a uv venv (pip seeded), when uv is there.
        uv = shutil.which("uv", path=env.get("PATH"))
        if not uv:
            print(
                f"::error::the image has Python {have}, the workflow wants {want} (no uv to install it)"
            )
            return 1, {}
        venv_dir = run.temp / f"setup-python-{want}"
        if not (venv_dir / "bin" / "python").exists():
            rc = subprocess.run(
                [uv, "venv", "--seed", "--python", want, str(venv_dir)],
                env=env,
                check=False,
            ).returncode
            if rc != 0:
                return rc, {}
        _STATE.path.append(str(venv_dir / "bin"))
        print(f"Python {want} from uv in {venv_dir} (the image has {have})")
        return 0, {"python-version": want}
    print(f"Python {have} (workflow: {want})")
    return 0, {"python-version": have}


def _resolve(run: Run, raw: str) -> Path:
    p = Path(os.path.expanduser(raw))
    return p if p.is_absolute() else run.workspace / p


def _present(path: Path) -> bool:
    if path.is_dir():
        return any(path.iterdir())
    return path.is_file()


def act_cache(run, step, ctx, env):
    """No Actions cache here. A restore is a hit when every path is already
    there (CircleCI's restore_cache put it there before this runner started);
    a save keeps nothing (the CircleCI job lists what save_cache keeps)."""
    w = render(step.get("with") or {}, ctx)
    key = str(w.get("key") or "")
    if str(step.get("uses", "")).split("@", 1)[0].endswith("/save"):
        print("No Actions cache on CircleCI: nothing saved.")
        return 0, {}
    paths = [
        _resolve(run, p.strip())
        for p in str(w.get("path", "")).splitlines()
        if p.strip() and not p.strip().startswith("!")
    ]
    if paths and all(_present(p) for p in paths):
        print(f"Cache hit: {', '.join(map(str, paths))} restored by CircleCI.")
        return 0, {
            "cache-hit": "true",
            "cache-primary-key": key,
            "cache-matched-key": key,
        }
    print("No Actions cache on CircleCI: a cache miss.")
    return 0, {"cache-hit": "false", "cache-primary-key": key}


def act_upload_artifact(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    dest = run.artifacts / str(w.get("name") or "artifact")
    dest.mkdir(parents=True, exist_ok=True)
    found = 0
    for raw in str(w.get("path", "")).splitlines():
        pattern = os.path.expanduser(raw.strip())
        if not pattern or pattern.startswith("!"):
            continue
        p = Path(pattern)
        matches = (
            [p]
            if p.is_absolute() and p.exists()
            else sorted(Path("/").glob(pattern.lstrip("/")))
            if p.is_absolute()
            else sorted(run.workspace.glob(pattern))
        )
        for src in matches:
            try:
                rel = src.relative_to(run.workspace)
            except ValueError:
                rel = Path(src.name)
            target = dest / rel
            if src.is_dir():
                shutil.copytree(src, target, dirs_exist_ok=True)
                found += sum(1 for f in target.rglob("*") if f.is_file())
            elif src.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                found += 1
    print(f"kept {found} file(s) in {dest} (CircleCI artifacts)")
    if found == 0 and str(w.get("if-no-files-found", "warn")) == "error":
        print("::error::no files found")
        return 1, {}
    return 0, {}


def act_skip_comment(run, step, ctx, env):
    print(
        "Skipped: a pull request comment needs a GitHub token. The report is in the log above."
    )
    return None, {}


def act_markdownlint(run, step, ctx, env):
    ref = _ref(step["uses"])
    version = MARKDOWNLINT_CLI2.get(ref)
    if version is None:
        print(
            f"::error::add the markdownlint-cli2 version of markdownlint-cli2-action@{ref} to MARKDOWNLINT_CLI2"
        )
        return 1, {}
    w = render(step.get("with") or {}, ctx)
    sep = str(w.get("separator") or "\n")
    globs = [
        g.strip()
        for g in str(w.get("globs", "*.{md,markdown}")).split(sep)
        if g.strip()
    ]
    cmd = ["npx", "--yes", f"markdownlint-cli2@{version}", *globs]
    if w.get("config"):
        cmd += ["--config", str(w["config"])]
    if str(w.get("fix", "false")).lower() == "true":
        cmd.append("--fix")
    print("+ " + shlex.join(cmd))
    return subprocess.run(cmd, cwd=run.workspace, env=env, check=False).returncode, {}


def _gitleaks(run: Run, version: str) -> Path:
    exe = run.temp / f"gitleaks-{version}" / "gitleaks"
    if exe.exists():
        return exe
    exe.parent.mkdir(parents=True, exist_ok=True)
    archive = f"gitleaks_{version}_linux_x64.tar.gz"
    base = f"https://github.com/gitleaks/gitleaks/releases/download/v{version}"
    _download(f"{base}/{archive}", exe.parent / archive)
    _download(f"{base}/gitleaks_{version}_checksums.txt", exe.parent / "checksums.txt")
    subprocess.run(
        f"grep ' {archive}$' checksums.txt | sha256sum --check --strict && tar -xzf {archive} gitleaks",
        shell=True,
        cwd=exe.parent,
        check=True,
    )
    return exe


def act_gitleaks(run, step, ctx, env):
    ref = _ref(step["uses"])
    version = GITLEAKS_ACTION.get(ref)
    if version is None:
        print(
            f"::error::add the gitleaks version of gitleaks-action@{ref} to GITLEAKS_ACTION"
        )
        return 1, {}
    exe = _gitleaks(run, version)
    # gitleaks-action on a pull request scans the pull request's commits
    # (`--no-merges --first-parent <first>^..<last>`); without the API, the
    # same commits are the ones between the fork point and the head.
    base = subprocess.check_output(
        ["git", "merge-base", run.pr_head_sha, run.base_sha],
        cwd=run.workspace,
        text=True,
    ).strip()
    cmd = [
        str(exe),
        "detect",
        "--redact",
        "-v",
        "--exit-code=2",
        f"--log-opts=--no-merges --first-parent {base}..{run.pr_head_sha}",
    ]
    print("+ " + shlex.join(cmd))
    rc = subprocess.run(cmd, cwd=run.workspace, env=env, check=False).returncode
    return rc, {"exit-code": str(rc)}


def _lychee(run: Run, version: str) -> None:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        raise ValueError(f"lycheeVersion must be pinned (vX.Y.Z), got {version!r}")
    exe = _bin_dir(run) / "lychee"
    if exe.exists():
        return
    work = run.temp / "lychee-download"
    work.mkdir(parents=True, exist_ok=True)
    # The musl build is static: the gnu build needs GLIBC_2.38+, which the
    # CircleCI image (Ubuntu 22.04) does not have, and every lychee step then
    # failed to start (PR #1438).
    name = "lychee-x86_64-unknown-linux-musl.tar.gz"
    base = f"https://github.com/lycheeverse/lychee/releases/download/lychee-{version}"
    _download(f"{base}/{name}", work / name)
    _download(f"{base}/{name}.sha256", work / f"{name}.sha256")
    want = (work / f"{name}.sha256").read_text(encoding="utf-8").split()[0].lower()
    got = hashlib.sha256((work / name).read_bytes()).hexdigest()
    if got != want:
        raise ValueError(f"{name}: sha256 {got}, release says {want}")
    subprocess.run(["tar", "-xzf", name], cwd=work, check=True)
    found = next((p for p in work.rglob("lychee") if p.is_file()), None)
    if found is None:
        raise FileNotFoundError("no lychee binary in the archive")
    shutil.copy2(found, exe)
    exe.chmod(0o755)


def act_lychee(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    _lychee(run, str(w.get("lycheeVersion", "")))
    env = {**env, "PATH": os.pathsep.join([str(_bin_dir(run)), env.get("PATH", "")])}
    args = str(w.get("args", "")).replace("\n", " ")
    fmt = "" if "--format " in args else f"--format {w.get('format', 'markdown')}"
    out = run.temp / "lychee-out.md"
    # lychee-action's entrypoint.sh: `eval lychee ${FORMAT} --output ... ${ARGS}`.
    rc = subprocess.run(
        ["bash", "-c", f"eval lychee {fmt} --output {shlex.quote(str(out))} {args}"],
        cwd=run.workspace,
        env=env,
        check=False,
    ).returncode
    text = out.read_text(encoding="utf-8") if out.exists() else ""
    print(text)
    empty = str(w.get("failIfEmpty", "true")).lower() == "true" and re.search(
        r"Total\s+\|\s+0", text
    )
    report = run.workspace / str(w.get("output") or "lychee/out.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    if str(w.get("jobSummary", "false")).lower() == "true":
        with run.summary.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    outputs = {"exit_code": str(rc)}
    if empty:
        print("No links were found.")
        return 1, outputs
    if str(w.get("fail", "true")).lower() == "true":
        return rc, outputs
    return 0, outputs


def _tool_cache() -> Path:
    """Where Go / the .NET SDK / uv are installed; the CircleCI job keeps it
    with save_cache so a pull request does not download them every time."""
    d = Path(
        os.environ.get("RUN_STEPS_TOOL_CACHE")
        or Path.home() / ".cache" / "run-workflow-job-steps"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def _go_version_wanted(run: Run, w: dict) -> str:
    want = str(w.get("go-version") or "").strip()
    if want:
        return want
    vfile = str(w.get("go-version-file") or "").strip()
    if not vfile:
        return ""
    text = (run.workspace / vfile).read_text(encoding="utf-8")
    if Path(vfile).name == "go.mod":
        found = re.search(r"^go\s+(\S+)", text, re.M)
        return found.group(1) if found else ""
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def _go_matches(have: str, want: str) -> bool:
    """``go1.26.3`` satisfies ``1.26`` and ``1.26.3`` (setup-go's ``1.26``
    is the newest 1.26.x; a cached 1.26.x is what it uses too)."""
    have = have.removeprefix("go")
    return have == want or have.startswith(want + ".")


def act_setup_go(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    want = _go_version_wanted(run, w)
    if not want:
        print("::error::setup-go: no go-version / go-version-file")
        return 1, {}
    if want in ("stable", "oldstable") or not re.fullmatch(r"\d+\.\d+(\.\d+)?", want):
        print(
            f"::error::setup-go: version {want!r} is not supported here (a pull request runs the pinned Go)"
        )
        return 1, {}
    go = shutil.which("go", path=env.get("PATH"))
    if go:
        have = subprocess.run(
            [go, "env", "GOVERSION"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        ).stdout.strip()
        if _go_matches(have, want):
            print(f"{have} on the PATH (workflow: {want})")
            return 0, {"go-version": have.removeprefix("go")}
    with urllib.request.urlopen(
        urllib.request.Request(
            "https://go.dev/dl/?mode=json&include=all",
            headers={"User-Agent": "piper-plus-ci"},
        ),
        timeout=60,
    ) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:  # newest first
        if not rel.get("stable") or not _go_matches(rel["version"], want):
            continue
        archive = next(
            (
                f
                for f in rel.get("files", [])
                if f.get("os") == "linux"
                and f.get("arch") == "amd64"
                and f.get("kind") == "archive"
            ),
            None,
        )
        if archive:
            break
    else:
        print(f"::error::setup-go: no Go release matches {want}")
        return 1, {}
    version = rel["version"]
    root = _tool_cache() / "go" / version
    if not (root / "go" / "bin" / "go").exists():
        root.mkdir(parents=True, exist_ok=True)
        tarball = root / archive["filename"]
        _download(f"https://go.dev/dl/{archive['filename']}", tarball)
        got = hashlib.sha256(tarball.read_bytes()).hexdigest()
        if got != archive["sha256"]:
            raise ValueError(
                f"{archive['filename']}: sha256 {got}, go.dev says {archive['sha256']}"
            )
        subprocess.run(["tar", "-xzf", str(tarball), "-C", str(root)], check=True)
        tarball.unlink()
    _STATE.path.append(str(root / "go" / "bin"))
    gopath = Path(os.environ.get("GOPATH") or Path.home() / "go")
    _STATE.path.append(str(gopath / "bin"))
    print(f"{version} in {root} (workflow: {want})")
    return 0, {"go-version": version.removeprefix("go")}


def act_setup_dotnet(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    want = str(w.get("dotnet-version") or "").strip()
    if not re.fullmatch(r"\d+\.\d+(\.(x|\d+))?", want):
        print(f"::error::setup-dotnet: dotnet-version {want!r} is not supported here")
        return 1, {}
    prefix = want[:-2] if want.endswith(".x") else want
    root = _tool_cache() / "dotnet"
    # ~/.dotnet/tools is on the Actions runner's PATH (dotnet tool install -g).
    _STATE.path.append(str(Path.home() / ".dotnet" / "tools"))
    for candidate in (shutil.which("dotnet", path=env.get("PATH")), root / "dotnet"):
        if not candidate or not Path(candidate).exists():
            continue
        sdks = subprocess.run(
            [str(candidate), "--list-sdks"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        ).stdout.split()
        have = [s for s in sdks if s == prefix or s.startswith(prefix + ".")]
        if have:
            dotnet_root = Path(candidate).resolve().parent
            _STATE.path.append(str(dotnet_root))
            _STATE.env["DOTNET_ROOT"] = str(dotnet_root)
            print(f".NET SDK {have[-1]} in {dotnet_root} (workflow: {want})")
            return 0, {"dotnet-version": have[-1]}
    script = _tool_cache() / "dotnet-install.sh"
    _download("https://dot.net/v1/dotnet-install.sh", script)
    which = (
        ["--channel", prefix]
        if want.endswith(".x") or want.count(".") == 1
        else ["--version", want]
    )
    rc = subprocess.run(
        ["bash", str(script), *which, "--install-dir", str(root), "--no-path"],
        env=env,
        check=False,
    ).returncode
    if rc != 0:
        return rc, {}
    _STATE.path.append(str(root))
    _STATE.env["DOTNET_ROOT"] = str(root)
    out = subprocess.run(
        [str(root / "dotnet"), "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    ).stdout.strip()
    print(f".NET SDK {out} installed in {root} (workflow: {want})")
    return 0, {"dotnet-version": out}


def act_setup_uv(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    version = str(w.get("version") or "").strip()
    uv = shutil.which("uv", path=env.get("PATH"))
    if not uv:
        bin_dir = _tool_cache() / "uv" / (version or "latest")
        if not (bin_dir / "uv").exists():
            script = _tool_cache() / "uv-install.sh"
            url = (
                f"https://astral.sh/uv/{version}/install.sh"
                if version
                else "https://astral.sh/uv/install.sh"
            )
            _download(url, script)
            subprocess.run(
                ["sh", str(script)],
                env={**env, "UV_INSTALL_DIR": str(bin_dir), "UV_NO_MODIFY_PATH": "1"},
                check=True,
            )
        uv = str(bin_dir / "uv")
        _STATE.path.append(str(bin_dir))
    have = subprocess.run(
        [uv, "--version"], capture_output=True, text=True, check=False
    ).stdout.split()
    print(f"uv {' '.join(have[1:2])} (the uv cache of the action is not used here)")
    return 0, {"uv-version": have[1] if len(have) > 1 else "", "cache-hit": "false"}


def act_skip_codecov(run, step, ctx, env):
    print(
        "Skipped: the Codecov upload (continue-on-error on Actions; no check reads it)."
    )
    return None, {}


_TRX_NS = {"t": "http://microsoft.com/schemas/VisualStudio/TeamTest/2010"}


def _trx_seconds(text: str | None) -> float:
    if not text:
        return 0.0
    hours, minutes, seconds = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def trx_to_junit(trx: Path) -> str:
    """A .NET TRX file as JUnit XML, the format CircleCI reads."""
    import xml.etree.ElementTree as ET

    root = ET.parse(trx).getroot()
    classes = {
        d.get("id"): (d.find("t:TestMethod", _TRX_NS).get("className") or "")
        for d in root.iterfind(".//t:TestDefinitions/t:UnitTest", _TRX_NS)
        if d.find("t:TestMethod", _TRX_NS) is not None
    }
    suite = ET.Element("testsuite", name=trx.parent.parent.name or trx.stem)
    counts = {"tests": 0, "failures": 0, "skipped": 0}
    for res in root.iterfind(".//t:Results/t:UnitTestResult", _TRX_NS):
        counts["tests"] += 1
        case = ET.SubElement(
            suite,
            "testcase",
            classname=classes.get(res.get("testId"), ""),
            name=res.get("testName", ""),
            time=f"{_trx_seconds(res.get('duration')):.3f}",
        )
        outcome = res.get("outcome", "")
        if outcome == "Failed":
            counts["failures"] += 1
            message = res.findtext(".//t:ErrorInfo/t:Message", "", _TRX_NS)
            trace = res.findtext(".//t:ErrorInfo/t:StackTrace", "", _TRX_NS)
            ET.SubElement(
                case, "failure", message=message[:500]
            ).text = f"{message}\n{trace}"
        elif outcome != "Passed":
            counts["skipped"] += 1
            ET.SubElement(case, "skipped", message=outcome)
    for k, v in counts.items():
        suite.set(k, str(v))
    return ET.tostring(suite, encoding="unicode")


def act_test_reporter(run, step, ctx, env):
    """dorny/test-reporter writes to the Checks tab (a token). For
    ``reporter: dotnet-trx`` write the results as JUnit XML for CircleCI's
    store_test_results instead; other reporters are skipped."""
    w = render(step.get("with") or {}, ctx)
    if str(w.get("reporter")) != "dotnet-trx":
        print(
            f"Skipped: test-reporter {w.get('reporter')!r} has no CircleCI replacement."
        )
        return None, {}
    dest = run.test_results / re.sub(
        r"[^A-Za-z0-9_.-]+", "-", str(w.get("name") or "tests")
    )
    dest.mkdir(parents=True, exist_ok=True)
    found = 0
    for pattern in str(w.get("path", "")).split(","):
        for trx in sorted(run.workspace.glob(pattern.strip())):
            if trx.is_file():
                found += 1
                (dest / f"{found}-{trx.parent.parent.name}.xml").write_text(
                    trx_to_junit(trx), encoding="utf-8"
                )
    print(f"{found} TRX file(s) written as JUnit XML to {dest} (CircleCI test results)")
    return 0, {}


HANDLERS = {
    "actions/checkout": act_checkout,
    "actions/setup-go": act_setup_go,
    "actions/setup-dotnet": act_setup_dotnet,
    "astral-sh/setup-uv": act_setup_uv,
    "codecov/codecov-action": act_skip_codecov,
    "dorny/test-reporter": act_test_reporter,
    "actions/setup-python": act_setup_python,
    "actions/cache": act_cache,
    "actions/cache/restore": act_cache,
    "actions/cache/save": act_cache,
    "actions/upload-artifact": act_upload_artifact,
    "DavidAnson/markdownlint-cli2-action": act_markdownlint,
    "gitleaks/gitleaks-action": act_gitleaks,
    "lycheeverse/lychee-action": act_lychee,
    "marocchino/sticky-pull-request-comment": act_skip_comment,
    "actions/github-script": act_skip_comment,
}


def handler_for(uses: str):
    return HANDLERS.get(uses.split("@", 1)[0])


# ---------------------------------------------------------------------------


def _record(
    step: dict, outcome: str, outputs: dict[str, str], prefix: str = ""
) -> None:
    conclusion = outcome
    if outcome == "failure" and step.get("continue-on-error") is True:
        conclusion = "success"
    if conclusion == "failure":
        _STATE.failed = True
        _STATE.failures += 1
    sid = step.get("id")
    if sid:
        _STATE.steps[sid] = {
            "outcome": outcome,
            "conclusion": conclusion,
            "outputs": outputs,
        }
    _STATE.results.append(
        (prefix + str(sid or step.get("name") or step.get("uses") or "run"), outcome)
    )


def _load_action(run: Run, uses: str) -> tuple[Path, dict] | None:
    """A local composite action (``./.github/actions/<name>``), or None."""
    base = run.workspace / uses.removeprefix("./")
    for name in ("action.yml", "action.yaml"):
        if (base / name).is_file():
            doc = yaml.safe_load((base / name).read_text(encoding="utf-8"))
            runs = (doc or {}).get("runs") or {}
            if runs.get("using") == "composite":
                return base, doc
    return None


def _action_inputs(action: dict, step: dict, ctx: dict) -> dict:
    inputs: dict[str, Any] = {}
    for name, spec in (action.get("inputs") or {}).items():
        default = (spec or {}).get("default", "")
        inputs[name] = _shown(render(default, ctx))
    for name, value in render(step.get("with") or {}, ctx).items():
        inputs[name] = _shown(value)
    return inputs


# An env value that only hands `github.token` to a script as GITHUB_TOKEN /
# GH_TOKEN, for an optional use (ort-cache's Download step: the fallback of
# download_ort_android.sh), is set empty here instead of failing the step; a
# script that needs the token then fails on its own. `secrets.*` never is.
OPTIONAL_TOKEN_ENV = frozenset({"GITHUB_TOKEN", "GH_TOKEN"})


def _github_only(step: dict) -> bool:
    env = {
        k: v
        for k, v in (step.get("env") or {}).items()
        if not (
            k in OPTIONAL_TOKEN_ENV
            and "secrets." not in str(v)
            and not GITHUB_ONLY.search(str(v).replace("github.token", ""))
        )
    }
    raw = json.dumps({"run": step.get("run"), "env": env, "if": step.get("if")})
    return bool(GITHUB_ONLY.search(raw))


def run_composite(
    run: Run, step: dict, ctx: dict, outer_env: dict, prefix: str
) -> tuple[int | None, dict[str, str]]:
    """Run a local composite action's steps in their own ``steps`` scope."""
    loaded = _load_action(run, str(step["uses"]))
    if loaded is None:
        print(f"::error::{step['uses']}: not a local composite action")
        return 1, {}
    base, action = loaded
    inputs = _action_inputs(action, step, ctx)
    saved_steps, failures = _STATE.steps, _STATE.failures
    _STATE.steps = {}
    try:
        for inner in action["runs"].get("steps") or []:
            run_step(
                run, inner, outer_env, inputs, action_path=str(base), prefix=prefix
            )
        inner_ctx = context(run, inputs, str(base))
        outputs = {
            name: _shown(render((spec or {}).get("value", ""), inner_ctx))
            for name, spec in (action.get("outputs") or {}).items()
        }
    finally:
        _STATE.steps = saved_steps
    # An inner failure fails the composite step; that step's own conclusion
    # (continue-on-error) then decides for the job (run_step records it).
    failed = _STATE.failures > failures
    _STATE.failures = failures
    return (1 if failed else 0), outputs


def run_step(
    run: Run,
    step: dict,
    wf_env: dict,
    inputs: dict,
    defaults: dict | None = None,
    action_path: str | None = None,
    prefix: str = "",
) -> None:
    label = step.get("name") or step.get("uses") or step.get("id") or "run"
    ctx = context(run, inputs, action_path)
    if not condition(step.get("if"), ctx):
        print(f"\n== skip: {prefix}{label}")
        _record(step, "skipped", {}, prefix)
        return
    print(f"\n== {prefix}{label}", flush=True)
    step_env = {k: _shown(v) for k, v in render(wf_env, ctx).items()}
    step_env.update(
        {k: _shown(v) for k, v in render(step.get("env") or {}, ctx).items()}
    )
    env = {**_base_env(run), **step_env}
    timeout = (
        float(render(step["timeout-minutes"], ctx)) * 60
        if step.get("timeout-minutes")
        else None
    )
    if "uses" in step:
        uses = str(step["uses"])
        if uses.startswith("./"):
            failed_before = _STATE.failed
            rc, outputs = run_composite(
                run, step, ctx, step_env, f"{prefix}{step.get('id') or label} / "
            )
            _STATE.failed = failed_before
            _record(step, "success" if rc == 0 else "failure", outputs, prefix)
            return
        handler = handler_for(uses)
        if handler is None:
            print(
                f"::error::no CircleCI replacement for {uses}: add one to HANDLERS or move the step to a job that stays on Actions"
            )
            _record(step, "failure", {}, prefix)
            return
        try:
            rc, outputs = handler(run, step, ctx, env)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"::error::{uses}: {exc}")
            rc, outputs = 1, {}
        _record(
            step,
            "skipped" if rc is None else "success" if rc == 0 else "failure",
            outputs,
            prefix,
        )
        return
    if _github_only(step):
        print(
            f"::error::{label} reads a value only GitHub Actions has (token / labels / PR number): move it to a job that stays on Actions"
        )
        _record(step, "failure", {}, prefix)
        return
    defaults = defaults or {}
    script = render(str(step["run"]), ctx)
    workdir = step.get("working-directory") or defaults.get("working-directory") or "."
    cwd = run.workspace / str(render(workdir, ctx))
    shell = step.get("shell") or defaults.get("shell")
    try:
        rc, outputs = _execute(run, script, env, shell, cwd, timeout)
    except ValueError as exc:
        print(f"::error::{label}: {exc}")
        rc, outputs = 1, {}
    _record(step, "success" if rc == 0 else "failure", outputs, prefix)


def _plan_steps(
    run: Run,
    steps: list[dict],
    inputs: dict,
    defaults: dict,
    action_path: str | None,
    prefix: str,
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for step in steps:
        label = prefix + str(
            step.get("id") or step.get("name") or step.get("uses") or "run"
        )
        ctx = context(run, inputs, action_path)
        if not condition(step.get("if"), ctx):
            out.append((label, "skip"))
            continue
        if "uses" in step:
            uses = str(step["uses"])
            loaded = _load_action(run, uses) if uses.startswith("./") else None
            if loaded is not None:
                base, action = loaded
                out.append((label, f"composite:{uses}"))
                saved = _STATE.steps
                _STATE.steps = {}
                try:
                    out += _plan_steps(
                        run,
                        action["runs"].get("steps") or [],
                        _action_inputs(action, step, ctx),
                        {},
                        str(base),
                        f"{label} / ",
                    )
                finally:
                    _STATE.steps = saved
            else:
                kind = "uses" if handler_for(uses) else "unsupported"
                out.append((label, f"{kind}:{uses.split('@', 1)[0]}"))
        elif _github_only(step):
            out.append((label, "github-only"))
        else:
            shell = step.get("shell") or defaults.get("shell")
            try:
                shell_command(shell)
                out.append((label, "run"))
            except ValueError:
                out.append((label, f"unsupported:shell {shell}"))
        if step.get("id"):
            _STATE.steps[step["id"]] = {
                "outcome": "success",
                "conclusion": "success",
                "outputs": {},
            }
    return out


def _job_defaults(doc: dict, job: dict) -> dict:
    return {
        **((doc.get("defaults") or {}).get("run") or {}),
        **((job.get("defaults") or {}).get("run") or {}),
    }


def plan(
    run: Run,
    doc: dict,
    job_id: str,
    inputs: dict | None = None,
    matrix: dict | None = None,
) -> list[tuple[str, str]]:
    """What each step would do if every earlier step succeeded, without running
    anything: ``run``, ``skip``, ``uses:<action>``, ``composite:<action>``
    (followed by its steps), or a problem (``unsupported:<action or shell>`` /
    ``github-only``)."""
    saved = (_STATE.failed, _STATE.steps, _STATE.matrix, _STATE.workspace)
    try:
        _STATE.failed, _STATE.steps = False, {}
        _STATE.matrix, _STATE.workspace = dict(matrix or {}), run.workspace
        job = doc["jobs"][job_id]
        return _plan_steps(
            run, job.get("steps") or [], inputs or {}, _job_defaults(doc, job), None, ""
        )
    finally:
        _STATE.failed, _STATE.steps, _STATE.matrix, _STATE.workspace = saved


def _cpus_shim(run: Run) -> None:
    """``nproc`` printing ``run.cpus``, first on the PATH."""
    shim = run.temp / "cpus-shim"
    shim.mkdir(parents=True, exist_ok=True)
    exe = shim / "nproc"
    exe.write_text(f"#!/bin/sh\necho {int(run.cpus)}\n", encoding="utf-8")
    exe.chmod(0o755)
    _STATE.path.append(str(shim))


def run_job(
    run: Run,
    doc: dict,
    job_id: str,
    inputs: dict | None = None,
    matrix: dict | None = None,
) -> int:
    _STATE.__init__()
    _STATE.workspace = run.workspace
    job = doc["jobs"][job_id]
    if "uses" in job:
        raise ValueError(f"{job_id}: a reusable-workflow call; resolve_job() it first")
    if "strategy" in job and matrix is None:
        raise ValueError(f"{job_id}: a matrix job needs --matrix")
    _STATE.matrix = dict(matrix or {})
    if run.cpus:
        _cpus_shim(run)
    wf_env = {**(doc.get("env") or {}), **(job.get("env") or {})}
    defaults = _job_defaults(doc, job)
    for step in job.get("steps") or []:
        run_step(run, step, wf_env, inputs or {}, defaults)
    print("\n| step | outcome |\n|---|---|")
    for name, outcome in _STATE.results:
        print(f"| {name} | {outcome} |")
    failed = [n for n, o in _STATE.results if o == "failure"]
    if _STATE.failed:
        print(f"\n{len(failed)} step(s) failed: {', '.join(failed)}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# Choosing the job: matrix leg and reusable workflow
# ---------------------------------------------------------------------------


def select_matrix(job: dict, given: dict[str, str]) -> dict:
    """The matrix leg whose values are ``given``, among the legs a
    same-repository pull request to dev runs while the offload is off
    (``vars.CIRCLECI_PR_OFFLOAD == 'false'``): the leg CircleCI replaces."""
    spec = (job.get("strategy") or {}).get("matrix")
    if spec is None:
        if given:
            raise ValueError("the job has no matrix; drop --matrix")
        return {}
    ctx = m._context("pull_request", {})
    ctx["vars"] = {"CIRCLECI_PR_OFFLOAD": "false"}
    legs = m.expand_matrix(spec, ctx)
    found = [
        leg for leg in legs if all(_shown(leg.get(k)) == v for k, v in given.items())
    ]
    if len(found) != 1:
        raise ValueError(
            f"--matrix {given} matches {len(found)} of the pull request legs {legs}"
        )
    return found[0]


def _typed_input(spec: dict, value: Any) -> Any:
    kind = (spec or {}).get("type")
    if kind == "boolean" and isinstance(value, str):
        return value.strip().lower() == "true"
    if kind == "number" and isinstance(value, str) and value.strip():
        return float(value) if "." in value else int(value)
    return value


def resolve_job(
    run: Run, doc: dict, job_id: str, given_matrix: dict[str, str]
) -> tuple[dict, str, dict, dict | None]:
    """``(doc, job_id, inputs, matrix)`` of the steps to run. A caller of a
    local reusable workflow resolves to the callee's job, with the ``with:``
    values (evaluated for the chosen matrix leg) over the callee's defaults."""
    job = doc["jobs"][job_id]
    matrix = (
        select_matrix(job, given_matrix) if "strategy" in job or given_matrix else None
    )
    uses = job.get("uses")
    if not uses:
        return doc, job_id, {}, matrix
    if not str(uses).startswith("./.github/workflows/"):
        raise ValueError(
            f"{job_id}: only local reusable workflows are supported ({uses})"
        )
    callee = yaml.safe_load(
        (run.workspace / uses.removeprefix("./")).read_text(encoding="utf-8")
    )
    saved = _STATE.matrix
    _STATE.matrix = dict(matrix or {})
    try:
        ctx = context(run)
        given = {k: m.evaluate(v, ctx) for k, v in (job.get("with") or {}).items()}
    finally:
        _STATE.matrix = saved
    specs = (m._triggers(callee).get("workflow_call") or {}).get("inputs") or {}
    inputs = {name: (spec or {}).get("default") for name, spec in specs.items()}
    for name, value in given.items():
        if name not in specs:
            raise ValueError(f"{uses} has no input {name!r}")
        inputs[name] = _typed_input(specs[name], value)
    jobs = callee.get("jobs") or {}
    if len(jobs) != 1:
        raise ValueError(f"{uses}: callees with {len(jobs)} jobs are not supported")
    (callee_job,) = jobs
    if "strategy" in jobs[callee_job] or "uses" in jobs[callee_job]:
        raise ValueError(
            f"{uses}: a matrix or nested call in the callee is not supported"
        )
    return callee, callee_job, inputs, {}


def _matrix_args(values: list[str]) -> dict[str, str]:
    out = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--matrix wants KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workflow", type=Path, required=True)
    p.add_argument("--job", required=True)
    p.add_argument(
        "--matrix",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="the matrix leg to run (repeat for each key)",
    )
    p.add_argument(
        "--cpus",
        type=int,
        help="the resource class's vCPUs: an nproc that prints it goes first on the PATH",
    )
    p.add_argument("--event", default="pull_request", choices=("pull_request",))
    p.add_argument(
        "--base-sha",
        required=True,
        help="github.event.pull_request.base.sha (the dev the head was merged with)",
    )
    p.add_argument(
        "--pr-head-sha", required=True, help="the pull request head before the merge"
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="artifacts, JUnit test results, the step summary and RUNNER_TEMP (tmp/)",
    )
    p.add_argument(
        "--plan", action="store_true", help="print what each step would do; run nothing"
    )
    args = p.parse_args(argv)
    workspace = Path.cwd()
    out = args.out_dir.resolve()
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    (out / "test-results").mkdir(parents=True, exist_ok=True)
    temp = out / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    summary = out / "artifacts" / "step-summary.md"
    summary.touch()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run = Run(
        workspace,
        temp,
        out / "artifacts",
        summary,
        sha,
        args.base_sha,
        args.pr_head_sha,
        args.event,
        args.cpus,
    )
    doc = yaml.safe_load(args.workflow.read_text(encoding="utf-8"))
    _STATE.workspace = workspace
    doc, job_id, inputs, matrix = resolve_job(
        run, doc, args.job, _matrix_args(args.matrix)
    )
    if args.plan:
        steps = plan(run, doc, job_id, inputs, matrix)
        for label, what in steps:
            print(f"{what:45s} {label}")
        return (
            1
            if any(w.startswith(("unsupported", "github-only")) for _, w in steps)
            else 0
        )
    return run_job(run, doc, job_id, inputs, matrix)


if __name__ == "__main__":
    sys.exit(main())
