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
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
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
    # The workflow and job `env:` (evaluated once per job); `env` above is
    # what earlier steps wrote to $GITHUB_ENV, which overrides it.
    job_env: dict[str, str] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    results: list[tuple[str, str]] = field(default_factory=list)
    matrix: dict = field(default_factory=dict)
    workspace: Path = field(default_factory=Path.cwd)


_STATE = State()
# ``needs`` and ``vars`` of the job being run. Empty for one job; the bundle
# runner (scripts/run_offload_bundle.py) sets them for a job whose ``needs``
# ran earlier in the same CircleCI job.
_NEEDS: dict[str, dict] = {}
_VARS: dict[str, str] = {}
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
        "env": {**_STATE.job_env, **_STATE.env},
        "vars": dict(_VARS),
        "runner": {"os": "Linux", "arch": "X64", "temp": str(run.temp)},
        "steps": _STATE.steps,
        "matrix": dict(_STATE.matrix),
        "strategy": {},
        "needs": dict(_NEEDS),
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


def _base_env(
    run: Run, outer: dict[str, str] | None = None, own: dict[str, str] | None = None
) -> dict[str, str]:
    """The step's process environment, in the Actions order: the workflow /
    job env (``outer``; a composite step's env for its inner steps), then
    $GITHUB_ENV of earlier steps, then the step's own ``env:``."""
    env = dict(os.environ)
    # CircleCI's BASH_ENV was read when this runner started (its PATH is in
    # os.environ); read again by every bash step, it would put CircleCI's
    # Python before the one setup-python chose. Actions has no BASH_ENV.
    env.pop("BASH_ENV", None)
    env.update(outer or {})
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
    env.update(own or {})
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


_PYTHON_BASE_PROBE = (
    "import json, sys, sysconfig; v = sysconfig.get_config_var; "
    "print(json.dumps({"
    "'base_prefix': sys.base_prefix, "
    "'version': '%d.%d' % sys.version_info[:2], "
    "'shared': v('Py_ENABLE_SHARED') or 0, "
    "'ldlibrary': v('LDLIBRARY') or '', "
    "'libdir': v('LIBDIR') or '', "
    "'multiarch': v('MULTIARCH') or ''}))"
)


def _python_base_env(
    exe: Path | str, env: dict[str, str]
) -> tuple[dict[str, str], str | None]:
    """What actions/setup-python exports on Linux, for the base Python of
    ``exe`` (``sys.base_prefix``, not a venv): pythonLocation, the CMake
    ``Python*_ROOT_DIR``, PKG_CONFIG_PATH and LD_LIBRARY_PATH, and a warning
    when no shared libpython is found (Actions does not fail either; only
    what links to it, as ``cargo test -p piper-plus-python``, needs it).

    LD_LIBRARY_PATH gets the directory that has libpython: sysconfig's
    LIBDIR, LIBDIR/MULTIARCH (Debian's system Python:
    /usr/lib/x86_64-linux-gnu) or <base>/lib (python-build-standalone,
    whose LIBDIR is a build-time path); <base>/lib when none has it."""
    out = subprocess.run(
        [str(exe), "-c", _PYTHON_BASE_PROBE],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    info = json.loads(out.strip().splitlines()[-1])
    base = info["base_prefix"]
    want = f"libpython{info['version']}.so"
    names = [n for n in (info.get("ldlibrary"), want) if n]
    libdir = info.get("libdir") or ""
    candidates = [
        d
        for d in (
            libdir,
            f"{libdir}/{info['multiarch']}" if libdir and info.get("multiarch") else "",
            f"{base}/lib",
        )
        if d
    ]

    def has_lib(d: str) -> bool:
        # LDLIBRARY (libpython3.11.so), or the soname (libpython3.11.so.1.0).
        return any(Path(d, n).exists() for n in names) or any(Path(d).glob(f"{want}.*"))

    found = next((d for d in candidates if has_lib(d)), None)
    warning = None
    if not int(info.get("shared") or 0):
        warning = (
            f"the Python in {base} is not a shared build (Py_ENABLE_SHARED=0): "
            f"no {want} for what links to libpython"
        )
    elif found is None:
        warning = f"{want} is in none of {', '.join(dict.fromkeys(candidates))}"
    lib = found or f"{base}/lib"
    old = env.get("LD_LIBRARY_PATH", "")
    return {
        "pythonLocation": base,
        "Python_ROOT_DIR": base,
        "Python2_ROOT_DIR": base,
        "Python3_ROOT_DIR": base,
        "PKG_CONFIG_PATH": f"{base}/lib/pkgconfig",
        "LD_LIBRARY_PATH": f"{lib}{os.pathsep}{old}" if old else lib,
    }, warning


def act_setup_python(run, step, ctx, env):
    """As actions/setup-python: the wanted Python, with pip, first on the PATH
    for the rest of the job (``pip``, ``pip3``, ``python``, ``python3``), and
    the interpreter ``uv pip install --system`` installs into, and the base
    Python's pythonLocation / ``Python*_ROOT_DIR`` / PKG_CONFIG_PATH /
    LD_LIBRARY_PATH (``_python_base_env``).

    A uv venv (pip seeded) in RUNNER_TEMP, fresh for each job, also when the
    image's Python has the wanted version: CircleCI's Python is a venv
    without pip. uv skips a virtual environment for ``--system`` unless
    UV_PYTHON names it, so UV_PYTHON is its interpreter."""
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
    version = want or have
    if not version:
        print("::error::no python-version and no Python on the PATH")
        return 1, {}
    uv = shutil.which("uv", path=env.get("PATH"))
    if not uv:
        print(
            f"::error::the workflow wants Python {version}; uv makes it here and is not on the PATH"
        )
        return 1, {}
    venv_dir = run.temp / f"setup-python-{version}"
    exe = venv_dir / "bin" / "python"
    if not exe.exists():
        rc = subprocess.run(
            [uv, "venv", "--seed", "--python", version, str(venv_dir)],
            env=env,
            check=False,
        ).returncode
        if rc != 0:
            return rc, {}
    # `pip3` is not always among uv's seed scripts.
    for alias, target in (("pip3", "pip"), ("python3", "python")):
        link = venv_dir / "bin" / alias
        if not link.exists() and (venv_dir / "bin" / target).exists():
            link.symlink_to(target)
    try:
        base_env, warning = _python_base_env(exe, {**env, **_STATE.env})
    except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"::error::setup-python: {exc}")
        return 1, {}
    if warning:
        print(f"::warning::setup-python: {warning}")
    _STATE.path.append(str(venv_dir / "bin"))
    _STATE.env.update(base_env)
    _STATE.env["UV_PYTHON"] = str(exe)
    got = subprocess.run(
        [str(exe), "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(
        f"Python {got} in {venv_dir}, with pip (workflow: {want or 'unset'}; the image has {have or 'none'})"
    )
    return 0, {"python-version": got or version, "python-path": str(exe)}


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


def _flag(value: Any, default: bool = False) -> bool:
    """An action's boolean input (``'true'`` / ``'false'``; empty is the default)."""
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() == "true"


_GLOB_CHARS = re.compile(r"[*?\[]")


def _search_path(pattern: Path) -> Path:
    """@actions/glob's search path of a pattern: the part before the first
    segment with a glob character (the pattern itself when there is none)."""
    parts = pattern.parts
    for i, part in enumerate(parts):
        if _GLOB_CHARS.search(part):
            return Path(*parts[:i])
    return pattern


def _common_ancestor(paths: list[Path]) -> Path:
    common: list[str] = []
    for parts in zip(*(p.parts for p in paths), strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return Path(*common)


def _upload_files(
    run: Run, raw_paths: str, include_hidden: bool
) -> tuple[list[Path], Path | None]:
    """The files upload-artifact uploads for ``path:`` and the artifact's root
    directory, as upload-artifact's search.ts picks them: a directory's files,
    hidden files left out unless ``include-hidden-files``, ``!`` patterns
    removed; the root is the common ancestor of the search paths, or the
    parent of a single file named without a wildcard."""
    includes: list[Path] = []
    excludes: list[re.Pattern] = []
    for raw in raw_paths.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("!"):
            excludes.append(m._glob_re(str(_resolve(run, line[1:].strip()))))
        else:
            includes.append(Path(os.path.normpath(_resolve(run, line))))
    files: dict[Path, None] = {}
    for pattern in includes:
        search = _search_path(pattern)
        if search == pattern:
            candidates = [pattern] if pattern.exists() else []
        elif search.is_dir():
            candidates = sorted(search.glob(str(pattern.relative_to(search))))
        else:
            candidates = []
        for cand in candidates:
            found = (
                sorted(f for f in cand.rglob("*") if f.is_file())
                if cand.is_dir()
                else [cand]
                if cand.is_file()
                else []
            )
            for f in found:
                below = f.relative_to(search).parts
                if not include_hidden and any(p.startswith(".") for p in below):
                    continue
                if any(
                    rx.fullmatch(str(a)) for rx in excludes for a in (f, *f.parents)
                ):
                    continue
                files[f] = None
    if not files:
        return [], None
    kept: list[Path] = []
    for search in sorted(
        {_search_path(p) for p in includes}, key=lambda p: len(p.parts)
    ):
        if not any(k == search or k in search.parents for k in kept):
            kept.append(search)
    found_files = list(files)
    if len(kept) > 1:
        root = _common_ancestor(kept)
    elif len(found_files) == 1 and kept[0] == found_files[0]:
        root = found_files[0].parent
    else:
        root = kept[0]
    return found_files, root


def act_upload_artifact(run, step, ctx, env):
    """Keep the files in ``<out>/artifacts/<name>/`` with the layout the
    artifact has on Actions, so a later actions/download-artifact in the same
    CircleCI job (:func:`act_download_artifact`) gets the same tree."""
    w = render(step.get("with") or {}, ctx)
    name = str(w.get("name") or "artifact")
    files, root = _upload_files(
        run, str(w.get("path", "")), _flag(w.get("include-hidden-files"))
    )
    if not files or root is None:
        mode = str(w.get("if-no-files-found") or "warn")
        print(f"No files were found with the provided path for {name}.")
        if mode == "error":
            print("::error::no files found")
            return 1, {}
        return 0, {}
    dest = run.artifacts / name
    for f in files:
        target = dest / f.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
    print(f"kept {len(files)} file(s) in {dest} (CircleCI artifacts)")
    return 0, {}


def act_download_artifact(run, step, ctx, env):
    """The artifacts an earlier step of this CircleCI job kept
    (:func:`act_upload_artifact`), placed the way download-artifact places
    them: ``name`` (or a single match, or ``merge-multiple``) into ``path``,
    several into ``path/<name>/``. A missing ``name`` fails; a ``pattern``
    that matches nothing downloads nothing, as on Actions."""
    w = render(step.get("with") or {}, ctx)
    for key in ("artifact-ids", "github-token", "run-id"):
        if str(w.get(key) or "").strip():
            print(
                f"::error::download-artifact: {key} is not supported here (only this job's artifacts are on CircleCI)"
            )
            return 1, {}
    if str(w.get("repository") or REPOSITORY) != REPOSITORY:
        print("::error::download-artifact: another repository's artifacts are not here")
        return 1, {}
    if _flag(w.get("skip-decompress")):
        print("::error::download-artifact: skip-decompress is not supported here")
        return 1, {}
    raw = str(w.get("path") or "") or str(run.workspace)
    if raw.startswith("~"):
        raw = raw.replace("~", str(Path.home()), 1)
    dest = Path(os.path.normpath(_resolve(run, raw)))
    available = (
        sorted(p.name for p in run.artifacts.iterdir() if p.is_dir())
        if run.artifacts.is_dir()
        else []
    )
    name = str(w.get("name") or "")
    pattern = str(w.get("pattern") or "")
    if name:
        if name not in available:
            print(
                f"::error::Unable to download artifact(s): Artifact '{name}' not found (kept here: {available})"
            )
            return 1, {}
        chosen = [name]
    elif pattern:
        rx = m._glob_re(pattern)
        chosen = [a for a in available if rx.fullmatch(a)]
    else:
        chosen = available
    if not chosen:
        print(
            f"No artifact matches {pattern!r} (kept here: {available}); nothing downloaded."
        )
    flat = bool(name) or _flag(w.get("merge-multiple")) or len(chosen) == 1
    for art in chosen:
        target = dest if flat else dest / art
        shutil.copytree(run.artifacts / art, target, dirs_exist_ok=True)
        print(f"{art} -> {target}")
    return 0, {"download-path": str(dest)}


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


def _dotnet_version_from_global_json(path: Path) -> str:
    """The version actions/setup-dotnet installs for ``global-json-file``:
    ``sdk.version``, or ``<major>.<minor>`` (the newest SDK of that channel)
    when ``sdk.rollForward`` is ``latestFeature``."""
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    sdk = doc.get("sdk") if isinstance(doc, dict) else None
    version = str((sdk or {}).get("version") or "").strip()
    if not version:
        raise ValueError(f"{path}: no sdk.version")
    if (sdk or {}).get("rollForward") == "latestFeature":
        major, minor = version.split(".")[:2]
        version = f"{major}.{minor}"
    return version


def act_setup_dotnet(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    want = str(w.get("dotnet-version") or "").strip()
    gj = str(w.get("global-json-file") or "").strip()
    if not want and gj:
        try:
            want = _dotnet_version_from_global_json(_resolve(run, gj))
        except (OSError, ValueError) as exc:
            print(f"::error::setup-dotnet: global-json-file {gj}: {exc}")
            return 1, {}
        print(f"setup-dotnet: {gj} asks for {want}")
    elif want and gj:
        print(f"setup-dotnet: dotnet-version {want} given; {gj} is not installed too")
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


# ---------------------------------------------------------------------------
# Downloads with a checksum, into the tool cache
# ---------------------------------------------------------------------------


def _fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "piper-plus-ci"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_text(url: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "download"
        _download(url, dest)
        return dest.read_text(encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _listed_sha256(text: str, filename: str) -> str:
    """The SHA-256 of ``filename`` in a ``<sha256>  <file>`` list
    (SHASUMS256.txt, checksums.txt)."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == filename:
            return parts[0].lower()
    raise ValueError(f"{filename} is not in the published checksums")


# tarfile's extraction filters (Python 3.12+, backported to 3.11.4+).
_TAR_FILTERS = hasattr(tarfile, "data_filter")


def _inside(root: Path, path: Path) -> bool:
    return os.path.commonpath([str(root), str(path)]) == str(root)


def _safe_tar_members(tf: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """Every member, after checking that none writes or links outside
    ``dest`` (an absolute path, ``..``, a symlink or hard link pointing out,
    a device file); ValueError otherwise, before anything is written. The
    same members tarfile's ``data`` filter refuses."""
    root = Path(os.path.realpath(dest))
    members = tf.getmembers()
    for member in members:
        name = member.name
        if os.path.isabs(name) or ".." in Path(name).parts:
            raise ValueError(f"member {name!r} is outside the destination")
        target = Path(os.path.realpath(root / name))
        if not _inside(root, target):
            raise ValueError(f"member {name!r} is outside the destination")
        if member.issym() or member.islnk():
            link = member.linkname
            base = target.parent if member.issym() else root
            if os.path.isabs(link) or not _inside(
                root, Path(os.path.realpath(base / link))
            ):
                raise ValueError(f"link {name!r} -> {link!r} points outside")
        elif not (member.isfile() or member.isdir()):
            raise ValueError(f"member {name!r} is not a file, directory or link")
    return members


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)
        elif re.search(r"\.(tar|tar\.gz|tgz|tar\.xz|txz|tar\.bz2)$", name):
            with tarfile.open(archive) as tf:
                members = _safe_tar_members(tf, dest)
                if _TAR_FILTERS:
                    tf.extractall(dest, members=members, filter="data")
                else:
                    # Each member was checked above (_safe_tar_members).
                    for member in members:
                        tf.extract(member, dest)  # noqa: S202
        else:  # a bare binary
            shutil.copy2(archive, dest / name)
            (dest / name).chmod(0o755)
    except (tarfile.TarError, zipfile.BadZipFile, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _fetch_verified(url: str, sha256: str | None, work: Path, source: str) -> Path:
    """Download ``url`` into ``work`` and check it against ``sha256``."""
    work.mkdir(parents=True, exist_ok=True)
    archive = work / url.rsplit("/", 1)[1]
    _download(url, archive)
    if not sha256:
        print(f"{archive.name}: no published checksum to check")
        return archive
    got = _sha256(archive)
    if got != sha256.lower():
        archive.unlink()
        raise ValueError(f"{archive.name}: sha256 {got}, {source} says {sha256}")
    print(f"{archive.name}: sha256 matches {source}")
    return archive


def _install_tree(url: str, sha256: str | None, final: Path, source: str) -> None:
    """Download, check and unpack ``url`` into ``final``; nothing is left at
    ``final`` when a step fails (a later job would take it as installed)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".partial-") as tmp:
        archive = _fetch_verified(url, sha256, Path(tmp) / "download", source)
        out = Path(tmp) / "tree"
        _extract(archive, out)
        if final.exists():
            shutil.rmtree(final)
        out.rename(final)


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version))


# ---------------------------------------------------------------------------
# actions/setup-node
# ---------------------------------------------------------------------------

NODE_DIST = "https://nodejs.org/dist"


def _node_version_wanted(run: Run, w: dict) -> str:
    want = str(w.get("node-version") or "").strip()
    if want:
        return want
    vfile = str(w.get("node-version-file") or "").strip()
    if not vfile:
        return ""
    path = run.workspace / vfile
    text = path.read_text(encoding="utf-8")
    if path.name == "package.json":
        doc = json.loads(text)
        return str(
            (doc.get("volta") or {}).get("node")
            or (doc.get("engines") or {}).get("node")
            or ""
        ).strip()
    if path.name == ".tool-versions":
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("nodejs", "node"):
                return parts[1]
        return ""
    lines = [
        s.strip()
        for s in text.splitlines()
        if s.strip() and not s.strip().startswith("#")
    ]
    return lines[0] if lines else ""


def _node_spec(spec: str) -> tuple[str, Any]:
    """``('prefix', ['24'])`` for ``24`` / ``24.x`` / ``v24``, ``('lts', None
    | codename)`` for ``lts/*`` / ``lts/<name>``, ``('latest', None)``. A
    semver range (``>=18``, ``^24``) is not supported."""
    text = spec.strip()
    low = text.lower()
    if low in ("latest", "current", "node"):
        return "latest", None
    if low == "lts/*":
        return "lts", None
    if re.fullmatch(r"lts/[a-z]+", low):
        return "lts", low[4:]
    found = re.fullmatch(r"v?(\d+)(?:\.(\d+|x|\*))?(?:\.(\d+|x|\*))?", text)
    if not found:
        raise ValueError(
            f"node-version {spec!r} is not supported here (N, N.x, N.N.N, lts/*, lts/<name> or latest)"
        )
    parts: list[str] = []
    for group in found.groups():
        if group is None or group in ("x", "*"):
            break
        parts.append(group)
    return "prefix", parts


def _node_matches(version: str, spec: tuple[str, Any]) -> bool:
    kind, parts = spec
    if kind != "prefix":
        return False
    return version.strip().lstrip("v").split(".")[: len(parts)] == parts


def _node_pick(index: list[dict], spec_text: str) -> dict:
    """The newest release in nodejs.org's index.json that matches and has a
    linux-x64 build."""
    spec = _node_spec(spec_text)
    kind, arg = spec
    for rel in sorted(index, key=lambda r: _version_key(r["version"]), reverse=True):
        if "linux-x64" not in (rel.get("files") or []):
            continue
        lts = rel.get("lts")
        if (
            kind == "latest"
            or (kind == "lts" and lts and (arg is None or str(lts).lower() == arg))
            or _node_matches(rel["version"], spec)
        ):
            return rel
    raise ValueError(f"no Node.js release matches {spec_text!r}")


def _node_cached(spec: tuple[str, Any]) -> tuple[str, Path] | None:
    found = []
    for d in (_tool_cache() / "node").glob("v*"):
        bin_dir = d / f"node-{d.name}-linux-x64" / "bin"
        if (bin_dir / "node").exists() and _node_matches(d.name, spec):
            found.append((_version_key(d.name), d.name, bin_dir))
    if not found:
        return None
    _, version, bin_dir = max(found)
    return version, bin_dir


def act_setup_node(run, step, ctx, env):
    """Node.js from nodejs.org (index.json, linux-x64 tarball checked against
    SHASUMS256.txt) into the tool cache; a matching node on the PATH or in
    the tool cache is used without a download, as setup-node uses its tool
    cache. The npm cache inputs do nothing here."""
    w = render(step.get("with") or {}, ctx)
    for key in ("registry-url", "scope", "always-auth", "mirror", "mirror-token"):
        if str(w.get(key) or "").strip() not in ("", "false"):
            print(
                f"::error::setup-node: {key} is not supported here (an .npmrc for publishing; keep the job on Actions)"
            )
            return 1, {}
    arch = str(w.get("architecture") or "x64").strip()
    if arch != "x64":
        print(f"::error::setup-node: architecture {arch!r} is not supported here (x64)")
        return 1, {}
    ignored = [
        k
        for k in ("cache", "cache-dependency-path", "package-manager-cache", "token")
        if k in w
    ]
    if ignored:
        print(
            f"setup-node: ignored here: {', '.join(ignored)} (no Actions cache on CircleCI)"
        )
    want = _node_version_wanted(run, w)
    if not want:
        print("::error::setup-node: no node-version / node-version-file")
        return 1, {}
    spec = _node_spec(want)
    if spec[0] == "prefix" and not _flag(w.get("check-latest")):
        node = shutil.which("node", path=env.get("PATH"))
        if node:
            have = subprocess.run(
                [node, "--version"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            ).stdout.strip()
            if have and _node_matches(have, spec):
                print(f"Node.js {have} on the PATH ({node}; workflow: {want})")
                return 0, {"node-version": have}
        cached = _node_cached(spec)
        if cached:
            version, bin_dir = cached
            _STATE.path.append(str(bin_dir))
            print(f"Node.js {version} from the tool cache {bin_dir} (workflow: {want})")
            return 0, {"node-version": version}
    rel = _node_pick(_fetch_json(f"{NODE_DIST}/index.json"), want)
    version = rel["version"]
    name = f"node-{version}-linux-x64"
    root = _tool_cache() / "node" / version
    bin_dir = root / name / "bin"
    if not (bin_dir / "node").exists():
        sums = _download_text(f"{NODE_DIST}/{version}/SHASUMS256.txt")
        _install_tree(
            f"{NODE_DIST}/{version}/{name}.tar.gz",
            _listed_sha256(sums, f"{name}.tar.gz"),
            root,
            "SHASUMS256.txt",
        )
    _STATE.path.append(str(bin_dir))
    print(f"Node.js {version} in {bin_dir} (workflow: {want})")
    return 0, {"node-version": version}


# ---------------------------------------------------------------------------
# dtolnay/rust-toolchain, Swatinem/rust-cache
# ---------------------------------------------------------------------------

# A ref of dtolnay/rust-toolchain that names the toolchain (`@stable`,
# `@1.88`, `@nightly-2025-01-01`); any other ref needs `with.toolchain`.
_RUST_TOOLCHAIN_REF = re.compile(
    r"stable|beta|nightly(-\d{4}-\d{2}-\d{2})?|1\.\d+(\.\d+)?"
)
RUSTUP_DIST = "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu"


def _rust_parse_toolchain(toolchain: str, days: int | None = None) -> str:
    """The action's ``parse`` step: ``1.9`` is 1.90 once 1.90 exists (its
    date arithmetic); the ``stable N days ago`` forms are not supported."""
    if re.fullmatch(
        r"stable \d+ (year|month|week|day)s? ago|stable minus \d+ releases?", toolchain
    ):
        raise ValueError(f"toolchain {toolchain!r} is not supported here")
    found = re.fullmatch(r"1\.(\d+)", toolchain)
    if not found:
        return toolchain
    i = int(found.group(1))
    days = int(time.time() // 86400) if days is None else days
    c = (days - 16569) // 7 // 6
    return f"1.{i + 9 * i * (10 * i <= c) + 90 * i * (100 * i <= c)}"


def _rust_toolchain(uses: str, w: dict) -> str:
    toolchain = str(w.get("toolchain") or "").strip()
    if not toolchain:
        ref = _ref(uses)
        if not _RUST_TOOLCHAIN_REF.fullmatch(ref):
            raise ValueError(
                f"dtolnay/rust-toolchain@{ref}: 'toolchain' is a required input"
            )
        toolchain = ref
    return _rust_parse_toolchain(toolchain)


def _install_rustup(run: Run, cargo_home: Path, env: dict[str, str]) -> None:
    """rustup-init from static.rust-lang.org, checked against its .sha256."""
    work = run.temp / "rustup-init"
    init = _fetch_verified(
        f"{RUSTUP_DIST}/rustup-init",
        _download_text(f"{RUSTUP_DIST}/rustup-init.sha256").split()[0],
        work,
        "rustup-init.sha256",
    )
    init.chmod(0o755)
    cmd = [
        str(init),
        "-y",
        "--no-modify-path",
        "--profile",
        "minimal",
        "--default-toolchain",
        "none",
    ]
    print("+ " + shlex.join(cmd))
    subprocess.run(cmd, env={**env, "CARGO_HOME": str(cargo_home)}, check=True)


def act_rust_toolchain(run, step, ctx, env):
    """What dtolnay/rust-toolchain runs: rustup (installed when missing),
    ``rustup toolchain install <tc> --profile minimal`` with the targets and
    components, ``rustup default <tc>``, and the env it writes to
    GITHUB_ENV (CARGO_HOME, CARGO_INCREMENTAL=0 and CARGO_TERM_COLOR=always
    when unset, the crates.io protocol for 1.66-1.69)."""
    w = render(step.get("with") or {}, ctx)
    toolchain = _rust_toolchain(str(step["uses"]), w)
    cargo_home = Path(env.get("CARGO_HOME") or Path.home() / ".cargo")
    cargo_bin = cargo_home / "bin"
    _STATE.env["CARGO_HOME"] = str(cargo_home)
    rustup = shutil.which("rustup", path=env.get("PATH"))
    if not rustup:
        if not (cargo_bin / "rustup").exists():
            _install_rustup(run, cargo_home, env)
        rustup = str(cargo_bin / "rustup")
    # ~/.cargo/bin is on the PATH of an Actions runner.
    if str(cargo_bin) not in _STATE.path:
        _STATE.path.append(str(cargo_bin))
    run_env = {
        **env,
        "CARGO_HOME": str(cargo_home),
        "PATH": os.pathsep.join([str(cargo_bin), env.get("PATH", "")]),
        "RUSTUP_PERMIT_COPY_RENAME": "1",
    }
    components = str(w.get("components") or "")
    flags: list[str] = []
    for target in re.split(r"[,\s]+", str(w.get("targets") or w.get("target") or "")):
        if target:
            flags += ["--target", target]
    for comp in re.split(r"[,\s]+", components):
        if comp:
            flags += ["--component", comp]
    if toolchain == "nightly" and components.strip():
        flags.append("--allow-downgrade")
    cmd = [
        rustup,
        "toolchain",
        "install",
        toolchain,
        *flags,
        "--profile",
        "minimal",
        "--no-self-update",
        "--force-non-host",
    ]
    print("+ " + shlex.join(cmd))
    rc = subprocess.run(cmd, env=run_env, check=False).returncode
    if rc != 0:
        return rc, {}
    if subprocess.run(
        [rustup, "default", toolchain, "--force-non-host"], env=run_env, check=False
    ).returncode:
        print("rustup default failed (continue-on-error in the action)")
    rustc = shutil.which("rustc", path=run_env["PATH"])
    verbose = (
        subprocess.run(
            [rustc, f"+{toolchain}", "--version", "--verbose"],
            capture_output=True,
            text=True,
            env=run_env,
            check=False,
        ).stdout
        if rustc
        else ""
    )
    date = re.search(r"^commit-date: (\d{4})-(\d{2})-(\d{2})$", verbose, re.M)
    commit = re.search(r"^commit-hash: (\S+)$", verbose, re.M)
    cachekey = (
        ("".join(date.groups()) if date else "") + (commit.group(1) if commit else "")
    )[:12]
    for key, value in (("CARGO_INCREMENTAL", "0"), ("CARGO_TERM_COLOR", "always")):
        if key not in env:
            _STATE.env[key] = value
    release = re.search(r"^release: 1\.(\d+)\.", verbose, re.M)
    if release and "CARGO_REGISTRIES_CRATES_IO_PROTOCOL" not in env:
        minor = int(release.group(1))
        if minor in (68, 69):
            _STATE.env["CARGO_REGISTRIES_CRATES_IO_PROTOCOL"] = "sparse"
        elif minor in (66, 67):
            _STATE.env["CARGO_REGISTRIES_CRATES_IO_PROTOCOL"] = "git"
    print(
        f"Rust {toolchain} ({verbose.splitlines()[0] if verbose else 'rustc not found'})"
    )
    return 0, {"name": toolchain, "cachekey": cachekey}


def act_rust_cache(run, step, ctx, env):
    print(
        "No Actions cache on CircleCI: Swatinem/rust-cache restores and saves nothing "
        "(the CircleCI job's restore_cache / save_cache keep the cargo registry and target)."
    )
    return 0, {"cache-hit": "false"}


# ---------------------------------------------------------------------------
# taiki-e/install-action
# ---------------------------------------------------------------------------

# The action's own manifest of prebuilt binaries (URL, sha256, binary path per
# version), read at the action's ref: the same table the action installs from.
INSTALL_ACTION_MANIFEST = "https://raw.githubusercontent.com/taiki-e/install-action/{ref}/manifests/{tool}.json"
_INSTALL_ACTION_PLATFORMS = ("x86_64_linux_musl", "x86_64_linux_gnu")


def _install_action_manifest(ref: str, tool: str) -> dict | None:
    """The manifest of ``tool`` at the action's ``ref`` (kept in the tool
    cache), or None when the action has no prebuilt for it."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", ref) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", tool
    ):
        raise ValueError(f"install-action: unexpected ref {ref!r} / tool {tool!r}")
    path = _tool_cache() / "install-action" / "manifests" / ref / f"{tool}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        doc = _fetch_json(INSTALL_ACTION_MANIFEST.format(ref=ref, tool=tool))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def _install_action_prebuilt(manifest: dict, version: str) -> tuple[str, dict] | None:
    """``(version, {url, hash, bin})`` of the linux x86_64 prebuilt of
    ``version`` (empty: latest; ``0.15``: the manifest's alias), or None."""
    key = version or "latest"
    entry: Any = None
    for _ in range(5):
        entry = manifest.get(key)
        if (
            isinstance(entry, dict)
            and "version" in entry
            and not any(p in entry for p in _INSTALL_ACTION_PLATFORMS)
        ):
            key = str(entry["version"])
            continue
        break
    if not isinstance(entry, dict):
        return None
    for plat in _INSTALL_ACTION_PLATFORMS:
        if plat not in entry:
            continue
        spec = {**((manifest.get("template") or {}).get(plat) or {}), **entry[plat]}
        if not spec.get("url"):
            continue
        bins = spec.get("bin") or []
        bins = [bins] if isinstance(bins, str) else list(bins)
        return key, {
            "url": spec["url"].replace("${version}", key),
            "hash": spec.get("hash"),
            "bin": [b.replace("${version}", key) for b in bins],
        }
    return None


def _install_prebuilt(tool: str, prebuilt: dict, root: Path) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".partial-") as tmp:
        archive = _fetch_verified(
            prebuilt["url"],
            prebuilt["hash"],
            Path(tmp) / "download",
            "the install-action manifest",
        )
        tree = Path(tmp) / "tree"
        _extract(archive, tree)
        stage = Path(tmp) / "stage"
        (stage / "bin").mkdir(parents=True)
        if prebuilt["bin"]:
            sources = [(tree / b, Path(b).name) for b in prebuilt["bin"]]
        else:
            named = sorted(p for p in tree.rglob(tool) if p.is_file())
            every = [p for p in tree.rglob("*") if p.is_file()]
            pick = named[0] if named else every[0] if len(every) == 1 else None
            if pick is None:
                raise FileNotFoundError(f"no {tool} binary in {archive.name}")
            sources = [(pick, tool)]
        for src, name in sources:
            if not src.is_file():
                raise FileNotFoundError(
                    f"{src.relative_to(tree)} is not in {archive.name}"
                )
            shutil.copy2(src, stage / "bin" / name)
            (stage / "bin" / name).chmod(0o755)
        (stage / ".installed").write_text(prebuilt["url"] + "\n", encoding="utf-8")
        if root.exists():
            shutil.rmtree(root)
        stage.rename(root)


def act_install_action(run, step, ctx, env):
    """Each ``tool`` (``name`` or ``name@version``) from the prebuilt the
    action's manifest lists (GitHub release, sha256 checked), into the tool
    cache with its bin on the PATH; a tool or version without a prebuilt is
    built with ``cargo install --locked`` (not cargo-binstall)."""
    w = render(step.get("with") or {}, ctx)
    tools = [t for t in re.split(r"[,\s]+", str(w.get("tool") or "")) if t]
    if not tools:
        print("::error::install-action: no tool")
        return 1, {}
    if "checksum" in w:
        print(
            f"install-action: checksum={w['checksum']} ignored (the manifest sha256 is always checked)"
        )
    fallback = str(w.get("fallback") or "cargo-binstall")
    ref = _ref(str(step["uses"])) or "main"
    base = _tool_cache() / "install-action"
    for spec in tools:
        tool, _, version = spec.partition("@")
        version = "" if version == "latest" else version
        if (
            re.fullmatch(r"\d+\.\d+\.\d+", version)
            and (base / tool / version / ".installed").exists()
        ):
            _STATE.path.append(str(base / tool / version / "bin"))
            print(f"{tool} {version} from the tool cache")
            continue
        manifest = _install_action_manifest(ref, tool)
        found = _install_action_prebuilt(manifest, version) if manifest else None
        if found:
            resolved, prebuilt = found
            root = base / tool / resolved
            if not (root / ".installed").exists():
                _install_prebuilt(tool, prebuilt, root)
            _STATE.path.append(str(root / "bin"))
            print(f"{tool} {resolved} in {root / 'bin'} ({prebuilt['url']})")
            continue
        if fallback == "none":
            print(f"::error::install-action: no prebuilt {spec} and fallback: none")
            return 1, {}
        cargo = shutil.which("cargo", path=env.get("PATH"))
        if not cargo:
            print(
                f"::error::install-action: no prebuilt {spec} in the install-action@{ref} manifest and no cargo on the PATH to build it"
            )
            return 1, {}
        root = base / tool / (version or "latest")
        cmd = [cargo, "install", "--locked", tool]
        if version:
            cmd += ["--version", version]
        cmd += ["--root", str(root)]
        print("+ " + shlex.join(cmd))
        rc = subprocess.run(cmd, env=env, check=False).returncode
        if rc != 0:
            return rc, {}
        root.mkdir(parents=True, exist_ok=True)
        (root / ".installed").write_text("cargo install\n", encoding="utf-8")
        _STATE.path.append(str(root / "bin"))
    return 0, {}


# ---------------------------------------------------------------------------
# golangci/golangci-lint-action
# ---------------------------------------------------------------------------

# The action resolves `latest` / `v2.N` with this file (src/version.ts).
GOLANGCI_VERSION_MAP = "https://raw.githubusercontent.com/golangci/golangci-lint/HEAD/assets/github-action-config-v2.json"


def _golangci_version(run: Run, w: dict) -> str:
    """The golangci-lint version the action installs: ``vX.Y.Z`` as given,
    ``latest`` / empty / ``vX.Y`` through the action's version map."""
    req = str(w.get("version") or "").strip()
    vfile = str(w.get("version-file") or "").strip()
    if not req and vfile:
        text = (
            run.workspace / str(w.get("working-directory") or "") / vfile
        ).read_text(encoding="utf-8")
        if Path(vfile).name == ".tool-versions":
            req = next(
                (
                    line.split()[1]
                    for line in text.splitlines()
                    if len(line.split()) >= 2 and line.split()[0] == "golangci-lint"
                ),
                "",
            )
        else:
            req = text.strip().splitlines()[0].strip() if text.strip() else ""
        if req and not req.startswith("v"):
            req = "v" + req
    key = "latest"
    if req not in ("", "latest"):
        found = re.fullmatch(r"v(\d+)\.(\d+)(?:\.(\d+))?", req)
        if not found:
            raise ValueError(
                f"invalid version string '{req}', expected format v1.2 or v1.2.3"
            )
        if found.group(1) != "2":
            raise ValueError(
                f"golangci-lint {req} is not supported by golangci-lint-action >= v7"
            )
        if found.group(3) is not None:
            return req
        key = req
    mapping = (_fetch_json(GOLANGCI_VERSION_MAP) or {}).get(
        "MinorVersionToConfig"
    ) or {}
    info = mapping.get(key)
    if not info:
        raise ValueError(f"requested golangci-lint version '{key}' doesn't exist")
    if info.get("Error"):
        raise ValueError(f"golangci-lint '{key}': {info['Error']}")
    return str(info["TargetVersion"])


def _golangci(version: str) -> Path:
    """The directory of the golangci-lint binary (GitHub release, checked
    against the release's checksums.txt)."""
    v = version.removeprefix("v")
    name = f"golangci-lint-{v}-linux-amd64"
    root = _tool_cache() / "golangci-lint" / version
    bin_dir = root / name
    if not (bin_dir / "golangci-lint").exists():
        base = f"https://github.com/golangci/golangci-lint/releases/download/{version}"
        sums = _download_text(f"{base}/golangci-lint-{v}-checksums.txt")
        _install_tree(
            f"{base}/{name}.tar.gz",
            _listed_sha256(sums, f"{name}.tar.gz"),
            root,
            "checksums.txt",
        )
    return bin_dir


def act_golangci_lint(run, step, ctx, env):
    """golangci-lint-action: install the version (binary mode), ``config
    verify`` when there is a config, then ``golangci-lint run [--path-mode=abs]
    <args>`` in ``working-directory``; its exit status is the step's. The
    cache inputs do nothing here."""
    w = render(step.get("with") or {}, ctx)
    mode = str(w.get("install-mode") or "binary")
    if mode not in ("binary", "none"):
        print(
            f"::error::golangci-lint-action: install-mode {mode!r} is not supported here"
        )
        return 1, {}
    if _flag(w.get("only-new-issues")):
        print(
            "::error::golangci-lint-action: only-new-issues needs the pull request patch from the GitHub API"
        )
        return 1, {}
    if str(w.get("experimental") or "").strip():
        print(
            "::error::golangci-lint-action: experimental options are not supported here"
        )
        return 1, {}
    ignored = [
        k
        for k in (
            "github-token",
            "skip-cache",
            "skip-save-cache",
            "cache-invalidation-interval",
            "problem-matchers",
            "debug",
        )
        if k in w
    ]
    if ignored:
        print(
            f"golangci-lint-action: ignored here: {', '.join(ignored)} (no Actions cache / annotations)"
        )
    wd_raw = str(w.get("working-directory") or "")
    cwd = run.workspace / wd_raw if wd_raw else run.workspace
    if wd_raw and not cwd.is_dir():
        print(f"::error::working-directory ({wd_raw}) was not a path")
        return 1, {}
    if mode == "none":
        found = shutil.which("golangci-lint", path=env.get("PATH"))
        if not found:
            print("::error::install-mode: none and no golangci-lint on the PATH")
            return 1, {}
        exe = Path(found)
    else:
        version = _golangci_version(run, w)
        exe = _golangci(version) / "golangci-lint"
        _STATE.path.append(str(exe.parent))
        print(f"golangci-lint {version} in {exe.parent}")
    if _flag(w.get("install-only")):
        return 0, {}
    args = str(w.get("args") or "")
    user = dict(
        (a.lstrip("-").split("=", 1) + [""])[:2]
        for a in args.split()
        if a.startswith("-")
    )
    user = {k.lower(): v for k, v in user.items()}
    added = (
        []
        if not wd_raw or {"path-prefix", "path-mode"} & set(user)
        else ["--path-mode=abs"]
    )
    run_env = {**env, "PATH": os.pathsep.join([str(exe.parent), env.get("PATH", "")])}
    config = f" --config={user['config']}" if user.get("config") else ""
    if _flag(w.get("verify"), default=True):
        res = subprocess.run(
            f"{shlex.quote(str(exe))} config path{config}",
            shell=True,
            cwd=cwd,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stderr.strip():
            rc = subprocess.run(
                f"{shlex.quote(str(exe))} config verify{config}",
                shell=True,
                cwd=cwd,
                env=run_env,
                check=False,
            ).returncode
            if rc != 0:
                print(f"::error::golangci-lint config verify exit with code {rc}")
                return rc, {}
    cmd = f"{shlex.quote(str(exe))} run {' '.join(added)} {args}".rstrip()
    print(f"Running [{cmd}] in [{cwd}] ...")
    rc = subprocess.run(cmd, shell=True, cwd=cwd, env=run_env, check=False).returncode
    if rc == 1:
        print("::error::issues found")
    elif rc != 0:
        print(f"::error::golangci-lint exit with code {rc}")
    return rc, {}


# ---------------------------------------------------------------------------
# dorny/paths-filter
# ---------------------------------------------------------------------------


def _pr_changed_files(run: Run) -> list[str]:
    """The pull request's files: the head's changes since its fork point
    from dev (what .circleci/pr-offload.yml's stop-unless-workflow-paths
    reads); a rename is the old and the new path, as dorny lists them."""
    base = subprocess.check_output(
        ["git", "merge-base", run.base_sha, run.pr_head_sha],
        cwd=run.workspace,
        text=True,
    ).strip()
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, run.pr_head_sha],
        cwd=run.workspace,
        text=True,
    )
    return [f for f in out.split("\0") if f]


def _paths_filter_patterns(name: str, items: Any) -> list[str]:
    def check(item: Any) -> None:
        if isinstance(item, list):
            for x in item:
                check(x)
        elif isinstance(item, dict):
            raise ValueError(
                f"filter {name!r}: change-type entries ({item}) are not supported here"
            )
        elif str(item).startswith("!"):
            raise ValueError(
                f"filter {name!r}: {item!r}: a negated pattern matches differently in dorny (picomatch); not supported here"
            )

    check(items)
    return m._flat(items)


def act_paths_filter(run, step, ctx, env):
    """dorny/paths-filter on the pull request's files (git, not the API):
    ``<filter>`` ``'true'`` / ``'false'``, ``<filter>_count`` and ``changes``
    (the JSON list of the filters that matched)."""
    w = render(step.get("with") or {}, ctx)
    bad = [
        k for k in ("base", "ref", "working-directory") if str(w.get(k) or "").strip()
    ]
    if str(w.get("list-files") or "none") != "none":
        bad.append("list-files")
    quantifier = str(w.get("predicate-quantifier") or "some")
    if quantifier not in ("some", "every"):
        bad.append("predicate-quantifier")
    if bad:
        print(
            f"::error::dorny/paths-filter: {', '.join(bad)} not supported here (the files are the pull request's, from git)"
        )
        return 1, {}
    if "token" in w:
        print("paths-filter: token not used (the pull request's files come from git)")
    raw = w.get("filters") or ""
    if (
        isinstance(raw, str)
        and "\n" not in raw
        and raw.strip()
        and (run.workspace / raw.strip()).is_file()
    ):
        raw = (run.workspace / raw.strip()).read_text(encoding="utf-8")
    try:
        filters = yaml.safe_load(raw) if isinstance(raw, str) else raw
        if not isinstance(filters, dict) or not filters:
            raise ValueError("filters is not a mapping of filter name to patterns")
        patterns = {
            str(k): _paths_filter_patterns(str(k), v) for k, v in filters.items()
        }
    except (ValueError, yaml.YAMLError) as exc:
        print(f"::error::dorny/paths-filter: {exc}")
        return 1, {}
    files = _pr_changed_files(run)
    print(f"{len(files)} file(s) changed by the pull request")
    outputs: dict[str, str] = {}
    matched: list[str] = []
    for name, pats in patterns.items():
        if quantifier == "every":
            rxs = [m._glob_re(p) for p in pats]
            hits = [f for f in files if rxs and all(rx.fullmatch(f) for rx in rxs)]
        else:
            hits = [f for f in files if m.paths_match(pats, [f])]
        outputs[name] = "true" if hits else "false"
        outputs[f"{name}_count"] = str(len(hits))
        if hits:
            matched.append(name)
        print(f"Filter {name} = {bool(hits)} ({len(hits)} file(s))")
    outputs["changes"] = json.dumps(matched)
    return 0, outputs


HANDLERS = {
    "actions/checkout": act_checkout,
    "actions/setup-go": act_setup_go,
    "actions/setup-dotnet": act_setup_dotnet,
    "actions/setup-node": act_setup_node,
    "astral-sh/setup-uv": act_setup_uv,
    "codecov/codecov-action": act_skip_codecov,
    "dorny/test-reporter": act_test_reporter,
    "dorny/paths-filter": act_paths_filter,
    "actions/setup-python": act_setup_python,
    "actions/cache": act_cache,
    "actions/cache/restore": act_cache,
    "actions/cache/save": act_cache,
    "actions/upload-artifact": act_upload_artifact,
    "actions/download-artifact": act_download_artifact,
    "dtolnay/rust-toolchain": act_rust_toolchain,
    "Swatinem/rust-cache": act_rust_cache,
    "taiki-e/install-action": act_install_action,
    "golangci/golangci-lint-action": act_golangci_lint,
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
    # env context and process env: workflow / job env < $GITHUB_ENV < the
    # step's env (Actions' order).
    outer = {k: _shown(v) for k, v in render(wf_env, ctx).items()}
    ctx["env"] = {**outer, **_STATE.env}
    own = {k: _shown(v) for k, v in render(step.get("env") or {}, ctx).items()}
    ctx["env"] = {**ctx["env"], **own}
    step_env = {**outer, **own}
    env = _base_env(run, outer, own)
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
    # `${{ env.X }}` of every step (with:, run:, if:) reads these.
    _STATE.job_env = {
        k: _shown(v) for k, v in render(wf_env, context(run, inputs)).items()
    }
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


def job_outputs(run: Run, job: dict, inputs: dict | None = None) -> dict[str, str]:
    """The job's ``outputs:`` evaluated against the steps :func:`run_job` just
    ran, as ``needs.<job>.outputs`` shows them to a later job."""
    ctx = context(run, inputs)
    return {
        name: _shown(render(value, ctx))
        for name, value in (job.get("outputs") or {}).items()
    }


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
