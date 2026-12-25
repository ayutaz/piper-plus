#!/usr/bin/env python3
"""Run the steps of one GitHub Actions job outside GitHub Actions.

.circleci/pr-offload.yml runs the `lint` job of lint-gates.yml ("Lint and
gates") with this script on a same-repository pull request
(docs/ci/circleci-pilot.md, PR offload). The steps are read from the workflow
at run time, so the CircleCI job and the Actions job cannot drift: a step
added to the workflow runs on CircleCI too.

What it does, the way the Actions runner does it:

* evaluates each step's ``if:`` (``success()`` is implied when no status
  function is used), ``env:`` and the ``${{ }}`` in ``run:``;
* runs ``run:`` with the same shell (``bash -e`` by default, ``bash
  --noprofile --norc -eo pipefail`` for ``shell: bash``), ``working-directory``
  and ``timeout-minutes``;
* keeps ``$GITHUB_OUTPUT`` / ``$GITHUB_ENV`` / ``$GITHUB_PATH`` /
  ``$GITHUB_STEP_SUMMARY`` between steps and records each step's
  ``outcome`` / ``conclusion`` / ``outputs`` for later ``steps.*``.

An action (``uses:``) runs only if it is in ``HANDLERS``: a replacement that
does the same with a binary (markdownlint-cli2, gitleaks, lychee), a no-op
whose effect CircleCI already has (checkout, setup-python checks the version)
or a step that needs a GitHub token and is skipped (comments). Any other
action fails the job, and so does a ``run:`` step that would run and reads a
value only GitHub has (``secrets.*``, ``github.token``, the pull request's
labels or number): move such a step to a job that stays on Actions.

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
    steps: dict[str, dict] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    results: list[tuple[str, str]] = field(default_factory=list)


_STATE = State()
_BASE_CALL = m._call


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


def context(run: Run, inputs: dict | None = None) -> dict:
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
            "run_attempt": "1",
            "server_url": "https://github.com",
            "event": {"pull_request": pr},
        },
        "inputs": inputs or {},
        "env": dict(_STATE.env),
        "vars": {},
        "runner": {"os": "Linux", "temp": str(run.temp)},
        "steps": _STATE.steps,
        "matrix": {},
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


def _execute(
    run: Run,
    script: str,
    env: dict[str, str],
    shell: str | None,
    cwd: Path,
    timeout: float | None,
) -> tuple[int, dict[str, str]]:
    """Run ``script``; return the exit status and the step's outputs."""
    if shell not in SHELLS:
        raise ValueError(f"unsupported shell {shell!r}")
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
        cmd = [part.replace("{0}", str(script_file)) for part in SHELLS[shell]]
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
    have = subprocess.run(
        ["python", "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    ).stdout.strip()
    if want and not (have == want or have.startswith(want + ".")):
        print(f"::error::the image has Python {have}, the workflow wants {want}")
        return 1, {}
    print(f"Python {have} (workflow: {want})")
    return 0, {}


def act_cache(run, step, ctx, env):
    print("No Actions cache on CircleCI: a cache miss.")
    return 0, {"cache-hit": "false", "cache-primary-key": ""}


def act_upload_artifact(run, step, ctx, env):
    w = render(step.get("with") or {}, ctx)
    dest = run.artifacts / str(w.get("name") or "artifact")
    dest.mkdir(parents=True, exist_ok=True)
    found = 0
    for raw in str(w.get("path", "")).splitlines():
        pattern = raw.strip()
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
            if src.is_file():
                shutil.copy2(src, dest / src.name)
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


HANDLERS = {
    "actions/checkout": act_checkout,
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


def _record(step: dict, outcome: str, outputs: dict[str, str]) -> None:
    conclusion = outcome
    if outcome == "failure" and step.get("continue-on-error") is True:
        conclusion = "success"
    if conclusion == "failure":
        _STATE.failed = True
    sid = step.get("id")
    if sid:
        _STATE.steps[sid] = {
            "outcome": outcome,
            "conclusion": conclusion,
            "outputs": outputs,
        }
    _STATE.results.append(
        (str(sid or step.get("name") or step.get("uses") or "run"), outcome)
    )


def run_step(run: Run, step: dict, wf_env: dict, inputs: dict) -> None:
    label = step.get("name") or step.get("uses") or step.get("id") or "run"
    ctx = context(run, inputs)
    if not condition(step.get("if"), ctx):
        print(f"\n== skip: {label}")
        _record(step, "skipped", {})
        return
    print(f"\n== {label}", flush=True)
    env = _base_env(run)
    env.update({k: _shown(v) for k, v in render(wf_env, ctx).items()})
    env.update({k: _shown(v) for k, v in render(step.get("env") or {}, ctx).items()})
    timeout = (
        float(step["timeout-minutes"]) * 60 if step.get("timeout-minutes") else None
    )
    if "uses" in step:
        handler = handler_for(str(step["uses"]))
        if handler is None:
            print(
                f"::error::no CircleCI replacement for {step['uses']}: add one to HANDLERS or move the step to a job that stays on Actions"
            )
            _record(step, "failure", {})
            return
        try:
            rc, outputs = handler(run, step, ctx, env)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"::error::{step['uses']}: {exc}")
            rc, outputs = 1, {}
        _record(
            step,
            "skipped" if rc is None else "success" if rc == 0 else "failure",
            outputs,
        )
        return
    raw = json.dumps(
        {"run": step.get("run"), "env": step.get("env"), "if": step.get("if")}
    )
    if GITHUB_ONLY.search(raw):
        print(
            f"::error::{label} reads a value only GitHub Actions has (token / labels / PR number): move it to a job that stays on Actions"
        )
        _record(step, "failure", {})
        return
    script = render(str(step["run"]), ctx)
    cwd = run.workspace / str(render(step.get("working-directory") or ".", ctx))
    rc, outputs = _execute(run, script, env, step.get("shell"), cwd, timeout)
    _record(step, "success" if rc == 0 else "failure", outputs)


def plan(run: Run, doc: dict, job_id: str) -> list[tuple[str, str]]:
    """What each step would do if every earlier step succeeded, without running
    anything: ``run``, ``skip``, ``uses:<action>``, or a problem
    (``unsupported:<action>`` / ``github-only``)."""
    saved = (_STATE.failed, dict(_STATE.steps))
    out: list[tuple[str, str]] = []
    try:
        _STATE.failed = False
        for step in doc["jobs"][job_id].get("steps") or []:
            label = str(step.get("id") or step.get("name") or step.get("uses") or "run")
            if not condition(step.get("if"), context(run)):
                out.append((label, "skip"))
                continue
            if "uses" in step:
                uses = str(step["uses"])
                kind = "uses" if handler_for(uses) else "unsupported"
                out.append((label, f"{kind}:{uses.split('@', 1)[0]}"))
            else:
                raw = json.dumps(
                    {
                        "run": step.get("run"),
                        "env": step.get("env"),
                        "if": step.get("if"),
                    }
                )
                out.append((label, "github-only" if GITHUB_ONLY.search(raw) else "run"))
            if step.get("id"):
                _STATE.steps[step["id"]] = {
                    "outcome": "success",
                    "conclusion": "success",
                    "outputs": {},
                }
    finally:
        _STATE.failed, _STATE.steps = saved[0], saved[1]
    return out


def run_job(run: Run, doc: dict, job_id: str, inputs: dict | None = None) -> int:
    _STATE.__init__()
    job = doc["jobs"][job_id]
    if "uses" in job or "strategy" in job:
        raise ValueError(
            f"{job_id}: reusable-workflow and matrix jobs are not supported"
        )
    wf_env = {**(doc.get("env") or {}), **(job.get("env") or {})}
    for step in job.get("steps") or []:
        run_step(run, step, wf_env, inputs or {})
    print("\n| step | outcome |\n|---|---|")
    for name, outcome in _STATE.results:
        print(f"| {name} | {outcome} |")
    failed = [n for n, o in _STATE.results if o == "failure"]
    if _STATE.failed:
        print(f"\n{len(failed)} step(s) failed: {', '.join(failed)}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workflow", type=Path, required=True)
    p.add_argument("--job", required=True)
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
        "--out-dir", type=Path, required=True, help="artifacts and the step summary"
    )
    p.add_argument(
        "--plan", action="store_true", help="print what each step would do; run nothing"
    )
    args = p.parse_args(argv)
    workspace = Path.cwd()
    out = args.out_dir.resolve()
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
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
    )
    doc = yaml.safe_load(args.workflow.read_text(encoding="utf-8"))
    if args.plan:
        steps = plan(run, doc, args.job)
        for label, what in steps:
            print(f"{what:45s} {label}")
        return (
            1
            if any(w.startswith(("unsupported", "github-only")) for _, w in steps)
            else 0
        )
    return run_job(run, doc, args.job)


if __name__ == "__main__":
    sys.exit(main())
