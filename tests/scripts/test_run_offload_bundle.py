"""scripts/run_offload_bundle.py runs a bundle of Actions jobs in one CircleCI job.

A bundle (several .circleci/offload.toml entries with the same
``circleci_job`` and a ``job``) replaces several short Linux Actions jobs of a
same-repository pull request. These tests keep the bundle runner's choices the
ones Actions makes with the offload off: which jobs a pull request starts
(workflow paths, dorny/paths-filter outputs, the job's ``if:``), the ``needs``
order and context, the status functions of a job's ``if:``, and a clean
checkout for every job. The last tests keep every bundle entry of the real map
runnable on CircleCI.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_offload_bundle.py"
MAP = ROOT / ".circleci" / "offload.toml"

_SPEC = importlib.util.spec_from_file_location("run_offload_bundle", SCRIPT)
assert _SPEC and _SPEC.loader
bundle = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bundle
_SPEC.loader.exec_module(bundle)
runner = bundle.runner

_LINUX_ONLY = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)


# --------------------------------------------------------------------------
# A small repository: workflows and a map on dev, a pull request head
# --------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _wf(name: str, paths: list[str], jobs: dict) -> dict:
    return {
        "name": name,
        "on": {"pull_request": {"branches": ["dev"], "paths": paths}},
        "jobs": jobs,
    }


def _toml(entries: list[dict]) -> str:
    out = ["schema_version = 1", ""]
    for e in entries:
        out.append("[[job]]")
        for key in ("circleci_job", "workflow", "gha_job", "job"):
            if key in e:
                out.append(f"{key} = {json.dumps(e[key])}")
        if "matrix" in e:
            leg = ", ".join(f"{k} = {json.dumps(v)}" for k, v in e["matrix"].items())
            out.append(f"matrix = {{ {leg} }}")
        out.append("")
    return "\n".join(out)


def _entry(workflow: str, job: str, gha_job: str | None = None, **extra) -> dict:
    return {
        "circleci_job": "bundle-x",
        "workflow": workflow,
        "gha_job": gha_job or job,
        "job": job,
        **extra,
    }


def _repo(
    tmp_path: Path, workflows: dict[str, dict], entries: list[dict], pr: dict[str, str]
) -> tuple[Path, str, str]:
    """dev with the workflows and the map, and a pull request head that
    writes ``pr``; the workspace is left at the head. Returns (ws, dev, head)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q", "-b", "dev")
    _git(ws, "config", "user.email", "ci@example.invalid")
    _git(ws, "config", "user.name", "ci")
    _git(ws, "config", "commit.gpgsign", "false")
    for fname, doc in workflows.items():
        _write(
            ws / ".github" / "workflows" / fname, yaml.safe_dump(doc, sort_keys=False)
        )
    _write(ws / ".circleci" / "offload.toml", _toml(entries))
    _write(ws / "tracked.txt", "orig\n")
    _write(ws / ".gitignore", "ignored/\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "base")
    dev = _git(ws, "rev-parse", "HEAD")
    _git(ws, "checkout", "-qb", "feat")
    for rel, text in pr.items():
        _write(ws / rel, text)
    if pr:
        _git(ws, "add", "-A")
        _git(ws, "commit", "-qm", "pr")
    return ws, dev, _git(ws, "rev-parse", "HEAD")


def _main(
    ws: Path, tmp_path: Path, monkeypatch, base: str, head: str, *extra: str
) -> int:
    monkeypatch.chdir(ws)
    return bundle.main(
        [
            "--map",
            ".circleci/offload.toml",
            "--circleci-job",
            "bundle-x",
            "--base-sha",
            base,
            "--pr-head-sha",
            head,
            "--out-dir",
            str(tmp_path / "out"),
            *extra,
        ]
    )


@pytest.fixture
def log(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "log.txt"
    path.touch()
    monkeypatch.setenv("BUNDLE_LOG", str(path))
    return path


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _step(text: str) -> dict:
    return {"run": text}


def _logs(word: str) -> dict:
    return _step(f'echo "{word}" >> "$BUNDLE_LOG"')


# Workflow A: `second` needs `first`'s output and artifact. B: other paths.
_CHAIN = {
    "a.yml": _wf(
        "A",
        ["src/a/**"],
        {
            "first": {
                "runs-on": "ubuntu-latest",
                "outputs": {"val": "${{ steps.s.outputs.val }}"},
                "steps": [
                    {
                        "id": "s",
                        "run": (
                            'echo first >> "$BUNDLE_LOG"\n'
                            'echo "val=hello" >> "$GITHUB_OUTPUT"\n'
                            "echo changed > tracked.txt\n"
                            "echo junk > untracked.txt\n"
                            "mkdir -p ignored/cache && echo keep > ignored/cache/c.txt\n"
                            "echo stale > ignored/stale.txt\n"
                            'echo t > "$RUNNER_TEMP/scratch.txt"\n'
                            'mkdir -p "$RUNNER_TEMP/kept" && echo k > "$RUNNER_TEMP/kept/k.txt"\n'
                            'echo n > "$BUNDLE_SCRATCH/made-by-first"\n'
                            "mkdir -p dist && echo payload > dist/p.txt\n"
                        ),
                    },
                    {
                        "uses": "actions/upload-artifact@v4",
                        "with": {"name": "pay", "path": "dist/"},
                    },
                ],
            },
            "second": {
                "runs-on": "ubuntu-latest",
                "needs": "first",
                "steps": [
                    _step(
                        'echo "second:${{ needs.first.outputs.val }}:${{ needs.first.result }}" >> "$BUNDLE_LOG"\n'
                        'printf "%s|%s|%s\\n" "$(cat tracked.txt)" '
                        '"$(test -e untracked.txt && echo yes || echo no)" '
                        '"$(cat ignored/cache/c.txt)" >> "$BUNDLE_LOG"\n'
                        'for f in ignored/stale.txt "$RUNNER_TEMP/scratch.txt" '
                        '"$RUNNER_TEMP/kept/k.txt" "$BUNDLE_SCRATCH/made-by-first" '
                        '"$BUNDLE_SCRATCH/pre"; do '
                        'test -e "$f" && echo "${f##*/}:yes" || echo "${f##*/}:no"; '
                        'done >> "$BUNDLE_LOG"\n'
                        "test ! -e dist"
                    ),
                    {
                        "uses": "actions/download-artifact@v4",
                        "with": {"name": "pay", "path": "got"},
                    },
                    _step('echo "got:$(cat got/p.txt)" >> "$BUNDLE_LOG"'),
                ],
            },
        },
    ),
    "b.yml": _wf(
        "B", ["src/b/**"], {"only": {"runs-on": "ubuntu-latest", "steps": [_logs("b")]}}
    ),
}
# `second` is listed first: the run order follows `needs`, not the map.
_CHAIN_ENTRIES = [_entry("A", "second"), _entry("A", "first"), _entry("B", "only")]


# --------------------------------------------------------------------------
# Choosing the jobs
# --------------------------------------------------------------------------


def test_only_the_jobs_a_pull_request_starts_are_selected(
    tmp_path, monkeypatch, capsys
):
    ws, dev, head = _repo(tmp_path, _CHAIN, _CHAIN_ENTRIES, {"src/a/x.txt": "x\n"})
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only") == 0
    out = capsys.readouterr().out
    chosen = {
        (c.entry.workflow, c.entry.job): c.selected
        for c in bundle.select(
            bundle.load_entries(ws / ".circleci/offload.toml", "bundle-x", ws),
            ["src/a/x.txt"],
            ws / ".github" / "workflows",
        )
    }
    assert chosen == {("A", "second"): True, ("A", "first"): True, ("B", "only"): False}
    assert "none of b.yml's paths" in out


@pytest.mark.parametrize(
    "pr",
    [
        {".circleci/pr-offload.yml": "x\n"},
        {"scripts/run_workflow_job_steps.py": "#\n"},
        {"scripts/ci_job_matrix.py": "#\n"},
        {"scripts/run_offload_bundle.py": "#\n"},
    ],
)
def test_a_change_to_circleci_or_the_runner_selects_every_entry(
    tmp_path, monkeypatch, capsys, pr
):
    ws, dev, head = _repo(tmp_path, _CHAIN, _CHAIN_ENTRIES, pr)
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only") == 0
    assert "changes .circleci/ or the bundle runner" in capsys.readouterr().out
    selection = bundle.select(
        bundle.load_entries(ws / ".circleci/offload.toml", "bundle-x", ws),
        list(pr),
        ws / ".github" / "workflows",
    )
    assert all(c.selected for c in selection)


def test_all_selects_every_entry(tmp_path, monkeypatch):
    ws, dev, head = _repo(tmp_path, _CHAIN, _CHAIN_ENTRIES, {"docs/x.md": "x\n"})
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only") == 3
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only", "--all") == 0


def test_select_only_exits_3_when_nothing_is_selected(tmp_path, monkeypatch, capsys):
    ws, dev, head = _repo(tmp_path, _CHAIN, _CHAIN_ENTRIES, {"docs/x.md": "x\n"})
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only") == 3
    # No change at all (base == head) selects nothing either.
    assert _main(ws, tmp_path, monkeypatch, head, head, "--select-only") == 3
    assert "not selected" in capsys.readouterr().out


def test_unknown_circleci_job_or_workflow_exits_2(tmp_path, monkeypatch):
    ws, dev, head = _repo(
        tmp_path,
        _CHAIN,
        [*_CHAIN_ENTRIES, {**_entry("A", "first"), "circleci_job": "bundle-y"}],
        {"src/a/x.txt": "x\n"},
    )
    monkeypatch.chdir(ws)
    args = ["--map", ".circleci/offload.toml", "--base-sha", dev, "--pr-head-sha", head]
    args += ["--out-dir", str(tmp_path / "out"), "--select-only"]
    assert bundle.main([*args, "--circleci-job", "bundle-none"]) == 2
    _write(ws / ".github/workflows/dup.yml", yaml.safe_dump(_CHAIN["a.yml"]))
    assert bundle.main([*args, "--circleci-job", "bundle-y"]) == 2


# --------------------------------------------------------------------------
# Running the jobs
# --------------------------------------------------------------------------


@_LINUX_ONLY
def test_jobs_run_in_needs_order_with_outputs_artifacts_and_a_clean_checkout(
    tmp_path, monkeypatch, log, capsys
):
    ws, dev, head = _repo(tmp_path, _CHAIN, _CHAIN_ENTRIES, {"src/a/x.txt": "x\n"})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "pre").write_text("from before the bundle\n")
    monkeypatch.setenv("BUNDLE_SCRATCH", str(scratch))
    # The workspace paths and RUNNER_TEMP entries CircleCI's save_cache keeps.
    monkeypatch.setattr(bundle, "KEEP_IGNORED", ("ignored/cache",))
    monkeypatch.setattr(bundle, "KEEP_TEMP", ("kept",))
    assert (
        _main(
            ws,
            tmp_path,
            monkeypatch,
            dev,
            head,
            "--cpus",
            "2",
            "--clean-tmp",
            str(scratch),
        )
        == 0
    )
    # first runs before second although the map lists second first; each
    # job starts as on a fresh Actions runner: the tracked change, the
    # untracked file and the ignored files of first are gone for second, and
    # so are what first wrote to RUNNER_TEMP and to the --clean-tmp
    # directory; the kept build cache and RUNNER_TEMP entry and what was in
    # the --clean-tmp directory before the bundle stay; the artifact
    # round-trips; the output and result reach needs.first.
    assert _lines(log) == [
        "first",
        "second:hello:success",
        "orig|no|keep",
        "stale.txt:no",
        "scratch.txt:no",
        "k.txt:yes",
        "made-by-first:no",
        "pre:yes",
        "got:payload",
    ]
    assert not (scratch / "made-by-first").exists()
    assert (scratch / "pre").exists()
    out = capsys.readouterr().out
    assert out.index(">>> [1/2] A / first") < out.index(">>> [2/2] A / second")
    assert "<<< [2/2] A / second: success" in out
    table = out.split("| workflow |")[-1]
    assert "| B | only | not selected |" in table
    assert "| A | first | success |" in table


_FAILING = {
    "c.yml": _wf(
        "C",
        ["src/**"],
        {
            "bad": {
                "runs-on": "ubuntu-latest",
                "steps": [_logs("bad"), _step("exit 1")],
            },
            "after": {
                "runs-on": "ubuntu-latest",
                "needs": "bad",
                "steps": [_logs("after")],
            },
            "always": {
                "runs-on": "ubuntu-latest",
                "needs": "bad",
                "if": "${{ always() }}",
                "steps": [_logs("always")],
            },
            "chain": {
                "runs-on": "ubuntu-latest",
                "needs": "after",
                "if": "failure()",
                "steps": [_logs("chain-on-failure")],
            },
            "notcancelled": {
                "runs-on": "ubuntu-latest",
                "needs": ["bad", "after"],
                "if": "${{ !cancelled() && needs.after.result == 'skipped' }}",
                "steps": [_logs("notcancelled")],
            },
        },
    )
}


@_LINUX_ONLY
def test_a_failed_need_skips_the_job_and_fails_the_bundle(
    tmp_path, monkeypatch, log, capsys
):
    entries = [
        _entry("C", j) for j in ("notcancelled", "chain", "always", "after", "bad")
    ]
    ws, dev, head = _repo(tmp_path, _FAILING, entries, {"src/a.txt": "x\n"})
    assert _main(ws, tmp_path, monkeypatch, dev, head) == 1
    # `after` (success() implied) is skipped; always() runs; failure() sees a
    # failed ancestor through the skipped `after`; !cancelled() runs.
    assert sorted(_lines(log)) == ["always", "bad", "chain-on-failure", "notcancelled"]
    table = capsys.readouterr().out.split("| workflow |")[-1]
    assert "| C | bad | failure |" in table
    assert "| C | after | skipped |" in table
    assert "| C | always | success |" in table


_DORNY = {
    "d.yml": _wf(
        "D",
        ["src/**"],
        {
            "changes": {
                "runs-on": "ubuntu-latest",
                "outputs": {"py": "${{ steps.f.outputs.py }}"},
                "steps": [
                    {
                        "id": "f",
                        "uses": "dorny/paths-filter@v4.0.3",
                        "with": {"filters": "py:\n  - 'src/py/**'\n"},
                    }
                ],
            },
            "audit": {
                "runs-on": "ubuntu-latest",
                "needs": "changes",
                "if": "${{ !cancelled() && needs.changes.outputs.py == 'true' }}",
                "steps": [_logs("audit:${{ needs.changes.outputs.py }}")],
            },
        },
    )
}


def test_a_paths_filter_job_outside_the_bundle_decides_the_if(tmp_path):
    doc = _DORNY["d.yml"]
    for files, want in ((["src/other.txt"], False), (["src/py/a.py"], True)):
        needs = bundle.needs_context(doc, "audit", {}, set(), files)
        assert needs["changes"] == {
            "result": "success",
            "outputs": {"py": "true" if want else "false"},
        }
        assert bundle.job_runs(doc, "audit", needs, {}) is want


@_LINUX_ONLY
@pytest.mark.parametrize(
    "pr,want,rc",
    [
        ({"src/py/a.py": "x\n"}, ["audit:true"], 0),
        ({"src/other.txt": "x\n"}, [], 3),
    ],
)
def test_paths_filter_outputs_choose_and_feed_the_job(
    tmp_path, monkeypatch, log, pr, want, rc
):
    ws, dev, head = _repo(tmp_path, _DORNY, [_entry("D", "audit")], pr)
    assert _main(ws, tmp_path, monkeypatch, dev, head, "--select-only") == rc
    assert _main(ws, tmp_path, monkeypatch, dev, head) == 0
    assert _lines(log) == want


@_LINUX_ONLY
def test_every_paths_filter_matches_when_every_entry_is_selected(
    tmp_path, monkeypatch, log
):
    """A change to .circleci/ runs the whole bundle: a paths filter then reads
    as matched, so the job is not skipped by its own ``if:``."""
    ws, dev, head = _repo(
        tmp_path, _DORNY, [_entry("D", "audit")], {".circleci/x.yml": "x\n"}
    )
    assert _main(ws, tmp_path, monkeypatch, dev, head) == 0
    assert _lines(log) == ["audit:true"]


def test_vars_read_with_the_offload_off(tmp_path):
    doc = _wf(
        "E",
        ["src/**"],
        {
            "j": {
                "runs-on": "ubuntu-latest",
                "if": "vars.CIRCLECI_PR_OFFLOAD == 'false'",
                "steps": [_logs("j")],
            }
        },
    )
    assert bundle.job_runs(doc, "j", {}, {}) is True


def test_order_keeps_the_map_order_within_needs():
    doc = {
        "jobs": {
            "a": {},
            "b": {"needs": ["a"]},
            "c": {},
            "d": {"needs": ["b", "c"]},
        }
    }
    entries = [
        bundle.Entry("x", "W", "d", "d", {}, Path("w.yml"), doc),
        bundle.Entry("x", "W", "c", "c", {}, Path("w.yml"), doc),
        bundle.Entry("x", "W", "b", "b", {}, Path("w.yml"), doc),
        bundle.Entry("x", "V", "a", "a", {}, Path("v.yml"), doc),
        bundle.Entry("x", "W", "a", "a", {}, Path("w.yml"), doc),
    ]
    got = [(e.workflow, e.job) for e in bundle.order(entries)]
    assert got == [("W", "c"), ("V", "a"), ("W", "a"), ("W", "b"), ("W", "d")]


# --------------------------------------------------------------------------
# The real map
# --------------------------------------------------------------------------


def _bundle_entries() -> list[dict]:
    return [
        e for e in tomllib.loads(MAP.read_text(encoding="utf-8"))["job"] if "job" in e
    ]


def _id(e: dict) -> str:
    leg = ",".join(f"{k}={v}" for k, v in (e.get("matrix") or {}).items())
    return f"{e['circleci_job']}:{e['workflow']}:{e['job']}" + (
        f"[{leg}]" if leg else ""
    )


def _real_run(tmp_path: Path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "tmp").mkdir()
    summary = tmp_path / "artifacts" / "summary.md"
    summary.touch()
    return runner.Run(
        ROOT,
        tmp_path / "tmp",
        tmp_path / "artifacts",
        summary,
        "a" * 40,
        "b" * 40,
        "c" * 40,
        "pull_request",
    )


@pytest.mark.parametrize("entry", _bundle_entries(), ids=_id)
def test_every_bundle_entry_resolves_and_can_run_on_circleci(tmp_path, entry):
    path = bundle.find_workflow(ROOT / ".github" / "workflows", entry["workflow"])
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    run = _real_run(tmp_path)
    runner._STATE.__init__()
    runner._STATE.workspace = ROOT
    leg = {k: runner._shown(v) for k, v in (entry.get("matrix") or {}).items()}
    rdoc, job_id, inputs, matrix = runner.resolve_job(run, doc, entry["job"], leg)
    steps = runner.plan(run, rdoc, job_id, inputs, matrix)
    problems = [
        (label, what)
        for label, what in steps
        if what.startswith(("unsupported", "github-only"))
    ]
    assert not problems, (
        f"{_id(entry)}: these steps cannot run on CircleCI; give the action a "
        f"replacement in scripts/run_workflow_job_steps.py HANDLERS or take the "
        f"entry out of the bundle: {problems}"
    )


def test_every_bundle_entry_is_a_job_actions_starts_with_the_offload_off():
    """Selection looks the entry up by its display name: a name Actions does
    not show would never be selected (and never run)."""
    jobs, _ = runner.m.expand(
        "pull_request", files=None, vars={"CIRCLECI_PR_OFFLOAD": "false"}
    )
    shown = {(j.workflow, j.name) for j in jobs}
    missing = []
    for e in _bundle_entries():
        path = bundle.find_workflow(ROOT / ".github" / "workflows", e["workflow"])
        if (path.name, e["gha_job"]) not in shown:
            missing.append(_id(e))
    assert not missing
