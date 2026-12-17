#!/usr/bin/env python3
"""Expand the GitHub Actions jobs one event starts, without running them.

Reads ``.github/workflows/*.yml`` and lists every job (matrix entry included)
that a ``pull_request`` to dev or a ``push`` to dev would start, with the OS
its runner uses. Path filters are ignored, so the result is the job set of a
change that touches every runtime: the worst case one pull request can queue.

Used by ``tests/scripts/test_pr_os_job_allowlist.py`` (the macOS / Windows
jobs a pull request may start) and by hand to compare job counts::

    python scripts/ci_job_matrix.py --event pull_request --summary
    python scripts/ci_job_matrix.py --event push --os macos

Expressions (``${{ ... }}``) are evaluated with a small evaluator. ``needs``
outputs read as ``'true'`` (every path filter matched) and unknown values as
empty. A job whose ``if`` cannot be evaluated is counted (fail-safe: the
allowlist test then sees it).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
REPOSITORY = "ayutaz/piper-plus"

# ---------------------------------------------------------------------------
# Expression evaluator (the subset the workflows here use)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<num>-?\d+(?:\.\d+)?)|(?P<str>'(?:[^']|'')*')"
    r"|(?P<op>==|!=|<=|>=|&&|\|\||[!<>()\[\],.*])|(?P<name>[A-Za-z_][A-Za-z0-9_-]*))"
)


class ExprError(Exception):
    pass


class _Any(dict):
    """A context whose every key reads as ``value`` (``needs.*.outputs.*``)."""

    def __init__(self, value: Any):
        super().__init__()
        self._value = value

    def get(self, key, default=None):  # noqa: ARG002 - dict API
        return self._value


def _tokens(text: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ExprError(f"cannot tokenize {text[pos:]!r}")
        pos = m.end()
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
    return out


def _truthy(v: Any) -> bool:
    return (
        v not in (None, False, 0, "", -0.0) if not isinstance(v, (list, dict)) else True
    )


def _coerce_eq(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return a == b


class _Parser:
    def __init__(self, text: str, ctx: dict):
        self.toks = _tokens(text)
        self.i = 0
        self.ctx = ctx

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if value is not None and tok[1] != value:
            raise ExprError(f"expected {value!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self):
        v = self.or_()
        if self.i != len(self.toks):
            raise ExprError(f"trailing tokens {self.toks[self.i :]}")
        return v

    def or_(self):
        v = self.and_()
        while self.peek()[1] == "||":
            self.take()
            r = self.and_()
            v = v if _truthy(v) else r
        return v

    def and_(self):
        v = self.cmp()
        while self.peek()[1] == "&&":
            self.take()
            r = self.cmp()
            v = r if _truthy(v) else v
        return v

    def cmp(self):
        v = self.unary()
        while self.peek()[1] in ("==", "!=", "<", ">", "<=", ">="):
            op = self.take()[1]
            r = self.unary()
            if op == "==":
                v = _coerce_eq(v, r)
            elif op == "!=":
                v = not _coerce_eq(v, r)
            else:
                v = {"<": v < r, ">": v > r, "<=": v <= r, ">=": v >= r}[op]
        return v

    def unary(self):
        if self.peek()[1] == "!":
            self.take()
            return not _truthy(self.unary())
        return self.postfix()

    def postfix(self):
        v = self.primary()
        while self.peek()[1] in (".", "["):
            if self.take()[1] == ".":
                kind, name = self.take()
                if kind != "name" and name != "*":
                    raise ExprError(f"bad property {name!r}")
                v = v.get(name) if isinstance(v, dict) else None
            else:
                key = self.or_()
                self.take("]")
                if isinstance(v, dict):
                    v = v.get(key)
                elif isinstance(v, list) and isinstance(key, (int, float)):
                    v = v[int(key)] if 0 <= int(key) < len(v) else None
                else:
                    v = None
        return v

    def primary(self):
        kind, val = self.take()
        if kind == "num":
            return float(val) if "." in val else int(val)
        if kind == "str":
            return val[1:-1].replace("''", "'")
        if val == "(":
            v = self.or_()
            self.take(")")
            return v
        if kind != "name":
            raise ExprError(f"unexpected {val!r}")
        if val in ("true", "false"):
            return val == "true"
        if val == "null":
            return None
        if self.peek()[1] == "(":
            self.take()
            args = []
            while self.peek()[1] != ")":
                args.append(self.or_())
                if self.peek()[1] == ",":
                    self.take()
            self.take(")")
            return _call(val, args)
        return self.ctx.get(val)


def _call(name: str, args: list) -> Any:
    lname = name.lower()
    if lname == "fromjson":
        return json.loads(args[0])
    if lname == "tojson":
        return json.dumps(args[0])
    if lname == "contains":
        hay, needle = args
        if isinstance(hay, list):
            return any(_coerce_eq(x, needle) for x in hay)
        return isinstance(hay, str) and str(needle).lower() in hay.lower()
    if lname == "startswith":
        return isinstance(args[0], str) and args[0].lower().startswith(
            str(args[1]).lower()
        )
    if lname == "endswith":
        return isinstance(args[0], str) and args[0].lower().endswith(
            str(args[1]).lower()
        )
    if lname == "format":
        fmt = args[0]
        for n, a in enumerate(args[1:]):
            fmt = fmt.replace(f"{{{n}}}", "" if a is None else str(a))
        return fmt
    if lname == "join":
        sep = args[1] if len(args) > 1 else ","
        return sep.join(map(str, args[0])) if isinstance(args[0], list) else args[0]
    if lname in ("always", "success"):
        return True
    if lname in ("failure", "cancelled"):
        return False
    if lname == "hashfiles":
        return "hash"
    raise ExprError(f"unknown function {name}")


_EXPR = re.compile(r"\$\{\{((?:(?!\}\}).)*)\}\}", re.S)


def evaluate(value: Any, ctx: dict) -> Any:
    """Evaluate every ``${{ }}`` in ``value`` (recursively for lists / dicts)."""
    if isinstance(value, list):
        return [evaluate(v, ctx) for v in value]
    if isinstance(value, dict):
        return {k: evaluate(v, ctx) for k, v in value.items()}
    if not isinstance(value, str) or "${{" not in value:
        return value
    whole = _EXPR.fullmatch(value.strip())
    if whole:
        return _Parser(whole.group(1), ctx).parse()
    return _EXPR.sub(lambda m: str(_Parser(m.group(1), ctx).parse()), value)


def evaluate_if(cond: Any, ctx: dict) -> bool:
    if cond is None:
        return True
    if isinstance(cond, bool):
        return cond
    text = str(cond).strip()
    whole = _EXPR.fullmatch(text)
    return _truthy(_Parser(whole.group(1) if whole else text, ctx).parse())


# ---------------------------------------------------------------------------
# Matrix expansion (GitHub's include / exclude semantics)
# ---------------------------------------------------------------------------


def expand_matrix(matrix: Any, ctx: dict) -> list[dict]:
    if matrix is None:
        return [{}]
    matrix = evaluate(matrix, ctx)
    if not isinstance(matrix, dict):
        raise ExprError(f"matrix is not a mapping: {matrix!r}")
    include = matrix.get("include") or []
    exclude = matrix.get("exclude") or []
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    for k, v in axes.items():
        if not isinstance(v, list):
            raise ExprError(f"matrix axis {k} is not a list: {v!r}")
    combos = (
        [
            dict(zip(axes, vals, strict=True))
            for vals in itertools.product(*axes.values())
        ]
        if axes
        else []
    )

    def matches(combo: dict, pattern: dict) -> bool:
        return all(k in combo and _coerce_eq(combo[k], v) for k, v in pattern.items())

    combos = [c for c in combos if not any(matches(c, e) for e in exclude)]
    originals = [dict(c) for c in combos]
    for inc in include:
        merged = False
        for n, base in enumerate(originals):
            if all(
                k not in base or _coerce_eq(base[k], v)
                for k, v in inc.items()
                if k in axes
            ):
                combos[n].update(inc)
                merged = True
        if not merged:
            combos.append(dict(inc))
    return combos or ([] if (axes or include) else [{}])


# ---------------------------------------------------------------------------
# Workflow walking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    workflow: str  # file name, e.g. python-tests.yml
    job: str  # "test" or "caller / callee"
    name: str  # display name with the matrix values
    os: str  # linux | macos | windows | unknown
    runs_on: str

    @property
    def key(self) -> str:
        return f"{self.workflow}::{self.name}"


def _os_of(runs_on: Any) -> str:
    text = json.dumps(runs_on).lower()
    if "macos" in text:
        return "macos"
    if "windows" in text:
        return "windows"
    if "ubuntu" in text or "linux" in text:
        return "linux"
    return "unknown"


def _triggers(doc: dict) -> dict:
    on = doc.get(True, doc.get("on"))
    if isinstance(on, str):
        return {on: {}}
    if isinstance(on, list):
        return {k: {} for k in on}
    return {k: (v or {}) for k, v in (on or {}).items()}


def _branch_ok(spec: dict, branch: str) -> bool:
    branches = spec.get("branches")
    if branches is not None:
        return any(re.fullmatch(b.replace("*", ".*"), branch) for b in branches)
    ignore = spec.get("branches-ignore")
    if ignore is not None:
        return not any(re.fullmatch(b.replace("*", ".*"), branch) for b in ignore)
    # A tag-only push never starts on a branch.
    return not ("tags" in spec and "branches" not in spec)


def starts_on(doc: dict, event: str, branch: str = "dev") -> bool:
    trig = _triggers(doc)
    if event not in trig:
        return False
    return _branch_ok(trig[event], branch)


def _context(event: str, inputs: dict, matrix: dict | None = None) -> dict:
    ref = "refs/heads/dev" if event == "push" else "refs/pull/1/merge"
    pr = {
        "number": 1,
        "draft": False,
        "labels": [],
        "head": {"repo": {"fork": False, "full_name": REPOSITORY}, "ref": "feature"},
        "base": {"ref": "dev"},
    }
    return {
        "github": {
            "event_name": event,
            "ref": ref,
            "ref_name": "dev" if event == "push" else "1/merge",
            "base_ref": "dev" if event == "pull_request" else "",
            "head_ref": "feature" if event == "pull_request" else "",
            "repository": REPOSITORY,
            "repository_owner": REPOSITORY.split("/", maxsplit=1)[0],
            "actor": "maintainer",
            "event": {"pull_request": pr} if event == "pull_request" else {"ref": ref},
            "workflow": "",
        },
        "inputs": inputs,
        "needs": _Any({"outputs": _Any("true"), "result": "success"}),
        "matrix": matrix or {},
        "vars": _Any(""),
        "secrets": _Any(""),
        "env": _Any(""),
        "runner": {"os": "Linux", "temp": "/tmp"},
        "strategy": {},
        "steps": _Any({}),
    }


def _callee_inputs(callee: dict, given: dict) -> dict:
    trig = _triggers(callee).get("workflow_call") or {}
    out = {}
    for name, spec in (trig.get("inputs") or {}).items():
        out[name] = (spec or {}).get("default")
    out.update(given or {})
    return out


def _shown(value: Any) -> str:
    """A matrix value the way GitHub prints it in a job name."""
    return json.dumps(value) if isinstance(value, bool) or value is None else str(value)


def _jobs_of(
    path: Path, doc: dict, event: str, inputs: dict, prefix: str, warnings: list
) -> list[Job]:
    jobs: list[Job] = []
    for job_id, job in (doc.get("jobs") or {}).items():
        base_ctx = _context(event, inputs)
        try:
            combos = expand_matrix((job.get("strategy") or {}).get("matrix"), base_ctx)
        except (ExprError, json.JSONDecodeError, TypeError) as exc:
            warnings.append(
                f"{path.name}:{job_id}: matrix not expanded ({exc}); counted once"
            )
            combos = [{}]
        for combo in combos:
            ctx = _context(event, inputs, combo)
            try:
                if not evaluate_if(job.get("if"), ctx):
                    continue
            except (ExprError, json.JSONDecodeError, TypeError) as exc:
                warnings.append(
                    f"{path.name}:{job_id}: if not evaluated ({exc}); counted"
                )
            suffix = (
                f" ({', '.join(_shown(v) for v in combo.values())})" if combo else ""
            )
            try:
                shown = evaluate(job.get("name"), ctx) if job.get("name") else None
            except (ExprError, json.JSONDecodeError, TypeError):
                shown = None
            # GitHub appends the matrix values to a name that does not use them.
            raw_name = str(job.get("name") or "")
            label = (
                f"{prefix}{shown or job_id}{'' if 'matrix.' in raw_name else suffix}"
            )
            uses = job.get("uses")
            if isinstance(uses, str) and uses.startswith("./.github/workflows/"):
                callee_path = ROOT / uses[2:]
                callee = yaml.safe_load(callee_path.read_text("utf-8"))
                try:
                    given = evaluate(job.get("with") or {}, ctx)
                except (ExprError, json.JSONDecodeError, TypeError) as exc:
                    warnings.append(f"{path.name}:{job_id}: with not evaluated ({exc})")
                    given = {}
                inner = _jobs_of(
                    callee_path,
                    callee,
                    event,
                    _callee_inputs(callee, given),
                    f"{label} / ",
                    warnings,
                )
                jobs.extend(
                    Job(path.name, f"{job_id} / {j.job}", j.name, j.os, j.runs_on)
                    for j in inner
                )
                continue
            try:
                runs_on = evaluate(job.get("runs-on"), ctx)
            except (ExprError, json.JSONDecodeError, TypeError):
                runs_on = job.get("runs-on")
            jobs.append(
                Job(path.name, job_id, label, _os_of(runs_on), json.dumps(runs_on))
            )
    return jobs


def expand(event: str, workflows: Path = WORKFLOWS) -> tuple[list[Job], list[str]]:
    """Every job one ``event`` to dev starts, paths ignored."""
    jobs: list[Job] = []
    warnings: list[str] = []
    for path in sorted(workflows.glob("*.yml")):
        doc = yaml.safe_load(path.read_text("utf-8"))
        if not isinstance(doc, dict) or not starts_on(doc, event):
            continue
        jobs.extend(_jobs_of(path, doc, event, {}, "", warnings))
    return jobs, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event", choices=("pull_request", "push"), default="pull_request")
    ap.add_argument("--os", choices=("linux", "macos", "windows", "unknown"))
    ap.add_argument(
        "--summary", action="store_true", help="counts per OS and workflow only"
    )
    ap.add_argument("--workflows", type=Path, default=WORKFLOWS)
    args = ap.parse_args(argv)
    jobs, warnings = expand(args.event, args.workflows)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.os:
        jobs = [j for j in jobs if j.os == args.os]
    if args.summary:
        by_os = Counter(j.os for j in jobs)
        print(
            f"total {len(jobs)}: "
            + ", ".join(f"{k} {v}" for k, v in sorted(by_os.items()))
        )
        per_wf = Counter(
            (j.workflow, j.os) for j in jobs if j.os in ("macos", "windows")
        )
        for (wf, os_), n in sorted(per_wf.items()):
            print(f"  {os_:8} {n:3}  {wf}")
        return 0
    for j in sorted(jobs, key=lambda j: (j.os, j.key)):
        print(f"{j.os}\t{j.key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
