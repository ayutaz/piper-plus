#!/usr/bin/env python3
"""A workflow only re-runs on the files its trigger names (Issue #1113).

``scripts/check_trigger_coverage.py`` holds a GATE to what it asserts on and
to what its ``scripts/{check,test,verify}_*.py`` read. Two kinds of input sit
outside that on purpose, and the CI audit of 2026-12-08 (origin/dev 7ab64fac)
found 13 un-triggered cases among them (#1108 C++, #1109 C#, #1110 WASM,
#1111 Go, #1112 the rest):

* the helpers a workflow runs -- a composite action or reusable workflow it
  calls with ``uses: ./...``, and the ``*.sh``, ``tools/*.py`` and
  ``scripts/*.py`` its ``run:`` steps call. ``build-linux-armv7.yml`` used
  ``.github/actions/retry-upload`` and six workflows ran
  ``scripts/install_onnxruntime_nuget.sh`` without listing them, so a broken
  helper surfaced only after merge or at release time.
* the files a runtime's tests open -- contract fixtures, test models, golden
  data. A pull request that regenerated ``tests/fixtures/ssml/contract.json``
  ran no C++ or npm test against it.

This gate checks both:

``helper``
    Every workflow that filters on ``paths:`` must list each helper it calls,
    under every ``paths:`` block (``pull_request`` and ``push`` are separate
    filters). The helpers of a called composite action or reusable workflow
    count too, because a change to them changes what the caller runs. A job
    that a ``dorny/paths-filter`` output gates (``ci.yml``) must also have
    the helper matched by the filters its ``if:`` reads -- otherwise the
    workflow starts but the job that uses the helper is skipped.

``fixture``
    ``docs/spec/test-trigger-map.toml`` maps each runtime's test sources to
    the workflows (or the ``ci.yml`` jobs) that run them. Every repository
    file a test source names -- a literal path, or path pieces joined with
    ``/``, ``+``, ``Path.Join`` / ``filepath.Join`` / ``path.join`` arguments
    or ``.join(...)`` calls -- must be matched by each runner's trigger.

``docker-copy``
    ``tests/scripts/test_docker_workflow_paths.py`` checks the files a
    Dockerfile copies against ``docker-build.yml``. It reads its exemptions
    from the same table, so every kind of exemption has the same shape.

Exemptions live in ``[[exemptions]]`` of the TOML: ``check``, ``workflow``,
``path`` (a file, or a ``paths:``-style glob), ``reason`` and, where it
narrows the entry, ``source`` (the test file, Dockerfile or job). An entry
that no longer matches a finding fails, so a fixed gap cannot leave a stale
exemption behind.

Where it runs: ``tests/scripts/test_check_helper_fixture_triggers.py`` runs it
on the repository, and scripts-tests.yml runs that test on every pull request
(it has no ``paths:`` filter), so a gap fails CI whichever file opened it --
a new fixture read in a test, a new helper call, or a trimmed ``paths:``.
No pre-commit hook: its ``files:`` would have to repeat every test root of
the map. ``--root`` checks another checkout (the RED run against the audited
commit used it).

Exit codes: 0 = every trigger covers its helpers and fixtures, 1 = a gap.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency is in project dev extras
    raise SystemExit("PyYAML is required by check_helper_fixture_triggers.py") from exc

REPO_ROOT = Path(__file__).resolve().parent.parent
MAP_REL = "docs/spec/test-trigger-map.toml"

CHECKS = ("helper", "fixture", "docker-copy")


# --------------------------------------------------------------------------
# paths: semantics
# --------------------------------------------------------------------------


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """``paths:`` glob: ``*`` stays in one directory, ``**`` crosses them."""
    out: list[str] = []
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
    return re.compile("".join(out))


def glob_matches(pattern: str, path: str) -> bool:
    return _glob_regex(pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class Filter:
    """One trigger list: the ``paths:`` of one event, or a paths-filter union.

    ``ignore`` is True for ``paths-ignore``: the path is covered when no
    pattern matches it.
    """

    label: str
    patterns: tuple[str, ...]
    ignore: bool = False

    def covers(self, path: str) -> bool:
        if self.ignore:
            return not any(glob_matches(p, path) for p in self.patterns)
        # GitHub evaluates the list in order and a later `!pattern` wins over
        # an earlier match, so `src/cpp/**` then `!src/cpp/tests/**` does not
        # cover a test file.
        covered = False
        for pattern in self.patterns:
            if pattern.startswith("!"):
                if glob_matches(pattern[1:], path):
                    covered = False
            elif glob_matches(pattern, path):
                covered = True
        return covered


def workflow_filters(document: dict) -> list[Filter] | None:
    """The ``paths`` filters of ``pull_request`` and ``push``.

    None when the workflow is not path-filtered for any of them (it always
    runs, or only runs on events a change cannot start, such as
    ``workflow_call``).
    """
    trigger = document.get("on", document.get(True))
    if not isinstance(trigger, dict):
        return None
    filters: list[Filter] = []
    for event in ("pull_request", "push"):
        spec = trigger.get(event) if event in trigger else None
        if not isinstance(spec, dict):
            continue
        for key, ignore in (("paths", False), ("paths-ignore", True)):
            patterns = spec.get(key)
            if patterns is None:
                continue
            if isinstance(patterns, str):
                patterns = [patterns]
            filters.append(
                Filter(f"on.{event}.{key}", tuple(str(p) for p in patterns), ignore)
            )
    return filters or None


def _flatten(items: object) -> list[str]:
    if isinstance(items, str):
        return [items]
    if isinstance(items, list):
        return [glob for item in items for glob in _flatten(item)]
    return []


_NEEDS_OUTPUT_RE = re.compile(r"needs\.([\w-]+)\.outputs\.([\w-]+)")
_STEP_OUTPUT_RE = re.compile(r"steps\.([\w-]+)\.outputs\.([\w-]+)")


def job_filter(document: dict, job_id: str) -> Filter | None:
    """The paths-filter union a job's ``if:`` reads, or None if it reads none.

    ``ci.yml`` starts on every pull request and skips each job unless one of
    the ``changes`` outputs its ``if:`` names is true, so for such a job the
    trigger is the union of those dorny/paths-filter lists.
    """
    jobs = document.get("jobs") or {}
    job = jobs.get(job_id)
    if not isinstance(job, dict):
        return None
    patterns: list[str] = []
    names: list[str] = []
    for needs_job, output in _NEEDS_OUTPUT_RE.findall(str(job.get("if", ""))):
        producer = jobs.get(needs_job)
        if not isinstance(producer, dict):
            continue
        expr = str((producer.get("outputs") or {}).get(output, ""))
        for step_id, name in _STEP_OUTPUT_RE.findall(expr):
            for step in producer.get("steps") or []:
                if not isinstance(step, dict) or step.get("id") != step_id:
                    continue
                if not str(step.get("uses", "")).startswith("dorny/paths-filter@"):
                    continue
                raw = (step.get("with") or {}).get("filters")
                parsed = yaml.safe_load(raw) if isinstance(raw, str) else raw
                if isinstance(parsed, dict) and name in parsed:
                    patterns.extend(_flatten(parsed[name]))
                    names.append(name)
    if not names:
        return None
    return Filter(f"job {job_id} (filters {', '.join(sorted(set(names)))})", tuple(patterns))


# --------------------------------------------------------------------------
# Repository
# --------------------------------------------------------------------------


@dataclass
class Repo:
    root: Path
    tracked: set[str]

    def __post_init__(self) -> None:
        dirs: set[str] = set()
        for path in self.tracked:
            parts = path.split("/")
            for i in range(1, len(parts)):
                dirs.add("/".join(parts[:i]))
        self.dirs = dirs
        self._sh_by_name: dict[str, list[str]] = {}
        for path in self.tracked:
            if path.endswith(".sh"):
                self._sh_by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)

    @classmethod
    def at(cls, root: Path) -> "Repo":
        out = subprocess.run(
            ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
        )
        return cls(root, set(out.stdout.split()))

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8", errors="replace")

    def files_under(self, rel_dir: str) -> list[str]:
        prefix = rel_dir.rstrip("/") + "/"
        return sorted(p for p in self.tracked if p.startswith(prefix))

    def unique_shell_script(self, name: str) -> str | None:
        found = self._sh_by_name.get(name, [])
        return found[0] if len(found) == 1 else None


def load_yaml(repo: Repo, rel: str) -> dict:
    document = yaml.safe_load(repo.read(rel)) or {}
    if not isinstance(document, dict):
        raise ValueError(f"{rel}: not a YAML mapping")
    return document


# --------------------------------------------------------------------------
# helper: what a workflow calls
# --------------------------------------------------------------------------

# A helper named in a `run:` script. `$VAR/x.sh` and `./x.sh` are resolved
# below; `curl .../install.sh` is not a repository file and is dropped there.
_SHELL_RE = re.compile(r"(?<![\w.-])((?:[\w$.{}-]+/)*[\w.-]+\.sh)\b")
_PY_HELPER_RE = re.compile(r"(?<![\w./-])(?:\./)?((?:tools|scripts)/[\w./-]+\.py)\b")


@dataclass(frozen=True)
class Helper:
    path: str
    via: str  # how the workflow reaches it, for the report


def _norm(path: str) -> str:
    parts: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def run_helpers(repo: Repo, script: str, workdir: str) -> set[str]:
    found: set[str] = set()
    for token in _SHELL_RE.findall(script):
        if "://" in token:
            continue
        resolved = None
        if "$" not in token and "{" not in token:
            candidates = [_norm(token)]
            if workdir:
                candidates.append(_norm(f"{workdir}/{token}"))
            resolved = next((c for c in candidates if c in repo.tracked), None)
        else:
            # `$SCRIPTS/install_onnxruntime_nuget.sh`: the directory is a
            # variable; the name is unique in the repository.
            resolved = repo.unique_shell_script(token.rsplit("/", 1)[-1])
        if resolved:
            found.add(resolved)
    for token in _PY_HELPER_RE.findall(script):
        candidates = [_norm(token)]
        if workdir:
            candidates.append(_norm(f"{workdir}/{token}"))
        resolved = next((c for c in candidates if c in repo.tracked), None)
        if resolved:
            found.add(resolved)
    return found


def _local_uses(repo: Repo, uses: str) -> list[str]:
    """The repository files a ``uses: ./...`` reference loads."""
    target = _norm(uses)
    if target in repo.tracked:
        return [target]  # a reusable workflow
    return repo.files_under(target)  # a composite action directory


def _steps_of(document: dict) -> list[tuple[str, dict, str]]:
    """(job id, step, working directory) for workflows and composite actions."""
    out: list[tuple[str, dict, str]] = []
    runs = document.get("runs")
    if isinstance(runs, dict):  # composite action
        for step in runs.get("steps") or []:
            if isinstance(step, dict):
                out.append(("", step, str(step.get("working-directory") or "")))
        return out
    default_dir = str(
        (((document.get("defaults") or {}).get("run") or {}).get("working-directory"))
        or ""
    )
    for job_id, job in (document.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        job_dir = str(
            (((job.get("defaults") or {}).get("run") or {}).get("working-directory"))
            or default_dir
        )
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                out.append(
                    (str(job_id), step, str(step.get("working-directory") or job_dir))
                )
    return out


def _clean_workdir(workdir: str) -> str:
    # `${{ github.workspace }}/x` and `${{ ... }}` are the root or unknowable.
    workdir = re.sub(r"\$\{\{\s*github\.workspace\s*\}\}/?", "", workdir)
    return "" if "${{" in workdir else _norm(workdir)


def _declared_input_defaults(document: dict) -> dict[str, str]:
    """``inputs.<name>.default`` of a reusable workflow or composite action."""
    trigger = document.get("on", document.get(True))
    declared = None
    if isinstance(trigger, dict) and isinstance(trigger.get("workflow_call"), dict):
        declared = trigger["workflow_call"].get("inputs")
    if declared is None:
        declared = document.get("inputs")
    defaults: dict[str, str] = {}
    for name, spec in (declared or {}).items():
        if isinstance(spec, dict) and "default" in spec:
            defaults[str(name)] = _literal(spec["default"])
    return defaults


def _literal(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


_INPUT_TEST_RE = re.compile(r"^inputs\.([\w-]+)\s*(==|!=)\s*'([^']*)'$")


def skipped_by_inputs(condition: object, inputs: dict[str, str]) -> bool:
    """True when a step's ``if:`` is false for the caller's literal inputs.

    ``build-piper.yml`` runs ``tts-e2e-japanese`` only under
    ``if: inputs.e2e == 'japanese'``; a caller passing ``e2e: multilingual``
    never reaches it. Only ``&&``-joined ``inputs.x == / != 'v'`` tests are
    read; an input the caller passes as an expression, and any other
    condition, count as "may run".
    """
    if not isinstance(condition, str) or not inputs:
        return False
    expr = condition.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    if "||" in expr or "(" in expr:
        return False
    for conjunct in expr.split("&&"):
        match = _INPUT_TEST_RE.match(conjunct.strip())
        if not match:
            continue
        name, op, expected = match.groups()
        actual = inputs.get(name)
        if actual is None or "${{" in actual:
            continue
        if (actual == expected) != (op == "=="):
            return True
    return False


def helpers_by_job(
    repo: Repo,
    rel: str,
    seen: frozenset[str] = frozenset(),
    inputs: dict[str, str] | None = None,
) -> dict[str, set[Helper]]:
    """Helpers a workflow or composite action calls, grouped by job id.

    Called composite actions and reusable workflows contribute their own
    helpers (transitively), attributed to the calling job. ``inputs`` are the
    literal ``with:`` values the caller passes, used to drop steps whose
    ``if:`` they rule out.
    """
    document = load_yaml(repo, rel)
    grouped: dict[str, set[Helper]] = {}
    seen = seen | {rel}
    known = {**_declared_input_defaults(document), **(inputs or {})}

    def add(job: str, helper: Helper) -> None:
        grouped.setdefault(job, set()).add(helper)

    def add_uses(job: str, uses: str, with_: object) -> None:
        files = _local_uses(repo, uses)
        for path in files:
            add(job, Helper(path, f"uses: {uses}"))
        passed = {
            str(k): _literal(v) for k, v in (with_ or {}).items()
        } if isinstance(with_, dict) else {}
        for path in files:
            if path in seen or not path.endswith((".yml", ".yaml")):
                continue
            if not (path.endswith("/action.yml") or path.endswith("/action.yaml")
                    or path.startswith(".github/workflows/")):
                continue
            for inner in helpers_by_job(repo, path, seen, passed).values():
                for helper in inner:
                    add(job, Helper(helper.path, f"{uses} -> {helper.via}"))

    # Job-level `uses: ./.github/workflows/x.yml` (reusable workflow call).
    for job_id, job in (document.get("jobs") or {}).items():
        if isinstance(job, dict) and str(job.get("uses", "")).startswith("./"):
            add_uses(str(job_id), str(job["uses"]), job.get("with"))
    for job_id, step, workdir in _steps_of(document):
        if skipped_by_inputs(step.get("if"), known) or never_runs_on_change(
            step.get("if")
        ):
            continue
        uses = str(step.get("uses", ""))
        if uses.startswith("./"):
            add_uses(job_id, uses, step.get("with"))
        script = step.get("run")
        if isinstance(script, str):
            for path in run_helpers(repo, script, _clean_workdir(workdir)):
                add(job_id, Helper(path, "run:"))
    return grouped


# Events a change to a file can start: only these honour `paths:`.
_CHANGE_EVENTS = {"pull_request", "pull_request_target", "push"}
_NEVER_ATOMS = (
    re.compile(r"^startsWith\(\s*github\.ref\s*,\s*'refs/tags/[^']*'\s*\)$"),
    re.compile(r"^github\.event_name\s*==\s*'(?P<event>\w+)'$"),
)


def never_runs_on_change(condition: object) -> bool:
    """True when a job's ``if:`` admits only tag pushes or non-change events.

    ``cpp-tests.yml``'s sanitizer jobs run on ``workflow_dispatch`` only and
    the release jobs of ``release-shared-lib.yml`` on a tag or a manual run;
    no file change starts them, so their helpers need no ``paths:`` entry.
    Anything this cannot read (parentheses, ``!=``, other functions) is
    treated as "may run" -- the check stays strict when unsure.
    """
    if not isinstance(condition, str):
        return False
    expr = condition.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    if not expr or "(" in expr.replace("startsWith(", ""):
        return False
    for alternative in expr.split("||"):
        conjuncts = [c.strip() for c in alternative.split("&&")]
        if not any(_never_atom(c) for c in conjuncts):
            return False
    return True


def _never_atom(text: str) -> bool:
    tags, event = _NEVER_ATOMS
    if tags.match(text):
        return True
    match = event.match(text)
    return bool(match and match.group("event") not in _CHANGE_EVENTS)


# Gate scripts are held to their trigger by check_trigger_coverage.py (with
# their inputs and its own ALLOWLIST); repeating them here would report one
# gap twice under two allowlists.
GATE_SCRIPT_RE = re.compile(r"^scripts/(?:check|test|verify)_[\w]+\.py$")


@dataclass(frozen=True)
class Finding:
    check: str
    workflow: str
    path: str
    source: str  # test file / job / Dockerfile
    message: str


def helper_findings(repo: Repo) -> list[Finding]:
    findings: list[Finding] = []
    for workflow in sorted(
        p for p in repo.tracked if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", p)
    ):
        name = workflow.rsplit("/", 1)[-1]
        document = load_yaml(repo, workflow)
        filters = workflow_filters(document)
        grouped = helpers_by_job(repo, workflow)
        jobs = document.get("jobs") or {}
        for job_id, helpers in sorted(grouped.items()):
            if never_runs_on_change((jobs.get(job_id) or {}).get("if")):
                continue
            job_level = job_filter(document, job_id) if job_id else None
            for helper in sorted(helpers, key=lambda h: (h.path, h.via)):
                if GATE_SCRIPT_RE.match(helper.path):
                    continue
                misses = [f for f in filters or [] if not f.covers(helper.path)]
                if job_level is not None and not job_level.covers(helper.path):
                    misses.append(job_level)
                for miss in misses:
                    findings.append(
                        Finding(
                            "helper",
                            name,
                            helper.path,
                            job_id,
                            f"{name}: job {job_id} calls {helper.path} "
                            f"({helper.via}) but {miss.label} does not match it",
                        )
                    )
    return _dedupe(findings)


def _dedupe(findings: list[Finding]) -> list[Finding]:
    seen: set[str] = set()
    out: list[Finding] = []
    for finding in findings:
        if finding.message not in seen:
            seen.add(finding.message)
            out.append(finding)
    return out


# --------------------------------------------------------------------------
# fixture: what a test opens
# --------------------------------------------------------------------------

_C_LIKE_SUFFIXES = (
    ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".js", ".mjs",
    ".cjs", ".ts", ".kt", ".kts", ".java", ".swift",
)
SOURCE_SUFFIXES = _C_LIKE_SUFFIXES + (".py",)

# What may sit between two string literals that build one path:
# `"a" / "b"`, `"a" + "b"`, `path("a") / "b"`, `Join(d, "a", "b")`,
# `.join("a").join("b")`,
# and line breaks inside an argument list.
_GLUE_RE = re.compile(
    r"""(?x)^(?:
        \s | , | / | \+ | <<       # `<<`: a C++ stream message
      | \)(?=\s*[/+])         # C++ `fs::path("tests") / "fixtures"`
      | \)\s*\.\s*(?:join|Join|resolve|joinpath|appendingPathComponent|appending)\s*\(
      | path\s*:\s*            # Swift `appending(path: "x")`
    )*$"""
)
_PATH_LITERAL_RE = re.compile(r"/?[\w.@-]+(?:/[\w.@-]+)+")


def _scan_literals(text: str) -> list[tuple[int, int, str]]:
    """(start, end, value) of string literals in a C-like source.

    Comments are skipped, so a path named in prose does not count. Escapes
    are not decoded; a path never needs one.
    """
    out: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch == '"' and text.startswith('"""', i):  # Kotlin / Swift raw
            j = text.find('"""', i + 3)
            j = n if j < 0 else j
            out.append((i, j + 3, text[i + 3 : j]))
            i = j + 3
            continue
        if ch in "\"'`":
            j = i + 1
            while j < n and text[j] != ch:
                if text[j] == "\\":
                    j += 1
                elif text[j] == "\n" and ch != "`":
                    break
                j += 1
            if j < n and text[j] == ch:
                # A char literal ('a') is not a path; keep it, it matches nothing.
                out.append((i, j + 1, text[i + 1 : j]))
                i = j + 1
                continue
            i = j
            continue
        i += 1
    return out


# A sequence of string literals that may build one path, each with the text
# that joined it to the previous one ("" for the first).
Run = list[tuple[str, str]]

# `const string FixtureFileName = "apply_cases.json";` (C#), `const X = "..."`
# (JS), `X := "..."` (Go), `let X = "..."` / `const X: &str = "..."` (Rust),
# `constexpr char X[] = "..."` (C++): a name bound once to a file name, then
# used as the last piece of a `Join(...)`.
_CONST_RE = re.compile(
    r"""(?x)\b([A-Za-z_]\w*)\s*(?:\[\s*\]\s*)?(?::\s*&(?:'static\s+)?str\s*)?(?::=|=)\s*
        (?P<q>["'])([\w.@/-]+)(?P=q)\s*[;,\n)]"""
)


def _constants(text: str) -> dict[str, str]:
    seen: dict[str, set[str]] = {}
    for match in _CONST_RE.finditer(text):
        seen.setdefault(match.group(1), set()).add(match.group(3))
    return {name: next(iter(v)) for name, v in seen.items() if len(v) == 1}


def _literal_runs(text: str) -> list[Run]:
    tokens = [(s, e, v) for s, e, v in _scan_literals(text)]
    constants = _constants(text)
    if constants:
        names = re.compile(r"\b(" + "|".join(map(re.escape, constants)) + r")\b")
        spans = [(s, e) for s, e, _ in tokens]
        for match in names.finditer(text):
            inside = any(s <= match.start() < e for s, e in spans)
            if not inside:
                tokens.append((match.start(), match.end(), constants[match.group(1)]))
        tokens.sort()
    runs: list[Run] = []
    current: Run = []
    last_end = -1
    for start, end, value in tokens:
        glue = text[last_end:start]
        if current and _GLUE_RE.match(glue):
            current.append((glue, value))
        else:
            if current:
                runs.append(current)
            current = [("", value)]
        last_end = end
    if current:
        runs.append(current)
    return runs


def _python_runs(text: str, rel: str) -> list[Run]:
    """String constants of a Python test (docstrings excluded) and the paths
    ``Path(__file__).parents[n] / "a" / "b"`` builds."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _literal_runs(text)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(
                getattr(body[0], "value", None), ast.Constant
            ):
                docstrings.add(id(body[0].value))
    runs: list[Run] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            runs.append([("", node.value)])
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            pieces = _div_pieces(node)
            if pieces and len(pieces) > 1:
                runs.append([("", pieces[0])] + [("/", p) for p in pieces[1:]])
        elif isinstance(node, ast.Call) and node.args:
            consts = [
                a.value
                for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)
            ]
            if len(consts) > 1:
                runs.append([("", consts[0])] + [(",", c) for c in consts[1:]])
    return runs


def _div_pieces(node: ast.AST) -> list[str] | None:
    """``x / "a" / "b"`` -> ["a", "b"] (the non-literal base is dropped)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _div_pieces(node.left) or []
        right = node.right
        if isinstance(right, ast.Constant) and isinstance(right.value, str):
            return left + [right.value]
        return left or None
    return None


def _segments(run: Run) -> list[list[str]]:
    """Split a run into the pieces of each path it may build.

    A literal with whitespace is prose, and so is a literal glued to prose
    only by `+`, `<<` or adjacency: `"regenerate with " + "scripts/x.py"` names a
    file the test does not open. A literal joined to prose by a path join
    (`.expect("repository root").join("tests/x.json")`) starts a new path.
    """
    segments: list[list[str]] = []
    current: list[str] = []
    in_message = False
    for glue, value in run:
        if re.search(r"\s", value):
            if current:
                segments.append(current)
                current = []
            in_message = True
            continue
        if in_message and re.fullmatch(r"(?:\s|\+|<<)*", glue):
            continue
        in_message = False
        if not re.fullmatch(r"[\w.@/-]*", value):
            if current:
                segments.append(current)
                current = []
            continue
        current.append(value)
    if current:
        segments.append(current)
    return segments


def referenced_files(repo: Repo, rel: str) -> set[str]:
    """Repository files a test source names (see the module docstring)."""
    text = repo.read(rel)
    runs = _python_runs(text, rel) if rel.endswith(".py") else _literal_runs(text)
    found: set[str] = set()
    for run in runs:
        for segment in _segments(run):
            # Each literal on its own, then the pieces joined
            # (`Join(root, "tests", "fixtures", "x.json")`).
            candidates = [v.split("/") for v in segment if _PATH_LITERAL_RE.fullmatch(v)]
            if len(segment) > 1:
                candidates.append([p for v in segment for p in v.split("/")])
            for parts in candidates:
                resolved = _resolve_tokens(repo, parts)
                if resolved:
                    found.add(resolved)
    return found


def _resolve_tokens(repo: Repo, parts: list[str]) -> str | None:
    """The longest tracked FILE the parts end in (`../../tests/x` -> tests/x)."""
    parts = [p for p in parts if p not in ("", ".", "..")]
    for start in range(len(parts)):
        candidate = "/".join(parts[start:])
        if candidate in repo.tracked:
            # A one-component match (`"README.md"`) says nothing about where.
            return candidate if start < len(parts) - 1 else None
    return None


@dataclass(frozen=True)
class Runner:
    workflow: str
    job: str | None

    @property
    def label(self) -> str:
        return f"{self.workflow} job {self.job}" if self.job else self.workflow


@dataclass(frozen=True)
class Root:
    id: str
    tests: tuple[str, ...]
    exclude: tuple[str, ...]
    runners: tuple[Runner, ...]

    def sources(self, repo: Repo) -> list[str]:
        return sorted(
            p
            for p in repo.tracked
            if p.endswith(SOURCE_SUFFIXES)
            and any(glob_matches(g, p) for g in self.tests)
            and not any(glob_matches(g, p) for g in self.exclude)
        )


_MAP_KEYS = {
    "": {"meta", "roots", "exemptions"},
    "roots": {"id", "tests", "exclude", "runners"},
    "runners": {"workflow", "job"},
    "exemptions": {"check", "workflow", "path", "source", "reason"},
}


def map_schema_errors(repo: Repo) -> list[str]:
    """``forward_compat_policy = "strict"``: an unknown key is an error."""
    document = tomllib.loads(repo.read(MAP_REL))
    errors = [
        f"{MAP_REL}: unknown top-level key {key!r}"
        for key in sorted(set(document) - _MAP_KEYS[""])
    ]
    for table in ("roots", "exemptions"):
        for index, entry in enumerate(document.get(table, [])):
            for key in sorted(set(entry) - _MAP_KEYS[table]):
                errors.append(f"{MAP_REL}: {table}[{index}]: unknown key {key!r}")
            for r_index, runner in enumerate(entry.get("runners", []) if table == "roots" else []):
                for key in sorted(set(runner) - _MAP_KEYS["runners"]):
                    errors.append(
                        f"{MAP_REL}: roots[{index}].runners[{r_index}]: unknown key {key!r}"
                    )
    return errors


def load_map(repo: Repo) -> tuple[list[Root], list[dict]]:
    document = tomllib.loads(repo.read(MAP_REL))
    roots: list[Root] = []
    for entry in document.get("roots", []):
        runners = tuple(
            Runner(str(r["workflow"]), r.get("job")) for r in entry.get("runners", [])
        )
        roots.append(
            Root(
                str(entry["id"]),
                tuple(entry["tests"]),
                tuple(entry.get("exclude", [])),
                runners,
            )
        )
    return roots, list(document.get("exemptions", []))


def runner_filters(repo: Repo, runner: Runner) -> list[Filter] | str:
    rel = f".github/workflows/{runner.workflow}"
    if rel not in repo.tracked:
        return f"runner {runner.label}: no such workflow"
    document = load_yaml(repo, rel)
    if runner.job is not None:
        if runner.job not in (document.get("jobs") or {}):
            return f"runner {runner.label}: no such job"
        job_level = job_filter(document, runner.job)
        if job_level is not None:
            return [job_level]
    return workflow_filters(document) or []


def fixture_findings(repo: Repo, roots: list[Root]) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    errors: list[str] = []
    for root in roots:
        sources = root.sources(repo)
        if not sources:
            errors.append(f"{MAP_REL}: root {root.id} matches no test source")
            continue
        refs = {src: referenced_files(repo, src) for src in sources}
        for runner in root.runners:
            filters = runner_filters(repo, runner)
            if isinstance(filters, str):
                errors.append(f"{MAP_REL}: root {root.id}: {filters}")
                continue
            for src in sources:
                for path in sorted(refs[src]):
                    for flt in filters:
                        if flt.covers(path):
                            continue
                        findings.append(
                            Finding(
                                "fixture",
                                runner.workflow,
                                path,
                                src,
                                f"{runner.label}: {src} opens {path} but "
                                f"{flt.label} does not match it",
                            )
                        )
    return _dedupe(findings), errors


# --------------------------------------------------------------------------
# exemptions
# --------------------------------------------------------------------------


def _exemption_matches(entry: dict, finding: Finding) -> bool:
    if entry.get("check") != finding.check or entry.get("workflow") != finding.workflow:
        return False
    if not glob_matches(str(entry.get("path", "")), finding.path):
        return False
    source = entry.get("source")
    return source is None or glob_matches(str(source), finding.source)


def exemption_errors(exemptions: list[dict]) -> list[str]:
    errors: list[str] = []
    for index, entry in enumerate(exemptions):
        where = f"{MAP_REL}: exemptions[{index}]"
        if entry.get("check") not in CHECKS:
            errors.append(f"{where}: check must be one of {', '.join(CHECKS)}")
        for key in ("workflow", "path"):
            if not str(entry.get(key, "")).strip():
                errors.append(f"{where}: {key} is required")
        if not str(entry.get("reason", "")).strip():
            errors.append(f"{where}: reason is required")
    return errors


def apply_exemptions(
    findings: list[Finding], exemptions: list[dict], checks: tuple[str, ...]
) -> tuple[list[Finding], list[str]]:
    """Drop exempted findings; report exemptions of ``checks`` nothing used."""
    used: set[int] = set()
    remaining: list[Finding] = []
    for finding in findings:
        hits = [i for i, e in enumerate(exemptions) if _exemption_matches(e, finding)]
        if hits:
            used.update(hits)
        else:
            remaining.append(finding)
    stale = [
        f"{MAP_REL}: exemptions[{i}] ({e.get('check')} {e.get('workflow')} "
        f"{e.get('path')}) matches no finding any more; drop it"
        for i, e in enumerate(exemptions)
        if e.get("check") in checks and i not in used
    ]
    return remaining, stale


def docker_exemptions(repo: Repo) -> dict[tuple[str, str, str], str]:
    """``check = "docker-copy"`` entries keyed (workflow, Dockerfile, source)."""
    _, exemptions = load_map(repo)
    return {
        (str(e["workflow"]), str(e["source"]), str(e["path"])): str(e["reason"])
        for e in exemptions
        if e.get("check") == "docker-copy"
    }


# --------------------------------------------------------------------------


def run(repo: Repo) -> tuple[list[str], int, int]:
    roots, exemptions = load_map(repo)
    errors = map_schema_errors(repo) + exemption_errors(exemptions)
    for entry in exemptions:
        if entry.get("check") == "docker-copy" and not entry.get("source"):
            errors.append(
                f"{MAP_REL}: docker-copy exemption for {entry.get('path')} needs "
                "source = <Dockerfile>"
            )
    helpers = helper_findings(repo)
    fixtures, map_errors = fixture_findings(repo, roots)
    errors.extend(map_errors)
    remaining, stale = apply_exemptions(
        helpers + fixtures, exemptions, ("helper", "fixture")
    )
    messages = errors + stale + [f"[{f.check}] {f.message}" for f in remaining]
    return messages, len(roots), sum(len(r.runners) for r in roots)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository to check (default: this checkout)",
    )
    args = parser.parse_args(argv)
    repo = Repo.at(args.root.resolve())
    messages, n_roots, n_runners = run(repo)
    if messages:
        print(
            f"ERROR: {len(messages)} trigger gap(s) in helpers / test fixtures:",
            file=sys.stderr,
        )
        for message in messages:
            print(f"  - {message}", file=sys.stderr)
        print(
            "\nAdd the path to the trigger (every paths: block, and the "
            "dorny/paths-filter lists a gated job reads), or add an "
            f"[[exemptions]] entry with a reason to {MAP_REL}.",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: workflow helpers and the fixtures of {n_roots} test root(s) "
        f"({n_runners} runner(s)) are covered by their triggers"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
