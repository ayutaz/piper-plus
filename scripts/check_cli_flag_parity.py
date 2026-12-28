#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2-space indented bullet lists)
"""CLI flag naming parity across 5 runtimes.

Verifies that the common hyphen-form CLI flag names are recognised by
every runtime that exposes them. Drift example caught: C++ `main.cpp:865`
historically accepted both ``--sentence_silence`` (underscore) and
``--sentence-silence`` (hyphen) while Rust / Go accepted only the
hyphen form, leaving users who learned the underscore form from the
C++ help text confused on Rust / Go.

The flag matrix, runtime paths, and skip allowlist live in
``docs/spec/cli-flag-contract.toml`` so the data is reviewable in
isolation from the verifier logic. This script is the *enforcer* —
edits to the contract are the right place to register new flags or
add/remove a runtime.

Source of truth: hyphen-separated flag names (Unix convention). Each
runtime source is read for its *declarations*, in the idiom that runtime
uses (Issues #1090 / #1019). The idiom is chosen by file extension:

  - ``.py``  Python argparse:  ``add_argument("--sentence-silence", ...)``
  - ``.rs``  Rust clap derive: ``#[arg(long)] sentence_silence: f32`` (the
    default long name is the kebab-case field name), ``long = "..."``,
    ``alias`` / ``aliases`` / ``visible_alias(es)``
  - ``.go``  Go flag / pflag:  ``f.Float64Var(&v, "sentence-silence", ...)``
  - ``.cs``  C# System.CommandLine ``new Option<T>("--a", "--b")`` /
    ``Aliases.Add("--a")``, or hand-written ``case "--a":`` / ``== "--a"``
  - ``.cpp`` C++ hand-written:  ``arg == "--sentence-silence"`` /
    ``strcmp(argv[i], "--sentence-silence") == 0``
  - ``.js``  npm bin hand-written: ``case '--json-input':`` / ``=== '--a'``

A flag counts as present only when the hyphen form is declared. A comment,
help text, log message or unrelated identifier does not count, and neither
does a declaration of the snake_case form alone (``--sentence_silence``);
that case is reported separately so the fix is obvious.

Every runtime source is also scanned for flags declared *only* in
snake_case, whether or not the contract lists them. Each needs a
``[[skips]]`` entry for its hyphen form (C#'s legacy no-op ``--espeak_data``
is one), so a new underscore-only flag cannot slip in.

``[[skips]]`` entries must give a ``reason`` and must still apply: a skip
whose flag is neither a ``[[flags]]`` entry for that runtime nor one of its
snake_case-only declarations is stale. A skip with ``alternatives`` records
a name drift (the Python runtime's ``--data-dir`` / ``--download-dir``
for ``--model-dir``): every
alternative must be declared, and the skip is stale once the runtime
declares the contract name. Without ``alternatives`` a skip is stale as
soon as the runtime declares the flag, unless it has
``declared_but_unsupported = true``: the runtime declares the flag but does
not implement it (C++ ``--reference-audio`` stops with "not implemented").
That mark needs the declaration, and cannot be combined with
``alternatives``.

``[language_resolution]`` states how ``--language`` resolves (Issue #1019:
a code the model's language_id_map lacks is an error, a model without a map
warns and goes on unless --quiet, an empty code means "not given", ...) and
names one test per ``common`` CLI that pins it; the rules must keep those
values and every named test must exist.

``[speaker_resolution]`` states how the speaker flags combine (B-2: --speaker
with --speaker-embedding feeds both, a JSONL line wins over the flag, a
negative id is out-of-range) and ``[[output_timing.known_differences]]``
records that the timing file names are each CLI's own; the rule values and
the known difference ids are pinned.

A flag with a ``default`` in the contract also has ``default_pins``: one
regex per runtime source whose first group must equal that default
(Issue #1074, where Python's ``--sentence-silence`` default drifted to 0.0).

Usage:
    python scripts/check_cli_flag_parity.py

Exit codes:
    0 -- every required (flag, runtime) pair found and every skip applies
    1 -- a flag is missing in a runtime, a snake_case-only flag is not
         allowlisted, or a [[skips]] entry is stale or has no reason
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]


# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = ("toml:docs/spec/cli-flag-contract.toml",)
REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = REPO_ROOT / "docs" / "spec" / "cli-flag-contract.toml"

# [[skips]] key that marks a flag the runtime declares but does not implement.
UNSUPPORTED_KEY = "declared_but_unsupported"


_STRING = r"""(?:"[^"\n]*"|'[^'\n]*')"""

# Python argparse: the leading string literals of an add_argument() call.
_ARGPARSE_CALL = re.compile(r"add_argument\(\s*((?:" + _STRING + r"\s*,?\s*)+)")

# Go flag / pflag: (&var,) "name" as the first string argument of a flag
# definition method. Logging calls such as logger.Info("name", ...) are not
# flag methods, so they are ignored.
_GO_FLAG = re.compile(
    r"\.(?:Bool|String|StringArray|StringSlice|StringToString|Int|Int8|Int16|"
    r"Int32|Int64|IntSlice|Uint|Uint8|Uint16|Uint32|Uint64|Float32|Float64|"
    r"Float64Slice|Duration|Count|IP|Var|Func|BoolFunc|TextVar)(?:Var)?P?\(\s*"
    r"(?:[^\s,()\"]+\s*,\s*)?\"([^\"\n]+)\""
)

# C# System.CommandLine: the leading string literals of new Option<T>(...).
_CSHARP_OPTION = re.compile(r"new\s+Option<[^(\n]*>\s*\(\s*((?:\"[^\"\n]*\"\s*,?\s*)+)")
_CSHARP_ALIAS = re.compile(r"\.(?:AddAlias|Aliases\.Add)\(\s*\"([^\"\n]+)\"")

# Hand-written parsers (C++, C#, npm bin): a flag literal compared with the
# current argument, or a switch label.
_MANUAL = (
    re.compile(r"""(?:==|\bcase)\s*(["'])(--[^"'\n]+)\1"""),
    re.compile(r"""(["'])(--[^"'\n]+)\1\s*=="""),
    re.compile(r"""\bstrcmp\([^,\n]+,\s*(")(--[^"\n]+)"\)\s*==\s*0"""),
)

# Rust clap derive.
_RUST_ATTR_START = re.compile(r"^#\[(?:arg|clap)\(")
_RUST_FIELD = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:r#)?([A-Za-z_]\w*)\s*:")
_RUST_LONG_EXPLICIT = re.compile(r"\blong\s*=\s*\"([^\"]+)\"")
_RUST_LONG_BARE = re.compile(r"(?<![\w.])long(?![\w])(?!\s*=)")
_RUST_ALIAS = re.compile(r"(?<![\w])(?:visible_)?alias\s*=\s*\"([^\"]+)\"")
_RUST_ALIASES = re.compile(r"(?<![\w])(?:visible_)?aliases\s*=\s*\[([^\]]*)\]")


def _strip_line_comments(text: str, markers: tuple[str, ...]) -> str:
    """Blank lines that are only a comment, keeping line breaks."""
    return "\n".join(
        "" if line.lstrip().startswith(markers) else line for line in text.splitlines()
    )


def _long_names(literals: list[str]) -> set[str]:
    return {lit[2:] for lit in literals if lit.startswith("--") and len(lit) > 2}


def _string_literals(text: str) -> list[str]:
    return [m.group(0)[1:-1] for m in re.finditer(_STRING, text)]


def _argparse_flags(text: str) -> set[str]:
    text = _strip_line_comments(text, ("#",))
    names: set[str] = set()
    for match in _ARGPARSE_CALL.finditer(text):
        names |= _long_names(_string_literals(match.group(1)))
    return names


def _clap_flags(text: str) -> set[str]:
    names: set[str] = set()
    pending: list[str] = []
    buffer: list[str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if buffer is not None:
            buffer.append(line)
            if line.endswith(")]"):
                pending.append(" ".join(buffer))
                buffer = None
            continue
        if not line or line.startswith("//"):
            continue
        if _RUST_ATTR_START.match(line):
            if line.endswith(")]"):
                pending.append(line)
            else:
                buffer = [line]
            continue
        if line.startswith("#["):
            continue
        field = _RUST_FIELD.match(line)
        if field and pending:
            attrs = " ".join(pending)
            bare = re.sub(r"\"[^\"]*\"", '""', attrs)
            explicit = _RUST_LONG_EXPLICIT.findall(attrs)
            names.update(explicit)
            if not explicit and _RUST_LONG_BARE.search(bare):
                names.add(field.group(1).replace("_", "-"))
            names.update(_RUST_ALIAS.findall(attrs))
            for group in _RUST_ALIASES.findall(attrs):
                names.update(re.findall(r"\"([^\"]+)\"", group))
        pending = []
    return names


def _go_flags(text: str) -> set[str]:
    text = _strip_line_comments(text, ("//",))
    return set(_GO_FLAG.findall(text))


def _manual_flags(text: str) -> set[str]:
    names: set[str] = set()
    for pattern in _MANUAL:
        names |= _long_names([m.group(2) for m in pattern.finditer(text)])
    return names


def _csharp_flags(text: str) -> set[str]:
    text = _strip_line_comments(text, ("//", "*", "/*"))
    names: set[str] = set()
    for match in _CSHARP_OPTION.finditer(text):
        names |= _long_names(_string_literals(match.group(1)))
    names |= _long_names(_CSHARP_ALIAS.findall(text))
    return names | _manual_flags(text)


def _cpp_flags(text: str) -> set[str]:
    return _manual_flags(_strip_line_comments(text, ("//", "*", "/*")))


# Declaration idiom per source extension. A runtime whose extension is not
# listed fails closed instead of silently matching nothing.
DECLARATION_PARSERS = {
    ".py": _argparse_flags,
    ".rs": _clap_flags,
    ".go": _go_flags,
    ".cs": _csharp_flags,
    ".cpp": _cpp_flags,
    ".cc": _cpp_flags,
    ".js": _cpp_flags,
    ".mjs": _cpp_flags,
    ".cjs": _cpp_flags,
}


def declared_flags(path: Path) -> set[str]:
    """Return the long flag names (without ``--``) declared in ``path``.

    Names are returned as spelled, so ``--sentence_silence`` comes back as
    ``sentence_silence``. Raises ``ValueError`` for a file type with no
    declaration pattern.
    """
    parser = DECLARATION_PARSERS.get(path.suffix)
    if parser is None:
        raise ValueError(f"no declaration pattern for {path.suffix or path.name!r} sources: {path}")
    return parser(path.read_text(encoding="utf-8"))


def flag_status(path: Path, flag_basename: str) -> str:
    """Classify a hyphen-form flag in ``path``.

    ``"ok"`` when the hyphen form is declared, ``"snake_only"`` when only the
    snake_case form (``--sentence_silence``) is, and ``"missing"`` otherwise.
    """
    if not path.exists():
        return "missing"
    declared = declared_flags(path)
    if flag_basename in declared:
        return "ok"
    if flag_basename.replace("-", "_") in declared:
        return "snake_only"
    return "missing"


def snake_case_only_flags(declared: set[str]) -> set[str]:
    """Hyphen forms of the flags in ``declared`` spelled only in snake_case."""
    return {
        name.replace("_", "-")
        for name in declared
        if "_" in name and name.replace("_", "-") not in declared
    }


def contains_flag(path: Path, flag_basename: str) -> bool:
    """True when ``path`` declares the hyphen form of the flag."""
    return flag_status(path, flag_basename) == "ok"


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _load_contract() -> dict:
    if not CONTRACT.exists():
        print(f"::error::contract missing: {CONTRACT}", file=sys.stderr)
        sys.exit(1)
    with CONTRACT.open("rb") as f:
        return tomllib.load(f)


def _fixture_failures(entry: dict, runtimes_by_key: dict[str, tuple[str, Path]]) -> list[str]:
    """Validate a shared argv fixture and its concrete runtime consumers."""
    failures: list[str] = []
    fixture = entry.get("fixture")
    if not isinstance(fixture, str) or not fixture:
        return [f"  FAIL [{entry.get('flag')}] shared fixture is missing"]
    fixture_path = REPO_ROOT / fixture
    if not fixture_path.exists():
        return [f"  FAIL [{entry.get('flag')}] fixture missing: {fixture}"]
    try:
        data = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"  FAIL [{entry.get('flag')}] fixture cannot be read: {exc}"]
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        failures.append(f"  FAIL [{entry.get('flag')}] fixture cases are empty")
    for case in cases or []:
        if not isinstance(case, dict) or not isinstance(case.get("args"), list):
            failures.append(f"  FAIL [{entry.get('flag')}] fixture case has no args list")
        elif not isinstance(case.get("expected"), dict):
            failures.append(f"  FAIL [{entry.get('flag')}] fixture case has no expected map")
    for runtime_key in entry.get("fixture_consumers", []):
        if runtime_key not in runtimes_by_key:
            failures.append(f"  FAIL [{entry.get('flag')}] unknown fixture runtime {runtime_key!r}")
            continue
        label, path = runtimes_by_key[runtime_key]
        if not path.exists():
            failures.append(f"  FAIL [{label}] fixture consumer source missing: {path}")
        elif not contains_flag(path, entry["flag"]):
            failures.append(f"  FAIL [{label}] fixture consumer does not expose {entry['flag']}")
    for test_path in entry.get("fixture_test_paths", []):
        path = REPO_ROOT / test_path
        if not path.exists():
            failures.append(f"  FAIL fixture consumer test missing: {test_path}")
        elif fixture not in path.read_text(encoding="utf-8"):
            failures.append(f"  FAIL fixture consumer test does not read {fixture}: {test_path}")
    return failures


def _help_failures(entry: dict, root: Path = REPO_ROOT) -> list[str]:
    """Require canonical syntax tokens in committed runtime help captures."""
    failures: list[str] = []
    tokens_by_runtime = entry.get("help_tokens", {})
    files_by_runtime = entry.get("help_files", {})
    for runtime, help_path in files_by_runtime.items():
        tokens = tokens_by_runtime.get(runtime, [])
        path = Path(help_path)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            failures.append(f"  FAIL help capture missing: {help_path}")
            continue
        text = path.read_text(encoding="utf-8")
        for token in tokens:
            if token not in text:
                failures.append(f"  FAIL help capture {help_path} missing {token!r}")
    return failures


def _default_failures(
    entry: dict, required_runtimes: list[str], root: Path = REPO_ROOT
) -> list[str]:
    """Pin each runtime's default for the flag to the contract ``default``.

    Every ``default_pins`` regex must match its source at least once and
    every first-group capture must equal ``default``. Each runtime in
    ``required_runtimes`` (the flag's group minus ``[[skips]]``) needs at
    least one pin, so a runtime added to the group cannot slip past.
    Flags without ``default`` are not checked.
    """
    if "default" not in entry:
        return []
    flag = entry["flag"]
    expected = float(entry["default"])
    failures: list[str] = []
    covered: set[str] = set()
    for pin in entry.get("default_pins", []):
        runtime = pin.get("runtime")
        rel = pin.get("path", "")
        pattern = pin.get("pattern", "")
        if runtime not in required_runtimes:
            failures.append(
                f"  FAIL [{flag}] default pin names runtime {runtime!r} "
                f"outside the flag's runtimes"
            )
            continue
        covered.add(runtime)
        path = Path(rel)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            failures.append(f"  FAIL [{flag}] default pin source missing: {rel}")
            continue
        captures = re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
        if not captures:
            failures.append(
                f"  FAIL [{flag}] default pin not found in {rel}: {pattern}"
            )
            continue
        for value in captures:
            if float(value) != expected:
                failures.append(
                    f"  FAIL [{flag}] {rel} default is {value}, "
                    f"contract default is {entry['default']}"
                )
    for runtime in required_runtimes:
        if runtime not in covered:
            failures.append(f"  FAIL [{flag}] no default pin for runtime {runtime!r}")
    return failures


def _skip_failures(
    skips: list[dict],
    required_pairs: set[tuple[str, str]],
    runtimes_by_key: dict[str, tuple[str, Path]],
) -> list[str]:
    """Check the skip allowlist and the snake_case-only scan.

    ``required_pairs`` holds every (runtime key, flag) the [[flags]] matrix
    asks for. Runtimes whose source is missing or of an unknown kind are
    left to the per-flag loop, which already reports them.
    """
    failures: list[str] = []
    declared_by_key: dict[str, set[str]] = {}
    for key, (_, path) in runtimes_by_key.items():
        if not path.exists():
            continue
        try:
            declared_by_key[key] = declared_flags(path)
        except ValueError:
            continue
    snake_only = {key: snake_case_only_flags(d) for key, d in declared_by_key.items()}
    skipped = {(s["runtime"], s["flag"]) for s in skips}

    for key in sorted(snake_only):
        label, path = runtimes_by_key[key]
        for flag in sorted(snake_only[key]):
            if (key, flag) not in skipped:
                snake = flag.replace("-", "_")
                failures.append(
                    f"  FAIL [{label}] declares '--{snake}' without the hyphen "
                    f"form '--{flag}'. Add '--{flag}' in {_display(path)}, or "
                    f"add a [[skips]] entry (runtime = {key!r}, flag = {flag!r}) "
                    f"with a reason in docs/spec/cli-flag-contract.toml."
                )

    for skip in skips:
        key, flag = skip["runtime"], skip["flag"]
        label = runtimes_by_key[key][0]
        where = f"[[skips]] runtime = {key!r}, flag = {flag!r}"
        if not str(skip.get("reason", "")).strip():
            failures.append(f"  FAIL {where} has no reason")
        unsupported = skip.get(UNSUPPORTED_KEY, False)
        if not isinstance(unsupported, bool):
            failures.append(f"  FAIL {where}: {UNSUPPORTED_KEY} must be true or false")
            continue
        if unsupported and skip.get("alternatives"):
            failures.append(
                f"  FAIL {where} has both {UNSUPPORTED_KEY} and alternatives: a "
                f"runtime that spells the flag differently does not declare it"
            )
            continue
        declared = declared_by_key.get(key)
        if declared is None:
            continue
        if (key, flag) not in required_pairs and flag not in snake_only[key]:
            failures.append(
                f"  FAIL {where} is stale: '{flag}' is neither a [[flags]] "
                f"entry for {label} nor a snake_case-only declaration in it. "
                f"Remove the entry."
            )
            continue
        alternatives = skip.get("alternatives", [])
        if unsupported:
            if flag not in declared:
                failures.append(
                    f"  FAIL {where} sets {UNSUPPORTED_KEY}, but {label} does "
                    f"not declare '--{flag}'. Drop {UNSUPPORTED_KEY} (the "
                    f"runtime lacks the flag) or remove the entry."
                )
            continue
        if flag in declared:
            hint = (
                "Remove the entry."
                if alternatives
                else (
                    f"Remove the entry, or set {UNSUPPORTED_KEY} = true if "
                    f"{label} declares the flag but does not implement it."
                )
            )
            failures.append(f"  FAIL {where} is stale: {label} now declares '--{flag}'. {hint}")
        for alt in alternatives:
            if alt not in declared:
                failures.append(
                    f"  FAIL {where} names alternative '--{alt}', which "
                    f"{label} does not declare"
                )
    return failures


# The rules [language_resolution] must state (Issue #1019).
LANGUAGE_RESOLUTION_RULES = {
    "unknown_code": "error",
    "no_map": "warn-and-continue",
    "quiet": "no-warning",
    "empty_code": "unspecified",
    "combined_codes": "error-if-any-unknown",
    # B-5: a map-less phoneme_type "openjtalk" model reads Japanese.
    "no_map_openjtalk": "warn-and-read-japanese",
    "numeric_id_over_http": "400",
    # B-3: the language set, the config counts and the line's code.
    "language_set": "map-values-else-num-languages-range-else-none",
    "empty_map": "no-map",
    "config_counts": "never-reject",
    "jsonl_language_code": "same-as-language-flag",
    "jsonl_text_line": "line-picks-g2p-and-lid-language-id-wins",
    "no_map_unknown_text_code": "error",
    "library_no_map_warning": "once-per-voice",
    # The ids of the [[language_resolution.known_differences]] rows.
    "known_differences": ["wyoming-per-request-language", "npm-map-less-japanese"],
}


# [language_resolution.jsonl_language_id]: the rules it must state, and the
# runtimes (besides the `common` CLIs) whose JSONL entry point must run the
# shared cases.
JSONL_LANGUAGE_ID_RULES = {
    "with_map": "error-outside-the-map",
    "no_map_single": "warn-and-feed-0",
    "no_map_multi": "feed-in-range-else-error",
}
JSONL_LANGUAGE_ID_EXTRA_RUNTIMES = ("python_train", "wasm_npm")


def _jsonl_language_id_failures(
    section: dict, common: list[str], root: Path = REPO_ROOT
) -> list[str]:
    """[language_resolution.jsonl_language_id] keeps its rules, its fixture,
    and a test per runtime that names the fixture."""
    table = section.get("jsonl_language_id")
    if not isinstance(table, dict):
        return ["  FAIL [language_resolution.jsonl_language_id] is missing"]
    failures: list[str] = []
    for key, value in JSONL_LANGUAGE_ID_RULES.items():
        if table.get(key) != value:
            failures.append(
                f"  FAIL [language_resolution.jsonl_language_id].{key} must be "
                f"{value!r}, got {table.get(key)!r}"
            )
    fixture = table.get("fixture")
    if not isinstance(fixture, str) or not (root / fixture).is_file():
        failures.append(
            f"  FAIL [language_resolution.jsonl_language_id].fixture missing: {fixture!r}"
        )
        return failures
    fixture_name = Path(fixture).name
    covered: set[str] = set()
    for row in table.get("consumers", []):
        runtime, rel = row.get("runtime"), row.get("path")
        if not isinstance(rel, str) or not (root / rel).is_file():
            failures.append(
                f"  FAIL [language_resolution.jsonl_language_id] {runtime}: missing {rel!r}"
            )
            continue
        if fixture_name not in (root / rel).read_text(encoding="utf-8"):
            failures.append(
                f"  FAIL [language_resolution.jsonl_language_id] {runtime}: {rel} "
                f"does not read {fixture_name}"
            )
            continue
        covered.add(runtime)
    for runtime in (*common, *JSONL_LANGUAGE_ID_EXTRA_RUNTIMES):
        if runtime not in covered:
            failures.append(
                f"  FAIL [language_resolution.jsonl_language_id] has no test for {runtime!r}"
            )
    return failures


# [speaker_resolution] (B-2 D3 / D4 / D5): the rules it must state.
SPEAKER_RESOLUTION_RULES = {
    "speaker_with_embedding": "both-fed",
    "line_over_flag": "line",
    "negative": "out-of-range",
    "upper_bound": "num-speakers-above-1",
}

# The ids of the [[output_timing.known_differences]] rows (B-5: the timing
# file names for several utterances are each CLI's own, on purpose).
OUTPUT_TIMING_KNOWN_DIFFERENCES = ["per-runtime-timing-file-names"]


def _lists_flags(contract: dict, *flags: str) -> bool:
    listed = {entry.get("flag") for entry in contract.get("flags", [])}
    return all(flag in listed for flag in flags)


def _speaker_resolution_failures(contract: dict, root: Path = REPO_ROOT) -> list[str]:
    """[speaker_resolution] keeps the B-2 rules and names an existing fixture.

    Applies to a contract that lists the ``speaker-embedding`` flag.
    """
    if not _lists_flags(contract, "speaker-embedding"):
        return []
    section = contract.get("speaker_resolution")
    if not isinstance(section, dict):
        return ["  FAIL [speaker_resolution] is missing"]
    failures = [
        f"  FAIL [speaker_resolution].{key} must be {value!r}, got {section.get(key)!r}"
        for key, value in SPEAKER_RESOLUTION_RULES.items()
        if section.get(key) != value
    ]
    fixture = section.get("fixture")
    if not isinstance(fixture, str) or not (root / fixture).is_file():
        failures.append(f"  FAIL [speaker_resolution].fixture missing: {fixture!r}")
    return failures


def _output_timing_failures(contract: dict) -> list[str]:
    """[[output_timing.known_differences]] keeps its pinned rows.

    Applies to a contract that lists ``output-timing`` and ``json-input`` (the
    names differ only when one run writes several utterances).
    """
    if not _lists_flags(contract, "output-timing", "json-input"):
        return []
    rows = contract.get("output_timing", {}).get("known_differences", [])
    ids = [row.get("id") if isinstance(row, dict) else row for row in rows]
    if ids != OUTPUT_TIMING_KNOWN_DIFFERENCES:
        return [
            "  FAIL [[output_timing.known_differences]] ids must be "
            f"{OUTPUT_TIMING_KNOWN_DIFFERENCES!r}, got {ids!r}"
        ]
    return []


def _language_resolution_failures(contract: dict, root: Path = REPO_ROOT) -> list[str]:
    """[language_resolution] keeps the #1019 rules and a test per `common` CLI.

    Applies to a contract that lists the ``language`` flag.
    """
    if not any(entry.get("flag") == "language" for entry in contract.get("flags", [])):
        return []
    section = contract.get("language_resolution")
    if not isinstance(section, dict):
        return ["  FAIL [language_resolution] is missing"]
    failures: list[str] = []
    for key, value in LANGUAGE_RESOLUTION_RULES.items():
        got = section.get(key)
        if key == "known_differences" and isinstance(got, list):
            # [[language_resolution.known_differences]] rows, each with an id
            # and a reason (the reason is checked by check_contract_consumers).
            got = [row.get("id") if isinstance(row, dict) else row for row in got]
        if got != value:
            failures.append(
                f"  FAIL [language_resolution].{key} must be {value!r}, "
                f"got {section.get(key)!r}"
            )
    tests = section.get("tests")
    if not isinstance(tests, dict):
        return [*failures, "  FAIL [language_resolution.tests] is missing"]
    common = contract.get("groups", {}).get("common", [])
    for key in common:
        rel = tests.get(key)
        if not isinstance(rel, str) or not rel:
            failures.append(f"  FAIL [language_resolution.tests] has no test for {key!r}")
        elif not (root / rel).is_file():
            failures.append(f"  FAIL [language_resolution.tests].{key} missing: {rel}")
    for key in sorted(set(tests) - set(common)):
        failures.append(f"  FAIL [language_resolution.tests].{key} is not a `common` runtime")
    failures.extend(_jsonl_language_id_failures(section, common, root))
    return failures


def main(argv: list[str] | None = None) -> int:
    contract = _load_contract()

    # Build runtime registry: key -> (label, path)
    runtimes_by_key: dict[str, tuple[str, Path]] = {}
    for r in contract.get("runtimes", []):
        runtimes_by_key[r["key"]] = (r["label"], REPO_ROOT / r["path"])

    groups: dict[str, list[str]] = contract.get("groups", {})

    # Skip allowlist: (label, flag) -> the skip entry.
    skips: dict[tuple[str, str], dict] = {}
    for s in contract.get("skips", []):
        runtime_key = s["runtime"]
        if runtime_key not in runtimes_by_key:
            print(
                f"::error::skips entry references unknown runtime key "
                f"{runtime_key!r}",
                file=sys.stderr,
            )
            return 1
        label, _ = runtimes_by_key[runtime_key]
        skips[(label, s["flag"])] = s

    failures: list[str] = []
    skipped = 0
    required_pairs: set[tuple[str, str]] = set()
    for entry in contract.get("flags", []):
        flag = entry["flag"]
        group_key = entry["runtimes"]
        if group_key not in groups:
            print(f"::error::unknown group {group_key!r} in [[flags]]", file=sys.stderr)
            return 1
        runtime_keys = groups[group_key]
        required_pairs.update((key, flag) for key in runtime_keys)
        print(f"== --{flag} ==")
        for key in runtime_keys:
            if key not in runtimes_by_key:
                print(f"::error::group {group_key!r} references unknown runtime {key!r}", file=sys.stderr)
                return 1
            label, path = runtimes_by_key[key]
            if (label, flag) in skips:
                alternatives = skips[(label, flag)].get("alternatives", [])
                if alternatives:
                    spelled = ", ".join(f"--{alt}" for alt in alternatives)
                    print(f"  SKIP {label} (allowlisted; declares {spelled} instead)")
                elif skips[(label, flag)].get(UNSUPPORTED_KEY) is True:
                    print(f"  SKIP {label} (allowlisted; declared but unsupported)")
                else:
                    print(f"  SKIP {label} (allowlisted as not-implemented)")
                skipped += 1
                continue
            if not path.exists():
                msg = f"  MISSING SOURCE [{label}] {path}"
                failures.append(msg)
                print(msg, file=sys.stderr)
                continue
            try:
                status = flag_status(path, flag)
            except ValueError as exc:
                msg = f"  FAIL [{label}] {exc}"
                failures.append(msg)
                print(msg, file=sys.stderr)
                continue
            if status == "ok":
                print(f"  OK   {label}")
                continue
            if status == "snake_only":
                snake = flag.replace("-", "_")
                msg = (
                    f"  FAIL [{label}] declares only the snake_case form "
                    f"'--{snake}', not '--{flag}'. Add the hyphen form in "
                    f"{_display(path)} (keep '--{snake}' as an alias if needed)."
                )
            else:
                msg = (
                    f"  FAIL [{label}] does not declare hyphen-form '{flag}'. "
                    f"Either add the flag in {_display(path)} "
                    f"or, if this runtime intentionally lacks the feature, "
                    f"add a [[skips]] entry in docs/spec/cli-flag-contract.toml."
                )
            failures.append(msg)
            print(msg, file=sys.stderr)
        print()
        required = [
            key for key in runtime_keys if (runtimes_by_key[key][0], flag) not in skips
        ]
        default_failures = _default_failures(entry, required)
        failures.extend(default_failures)
        for msg in default_failures:
            print(msg, file=sys.stderr)
        if "fixture" in entry:
            fixture_failures = _fixture_failures(entry, runtimes_by_key)
            failures.extend(fixture_failures)
            for msg in fixture_failures:
                print(msg, file=sys.stderr)
        help_failures = _help_failures(entry)
        failures.extend(help_failures)
        for msg in help_failures:
            print(msg, file=sys.stderr)

    resolution_failures = (
        _language_resolution_failures(contract)
        + _speaker_resolution_failures(contract)
        + _output_timing_failures(contract)
    )
    failures.extend(resolution_failures)
    for msg in resolution_failures:
        print(msg, file=sys.stderr)

    skip_failures = _skip_failures(contract.get("skips", []), required_pairs, runtimes_by_key)
    failures.extend(skip_failures)
    for msg in skip_failures:
        print(msg, file=sys.stderr)

    if failures:
        print(
            f"\n{len(failures)} CLI flag parity drift(s). "
            f"({skipped} allowlisted pair(s) skipped.)",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK every required hyphen-form flag is present in every required "
        f"runtime CLI ({skipped} pair(s) allowlisted as not-implemented)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
