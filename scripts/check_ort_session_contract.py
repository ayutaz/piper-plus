#!/usr/bin/env python3
"""Drift check between docs/spec/ort-session-contract.toml and the runtimes.

Two checks:

1. Python canonical values: ``src/python/piper_train/ort_utils.py`` must
   define the contract's constants (max intra threads, warmup length and
   runs), read the three env vars with a real read call, and set
   ``session.dynamic_block_base`` (Issue #1055).
2. Implementation status (Issue #1081): ``[implementation_status]`` of the
   toml says, for each runtime (Python train / Python runtime / Python API /
   Rust / C# / C++ / Go / WASM) and each contract item (thread counts,
   graph optimization level, execution mode, ``dynamic_block_base``,
   warmup, ``.opt.onnx`` cache, the three env vars and ``--no-warmup``),
   whether the runtime implements it. The gate reads each runtime's files
   (comments stripped, Rust ``#[cfg(test)]`` modules dropped) and fails when
   a row disagrees with the code in EITHER direction: "yes" without the code,
   or "no" while the code is there. A status other than "yes" needs a
   reason, and the cache rows must agree with ``[cache.exceptions]``.

The values themselves (4 threads, 100 phonemes, ...) are compared with
``tests/fixtures/ort_session/contract.json`` by each runtime's own tests;
this gate checks that each runtime implements the item at all.

Usage:
    python scripts/check_ort_session_contract.py            # CI mode
    python scripts/check_ort_session_contract.py --verbose  # show all values
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gate_source import strip_comments_and_docstrings  # noqa: E402


CONTRACT_PATH = REPO_ROOT / "docs/spec/ort-session-contract.toml"
ORT_UTILS_PATH = REPO_ROOT / "src/python/piper_train/ort_utils.py"


def _code(path: Path) -> str:
    """ort_utils.py without comments and docstrings (Issue #1055).

    The gate used to match the raw file, so a docstring such as
    ``Set PIPER_PLUS_DISABLE_WARMUP=1 to skip`` kept it green after the
    variable stopped being read.
    """
    return strip_comments_and_docstrings(path.read_text(encoding="utf-8"), ".py")


def _read_constant(code: str, name: str) -> str | None:
    """Extract a top-level module constant by name via regex (no import).

    Importing ort_utils.py at check-time pulls onnxruntime + numpy, so we
    read the source directly. ``code`` must already be stripped of comments
    and docstrings, so a docstring line ``NAME = 4`` cannot stand in.
    """
    m = re.search(
        rf"^{re.escape(name)}\s*[:=][^=].*?=\s*([^\s#]+)",
        code,
        flags=re.MULTILINE,
    )
    if m is None:
        m = re.search(rf"^{re.escape(name)}\s*=\s*([^\s#]+)", code, flags=re.MULTILINE)
    return m.group(1).rstrip(",") if m else None


def reads_env_var(code: str, name: str) -> bool:
    """True when ``code`` reads env var ``name`` with a call, not in prose.

    Accepts ``environ.get("NAME"``, ``getenv("NAME"`` and ``environ["NAME"]``
    (``os.`` prefix optional, whitespace and newlines allowed inside the
    call). ``code`` is stripped of comments and docstrings first, and a log
    message that merely contains the name does not have the call shape.
    """
    stripped = strip_comments_and_docstrings(code, ".py")
    # No backreference: the pattern below has two alternatives.
    quoted = rf"""["']{re.escape(name)}["']"""
    pattern = rf"\b(?:environ\s*\.\s*get|getenv)\s*\(\s*{quoted}|\benviron\s*\[\s*{quoted}\s*\]"
    return re.search(pattern, stripped) is not None


def sets_session_config(code: str, key: str, value: str) -> bool:
    """True when ``code`` calls ``add_session_config_entry("key", "value")``."""
    pattern = (
        r"\.add_session_config_entry\s*\(\s*"
        rf"""(["']){re.escape(key)}\1\s*,\s*(["']){re.escape(value)}\2\s*,?\s*\)"""
    )
    return re.search(pattern, code) is not None


def _coerce(literal: str | None) -> int | float | str | None:
    if literal is None:
        return None
    if literal.startswith('"') and literal.endswith('"'):
        return literal[1:-1]
    try:
        return int(literal)
    except ValueError:
        try:
            return float(literal)
        except ValueError:
            return literal


# ---------------------------------------------------------------------------
# Implementation status (Issue #1081)
# ---------------------------------------------------------------------------

# Every runtime row must list exactly these items, in any order.
STATUS_ITEMS: tuple[str, ...] = (
    "intra_threads",
    "inter_op_threads",
    "graph_optimization_level",
    "execution_mode",
    "dynamic_block_base",
    "warmup",
    "cache",
    "env_disable_warmup",
    "env_disable_cache",
    "env_intra_threads",
    "cli_no_warmup",
    "cli_intra_threads",
)

# Every runtime that creates an ORT session for TTS needs a row. The Python
# package has three: the training-side tools (ort_utils.py), the runtime
# package (voice.py) and the PiperPlus API / Wyoming engine (api/engine.py);
# the npm package has two: the library (onnxruntime-web) and its JSONL CLI
# (onnxruntime-node).
REQUIRED_RUNTIMES: tuple[str, ...] = (
    "python_train",
    "python_runtime",
    "python_api",
    "rust",
    "csharp",
    "cpp",
    "go",
    "wasm",
    "npm_cli",
)

# "yes": the code does it. "no": it does not. "ort_default": the code does
# not set it and ONNX Runtime's default equals the contract value. Both of
# the latter require the detector NOT to match, so a runtime that starts
# setting the item must be marked "yes". "via:<runtime>": the runtime calls
# another row's code for this item (the Python API uses voice.py's warmup).
PLAIN_STATUSES = ("yes", "no", "ort_default")
VIA_PREFIX = "via:"

# Language of each file suffix, for the detectors below.
SUFFIX_LANG = {
    ".py": "py",
    ".rs": "rs",
    ".cs": "cs",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".h": "cpp",
    ".go": "go",
    ".js": "js",
}

# Item -> language -> alternatives. An alternative is a regex, or a tuple of
# regexes that must ALL match. The item is implemented when any alternative
# matches the runtime's code. Patterns look for the call or assignment that
# applies the setting, so a constant or a log line naming it is not enough.
_PY_NOT_DEF = r"(?<!def )(?<![\w.])"
DETECTORS: dict[str, dict[str, list[str | tuple[str, ...]]]] = {
    "intra_threads": {
        "py": [(r"\.intra_op_num_threads\s*=", r"\b_?MAX_INTRA_THREADS\b")],
        "rs": [(r"\.with_intra_threads\(", r"\bMAX_INTRA_THREADS\b")],
        "cs": [(r"\.IntraOpNumThreads\s*=", r"\bMaxIntraThreads\b")],
        "cpp": [(r"\.SetIntraOpNumThreads\(", r"\bMAX_INTRA_THREADS\b")],
        "go": [(r"\.SetIntraOpNumThreads\(", r"\bmaxIntraThreads\b")],
        "js": [r"\bintraOpNumThreads\b", r"\.wasm\.numThreads\s*="],
    },
    "inter_op_threads": {
        "py": [r"\.inter_op_num_threads\s*="],
        "rs": [r"\.with_inter_threads\("],
        "cs": [r"\.InterOpNumThreads\s*="],
        "cpp": [r"\.SetInterOpNumThreads\("],
        "go": [r"\.SetInterOpNumThreads\("],
        "js": [r"\binterOpNumThreads\b"],
    },
    "graph_optimization_level": {
        "py": [r"GraphOptimizationLevel\.ORT_ENABLE_ALL\b"],
        # ort 2.0.0-rc.15 maps Level3 to ORT_ENABLE_LAYOUT; only All is ALL.
        "rs": [r"\.with_optimization_level\(\s*GraphOptimizationLevel::All\s*\)"],
        "cs": [r"GraphOptimizationLevel\.ORT_ENABLE_ALL\b"],
        "cpp": [r"GraphOptimizationLevel::ORT_ENABLE_ALL\b"],
        "go": [
            (r"\bGraphOptimizationLevelEnableAll\b", r"\.SetGraphOptimizationLevel\(")
        ],
        "js": [r"""graphOptimizationLevel\s*:\s*["']all["']"""],
    },
    "execution_mode": {
        "py": [r"ExecutionMode\.ORT_SEQUENTIAL\b"],
        "rs": [
            r"\.with_parallel_execution\(\s*false\s*\)",
            (
                r"\.with_parallel_execution\(\s*PARALLEL_EXECUTION\s*\)",
                r"\bPARALLEL_EXECUTION\s*:\s*bool\s*=\s*false\b",
            ),
        ],
        "cs": [r"ExecutionMode\.ORT_SEQUENTIAL\b"],
        "cpp": [r"ExecutionMode::ORT_SEQUENTIAL\b"],
        "go": [(r"\bExecutionModeSequential\b", r"\.SetExecutionMode\(")],
        "js": [r"""executionMode\s*:\s*["']sequential["']"""],
    },
    "dynamic_block_base": {
        "py": [
            r"""\.add_session_config_entry\(\s*["']session\.dynamic_block_base["']"""
        ],
        "rs": [r"\.with_dynamic_block_base\("],
        "cs": [r'\.AddSessionConfigEntry\(\s*"session\.dynamic_block_base"'],
        "cpp": [r'\.AddConfigEntry\(\s*"session\.dynamic_block_base"'],
        "go": [(r'"session\.dynamic_block_base"', r"\.AddSessionConfigEntry\(")],
        "js": [r"""["']session\.dynamic_block_base["']"""],
    },
    # A CALL of the warmup after loading a model, not only its definition:
    # C++ (#1073) and WASM both kept the function after losing the call.
    "warmup": {
        "py": [
            _PY_NOT_DEF
            + r"(?:warmup_onnx_session|_warmup_session|_shared_warmup|warmup_session)\(\s*\w"
        ],
        "rs": [r"\.warmup\(\s*(?:piper_plus::)?DEFAULT_WARMUP_RUNS\s*\)"],
        # C#: PiperModel.Warmup() (the CLI, model.Warmup(); the width resolved
        # at load, #1082) or the config-less SessionFactory.Warmup().
        "cs": [r"\bSessionFactory\.Warmup\(", r"\b[mM]odel\.Warmup\("],
        "cpp": [r"\bwarmupModel\(\s*[\w.>-]+\s*[,)]"],
        "go": [r"(?<!func )\bwarmupAfterLoad\("],
        "js": [r"\bthis\._runWarmup\("],
    },
    "cache": {
        "py": [
            r"\.optimized_model_filepath\s*=",
            _PY_NOT_DEF + r"_?(?:shared_)?create_session_with_cache\(",
        ],
        "rs": [r"\.with_optimized_model_path\("],
        "cs": [r"\.OptimizedModelFilePath\s*="],
        "cpp": [r"\bSetOptimizedModelFilePath\(", r'opt\.onnx"'],
        "go": [r"\.SetOptimizedModelFilePath\(", r'opt\.onnx"'],
        "js": [r"opt\.onnx"],
    },
    "cli_no_warmup": {
        "py": [r"""["']--no-warmup["']"""],
        # clap derive: the flag comes from the field name.
        "rs": [r"\bno_warmup\s*:\s*bool\b"],
        "cs": [r'"--no-warmup"'],
        "cpp": [r'"--no-warmup"'],
        "go": [r'"no-warmup"'],
        "js": [r"""["']--no-warmup["']"""],
    },
    # A CLI flag for the intra-op thread count. None exists today; the C API
    # field num_threads and the Python train argument are library APIs.
    "cli_intra_threads": {
        "py": [r"""["']--(?:intra-(?:op-)?threads|num-threads|threads)["']"""],
        "rs": [
            r"^\s*(?:pub\s+)?(?:intra_(?:op_)?threads|num_threads|threads)\s*:\s*(?:Option<\s*)?[ui](?:size|8|16|32|64)\b"
        ],
        "cs": [r'"--(?:intra-(?:op-)?threads|num-threads|threads)"'],
        "cpp": [r'"--(?:intra-(?:op-)?threads|num-threads|threads)"'],
        # A flag registration, not any "threads" string (slog keys use it).
        "go": [
            r'\.(?:Int|Int64|Uint|Uint64)(?:Var)?P?\([^)]*?"(?:intra-(?:op-)?threads|num-threads|threads)"'
        ],
        "js": [r"""["']--(?:intra-(?:op-)?threads|num-threads|threads)["']"""],
    },
}

# Env items: contract [env_vars] key of the variable each one reads.
ENV_ITEMS = {
    "env_disable_warmup": "disable_warmup",
    "env_disable_cache": "disable_cache",
    "env_intra_threads": "intra_threads",
}

# Calls that read an environment variable, per language. ``{names}`` is the
# quoted variable name or an identifier bound to it.
ENV_READ_CALLS = {
    "rs": r"\benv::var(?:_os)?\(\s*(?:{names})\s*\)",
    "cs": r"\b(?:Environment\.GetEnvironmentVariable|IsTruthyEnv)\(\s*(?:{names})\s*[,)]",
    "cpp": r"\bgetenv\(\s*(?:{names})\s*\)",
    "go": r"\bos\.(?:Getenv|LookupEnv)\(\s*(?:{names})\s*\)",
    # process.env[NAME], or env?.[NAME] / env[NAME] on an env parameter that
    # defaults to process.env (openjtalk-web's isWarmupDisabledByEnv).
    "js": r"\b(?:process\.)?env\s*(?:\?\.)?\s*\[\s*(?:{names})\s*\]",
}

_RUST_TEST_MODULE = re.compile(
    r"^#\[cfg\(test\)\]\s*\nmod \w+ \{\n.*?^\}\n?", re.DOTALL | re.MULTILINE
)


def runtime_code(paths: list[Path]) -> tuple[str, str]:
    """(language, code) of a runtime: its files with comments stripped.

    Python docstrings and Rust ``#[cfg(test)]`` modules are dropped too, so a
    docstring example or a unit test cannot stand in for the implementation.
    All files of one runtime must share a language.
    """
    langs = {SUFFIX_LANG[p.suffix] for p in paths}
    if len(langs) != 1:
        raise ValueError(f"files of one runtime mix languages: {sorted(langs)}")
    parts = []
    for p in paths:
        code = strip_comments_and_docstrings(p.read_text(encoding="utf-8"), p.suffix)
        if p.suffix == ".rs":
            code = _RUST_TEST_MODULE.sub("", code)
        parts.append(code)
    return langs.pop(), "\n".join(parts)


def _matches(alternative: str | tuple[str, ...], code: str) -> bool:
    patterns = (alternative,) if isinstance(alternative, str) else alternative
    return all(re.search(p, code, flags=re.MULTILINE) for p in patterns)


def reads_env_var_in(lang: str, code: str, name: str) -> bool:
    """True when ``code`` (of ``lang``) reads env var ``name`` with a call.

    Outside Python the name is usually bound to a constant first
    (``const string X = "NAME"``, ``constexpr const char* X = "NAME"``), so
    an identifier assigned the quoted name counts as the name.
    """
    if lang == "py":
        return reads_env_var(code, name)
    quoted = re.escape(f'"{name}"')
    idents = re.findall(
        rf"\b([A-Za-z_]\w*)\s*(?::\s*&(?:'static\s+)?str\s*)?=\s*{quoted}", code
    )
    names = "|".join([quoted, *(rf"\b{re.escape(i)}\b" for i in idents)])
    return re.search(ENV_READ_CALLS[lang].format(names=names), code) is not None


def detect(item: str, lang: str, code: str, contract: dict) -> bool:
    """Whether ``code`` implements ``item``."""
    if item in ENV_ITEMS:
        if lang == "js":
            name = contract["env_vars"][ENV_ITEMS[item]]
            return reads_env_var_in("js", code, name) or (
                re.search(rf"\bprocess\.env\.{re.escape(name)}\b", code) is not None
            )
        return reads_env_var_in(lang, code, contract["env_vars"][ENV_ITEMS[item]])
    return any(_matches(alt, code) for alt in DETECTORS[item][lang])


def check_implementation_status(
    contract: dict, repo_root: Path, verbose: bool = False
) -> list[str]:
    """Compare ``[implementation_status]`` with each runtime's code."""
    errors: list[str] = []
    status = contract.get("implementation_status")
    if not isinstance(status, dict) or not status:
        return [
            "  [implementation_status]: missing. List every runtime with its "
            f"files and a status for each of {', '.join(STATUS_ITEMS)}."
        ]

    rows = {k: v for k, v in status.items() if isinstance(v, dict)}
    for runtime in REQUIRED_RUNTIMES:
        if runtime not in rows:
            errors.append(f"  implementation_status.{runtime}: no row for this runtime")
    for runtime in sorted(set(rows) - set(REQUIRED_RUNTIMES)):
        errors.append(
            f"  implementation_status.{runtime}: unknown runtime "
            f"(expected {', '.join(REQUIRED_RUNTIMES)})"
        )
    for runtime, row in rows.items():
        files = row.get("files")
        if not isinstance(files, list) or not files:
            errors.append(f"  implementation_status.{runtime}.files: missing or empty")
            continue
        paths = []
        for rel in files:
            p = (repo_root / rel).resolve()
            if not p.is_relative_to(repo_root.resolve()) or not p.is_file():
                errors.append(
                    f"  implementation_status.{runtime}.files: {rel} does not exist"
                )
            elif p.suffix not in SUFFIX_LANG:
                errors.append(
                    f"  implementation_status.{runtime}.files: {rel}: unsupported file type"
                )
            else:
                paths.append(p)
        if len(paths) != len(files):
            continue
        try:
            lang, code = runtime_code(paths)
        except ValueError as e:
            errors.append(f"  implementation_status.{runtime}.files: {e}")
            continue

        reasons = row.get("reasons", {})
        listed = set(row) - {"files", "reasons"}
        for extra in sorted(listed - set(STATUS_ITEMS)):
            errors.append(f"  implementation_status.{runtime}.{extra}: unknown item")
        for extra in sorted(set(reasons) - set(STATUS_ITEMS)):
            errors.append(
                f"  implementation_status.{runtime}.reasons.{extra}: unknown item"
            )

        for item in STATUS_ITEMS:
            where = f"implementation_status.{runtime}.{item}"
            value = row.get(item)
            if value is None:
                errors.append(f"  {where}: missing")
                continue
            reason = reasons.get(item)
            if value == "yes":
                if reason is not None:
                    errors.append(
                        f'  {where}: "yes" but reasons.{item} is set; remove the stale reason'
                    )
            elif not isinstance(reason, str) or not reason.strip():
                errors.append(f"  {where}: {value!r} needs a reason in reasons.{item}")

            if isinstance(value, str) and value.startswith(VIA_PREFIX):
                target = value[len(VIA_PREFIX) :]
                if rows.get(target, {}).get(item) != "yes":
                    errors.append(
                        f'  {where}: {value!r} but implementation_status.{target}.{item} is not "yes"'
                    )
                elif verbose:
                    print(f"  OK {runtime}.{item} = {value}")
                continue
            if value not in PLAIN_STATUSES:
                errors.append(
                    f"  {where}: unknown status {value!r} "
                    f"(expected one of {', '.join(PLAIN_STATUSES)} or via:<runtime>)"
                )
                continue

            found = detect(item, lang, code, contract)
            if value == "yes" and not found:
                errors.append(
                    f'  {where}: toml says "yes" but {runtime}\'s code does not implement it'
                )
            elif value != "yes" and found:
                errors.append(
                    f'  {where}: toml says {value!r} but {runtime}\'s code implements it; mark it "yes"'
                )
            elif verbose:
                print(f"  OK {runtime}.{item} = {value}")

    # [cache.exceptions] must name exactly the runtimes without the cache.
    # Its "reasons" key is the one-reason-per-entry table that
    # the contract-consumers gate requires, not a runtime.
    exceptions = set(contract.get("cache", {}).get("exceptions", {})) - {"reasons"}
    without_cache = {
        rt for rt, row in rows.items() if row.get("cache") not in (None, "yes")
    }
    for rt in sorted(without_cache - exceptions):
        errors.append(
            f"  cache.exceptions: {rt} has no .opt.onnx cache but is not listed"
        )
    for rt in sorted(exceptions - without_cache):
        errors.append(
            f'  cache.exceptions.{rt}: listed, but implementation_status.{rt}.cache is not "no"'
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print all checked values"
    )
    args = parser.parse_args()

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    expectations: list[tuple[str, str, object]] = [
        # (label, ort_utils.py constant name, expected value)
        (
            "MAX_INTRA_THREADS",
            "MAX_INTRA_THREADS",
            contract["session"]["max_intra_threads"],
        ),
        (
            "WARMUP_PHONEME_LENGTH",
            "WARMUP_PHONEME_LENGTH",
            contract["warmup"]["phoneme_length"],
        ),
        (
            "DEFAULT_WARMUP_RUNS",
            "DEFAULT_WARMUP_RUNS",
            contract["warmup"]["default_runs"],
        ),
    ]

    code = _code(ORT_UTILS_PATH)
    errors: list[str] = []
    for label, name, expected in expectations:
        literal = _read_constant(code, name)
        actual = _coerce(literal)
        if actual is None:
            errors.append(
                f"  {label}: not found in {ORT_UTILS_PATH.relative_to(REPO_ROOT)}"
            )
        elif actual != expected:
            errors.append(
                f"  {label}: source={actual!r} (raw={literal!r}) != contract={expected!r}"
            )
        elif args.verbose:
            print(f"  OK {label} = {actual!r}")

    # Env vars are read inline, not as constants: require the read call
    # itself (``os.environ.get("NAME"`` etc.), not just the name somewhere.
    env_checks: list[tuple[str, str]] = [
        ("disable_warmup", contract["env_vars"]["disable_warmup"]),
        ("disable_cache", contract["env_vars"]["disable_cache"]),
        ("intra_threads", contract["env_vars"]["intra_threads"]),
    ]
    for key, name in env_checks:
        if not reads_env_var(code, name):
            errors.append(
                f"  env_vars.{key}: ort_utils.py does not read {name} "
                '(expected os.environ.get("NAME" / os.getenv("NAME" in code, '
                "not only in a comment, docstring or message)"
            )
        elif args.verbose:
            print(f"  OK env_vars.{key}: reads {name}")

    block_base = str(contract["session"]["dynamic_block_base"])
    if not sets_session_config(code, "session.dynamic_block_base", block_base):
        errors.append(
            "  session.dynamic_block_base: ort_utils.py does not call "
            f'add_session_config_entry("session.dynamic_block_base", "{block_base}")'
        )
    elif args.verbose:
        print(f"  OK session.dynamic_block_base = {block_base!r}")

    errors.extend(check_implementation_status(contract, REPO_ROOT, args.verbose))

    if errors:
        print("ERROR: ORT session contract drift detected:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"Update {CONTRACT_PATH.relative_to(REPO_ROOT)} or the runtime "
            "code so they agree.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: ORT session contract ({CONTRACT_PATH.relative_to(REPO_ROOT)}) "
        "matches Python canonical (ort_utils.py) and every runtime's "
        "[implementation_status] row."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
