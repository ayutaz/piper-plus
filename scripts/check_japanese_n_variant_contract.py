#!/usr/bin/env python3
"""Japanese N-variant cross-runtime contract gate.

「ん」の 4 つの allophone (N_m / N_n / N_ng / N_uvular) が同一の同化規則で
全 G2P ランタイムに実装されているかを検証する。 drift = silent acoustic
regression for Japanese audio.

検証内容:

  1. contract toml が parse でき、 [rules.*] / [runtime_sources] が揃う
  2. 4 つの variant symbol が canonical Python 実装に出現する
  3. canonical Python 実装の trigger_phonemes tuple が contract と一致
  4. [rule_sources] に登録した各実装の N-variant 条件分岐の trigger set が
     contract と一致する。N_uvular は明示的な trigger を持たない default
     なので、下の inventory check で symbol の存在を検証する
  5. その他の runtime source に 4 つの variant symbol が string literal として
     出現する (G2P-only と inference-only で別パスを許容)
  6. [[consumers]] が runtime_registry module の全ランタイムを 1 行ずつ
     持ち、covered の行のテストが golden を読んで本番の入口を呼ぶ
     (contract_consumers module)。canonical と [rule_sources] の各ファイルは
     パス接頭辞で registry のランタイムに対応づけ、covered / gap の
     ランタイムに規則のファイル (または [implementation_via]) があること、
     規則か inventory のファイルを持つランタイムが n/a でないことを確かめる
     (contract_impl_sources module)。以前の REQUIRED_RULE_SOURCES
     (手書きの 7 ランタイム) はこれに置き換えた

完全 byte-for-byte byte 比較は要求しない (HashSet vs tuple の表現差を許容)。
変更が必要な場合は contract toml と canonical Python 実装の両方を更新し、
他 runtime には grep ベースの存在確認を行う。

Usage:
    python scripts/check_japanese_n_variant_contract.py
    python scripts/check_japanese_n_variant_contract.py --verbose

Exit codes:
    0 -- drift なし
    1 -- variant 欠落 / trigger 不一致
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

from contract_impl_sources import (
    Source,
    check_implementation_coverage,
    consumer_errors,
)
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_REL = "docs/spec/japanese-n-variant-contract.toml"
CONTRACT = REPO_ROOT / CONTRACT_REL
EXPECTED_VARIANTS = ("N_m", "N_n", "N_ng", "N_uvular")
EXPLICIT_TRIGGER_VARIANTS = ("N_m", "N_n", "N_ng")
EXPECTED_DEFAULT_BRANCHES = ("end", "other")


def load_contract() -> dict:
    with CONTRACT.open("rb") as fh:
        return tomllib.load(fh)


def validate_contract_schema(contract: dict) -> list[str]:
    """Reject missing rule declarations before any gate lookup can default."""
    errors: list[str] = []
    variants_section = contract.get("variants")
    variants = (
        variants_section.get("all") if isinstance(variants_section, dict) else None
    )
    if variants != list(EXPECTED_VARIANTS):
        errors.append(
            "[variants].all must list exactly "
            f"{list(EXPECTED_VARIANTS)} in contract order"
        )

    rules = contract.get("rules")
    if not isinstance(rules, dict):
        errors.append("[rules.*] declarations are missing")
    else:
        for variant in EXPECTED_VARIANTS:
            rule = rules.get(variant)
            if not isinstance(rule, dict):
                errors.append(f"[rules.{variant}] declaration is missing")
                continue
            trigger_phonemes = rule.get("trigger_phonemes")
            if not isinstance(trigger_phonemes, list):
                errors.append(f"[rules.{variant}].trigger_phonemes must be a list")
                continue
            if variant in EXPLICIT_TRIGGER_VARIANTS and not trigger_phonemes:
                errors.append(f"[rules.{variant}].trigger_phonemes must be non-empty")
            if len(set(trigger_phonemes)) != len(trigger_phonemes):
                errors.append(
                    f"[rules.{variant}].trigger_phonemes must contain distinct values"
                )
            if any(
                not isinstance(phoneme, str) or not phoneme.strip()
                for phoneme in trigger_phonemes
            ):
                errors.append(
                    f"[rules.{variant}].trigger_phonemes contains an invalid value"
                )
            if variant == "N_uvular":
                default_branches = rule.get("default_branches")
                if default_branches != list(EXPECTED_DEFAULT_BRANCHES):
                    errors.append(
                        "[rules.N_uvular].default_branches must list exactly "
                        f"{list(EXPECTED_DEFAULT_BRANCHES)}"
                    )

    # Which runtimes need a rule source comes from the [[consumers]] rows and
    # runtime_registry module (check_consumer_coverage), not from a list
    # of runtime keys here.
    rule_sources = contract.get("rule_sources")
    if not isinstance(rule_sources, dict) or not rule_sources:
        errors.append("[rule_sources] declarations are missing")
    else:
        for name, path in rule_sources.items():
            if not isinstance(path, str) or not path.strip():
                errors.append(f"[rule_sources].{name} must be a non-empty path")
    return errors


def extract_python_trigger_phonemes(py_src: str) -> dict[str, list[str]]:
    """Parse `_apply_n_phoneme_rules` and return variant -> trigger list mapping.

    Strategy: locate the body of `_apply_n_phoneme_rules`, then scan it for
    any line that assigns a phoneme variant (``result[i] = "N_x"``) and walk
    *upwards* a few lines to find the nearest ``in (...)``/``in [...]`` /
    ``in {...}`` literal collection plus the contents of any tuple/list/set
    assigned to a module-level constant referenced by the condition. This is
    robust to refactors such as:

      - tuple → list → set literal swaps
      - hoisting trigger collections to module-level constants
      - splitting the ``in (...)`` literal onto multiple lines
      - single-quoted vs double-quoted strings
      - ``match/case`` rewrites (case heads carry the literal)

    If the body cannot be located we return ``{}`` and let the contract check
    flag the missing variant — better an explicit failure than silently
    accepting drift.
    """
    triggers: dict[str, list[str]] = {}

    # 1. Locate the function body. Capture up to the next top-level `def`.
    body_re = re.compile(
        r"def\s+_apply_n_phoneme_rules\b.*?(?=\ndef |\nclass |\Z)",
        re.DOTALL,
    )
    body_match = body_re.search(py_src)
    if not body_match:
        return triggers
    body = body_match.group(0)
    body_lines = body.splitlines()

    # 2. Module-level constant references: collect mapping name -> [items].
    const_re = re.compile(
        r"^\s*(?P<name>[A-Z_][A-Z0-9_]*)\s*=\s*[\(\[\{](?P<items>[^)\]\}]+)[\)\]\}]",
        re.MULTILINE,
    )
    const_lookup: dict[str, list[str]] = {}
    for m in const_re.finditer(py_src):
        const_name = m.group("name")
        items_raw = m.group("items")
        items = re.findall(r"['\"]([^'\"]+)['\"]", items_raw)
        if items:
            const_lookup[const_name] = items

    # 3. For each assignment to result[i] = "N_*", walk back ≤8 lines to find
    #    the controlling `if/elif/case` literal (parenthesised list / set
    #    / tuple) or a constant reference. Tolerate multi-line ``in (...)``
    #    by accumulating until the brackets balance.
    bracket_pairs = {"(": ")", "[": "]", "{": "}"}
    assign_re = re.compile(r'result\[i\]\s*=\s*[\'"](N_[a-z]+)[\'"]')
    in_literal_start_re = re.compile(r"in\s*([\(\[\{])(?P<rest>.*)$")
    in_constant_re = re.compile(r"in\s+([A-Z_][A-Z0-9_]*)\b")
    case_literal_re = re.compile(r"case\s*[\(\[\{](?P<body>[^)\]\}]*)[\)\]\}]")
    case_constant_re = re.compile(r"case\s+([A-Z_][A-Z0-9_]*)\b")

    for idx, line in enumerate(body_lines):
        am = assign_re.search(line)
        if not am:
            continue
        variant = am.group(1)
        triggers.setdefault(variant, [])
        # Walk back to find the controlling literal/constant.
        for look_back in range(idx - 1, max(idx - 9, -1), -1):
            up = body_lines[look_back]
            # Match `in CONST_NAME`
            cm = in_constant_re.search(up)
            if cm:
                triggers[variant] = list(const_lookup.get(cm.group(1), []))
                break
            # Match `case CONST_NAME`
            ccm = case_constant_re.search(up)
            if ccm:
                triggers[variant] = list(const_lookup.get(ccm.group(1), []))
                break
            # Match `case (...)` / `case [...]` / `case {...}`
            cl = case_literal_re.search(up)
            if cl:
                triggers[variant] = re.findall(r"['\"]([^'\"]+)['\"]", cl.group("body"))
                break
            # Match `in (...)` possibly multi-line; accumulate until balanced.
            ilm = in_literal_start_re.search(up)
            if ilm:
                open_bracket = ilm.group(1)
                close_bracket = bracket_pairs[open_bracket]
                accum = ilm.group("rest")
                depth = accum.count(open_bracket) + 1 - accum.count(close_bracket)
                j = look_back + 1
                while depth > 0 and j < len(body_lines):
                    accum += "\n" + body_lines[j]
                    depth += body_lines[j].count(open_bracket)
                    depth -= body_lines[j].count(close_bracket)
                    j += 1
                inner = accum.rsplit(close_bracket, 1)[0]
                triggers[variant] = re.findall(r"['\"]([^'\"]+)['\"]", inner)
                break
    return triggers


def verify_runtime_has_variants(source_path: Path, variants: list[str]) -> list[str]:
    """Return the subset of ``variants`` that do NOT appear in ``source_path``."""
    if not source_path.exists():
        return [f"<missing file: {source_path}>"]
    text = source_path.read_text(encoding="utf-8", errors="replace")
    return [v for v in variants if v not in text]


def extract_runtime_trigger_phonemes(source: str) -> dict[str, list[str]]:
    """Extract trigger collections from the supported rule-consumer branches.

    The source-specific forms cover Python, Rust, C#, Go, C++, and WASM.  The
    default ``N_uvular`` branch deliberately has no trigger collection; its
    symbol is checked through the runtime inventory below.
    """
    triggers: dict[str, list[str]] = {}
    # Python/WASM keep literals inline; Rust/C#/Go/C++ name collections and
    # select a variant in the same branch. These patterns deliberately require
    # the branch condition and assignment together, not mere symbol presence.
    python_rules = re.compile(
        r"next_phoneme\s+in\s*\((?P<literal>[^)]*)\)"
        r".*?result\.append\([\"'](?P<variant>N_[a-z]+)[\"']\)",
        re.DOTALL,
    )
    for match in python_rules.finditer(source):
        triggers[match.group("variant")] = re.findall(
            r"['\"]([^'\"]+)['\"]", match.group("literal")
        )

    wasm_rules = re.compile(
        r"\[(?P<literal>[^\]]*)\]\.includes\(nextPhoneme\)"
        r".*?result\.push\([\"'](?P<variant>N_[a-z]+)[\"']\)",
        re.DOTALL,
    )
    for match in wasm_rules.finditer(source):
        triggers[match.group("variant")] = re.findall(
            r"['\"]([^'\"]+)['\"]", match.group("literal")
        )

    go_rules = re.compile(
        r"case\s+(?P<const>bilabials|alveolars|velars)\[nextPhoneme\]:"
        r".*?result\s*=\s*append\(result,\s*[\"'](?P<variant>N_[a-z]+)[\"']\)",
        re.DOTALL,
    )
    cpp_rules = re.compile(
        r"else if\s*\((?P<const>bilabial|alveolar|velar)\.count\(nextReal\)\)"
        r".*?tokens\[i\]\s*=\s*[\"'](?P<variant>N_[a-z]+)[\"']",
        re.DOTALL,
    )
    go_const = re.compile(
        r"var\s+(?P<name>bilabials|alveolars|velars)\s*=\s*map\[string\]bool\s*\{"
        r"(?P<body>.*?)\}",
        re.DOTALL,
    )
    cpp_const = re.compile(
        r"static const std::unordered_set<std::string>\s+(?P<name>bilabial|alveolar|velar)"
        r"\s*=\s*\{(?P<body>.*?)\}",
        re.DOTALL,
    )
    named_values: dict[str, list[str]] = {}
    for match in list(go_const.finditer(source)) + list(cpp_const.finditer(source)):
        named_values[match.group("name")] = re.findall(
            r"['\"]([^'\"]+)['\"]", match.group("body")
        )
    for match in list(go_rules.finditer(source)) + list(cpp_rules.finditer(source)):
        triggers[match.group("variant")] = named_values.get(match.group("const"), [])

    rust_rules = re.compile(
        r"(?P<const>BILABIAL|ALVEOLAR|VELAR)\.contains\(ph\)\s*=>\s*"
        r"[\"'](?P<variant>N_[a-z]+)[\"']"
    )
    csharp_rules = re.compile(
        r"(?P<const>Bilabial|Alveolar|Velar)Phonemes\.Contains\(nextPhoneme\)"
        r".*?result\.Add\([\"'](?P<variant>N_[a-z]+)[\"']\)",
        re.DOTALL,
    )
    for match in list(rust_rules.finditer(source)) + list(
        csharp_rules.finditer(source)
    ):
        const = match.group("const")
        const_name = const if const.isupper() else f"{const}Phonemes"
        declaration = re.search(
            rf"{re.escape(const_name)}\b[^\[]*\[(?P<body>.*?)\]",
            source,
            re.DOTALL,
        )
        values = (
            re.findall(r"['\"]([^'\"]+)['\"]", declaration.group("body"))
            if declaration
            else []
        )
        triggers[match.group("variant")] = values
    return {variant: sorted(set(values)) for variant, values in triggers.items()}


# Keyed by the syntax of the rule source (syntax_of), not by runtime: a rule
# source in a language with no entry here has no fallback to match and fails.
_DEFAULT_BRANCH_PATTERNS: dict[str, dict[str, str]] = {
    "python_canonical": {
        "end": r"if\s+next_phoneme\s+is\s+None\s*:\s*"
        r"(?:#[^\n]*\n\s*)?result\[i\]\s*=\s*[\"']N_uvular[\"']",
        "other": r"else\s*:\s*result\[i\]\s*=\s*[\"']N_uvular[\"']",
    },
    "python": {
        "end": r"if\s+next_phoneme\s+is\s+None\s*:\s*"
        r"result\.append\(\s*[\"']N_uvular[\"']\s*\)",
        "other": r"else\s*:\s*result\.append\(\s*[\"']N_uvular[\"']\s*\)",
    },
    "rust": {
        "end": r"None\s*=>\s*[\"']N_uvular[\"']",
        "other": r"Some\(_\)\s*=>\s*[\"']N_uvular[\"']",
    },
    "csharp": {
        "end": r"if\s*\(nextPhoneme\s+is\s+null\)\s*\{\s*"
        r"result\.Add\(\s*[\"']N_uvular[\"']\s*\)",
        "other": r"else\s*\{\s*result\.Add\(\s*[\"']N_uvular[\"']\s*\)",
    },
    "go": {
        "end": r"case\s+nextPhoneme\s*==\s*[\"']\s*[\"']\s*:\s*"
        r"result\s*=\s*append\(result,\s*[\"']N_uvular[\"']\s*\)",
        "other": r"default\s*:\s*result\s*=\s*append\(result,\s*[\"']N_uvular[\"']\s*\)",
    },
    "cpp": {
        "end": r"if\s*\(nextReal\.empty\(\)\)\s*\{\s*"
        r"tokens\[i\]\s*=\s*[\"']N_uvular[\"']",
        "other": r"else\s*\{\s*tokens\[i\]\s*=\s*[\"']N_uvular[\"']",
    },
    "js": {
        "end": r"if\s*\(nextPhoneme\s*===\s*null\)\s*\{\s*"
        r"result\.push\(\s*[\"']N_uvular[\"']\s*\)",
        "other": r"else\s*\{\s*result\.push\(\s*[\"']N_uvular[\"']\s*\)",
    },
}


_SYNTAX_BY_SUFFIX = {
    ".py": "python",
    ".rs": "rust",
    ".cs": "csharp",
    ".go": "go",
    ".cpp": "cpp",
    ".js": "js",
}


def syntax_of(rel_path: str, *, canonical: bool = False) -> str:
    """The _DEFAULT_BRANCH_PATTERNS key of a rule source."""
    if canonical:
        return "python_canonical"
    return _SYNTAX_BY_SUFFIX.get(Path(rel_path).suffix, Path(rel_path).suffix)


def extract_runtime_default_branches(source: str, syntax: str) -> set[str]:
    """Return named N_uvular fallback associations in a rule consumer."""
    patterns = _DEFAULT_BRANCH_PATTERNS.get(syntax)
    if patterns is None:
        return set()
    return {
        branch
        for branch, pattern in patterns.items()
        if re.search(pattern, source, re.DOTALL)
    }


def check_consumer_coverage(root: Path, contract: dict) -> list[str]:
    """Return the errors of the [[consumers]] rows and the rule files.

    The canonical source and [rule_sources] implement the classification; a
    covered or gap runtime needs one of them (or [implementation_via]).
    [runtime_sources] files only carry the N_* inventory, so they keep their
    runtime from being n/a but do not stand in for the rule.
    """
    errors, runtimes = consumer_errors(root, CONTRACT_REL, contract)
    if not runtimes:
        return errors
    canonical = contract.get("meta", {}).get("canonical_source")
    sources: list[Source] = []
    if isinstance(canonical, str):
        sources.append(Source("canonical_source", canonical))
    sources += [
        Source(name, path)
        for name, path in contract.get("rule_sources", {}).items()
        if isinstance(path, str) and path.strip()
    ]
    sources += [
        Source(name, path, implements=False)
        for name, path in contract.get("runtime_sources", {}).items()
        if isinstance(path, str) and path != canonical
    ]
    errors += check_implementation_coverage(
        CONTRACT_REL, contract, sources, runtimes, section="rule_sources"
    )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    contract = load_contract()
    schema_errors = validate_contract_schema(contract)
    if schema_errors:
        print("Japanese N-variant contract schema drift:", file=sys.stderr)
        for line in schema_errors:
            print(f"  {line}", file=sys.stderr)
        return 1
    variants: list[str] = contract["variants"]["all"]
    rules = contract["rules"]
    runtime_sources = contract["runtime_sources"]
    canonical_path = REPO_ROOT / contract["meta"]["canonical_source"]

    consumer_problems = check_consumer_coverage(REPO_ROOT, contract)
    errors: list[str] = [f"  {e}" for e in consumer_problems]

    if not canonical_path.exists():
        print(f"error: canonical source not found: {canonical_path}", file=sys.stderr)
        return 1

    py_src = canonical_path.read_text(encoding="utf-8")
    py_triggers = extract_python_trigger_phonemes(py_src)

    # 2. variant symbols appear in canonical source
    for variant in variants:
        if variant not in py_src:
            errors.append(f"  canonical Python missing variant string: {variant}")

    # 3. trigger lists match contract
    for variant in variants:
        contract_triggers = list(rules[variant]["trigger_phonemes"])
        if not contract_triggers:
            continue  # N_uvular is the default; no explicit trigger list
        py_t = py_triggers.get(variant, [])
        if set(py_t) != set(contract_triggers):
            errors.append(
                f"  trigger mismatch for {variant}:\n"
                f"    contract: {sorted(contract_triggers)}\n"
                f"    python:   {sorted(py_t)}"
            )

    # 4. Every listed rule consumer has a concrete N_m/N_n/N_ng trigger set.
    # N_uvular is the explicit default branch and therefore has no trigger
    # collection to compare; its literal is checked in the inventory loop.
    for runtime_label, rel_path in contract.get("rule_sources", {}).items():
        src_path = REPO_ROOT / rel_path
        if not src_path.exists():
            errors.append(f"  rule source missing [{runtime_label}]: {rel_path}")
            continue
        source = src_path.read_text(encoding="utf-8", errors="replace")
        extracted = extract_runtime_trigger_phonemes(source)
        for variant in variants:
            contract_triggers = sorted(rules[variant]["trigger_phonemes"])
            if not contract_triggers:
                continue
            actual = sorted(extracted.get(variant, []))
            if actual != contract_triggers:
                errors.append(
                    f"  trigger mismatch for {runtime_label}/{variant}:\n"
                    f"    contract: {contract_triggers}\n"
                    f"    source:   {actual}"
                )

    # The default variant has two semantically distinct associations. Checking
    # only the N_uvular literal is insufficient because it may remain in the
    # other branch after one fallback is changed.
    default_rule_branches = set(rules["N_uvular"]["default_branches"])
    default_sources = [
        ("python_canonical", contract["meta"]["canonical_source"], "python_canonical")
    ]
    default_sources.extend(
        (name, path, syntax_of(path))
        for name, path in contract.get("rule_sources", {}).items()
    )
    for runtime_label, rel_path, syntax in default_sources:
        src_path = REPO_ROOT / rel_path
        if not src_path.exists():
            errors.append(
                f"  default rule source missing [{runtime_label}]: {rel_path}"
            )
            continue
        source = src_path.read_text(encoding="utf-8", errors="replace")
        actual = extract_runtime_default_branches(source, syntax)
        if actual != default_rule_branches:
            errors.append(
                f"  default branch mismatch for {runtime_label}:\n"
                f"    contract: {sorted(default_rule_branches)}\n"
                f"    source:   {sorted(actual)}"
            )

    # 5. variant symbols present in each runtime source
    for runtime_label, rel_path in runtime_sources.items():
        if runtime_label == "python":
            continue  # already canonical
        src_path = REPO_ROOT / rel_path
        missing = verify_runtime_has_variants(src_path, variants)
        if missing:
            errors.append(
                f"  runtime [{runtime_label}] ({rel_path}) missing variants: {missing}"
            )

    if errors:
        print("Japanese N-variant contract drift:", file=sys.stderr)
        for line in errors:
            print(line, file=sys.stderr)
        print(
            "\nFix: update docs/spec/japanese-n-variant-contract.toml + Python "
            "canonical (japanese.py:_apply_n_phoneme_rules) + missing runtimes.",
            file=sys.stderr,
        )
        return 1

    if args.verbose:
        print(f"verified variants: {variants}")
        for variant in variants:
            print(f"  {variant}: trigger={rules[variant]['trigger_phonemes']}")
    print(
        f"OK Japanese N-variant contract: {len(variants)} variants × "
        f"{len(runtime_sources)} inventory sources; "
        f"{len(contract.get('rule_sources', {}))} rule consumers; "
        f"{len(contract.get('consumers', []))} [[consumers]] rows"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
