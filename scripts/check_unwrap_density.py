#!/usr/bin/env python3
# Wave 5-9 — Rust panic/unwrap density gate (crate-level budget).
#
# Why: 1973 件の unwrap/expect/panic が Rust source 全体に散在。 production
#   経路 (piper-core / piper-cli / piper-python) は低密度を維持し、 WASM の
#   ような relaxed 領域とは別 budget で track。 既存 clippy lint
#   (unwrap_used / expect_used) は per-occurrence gate で全件 suppression が
#   必要だが、 本 gate は crate ごとの density budget で「許容上限」 を pin
#   する regression-only ゲート。
#
# How to apply: docs/spec/unwrap-density-budget.toml の max_pct を超えたら
#   fail。 budget 緩和は PR で本 TOML を更新 + justification 必須。
#   対象 crate は src/rust/Cargo.toml の [workspace].members から導き、
#   budget の無い member、 workspace に無い budget entry、 src が無い・0 行の
#   member、 max_pct が無い・正の数でない entry も fail にする (以前は警告か
#   skip で通った。 #1060)。 max_pct は実測 + 0.2 pt に置く。

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from platform_utils import force_utf8_output

force_utf8_output()

ROOT = Path(__file__).resolve().parent.parent
BUDGET = ROOT / "docs" / "spec" / "unwrap-density-budget.toml"
WORKSPACE = ROOT / "src" / "rust" / "Cargo.toml"

UNWRAP_PATTERN = re.compile(r"\.unwrap\(\)|\.expect\(|panic!\(")


def _scan_crate(crate_root: Path) -> tuple[int, int]:
    """Return (unwrap_count, total_lines) for a crate's src/ tree.

    tests/ ディレクトリは除外 (test では unwrap が許容される)。
    """
    src_root = crate_root / "src"
    if not src_root.exists():
        return (0, 0)

    total_lines = 0
    unwrap_count = 0
    for path in src_root.rglob("*.rs"):
        if "tests" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        total_lines += text.count("\n") + 1
        unwrap_count += len(UNWRAP_PATTERN.findall(text))
    return (unwrap_count, total_lines)


class SetupError(Exception):
    """The workspace or budget cannot be read."""


def _workspace_members(path: Path) -> list[str]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SetupError(f"cannot read workspace {path}: {exc}") from exc
    members = data.get("workspace", {}).get("members")
    if (
        not isinstance(members, list)
        or not members
        or not all(isinstance(m, str) for m in members)
    ):
        raise SetupError(f"no [workspace].members in {path}")
    globbed = [m for m in members if any(c in m for c in "*?[")]
    if globbed:
        raise SetupError(
            f"glob members are not supported, list the crates: {', '.join(globbed)}"
        )
    return members


def _load_budget(path: Path) -> dict[str, dict]:
    try:
        spec = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SetupError(f"cannot read budget {path}: {exc}") from exc
    crates = spec.get("crates")
    if not isinstance(crates, dict) or not crates:
        raise SetupError(f"no [crates.*] entries in {path}")
    return crates


def _max_pct(entry: object) -> float | None:
    value = entry.get("max_pct") if isinstance(entry, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0 < value <= 100:
        return None
    return float(value)


def main() -> int:
    try:
        members = _workspace_members(WORKSPACE)
        crates = _load_budget(BUDGET)
    except SetupError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1

    violations: list[str] = []
    for name in sorted(set(crates) - set(members)):
        violations.append(
            f"  - {name}: budget entry for a crate that is not a workspace "
            "member (remove it)"
        )

    ok_count = 0
    for crate_name in sorted(members):
        entry = crates.get(crate_name)
        if entry is None:
            violations.append(
                f"  - {crate_name}: workspace member without a budget "
                f"(add [crates.{crate_name}] with max_pct = measured + 0.2)"
            )
            continue
        max_pct = _max_pct(entry)
        if max_pct is None:
            violations.append(
                f"  - {crate_name}: max_pct must be a number in (0, 100]"
            )
            continue

        crate_root = ROOT / "src" / "rust" / crate_name
        unwraps, lines = _scan_crate(crate_root)
        if lines == 0:
            violations.append(
                f"  - {crate_name}: no Rust source under src/rust/{crate_name}/src"
            )
            continue
        pct = unwraps / lines * 100.0

        if pct > max_pct:
            violations.append(
                f"  - {crate_name}: {unwraps} unwrap/expect/panic / "
                f"{lines} lines = {pct:.2f}% (budget ≤ {max_pct}%)"
            )
        else:
            ok_count += 1

    if violations:
        print("::error::Unwrap density budget check failed:")
        for v in violations:
            print(v)
        print()
        print(
            f"Update {BUDGET.relative_to(ROOT)} and justify in the PR "
            f"description (intentional invariant pin via expect, or refactor "
            f"to Result+? propagation)."
        )
        return 1

    print(f"[check_unwrap_density] OK — {ok_count} crate(s) within budget.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
