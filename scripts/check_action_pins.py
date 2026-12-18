#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2-space indented bullet lists)
"""GitHub Actions pin safety gate (floating refs and mixed versions).

PR #414 fixed a multi-job CI failure where ``sigstore/cosign-installer@v4``
was a sliding major tag that the upstream had deleted, causing 7 jobs to
fail simultaneously. Memory entry ``feedback_pin_actions_sha.md`` records
the rule: pin actions by full SemVer (``@v1.2.3``) or 40-hex SHA, never by
a ref that moves.

Two checks run over the same ``uses:`` lines:

1. Pin shape. Every remote ref must be a 40-hex SHA or a full SemVer tag.
   Anything else — sliding major (``@v6``), sliding minor (``@v6.1``), a
   branch (``@main``, ``@stable``), a symbolic tag (``@latest``) — fails
   unless the exact ref is listed in ``scripts/action_pins_baseline.txt``
   with a justification comment. Branch and symbolic refs used to be
   classified "other" and only WARNed, so the PR #414 class of incident was
   still reachable through them (#1057).
2. One ref per action (#1225). Every use of one action — keyed by
   ``owner/repo``, so ``actions/cache`` and ``actions/cache/restore`` count as
   one, and case-insensitive like GitHub — must name the same version, across
   workflows and composite actions. A partial bump (by hand, or by a
   Dependabot run that did not reach ``.github/actions``) otherwise leaves
   fixes in some jobs only. A deliberate mix (mid-migration) goes in
   ``scripts/action_version_mix_allowlist.txt`` with a reason.

Scanning (see ``action_uses.py``, shared with ``check_action_sha_drift.py``):
  - ``.github/workflows/*.yml`` and ``*.yaml``
  - ``.github/actions/**/action.yml`` and ``action.yaml`` (composite actions)
  - Both YAML spellings of a step ref, quoted or not::

        - uses: actions/checkout@v4.2.2     # list form (the common one)
          uses: 'actions/checkout@v4.2.2'   # plain form (mapping continuation)

  - Lines inside a YAML block scalar (``run: |`` / ``script: >``) are skipped
    so an example ``uses:`` embedded in a shell heredoc is not mistaken for a
    real step reference.
  - YAML examples in ``docs/**/*.md`` are NOT scanned: nothing runs them and
    Dependabot never bumps them, so including them would fail the
    one-ref-per-action check on every action bump with no runtime effect.

Allowed pin forms (per `uses:` line):
  - 40-hex SHA:               ``actions/checkout@abcd1234...abcd1234``
  - Full SemVer:              ``actions/checkout@v4.2.2``
  - Pre-release SemVer:       ``foo/bar@v1.0.0-rc.1``
  - Local action / workflow:  ``./.github/actions/...``

Zero discovered ``uses:`` lines is a failure: it means discovery broke, not
that the tree is clean.

Usage:
    python scripts/check_action_pins.py
    python scripts/check_action_pins.py --update-baseline  # rare: refresh after batch migration
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

from action_uses import (
    BLOCK_SCALAR_RE,
    TARGET_GLOBS,
    USES_RE,
    action_key,
    collect_uses as _collect_uses,
    iter_target_files,
    iter_uses_refs,
)
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE = REPO_ROOT / "scripts/action_pins_baseline.txt"
MIX_ALLOWLIST = REPO_ROOT / "scripts/action_version_mix_allowlist.txt"

__all__ = [
    "BLOCK_SCALAR_RE",
    "TARGET_GLOBS",
    "USES_RE",
    "action_key",
    "classify",
    "collect_uses",
    "iter_target_files",
    "iter_uses_refs",
]

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SEMVER_RE = re.compile(r"^v?\d+\.\d+\.\d+(?:-[a-zA-Z0-9.+-]+)?$")
SLIDING_MAJOR_RE = re.compile(r"^v?\d+$")
SLIDING_MINOR_RE = re.compile(r"^v?\d+\.\d+$")

# Kinds that fail unless the exact ref is baselined.
FLOATING_KINDS = frozenset({"sliding-major", "sliding-minor", "other"})


def classify(ref: str) -> str:
    """Return one of: 'local', 'ok-sha', 'ok-semver', 'sliding-major',
    'sliding-minor', 'other' (branch / symbolic tag / no ref at all)."""
    if ref.startswith("./"):
        return "local"
    if "@" not in ref:
        return "other"
    _, _, version = ref.partition("@")
    if SHA_RE.match(version):
        return "ok-sha"
    if SEMVER_RE.match(version):
        return "ok-semver"
    if SLIDING_MAJOR_RE.match(version):
        return "sliding-major"
    if SLIDING_MINOR_RE.match(version):
        return "sliding-minor"
    return "other"


def collect_uses(repo_root: Path | None = None) -> list[tuple[Path, int, str]]:
    """Return (path, line-number, uses-ref) for every uses: line."""
    return _collect_uses(repo_root or REPO_ROOT)


def _read_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def load_baseline(baseline: Path | None = None) -> set[str]:
    return _read_list(baseline or BASELINE)


def load_mix_allowlist(path: Path | None = None) -> set[str]:
    return {entry.lower() for entry in _read_list(path or MIX_ALLOWLIST)}


DEFAULT_BASELINE_HEADER = [
    "# Grandfathered floating references (sliding tag, branch, symbolic tag)",
    "# for check_action_pins.py. Each entry needs a justification comment.",
    "# DO NOT add new entries to this file — pin new actions by SemVer or SHA.",
    "# Removing a line here: action is migrated to SemVer/SHA pin (good).",
    "# Adding a line here: undermines the gate (bad). Discuss in PR review first.",
]


def write_baseline(refs: set[str], baseline: Path | None = None) -> None:
    """Rewrite the ref lines, keeping the existing comment lines.

    The comments carry the justification for each grandfathered ref, so a
    refresh must not throw them away.
    """
    path = baseline or BASELINE
    header = DEFAULT_BASELINE_HEADER
    if path.exists():
        kept = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.strip() or line.strip().startswith("#")
        ]
        while kept and not kept[-1].strip():
            kept.pop()
        if kept:
            header = kept
    path.write_text("\n".join([*header, *sorted(refs)]) + "\n", encoding="utf-8")


def _display(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _locations(locs: list[str]) -> str:
    shown = ", ".join(locs[:3])
    more = f", +{len(locs) - 3} more" if len(locs) > 3 else ""
    return f"{len(locs)}x: {shown}{more}"


def find_mixed_versions(
    uses: list[tuple[str, str]],
) -> dict[str, dict[str, dict[str, list[str]]]]:
    """Return {action-key: {version: {ref: [location, ...]}}} for every
    action used with more than one version. `uses` is (location, ref)."""
    by_action: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for location, ref in uses:
        key = action_key(ref)
        if key is None or "@" not in ref:
            continue
        version = ref.partition("@")[2]
        by_action[key][version][ref].append(location)
    return {key: versions for key, versions in by_action.items() if len(versions) > 1}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--update-baseline",
        action="store_true",
        help="Rewrite scripts/action_pins_baseline.txt from the current floating-ref set.",
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Scan this tree instead of the repo the script lives in (tests).",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Baseline file to read/write instead of the repo default (tests).",
    )
    p.add_argument(
        "--mix-allowlist",
        type=Path,
        default=None,
        help="Allowlist of actions that may use several versions (tests).",
    )
    args = p.parse_args(argv)

    root = (args.repo_root or REPO_ROOT).resolve()
    baseline_path = args.baseline or BASELINE
    mix_allowlist_path = args.mix_allowlist or MIX_ALLOWLIST
    workflow_dir = root / ".github/workflows"
    if not workflow_dir.is_dir():
        print(f"ERROR: {workflow_dir} not found", file=sys.stderr)
        return 1

    all_uses = collect_uses(root)
    if not all_uses:
        # 0 件は「違反なし」ではなく「探索が壊れた」。 このゲートが塞ごうと
        # している欠陥そのもの (盲目を成功として報告する) を再現しないよう
        # fail-closed にする。
        print(
            "ERROR: discovery found 0 uses: lines — TARGET_GLOBS or USES_RE is broken",
            file=sys.stderr,
        )
        return 1

    floating: dict[str, list[str]] = defaultdict(list)
    located: list[tuple[str, str]] = []
    for wf, lineno, ref in all_uses:
        location = f"{_display(wf, root)}:{lineno}"
        located.append((location, ref))
        if classify(ref) in FLOATING_KINDS:
            floating[ref].append(location)

    if args.update_baseline:
        write_baseline(set(floating), baseline_path)
        print(f"Wrote {len(floating)} entries to {_display(baseline_path, root)}")
        return 0

    baseline = load_baseline(baseline_path)
    new_violations = sorted(set(floating) - baseline)
    stale_baseline = sorted(baseline - set(floating))

    mix_allowlist = load_mix_allowlist(mix_allowlist_path)
    mixed = find_mixed_versions(located)
    new_mixes = sorted(set(mixed) - mix_allowlist)
    allowed_mixes = sorted(set(mixed) & mix_allowlist)
    stale_mix_allowlist = sorted(mix_allowlist - set(mixed))

    if stale_baseline:
        print(
            f"INFO: {len(stale_baseline)} baseline entry(ies) no longer in tree "
            f"(action migrated or removed — please delete from baseline):"
        )
        for ref in stale_baseline:
            print(f"  - {ref}")
        print()

    if stale_mix_allowlist:
        print(
            f"INFO: {len(stale_mix_allowlist)} mix-allowlist entry(ies) now use a "
            f"single version (please delete from "
            f"{_display(mix_allowlist_path, root)}):"
        )
        for key in stale_mix_allowlist:
            print(f"  - {key}")
        print()

    failed = False
    if new_violations:
        failed = True
        print(
            f"FAIL: {len(new_violations)} unpinned ref(s) not in baseline. Pin by "
            f"full SemVer (@v1.2.3) or 40-hex SHA — never a sliding tag (@v6, "
            f"@v6.1), a branch (@main) or a symbolic tag (@latest). PR #414 "
            f"incident: cosign-installer@v4 was deleted upstream and crashed 7 jobs.",
            file=sys.stderr,
        )
        for ref in new_violations:
            print(f"  + {ref}  ({_locations(floating[ref])})", file=sys.stderr)
        print(
            "\nIf upstream publishes no immutable tag at all, add the exact ref to "
            "scripts/action_pins_baseline.txt with a justification comment.\n",
            file=sys.stderr,
        )

    if new_mixes:
        failed = True
        print(
            f"FAIL: {len(new_mixes)} action(s) used with more than one version. "
            f"Bump every use together (workflows and .github/actions) so a fix "
            f"does not land in some jobs only (#1225):",
            file=sys.stderr,
        )
        for key in new_mixes:
            versions = mixed[key]
            print(f"  {key}: {len(versions)} versions", file=sys.stderr)
            for version in sorted(versions):
                for ref, locs in sorted(versions[version].items()):
                    print(f"    {ref}  ({_locations(locs)})", file=sys.stderr)
        print(
            "\nIf the mix is deliberate (mid-migration), add the action "
            "(owner/repo) to scripts/action_version_mix_allowlist.txt with a reason.",
            file=sys.stderr,
        )

    if failed:
        return 1

    kinds = [classify(r) for _, _, r in all_uses]
    baselined_lines = sum(len(locs) for locs in floating.values())
    actions = {action_key(r) for _, _, r in all_uses} - {None}
    print(
        f"OK no unpinned refs and no mixed versions. "
        f"({len(all_uses)} total uses: {kinds.count('ok-sha')} SHA, "
        f"{kinds.count('ok-semver')} SemVer, {baselined_lines} baselined, "
        f"{kinds.count('local')} local; {len(actions)} actions, "
        f"{len(allowed_mixes)} allowlisted mix)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
