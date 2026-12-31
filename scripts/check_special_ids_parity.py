#!/usr/bin/env python3
"""PAD / BOS / EOS must be skipped by every runtime (issue #697).

`docs/spec/phoneme-timing-contract.toml` `[calculation.special_ids]` says ids
0 / 1 / 2 advance the timing cursor but produce no entry. Before that section
existed the runtimes split 4-2 -- python / rust / go / js emitted entries for
them, csharp / cpp did not -- so the same model and the same text produced
different entry counts depending on which runtime you called. Consumers
(lip-sync, subtitles, forced alignment) then had to know which runtime they
were talking to in order to interpret the output.

Two implementations satisfy the contract and both are in the tree:

  skip_during_walk   csharp / cpp -- advance the cursor, emit nothing
  filter_after_walk  python / rust / go / js -- walk everything, then remove

This gate checks, per runtime:

  1. the special-id set is spelled out as exactly PAD / BOS / EOS,
  2. the production CALL SITE exists -- for `filter_after_walk` runtimes the
     helper is useless unless the synthesis path actually invokes it,
  3. a named test covers it.

Check 2 is the one that matters, and it is written to fail on deletion rather
than on a rename: each pattern pins an argument, not a bare identifier. A
pattern that matched only the function name would also match its definition,
so deleting the single call from the CLI would leave this gate green -- the
exact vacuity that shipped in `check_reverse_map_parity.py`'s first version.

Every pattern is a regex over CODE: comments, Python docstrings and string
literals are removed first (`gate_source.strip_comments_and_strings`). Before
issue #1055 the patterns were substrings of the whole file, and the C# / C++
ones were the text of a comment, so commenting out the skip -- or reducing
the C# test file to its doc comment -- left the gate green.

Exit codes: 0 = every runtime skips them, 1 = at least one does not.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate_source import (  # noqa: E402
    string_literals,
    strip_comments,
    strip_comments_and_strings,
)


CONTRACT = REPO_ROOT / "docs/spec/phoneme-timing-contract.toml"


class Literal(str):
    """A check met by a string literal in code (not a comment or docstring)
    whose text is exactly this -- e.g. a JS ``describe`` title."""


# Per runtime, each kind is (file, [checks]). A check is a regex searched
# (re.MULTILINE) over the file with comments, docstrings and string literals
# removed, or a Literal.
#   decl      -- the id set, spelled as exactly 0 / 1 / 2
#   call_site -- the production path that applies the policy. MUST include an
#                argument so it cannot match a definition.
#   test      -- a named test for the behaviour, as a real declaration
RUNTIMES: dict[str, dict[str, object]] = {
    "python": {
        "impl": "filter_after_walk",
        "decl": (
            "src/python_run/piper_plus/timing.py",
            [
                r"^SPECIAL_PHONEME_IDS\s*:\s*frozenset\[int\]\s*=\s*frozenset\(\{\s*0\s*,\s*1\s*,\s*2\s*\}\)"
            ],
        ),
        "call_site": (
            "src/python_run/piper_plus/voice.py",
            # `aligned and` is the [calculation.special_ids]
            # on_length_mismatch guard (Issue #1447).
            [
                r"\bif\s+(?:aligned\s+and\s+)?pid\s+in\s+_SPECIAL_PHONEME_IDS\s*:"
                r"\s*\n\s*continue\b"
            ],
        ),
        "test": (
            "src/python_run/tests/test_phoneme_timing.py",
            [r"^def\s+test_special_phoneme_ids_are_exactly_pad_bos_eos\s*\("],
        ),
    },
    "rust": {
        "impl": "filter_after_walk",
        "decl": (
            "src/rust/piper-core/src/timing.rs",
            [
                r"\bconst\s+SPECIAL_PHONEME_IDS\s*:\s*\[i64;\s*3\]\s*=\s*\[\s*0\s*,\s*1\s*,\s*2\s*\]",
                r"\bfn\s+is_special_phoneme_id\s*\(",
            ],
        ),
        "call_site": (
            # The CLI's --output-timing goes through PiperVoice::synthesize_with_timing
            # since #1503, which drops the special ids per sentence.
            "src/rust/piper-core/src/voice.rs",
            [r"\bdrop_special_id_entries\(\s*&mut\s+timing\s*,"],
        ),
        "test": (
            "src/rust/piper-core/src/timing.rs",
            [r"#\[test\]\s*fn\s+special_id_set_is_exactly_pad_bos_eos\s*\("],
        ),
    },
    "go": {
        "impl": "filter_after_walk",
        "decl": (
            "src/go/piperplus/timing.go",
            [
                r"\bSpecialPhonemeIDs\s*=\s*\[3\]int64\{\s*0\s*,\s*1\s*,\s*2\s*\}",
                r"^func\s+IsSpecialPhonemeID\s*\(",
            ],
        ),
        "call_site": (
            "src/go/cmd/piper-plus/main.go",
            [r"\bDropSpecialIDEntries\(\s*timing\s*,"],
        ),
        "test": (
            "src/go/piperplus/timing_test.go",
            [
                r"^func\s+TestIsSpecialPhonemeID_IsExactlyPadBosEos\s*\(\s*t\s+\*testing\.T\s*\)"
            ],
        ),
    },
    "js": {
        "impl": "filter_after_walk",
        "decl": (
            "src/wasm/openjtalk-web/src/timing.js",
            [r"\bSPECIAL_PHONEME_IDS\s*=\s*new\s+Set\(\[\s*0\s*,\s*1\s*,\s*2\s*\]\)"],
        ),
        "call_site": (
            "src/wasm/openjtalk-web/src/index.js",
            [r"\bdropSpecialIdEntries\(\s*timing\s*,"],
        ),
        "test": (
            "src/wasm/openjtalk-web/test/js/test-phoneme-timing.js",
            [
                Literal("dropSpecialIdEntries (contract [calculation.special_ids])"),
                r"(?<![\w.])dropSpecialIdEntries\(\s*\w+\s*,",
            ],
        ),
    },
    # csharp / cpp skip during the walk: the "call site" IS the walk, so the
    # pinned pattern is the branch itself -- the id test, the cursor advance
    # and the `continue` -- rather than a helper invocation.
    "csharp": {
        "impl": "skip_during_walk",
        "decl": (
            "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
            [r"\bid\s+is\s+0\s+or\s+1\s+or\s+2\b"],
        ),
        "call_site": (
            "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
            [
                r"\bif\s*\(\s*id\s+is\s+0\s+or\s+1\s+or\s+2\s*\)\s*\{\s*currentTimeMs\s*\+=[^;{}]*;\s*continue\s*;"
            ],
        ),
        "test": (
            "src/csharp/PiperPlus.Core.Tests/TimingWriterTests.cs",
            [
                r"\[Fact\]\s*public\s+void\s+CalculateTiming_SkipsSpecialTokens\s*\(\s*\)"
            ],
        ),
    },
    "cpp": {
        "impl": "skip_during_walk",
        "decl": (
            "src/cpp/timing_helpers.hpp",
            [r"\bid\s*==\s*0\s*\|\|\s*id\s*==\s*1\s*\|\|\s*id\s*==\s*2\b"],
        ),
        "call_site": (
            "src/cpp/timing_helpers.hpp",
            [
                r"\bif\s*\(\s*id\s*==\s*0\s*\|\|\s*id\s*==\s*1\s*\|\|\s*id\s*==\s*2\s*\)\s*\{"
                r"[^{}]*\bcurrentTime\s*\+=[^;{}]*;\s*continue\s*;"
            ],
        ),
        "test": (
            "src/cpp/tests/test_timing_helpers.cpp",
            [
                r"\bTEST\(\s*TimingHelpers\s*,\s*SkipsPadBosEosButStillAdvancesTheCursor\s*\)"
            ],
        ),
    },
}

# The contract keys this gate exists to enforce. If the section is renamed or
# the policy is inverted, the gate must fail rather than keep policing a rule
# nobody declares any more.
CONTRACT_REQUIREMENTS = [
    "\n[calculation.special_ids]\n",
    "ids = [0, 1, 2]",
    "emits_entry = false",
    "advances_cursor = true",
    'position_invariant = "surviving_entries_keep_walk_positions"',
    'allowed_implementations = ["skip_during_walk", "filter_after_walk"]',
]


def _read(rel: str) -> str | None:
    path = Path(REPO_ROOT) / rel
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def main() -> int:
    failures: list[str] = []

    contract_path = Path(CONTRACT)
    if not contract_path.is_file():
        failures.append(f"contract missing: {contract_path}")
    else:
        # TOML comments cannot declare a key.
        contract = strip_comments(contract_path.read_text(encoding="utf-8"), ".toml")
        for needle in CONTRACT_REQUIREMENTS:
            if needle not in contract:
                failures.append(
                    f"contract: [calculation.special_ids] no longer declares "
                    f"{needle.strip()!r}"
                )

    for runtime, checks in sorted(RUNTIMES.items()):
        for kind in ("decl", "call_site", "test"):
            rel, patterns = checks[kind]
            source = _read(rel)
            if source is None:
                failures.append(f"{runtime}/{kind}: file not found: {rel}")
                continue
            suffix = Path(rel).suffix
            code = strip_comments_and_strings(source, suffix)
            literals: list[str] | None = None
            for pattern in patterns:
                if isinstance(pattern, Literal):
                    if literals is None:
                        literals = string_literals(source, suffix)
                    if str(pattern) not in literals:
                        failures.append(
                            f"{runtime}/{kind}: {rel} has no string literal {str(pattern)!r} in code"
                        )
                elif not re.search(pattern, code, re.MULTILINE):
                    failures.append(
                        f"{runtime}/{kind}: {rel} has no code matching {pattern!r}"
                    )

    # Anti-vacuity: a typo in every pattern would also produce zero failures on
    # a tree that has lost the feature entirely, so assert the table itself is
    # populated and that each call_site pattern carries an argument (a bare
    # identifier would match the definition too).
    if len(RUNTIMES) < 6:
        failures.append(
            f"gate covers only {len(RUNTIMES)} runtimes; all 6 must be listed"
        )
    for runtime, checks in sorted(RUNTIMES.items()):
        impl = checks["impl"]
        decl_file, _ = checks["decl"]
        call_file, call_patterns = checks["call_site"]
        needle = " ".join(str(p) for p in call_patterns)
        if impl == "filter_after_walk":
            # The helper and its call must live in different files. Otherwise
            # the pattern could be satisfied by the helper's own definition,
            # and deleting the production call would leave this gate green.
            if call_file == decl_file:
                failures.append(
                    f"{runtime}/call_site: {call_file} also declares the id "
                    f"set, so the pattern may be matching the definition"
                )
            # When the pattern names a function, it must also pass an
            # argument -- `helper(` alone matches `fn helper(` too. Patterns
            # that are not calls (python's `in` membership test) are already
            # covered by the file-difference check above.
            if any(
                re.search(r"\\\((?:\\s\*)?(?:\\\))?$", str(p)) for p in call_patterns
            ):
                failures.append(
                    f"{runtime}/call_site: pattern {needle!r} passes no "
                    f"argument, so it could match the definition"
                )
        elif impl == "skip_during_walk":
            # The branch IS the call site, so it has to name all three ids.
            if not all(re.search(rf"\b{i}\b", needle) for i in (0, 1, 2)):
                failures.append(
                    f"{runtime}/call_site: pattern {needle!r} does not name "
                    f"all of PAD/BOS/EOS, so it cannot be the skip branch"
                )
        else:
            failures.append(f"{runtime}: unknown impl {impl!r}")

    if failures:
        print("PAD/BOS/EOS skip parity: FAIL")
        for line in failures:
            print(f"  - {line}")
        print()
        print("Contract: docs/spec/phoneme-timing-contract.toml")
        print("          [calculation.special_ids]")
        return 1

    print(f"PAD/BOS/EOS skip parity: OK ({len(RUNTIMES)} runtimes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
