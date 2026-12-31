"""Meta-tests for scripts/check_special_ids_parity.py (issues #697, #1055).

Each mutation removes the PAD / BOS / EOS handling from one runtime while
leaving the same words behind in a comment, a docstring or a doc comment. The
gate must fail on every one of them: it checks code, not prose.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_special_ids_parity as gate  # noqa: E402


FILES = [
    "docs/spec/phoneme-timing-contract.toml",
    "src/python_run/piper_plus/timing.py",
    "src/python_run/piper_plus/voice.py",
    "src/python_run/tests/test_phoneme_timing.py",
    "src/rust/piper-core/src/timing.rs",
    "src/rust/piper-core/src/voice.rs",
    "src/go/piperplus/timing.go",
    "src/go/piperplus/timing_test.go",
    "src/go/cmd/piper-plus/main.go",
    "src/wasm/openjtalk-web/src/timing.js",
    "src/wasm/openjtalk-web/src/index.js",
    "src/wasm/openjtalk-web/test/js/test-phoneme-timing.js",
    "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
    "src/csharp/PiperPlus.Core.Tests/TimingWriterTests.cs",
    "src/cpp/timing_helpers.hpp",
    "src/cpp/tests/test_timing_helpers.cpp",
]


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for rel in FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, dst)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        gate, "CONTRACT", tmp_path / "docs/spec/phoneme-timing-contract.toml"
    )
    return tmp_path


def _replace(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: mutation anchor not found: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_repository_passes() -> None:
    assert gate.main() == 0


def test_copied_tree_passes(tree: Path) -> None:
    assert gate.main() == 0


# (rel, old, new): each removes the behaviour but keeps the words as prose.
MUTATIONS = {
    # Issue #1055 reproduction 1: the skip in the synthesis path is commented
    # out; the line survives as a comment.
    "python_call_site_commented_out": (
        "src/python_run/piper_plus/voice.py",
        "                        if aligned and pid in _SPECIAL_PHONEME_IDS:\n"
        "                            continue\n",
        "                        # if aligned and pid in _SPECIAL_PHONEME_IDS:\n"
        "                        #     continue\n",
    ),
    "python_decl_in_docstring_only": (
        "src/python_run/piper_plus/timing.py",
        "SPECIAL_PHONEME_IDS: frozenset[int] = frozenset({0, 1, 2})",
        '"""SPECIAL_PHONEME_IDS: frozenset[int] = frozenset({0, 1, 2})"""\n'
        "SPECIAL_PHONEME_IDS: frozenset[int] = frozenset({0, 1})",
    ),
    "python_test_only_in_docstring": (
        "src/python_run/tests/test_phoneme_timing.py",
        "def test_special_phoneme_ids_are_exactly_pad_bos_eos(",
        '"""def test_special_phoneme_ids_are_exactly_pad_bos_eos("""\ndef _disabled(',
    ),
    "rust_call_site_commented_out": (
        "src/rust/piper-core/src/voice.rs",
        "crate::timing::drop_special_id_entries(&mut timing, ids);",
        "// crate::timing::drop_special_id_entries(&mut timing, ids);\n let _ = ids;",
    ),
    "rust_test_commented_out": (
        "src/rust/piper-core/src/timing.rs",
        "fn special_id_set_is_exactly_pad_bos_eos(",
        "// fn special_id_set_is_exactly_pad_bos_eos(\n    fn disabled(",
    ),
    "go_call_site_commented_out": (
        "src/go/cmd/piper-plus/main.go",
        "\tpiperplus.DropSpecialIDEntries(timing, span.PhonemeIDs)\n",
        "\t// piperplus.DropSpecialIDEntries(timing, span.PhonemeIDs)\n",
    ),
    "go_test_commented_out": (
        "src/go/piperplus/timing_test.go",
        "func TestIsSpecialPhonemeID_IsExactlyPadBosEos(t *testing.T) {",
        "// func TestIsSpecialPhonemeID_IsExactlyPadBosEos(t *testing.T) {\nfunc disabled(t *testing.T) {",
    ),
    "js_call_site_commented_out": (
        "src/wasm/openjtalk-web/src/index.js",
        "return dropSpecialIdEntries(timing, phonemeIds.slice(0, minLen));",
        "// return dropSpecialIdEntries(timing, phonemeIds.slice(0, minLen));\n    return timing;",
    ),
    "csharp_skip_branch_commented_out": (
        "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
        "if (id is 0 or 1 or 2)",
        "// if (id is 0 or 1 or 2)\n            if (false)",
    ),
    "cpp_skip_branch_commented_out": (
        "src/cpp/timing_helpers.hpp",
        "if (id == 0 || id == 1 || id == 2) {",
        "// if (id == 0 || id == 1 || id == 2) {\n    if (false) {",
    ),
    "cpp_test_commented_out": (
        "src/cpp/tests/test_timing_helpers.cpp",
        "TEST(TimingHelpers, SkipsPadBosEosButStillAdvancesTheCursor) {",
        "// TEST(TimingHelpers, SkipsPadBosEosButStillAdvancesTheCursor)\nstatic void disabled() {",
    ),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_behaviour_left_only_in_prose_fails(tree: Path, name: str) -> None:
    rel, old, new = MUTATIONS[name]
    _replace(tree, rel, old, new)
    assert gate.main() == 1


def test_csharp_test_file_reduced_to_a_doc_comment_fails(tree: Path) -> None:
    # Issue #1055 reproduction 2: the whole C# test file becomes the doc
    # comment line the gate used to look for.
    (tree / "src/csharp/PiperPlus.Core.Tests/TimingWriterTests.cs").write_text(
        "/// PAD=0, BOS=1, EOS=2 are special and skipped by CalculateTiming.\n",
        encoding="utf-8",
    )
    assert gate.main() == 1


def test_js_describe_without_a_call_fails(tree: Path) -> None:
    # The describe title is a string; it must be backed by a real call.
    path = tree / "src/wasm/openjtalk-web/test/js/test-phoneme-timing.js"
    text = path.read_text(encoding="utf-8")
    text = text.replace("dropSpecialIdEntries(result,", "void (result,")
    path.write_text(text, encoding="utf-8")
    assert gate.main() == 1


def test_call_site_pattern_without_an_argument_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `helper\(` alone would also match the helper's own definition.
    runtimes = {k: dict(v) for k, v in gate.RUNTIMES.items()}
    rel, _ = runtimes["js"]["call_site"]
    runtimes["js"]["call_site"] = (rel, [r"\bdropSpecialIdEntries\("])
    monkeypatch.setattr(gate, "RUNTIMES", runtimes)
    assert gate.main() == 1


def test_skip_branch_pattern_must_name_all_three_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtimes = {k: dict(v) for k, v in gate.RUNTIMES.items()}
    rel, _ = runtimes["cpp"]["call_site"]
    runtimes["cpp"]["call_site"] = (rel, [r"\bif\s*\(\s*id\s*==\s*1\s*\)"])
    monkeypatch.setattr(gate, "RUNTIMES", runtimes)
    assert gate.main() == 1
