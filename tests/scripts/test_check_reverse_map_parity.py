"""Meta-tests for scripts/check_reverse_map_parity.py (issues #656, #1055).

The gate asserts that every runtime implements the phoneme-ID reverse map and
that the Rust/Go CLIs delegate token resolution to a tested helper. Each case
here copies the checked files into ``tmp_path``, applies one mutation that
removes an implementation while leaving its NAME behind in prose (a comment,
a docstring, a log string) or elsewhere in the file, and asserts the gate
fails. Before #1055 every one of these mutations passed.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_reverse_map_parity.py"

PY_TIMING = "src/python_run/piper_plus/timing.py"
RS_TIMING = "src/rust/piper-core/src/timing.rs"
RS_CLI = "src/rust/piper-cli/src/main.rs"
GO_TIMING = "src/go/piperplus/timing.go"
GO_TEST = "src/go/piperplus/timing_test.go"
GO_CLI = "src/go/cmd/piper-plus/main.go"
JS_TIMING = "src/wasm/openjtalk-web/src/timing.js"
CS_TIMING = "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs"
CPP_TIMING = "src/cpp/timing_helpers.hpp"

FILES = (
    PY_TIMING,
    RS_TIMING,
    RS_CLI,
    GO_TIMING,
    GO_TEST,
    GO_CLI,
    JS_TIMING,
    CS_TIMING,
    CPP_TIMING,
)


def _load_gate():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_reverse_map_parity_under_test", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for rel in FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, dst)
    return tmp_path


def _run(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str]:
    gate = _load_gate()
    monkeypatch.setattr(gate, "REPO_ROOT", root)
    code = gate.main()
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _edit(root: Path, rel: str, old: str, new: str, count: int = 1) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(old) >= 1, f"{rel}: mutation anchor not found: {old!r}"
    path.write_text(text.replace(old, new, count), encoding="utf-8")


def _sub(root: Path, rel: str, pattern: str, repl: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE)
    assert n == 1, f"{rel}: mutation pattern not found: {pattern!r}"
    path.write_text(new, encoding="utf-8")


# --- the real tree ------------------------------------------------------------


def test_real_tree_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(REPO_ROOT, monkeypatch, capsys)
    assert code == 0, out


def test_unmutated_copy_passes(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 0, out


# --- reverse map: prose must not satisfy the checks ----------------------------


def test_python_pua_branch_removed_but_docstring_remains(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Issue #1055 repro: the docstring still says "U+E000..U+F8FF" and the
    # doctest shows 'U+E019', which satisfied every check before.
    _sub(
        tree,
        PY_TIMING,
        r"^\s*elif len\(char\) == 1 and 0xE000 <= ord\(char\) <= 0xF8FF:\n\s*display = f\"U\+\{ord\(char\):04X\}\"\n",
        "",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "python" in out


def test_python_format_only_in_log_string(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The PUA branch keeps its bounds but stops formatting; a plain message
    # that mentions "U+" must not count as the output format.
    _edit(
        tree,
        PY_TIMING,
        'display = f"U+{ord(char):04X}"',
        'display = char  # was "U+XXXX"',
    )
    _edit(
        tree,
        PY_TIMING,
        "    reverse_map: dict[int, str] = {}",
        '    reverse_map: dict[int, str] = {}\n    _note = "renders U+ codepoints"',
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "U+" in out


def test_python_first_wins_only_in_docstring(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        PY_TIMING,
        "            if phoneme_id not in reverse_map:\n                reverse_map[phoneme_id] = display",
        '            """if phoneme_id not in reverse_map"""\n            reverse_map[phoneme_id] = display',
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "first-wins" in out


def test_csharp_tryadd_outside_the_reverse_map(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Issue #1055: `TryAdd` anywhere in the file satisfied the check. The
    # reverse map now overwrites (last-wins) while another member uses TryAdd.
    _edit(tree, CS_TIMING, "reverse.TryAdd(id, display);", "reverse[id] = display;")
    _sub(
        tree,
        CS_TIMING,
        r"^(\s*)internal static Dictionary<long, string> BuildReverseIdMap\(",
        r"\1private static void Unrelated(Dictionary<long, string> d) { d.TryAdd(0, \"\"); }\n"
        r"\1internal static Dictionary<long, string> BuildReverseIdMap(",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "csharp" in out


def test_cpp_emplace_back_elsewhere_does_not_count(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(tree, CPP_TIMING, "out.emplace(id, display);", "out[id] = display;")
    _edit(
        tree,
        CPP_TIMING,
        "keys.push_back(entry.first);",
        "keys.emplace_back(entry.first);",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "cpp" in out


def test_rust_first_wins_only_in_comment_inside_function(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        RS_TIMING,
        "reverse.entry(*id).or_insert_with(|| display.clone());",
        "reverse.insert(*id, display.clone()); // was or_insert_with",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "rust" in out


def test_go_pua_bounds_only_in_comment(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Both PUA bound checks (the loop in BuiltinPUANames and isPrivateUseArea)
    # are rewritten so the hex bounds survive only in the comments.
    _edit(
        tree,
        GO_TIMING,
        "for codepoint := rune(0xE000); codepoint <= 0xF8FF; codepoint++ {",
        "for codepoint := rune(57344); codepoint <= 63743; codepoint++ {",
    )
    _edit(
        tree,
        GO_TIMING,
        "return r >= 0xE000 && r <= 0xF8FF",
        "return r >= 57344 && r <= 63743",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "go" in out


# --- CLI wiring ----------------------------------------------------------------


def test_rust_cli_call_only_in_comment(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The CLI stops calling the helper; the call survives as a comment.
    _edit(
        tree,
        RS_CLI,
        "piper_plus::timing::resolve_timing_tokens(",
        "// piper_plus::timing::resolve_timing_tokens(\n                    inline_resolve(",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "does not call" in out


def test_go_guard_only_in_comment(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        GO_TIMING,
        "if len(phonemeIDs) == durationCount && durationCount > 0 {",
        "if len(phonemeIDs) == durationCount { // durationCount > 0",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "zero-duration guard" in out


def test_go_named_test_deleted_but_named_in_comment(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        GO_TEST,
        "func TestResolveTimingTokens_FallsBackWhenCountsDiffer(t *testing.T) {",
        "// TestResolveTimingTokens_FallsBackWhenCountsDiffer was here\nfunc helperFallsBack(t *testing.T) {",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "TestResolveTimingTokens_FallsBackWhenCountsDiffer" in out


def test_rust_named_test_loses_test_attribute(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        RS_TIMING,
        "    #[test]\n    fn resolve_timing_tokens_falls_back_when_counts_differ() {",
        "    #[allow(dead_code)]\n    fn resolve_timing_tokens_falls_back_when_counts_differ() {",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "resolve_timing_tokens_falls_back_when_counts_differ" in out


def test_rust_placeholder_only_in_doc_comment(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        RS_TIMING,
        '(0..duration_count).map(|i| format!("ph_{}", i)).collect(),',
        '(0..duration_count).map(|i| i.to_string()).collect(), // format!("ph_{}", i)',
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "ph_" in out


def test_go_pua_default_outside_the_helper(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The nil default is dropped from ResolveTimingTokens; the same assignment
    # in an unrelated function must not satisfy the check.
    _edit(
        tree,
        GO_TIMING,
        "\t\tif pua == nil {\n\t\t\tpua = BuiltinPUANames()\n\t\t}\n",
        "",
    )
    path = tree / GO_TIMING
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\nfunc unrelatedDefault() map[string]string {\n\tvar pua map[string]string\n\tpua = BuiltinPUANames()\n\treturn pua\n}\n",
        encoding="utf-8",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "BuiltinPUANames" in out


def test_forbidden_call_in_cli_comment_is_not_a_violation(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A ban is evaluated on code only: a comment explaining why the CLI does
    # NOT call BuildPhonemeIDReverseMap( must not fire.
    _edit(
        tree,
        GO_CLI,
        "tokens, resolved := piperplus.ResolveTimingTokens(",
        "// Do not call piperplus.BuildPhonemeIDReverseMap( here.\n\ttokens, resolved := piperplus.ResolveTimingTokens(",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 0, out


def test_forbidden_call_in_cli_code_is_a_violation(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit(
        tree,
        GO_CLI,
        "tokens, resolved := piperplus.ResolveTimingTokens(",
        "_ = piperplus.BuildPhonemeIDReverseMap(nil, nil)\n\ttokens, resolved := piperplus.ResolveTimingTokens(",
    )
    code, out = _run(tree, monkeypatch, capsys)
    assert code == 1, out
    assert "BuildPhonemeIDReverseMap(" in out
