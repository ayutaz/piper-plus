"""Unit tests for scripts/check_pua_consistency.py.

Regression focus (#1047): ``parse_js`` only read single-quoted entries
(``'a:': '\\uE000'``) while ``src/wasm/g2p/src/pua-map.js`` writes double
quotes and bare identifier keys (``"a:": "\\uE000"``, ``cl: "\\uE005"``). It
parsed 0 entries, and ``main`` skipped every runtime with 0 entries as if it
loaded pua.json dynamically, so a changed, missing or duplicated JS entry
passed the gate. Only the Python G2P (pua.py) loads pua.json at import time;
every other table must parse to the canonical entries.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_pua_consistency.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_pua_consistency", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def pua():
    return _load_module()


def _run(module, argv=("--check-version",)) -> int:
    """Run the gate's main() and return its exit code (SystemExit included)."""
    try:
        return module.main(list(argv))
    except SystemExit as exc:  # parser errors stop the gate with a message
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        # The interpreter prints a string SystemExit to stderr and exits 1.
        print(exc.code, file=sys.stderr)
        return 1


def _canonical_count() -> int:
    data = json.loads(
        (REPO_ROOT / "src/python/g2p/piper_plus_g2p/data/pua.json").read_text(
            encoding="utf-8"
        )
    )
    return len(data["entries"])


def _copy_js(module, tmp_path: Path, transform) -> Path:
    """Copy the real pua-map.js through ``transform`` and point the gate at it."""
    text = module.JS_PUA.read_text(encoding="utf-8")
    new_text = transform(text)
    assert new_text != text, "transform did not change pua-map.js"
    target = tmp_path / "pua-map.js"
    target.write_text(new_text, encoding="utf-8")
    module.JS_PUA = target
    return target


# ---------------------------------------------------------------------------
# The real tree
# ---------------------------------------------------------------------------


def test_real_tree_passes(pua):
    assert _run(pua) == 0


def test_real_js_parses_every_canonical_entry(pua):
    _version, canonical = pua.load_canonical()
    _js_version, js = pua.parse_js()
    assert len(canonical) == _canonical_count()
    assert len(js) == len(canonical)
    assert js == canonical


@pytest.mark.parametrize(
    "parser_name",
    [
        "parse_python_runtime",
        "parse_rust",
        "parse_go",
        "parse_csharp",
        "parse_swift",
        "parse_cpp",
    ],
)
def test_real_js_count_matches_other_mirrors(pua, parser_name):
    _js_version, js = pua.parse_js()
    _v, other = getattr(pua, parser_name)()
    assert len(js) == len(other) == _canonical_count()


# ---------------------------------------------------------------------------
# JS table drift must fail
# ---------------------------------------------------------------------------


def test_js_changed_value_fails(pua, tmp_path):
    _copy_js(pua, tmp_path, lambda t: t.replace('cl: "\\uE005"', 'cl: "\\uE006"', 1))
    assert _run(pua) != 0


def test_js_emptied_value_fails(pua, tmp_path):
    _copy_js(pua, tmp_path, lambda t: t.replace('"i:": "\\uE001"', '"i:": ""', 1))
    assert _run(pua) != 0


def test_js_deleted_line_fails(pua, tmp_path):
    _copy_js(
        pua,
        tmp_path,
        lambda t: re.sub(r'^\s*"u:": "\\uE002",.*\n', "", t, count=1, flags=re.M),
    )
    assert _run(pua) != 0


def test_js_deleted_bare_key_line_fails(pua, tmp_path):
    _copy_js(
        pua, tmp_path, lambda t: re.sub(r"^\s*tone3: .*\n", "", t, count=1, flags=re.M)
    )
    assert _run(pua) != 0


def test_js_duplicate_key_fails(pua, tmp_path, capsys):
    # A duplicated key would collapse in a dict and still compare equal.
    _copy_js(
        pua,
        tmp_path,
        lambda t: t.replace(
            '  cl: "\\uE005"', '  cl: "\\uE005",\n  "cl": "\\uE005"', 1
        ),
    )
    assert _run(pua) != 0
    out = capsys.readouterr()
    assert "twice" in (out.out + out.err) or "duplicate" in (out.out + out.err).lower()


def test_js_extra_key_fails(pua, tmp_path):
    _copy_js(
        pua,
        tmp_path,
        lambda t: t.replace('  cl: "\\uE005"', '  zz: "\\uE0FF",\n  cl: "\\uE005"', 1),
    )
    assert _run(pua) != 0


def test_js_missing_map_block_fails(pua, tmp_path):
    _copy_js(
        pua,
        tmp_path,
        lambda t: t.replace("export const PUA_MAP", "export const OTHER_MAP", 1),
    )
    assert _run(pua) != 0


# ---------------------------------------------------------------------------
# Quote styles
# ---------------------------------------------------------------------------


def _requote(text: str, quote: str) -> str:
    """Rewrite every PUA_MAP entry with ``quote``-quoted key and value."""

    def entry(m: re.Match) -> str:
        indent, key, value, rest = m.group(1), m.group(2), m.group(3), m.group(4)
        if key.startswith('"'):
            key = key[1:-1]
        return f"{indent}{quote}{key}{quote}: {quote}{value}{quote}{rest}"

    return re.sub(
        r'^(\s*)("(?:[^"\\]|\\.)+"|[A-Za-z_$][\w$]*)\s*:\s*"((?:[^"\\]|\\.)*)"(.*)$',
        entry,
        text,
        flags=re.M,
    )


@pytest.mark.parametrize("quote", ["'", '"'])
def test_js_single_and_double_quotes_both_parse(pua, tmp_path, quote):
    _v, canonical = pua.load_canonical()
    _copy_js(pua, tmp_path, lambda t: _requote(t, quote))
    _js_version, js = pua.parse_js()
    assert js == canonical
    assert _run(pua) == 0


def test_js_mixed_quote_styles_and_raw_utf8(pua, tmp_path):
    body = (
        "export const PUA_COMPAT_VERSION = 2;\n"
        "export const PUA_MAP = {\n"
        "  // comment line: 'ignored': '\\uE000'\n"
        '  cl: "\\uE005", // bare key\n'
        "  'a:': '\\uE000',\n"
        '  "t\\u0283": "\\uE054",\n'
        '  "ɔɪ": "\ue062",\n'
        "};\n"
    )
    target = tmp_path / "pua-map.js"
    target.write_text(body, encoding="utf-8")
    pua.JS_PUA = target
    version, mapping = pua.parse_js()
    assert version == 2
    assert mapping == {"cl": 0xE005, "a:": 0xE000, "tʃ": 0xE054, "ɔɪ": 0xE062}


# ---------------------------------------------------------------------------
# Empty or missing tables must fail (only Python G2P may be empty)
# ---------------------------------------------------------------------------


TABLE_ATTRS = [
    "PYTHON_RUNTIME",
    "RUST_TOKEN_MAP",
    "GO_PUA",
    "JS_PUA",
    "CSHARP_PUA",
    "SWIFT_PUA",
    "CPP_PUA",
    "CPP_TIMING_NAMES",
    "CPP_OPENJTALK_PUA",
    "PYTHON_JP_PHONEME_MAP",
]


@pytest.mark.parametrize("attr", TABLE_ATTRS)
def test_empty_table_fails(pua, tmp_path, attr):
    target = tmp_path / Path(getattr(pua, attr)).name
    target.write_text("// no entries\n", encoding="utf-8")
    setattr(pua, attr, target)
    assert _run(pua) != 0


@pytest.mark.parametrize("attr", TABLE_ATTRS + ["PYTHON_G2P_PUA"])
def test_missing_table_file_fails(pua, tmp_path, attr, capsys):
    setattr(pua, attr, tmp_path / "does-not-exist.txt")
    assert _run(pua) != 0
    out = capsys.readouterr()
    assert "does-not-exist.txt" in (out.out + out.err)


def test_python_g2p_may_be_empty(pua, tmp_path):
    # pua.py loads pua.json at import time; only its version constant is read.
    src = pua.PYTHON_G2P_PUA
    target = tmp_path / "pua.py"
    shutil.copy(src, target)
    pua.PYTHON_G2P_PUA = target
    assert pua.parse_python_g2p()[1] == {}
    assert _run(pua) == 0


# ---------------------------------------------------------------------------
# Secondary tables (#1084)
# ---------------------------------------------------------------------------
# Copies of the table that sit next to the 8 runtime tables: the C++ timing
# names, the C++ OpenJTalk mapping and the legacy Python jp_phoneme_map. The
# timing names must list every pua.json entry; the two Japanese tables list
# only the Japanese tokens, so a missing token is fine but a wrong codepoint
# or a token pua.json does not have is not.


def _copy_attr(module, attr: str, tmp_path: Path, transform) -> Path:
    """Copy the file behind ``attr`` through ``transform`` and point the gate at it."""
    source = Path(getattr(module, attr))
    text = source.read_text(encoding="utf-8")
    new_text = transform(text)
    assert new_text != text, f"transform did not change {source.name}"
    target = tmp_path / source.name
    target.write_text(new_text, encoding="utf-8")
    setattr(module, attr, target)
    return target


def test_real_cpp_timing_names_equal_canonical(pua):
    _version, canonical = pua.load_canonical()
    _v, names = pua.parse_cpp_timing_names()
    assert names == canonical


@pytest.mark.parametrize(
    "parser_name", ["parse_cpp_openjtalk", "parse_python_jp_phoneme_map"]
)
def test_real_japanese_secondary_tables_are_canonical_subsets(pua, parser_name):
    _version, canonical = pua.load_canonical()
    _v, table = getattr(pua, parser_name)()
    assert len(table) >= 22
    for token, codepoint in table.items():
        assert canonical[token] == codepoint, token


def test_cpp_timing_name_changed_fails(pua, tmp_path):
    _copy_attr(
        pua,
        "CPP_TIMING_NAMES",
        tmp_path,
        lambda t: t.replace('{0xE005, "cl"}', '{0xE005, "q"}', 1),
    )
    assert _run(pua) != 0


def test_cpp_timing_name_deleted_fails(pua, tmp_path):
    # The timing names must cover pua.json: a missing name prints as U+XXXX.
    _copy_attr(
        pua,
        "CPP_TIMING_NAMES",
        tmp_path,
        lambda t: re.sub(r'^.*\{0xE047, "tone2"\},.*\n', "", t, count=1, flags=re.M),
    )
    assert _run(pua) != 0


def test_cpp_timing_duplicate_codepoint_fails(pua, tmp_path):
    _copy_attr(
        pua,
        "CPP_TIMING_NAMES",
        tmp_path,
        lambda t: t.replace('{0xE005, "cl"},', '{0xE005, "cl"},\n{0xE005, "cl"},', 1),
    )
    assert _run(pua) != 0


def test_cpp_openjtalk_wrong_codepoint_fails(pua, tmp_path):
    # The mistake the WASM Japanese table carried: "sh" at "ty"'s codepoint.
    _copy_attr(
        pua,
        "CPP_OPENJTALK_PUA",
        tmp_path,
        lambda t: t.replace('{"sh", 0xE010}', '{"sh", 0xE00A}', 1),
    )
    assert _run(pua) != 0


def test_cpp_openjtalk_subset_may_omit_tokens(pua, tmp_path):
    _copy_attr(
        pua,
        "CPP_OPENJTALK_PUA",
        tmp_path,
        lambda t: t.replace('{"ry", 0xE015},', "", 1),
    )
    assert _run(pua) == 0


def test_cpp_openjtalk_unknown_token_fails(pua, tmp_path):
    _copy_attr(
        pua,
        "CPP_OPENJTALK_PUA",
        tmp_path,
        lambda t: t.replace('{"ry", 0xE015},', '{"ry", 0xE015}, {"xx", 0xE0FF},', 1),
    )
    assert _run(pua) != 0


def test_python_jp_phoneme_map_wrong_codepoint_fails(pua, tmp_path):
    _copy_attr(
        pua,
        "PYTHON_JP_PHONEME_MAP",
        tmp_path,
        lambda t: t.replace('"sh": "\\ue010"', '"sh": "\\ue00a"', 1),
    )
    assert _run(pua) != 0


# ---------------------------------------------------------------------------
# Per-language named constants (#1084 item 7)
# ---------------------------------------------------------------------------
# The language phonemizers of C++, Rust and WASM keep their PUA codepoints as
# named constants (`constexpr Phoneme PUA_PH = 0xE020; // pʰ`) rather than as a
# token table, so the comparisons above never read them. Each declaration must
# name a pua.json codepoint, and its comment must start with that codepoint's
# token, which is what lets the gate see a constant moved to another codepoint.

_LANGUAGE_CONSTANT_EXPECTED = {
    "src/cpp/chinese_phonemize.cpp",
    "src/cpp/korean_phonemize.cpp",
    "src/cpp/swedish_phonemize.cpp",
    "src/cpp/french_phonemize.cpp",
    "src/cpp/spanish_phonemize.cpp",
    "src/cpp/portuguese_phonemize.cpp",
    "src/rust/piper-plus-g2p/src/korean.rs",
    "src/rust/piper-plus-g2p/src/french.rs",
    "src/rust/piper-plus-g2p/src/spanish.rs",
    "src/rust/piper-plus-g2p/src/portuguese.rs",
    "src/rust/piper-core/src/phonemize/korean.rs",
    "src/rust/piper-core/src/phonemize/french.rs",
    "src/rust/piper-core/src/phonemize/spanish.rs",
    "src/rust/piper-core/src/phonemize/portuguese.rs",
    "src/wasm/g2p/src/ko/index.js",
    "src/wasm/g2p/src/fr/index.js",
    "src/wasm/g2p/src/es/index.js",
    "src/wasm/g2p/src/pt/index.js",
}


def _copy_constant_file(module, rel: str, tmp_path: Path, transform) -> Path:
    """Point the gate at a transformed copy of one language-constant file."""
    files = list(module.LANGUAGE_CONSTANT_FILES)
    index = [module._rel(p) for p in files].index(rel)
    text = files[index].read_text(encoding="utf-8")
    new_text = transform(text)
    assert new_text != text, f"transform did not change {rel}"
    target = tmp_path / Path(rel).name
    target.write_text(new_text, encoding="utf-8")
    files[index] = target
    module.LANGUAGE_CONSTANT_FILES = tuple(files)
    return target


def test_language_constant_files_cover_every_runtime_copy(pua):
    assert {
        pua._rel(p) for p in pua.LANGUAGE_CONSTANT_FILES
    } == _LANGUAGE_CONSTANT_EXPECTED


def test_real_language_constants_match_canonical(pua):
    _version, canonical = pua.load_canonical()
    by_codepoint = {cp: token for token, cp in canonical.items()}
    constants = pua.parse_language_constants()
    assert set(constants) == {pua._rel(p) for p in pua.LANGUAGE_CONSTANT_FILES}
    total = 0
    for rel, decls in constants.items():
        assert decls, f"{rel}: no PUA constant was parsed"
        for name, codepoint, comment_token in decls:
            assert codepoint in by_codepoint, (rel, name)
            assert comment_token == by_codepoint[codepoint], (rel, name)
            total += 1
    assert total >= 100


def test_language_constant_moved_codepoint_fails(pua, tmp_path):
    # tʰ's codepoint under pʰ's name and comment.
    _copy_constant_file(
        pua,
        "src/cpp/korean_phonemize.cpp",
        tmp_path,
        lambda t: t.replace("PUA_PH   = 0xE020;", "PUA_PH   = 0xE021;", 1),
    )
    assert _run(pua) != 0


def test_language_constant_unassigned_codepoint_fails(pua, tmp_path):
    # U+E053 is a gap in pua.json.
    _copy_constant_file(
        pua,
        "src/rust/piper-plus-g2p/src/korean.rs",
        tmp_path,
        lambda t: t.replace("'\\u{E052}'", "'\\u{E053}'", 1),
    )
    assert _run(pua) != 0


def test_language_constant_without_token_comment_fails(pua, tmp_path):
    _copy_constant_file(
        pua,
        "src/wasm/g2p/src/es/index.js",
        tmp_path,
        lambda t: re.sub(r'(const PUA_RR = "\\uE01D";).*', r"\1", t, count=1),
    )
    assert _run(pua) != 0


def test_language_constant_file_without_constants_fails(pua, tmp_path):
    _copy_constant_file(
        pua,
        "src/cpp/spanish_phonemize.cpp",
        tmp_path,
        lambda t: re.sub(
            r"^.*PUA_[A-Z_]+\s*=\s*0x[0-9A-Fa-f]+;.*\n", "", t, flags=re.M
        ),
    )
    assert _run(pua) != 0


def test_rel_joins_parts_with_slash_on_windows_paths(monkeypatch) -> None:
    """``_rel`` keys must not depend on the OS path separator.

    On Windows ``str(Path)`` joins the parts with ``\\``, so the language
    constant keys stopped matching the ``/`` paths the tests and messages
    use (tests/scripts on windows-latest). A ``PureWindowsPath`` shows the
    same thing on any OS.
    """
    from pathlib import PureWindowsPath

    pua = _load_module()
    monkeypatch.setattr(pua, "REPO_ROOT", PureWindowsPath("C:/repo"))
    assert (
        pua._rel(PureWindowsPath("C:/repo/src/cpp/korean_phonemize.cpp"))
        == "src/cpp/korean_phonemize.cpp"
    )
    assert pua._rel(PureWindowsPath("D:/elsewhere/a.cpp")) == "D:/elsewhere/a.cpp"
