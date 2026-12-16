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
        (REPO_ROOT / "src/python/g2p/piper_plus_g2p/data/pua.json").read_text(encoding="utf-8")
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
    ["parse_python_runtime", "parse_rust", "parse_go", "parse_csharp", "parse_swift", "parse_cpp"],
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
    _copy_js(pua, tmp_path, lambda t: re.sub(r'^\s*"u:": "\\uE002",.*\n', "", t, count=1, flags=re.M))
    assert _run(pua) != 0


def test_js_deleted_bare_key_line_fails(pua, tmp_path):
    _copy_js(pua, tmp_path, lambda t: re.sub(r"^\s*tone3: .*\n", "", t, count=1, flags=re.M))
    assert _run(pua) != 0


def test_js_duplicate_key_fails(pua, tmp_path, capsys):
    # A duplicated key would collapse in a dict and still compare equal.
    _copy_js(pua, tmp_path, lambda t: t.replace('  cl: "\\uE005"', '  cl: "\\uE005",\n  "cl": "\\uE005"', 1))
    assert _run(pua) != 0
    out = capsys.readouterr()
    assert "twice" in (out.out + out.err) or "duplicate" in (out.out + out.err).lower()


def test_js_extra_key_fails(pua, tmp_path):
    _copy_js(pua, tmp_path, lambda t: t.replace('  cl: "\\uE005"', '  zz: "\\uE0FF",\n  cl: "\\uE005"', 1))
    assert _run(pua) != 0


def test_js_missing_map_block_fails(pua, tmp_path):
    _copy_js(pua, tmp_path, lambda t: t.replace("export const PUA_MAP", "export const OTHER_MAP", 1))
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
        "  cl: \"\\uE005\", // bare key\n"
        "  'a:': '\\uE000',\n"
        "  \"t\\u0283\": \"\\uE054\",\n"
        "  \"ɔɪ\": \"\uE062\",\n"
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
