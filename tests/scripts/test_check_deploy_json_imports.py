"""Regression coverage for the deploy-bundle JSON-module import gate (#733, #1058).

The gate used to see only `import x from "./a.json"`. A dynamic
`import("./a.json", ...)` (how `cmudict.js` and `pinyin-dict.js` load their
data) and a side-effect `import "./a.json"` passed with the target missing,
so the bundle stayed correct only because the workflow happens to copy the
whole data directory.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_deploy_json_imports.py"
G2P = ROOT / "src/wasm/g2p"


def _module():
    spec = importlib.util.spec_from_file_location("check_deploy_json_imports", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the defining module up in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _bundle(tmp_path: Path, js: str, *, data: tuple[str, ...] = ()) -> Path:
    """A bundle with one `src/app.js` and the given files under `data/`."""
    bundle = tmp_path / "deploy"
    (bundle / "src").mkdir(parents=True)
    (bundle / "data").mkdir()
    (bundle / "src/app.js").write_text(js, encoding="utf-8")
    for name in data:
        (bundle / "data" / name).write_text("{}", encoding="utf-8")
    return bundle


def _run(bundle: Path, capsys) -> tuple[int, str]:
    rc = _module().main(["check_deploy_json_imports.py", str(bundle)])
    return rc, capsys.readouterr().out


IMPORT_FORMS = {
    "static-with": 'import a from "../data/a.json" with { type: "json" };\n',
    "static-assert": "import a from '../data/a.json' assert { type: 'json' };\n",
    "static-plain": 'import a from "../data/a.json";\n',
    "re-export": 'export { default as a } from "../data/a.json" with { type: "json" };\n',
    "side-effect": 'import "../data/a.json" with { type: "json" };\n',
    "side-effect-plain": "import '../data/a.json';\n",
    "dynamic": 'const a = await import("../data/a.json", { with: { type: "json" } });\n',
    "dynamic-plain": "import('../data/a.json').then((m) => m.default);\n",
    "dynamic-multiline": (
        "const p = Promise.all([\n"
        "  import(\n"
        '    "../data/a.json",\n'
        '    { with: { type: "json" } }\n'
        "  ),\n"
        "]);\n"
    ),
    "dynamic-template": "await import(`../data/a.json`, { with: { type: 'json' } });\n",
}


@pytest.mark.parametrize("form", sorted(IMPORT_FORMS))
def test_every_import_form_fails_when_target_is_missing(form, tmp_path, capsys):
    rc, out = _run(_bundle(tmp_path, IMPORT_FORMS[form]), capsys)
    assert rc == 1, out
    assert "../data/a.json" in out


@pytest.mark.parametrize("form", sorted(IMPORT_FORMS))
def test_every_import_form_passes_when_target_exists(form, tmp_path, capsys):
    rc, out = _run(_bundle(tmp_path, IMPORT_FORMS[form], data=("a.json",)), capsys)
    assert rc == 0, out
    assert "1 relative import(s)" in out


COMMENTED = (
    "// import a from '../data/gone.json';\n"
    "/* import('../data/gone.json', { with: { type: 'json' } }); */\n"
    "/**\n"
    " * import '../data/gone.json';\n"
    " * @param {import('../data/gone.json')} x\n"
    " */\n"
    "const url = 'http://example.com/x'; // import('../data/gone.json')\n"
    'import a from "../data/a.json" with { type: "json" };\n'
)


def test_imports_inside_comments_are_not_counted(tmp_path, capsys):
    rc, out = _run(_bundle(tmp_path, COMMENTED, data=("a.json",)), capsys)
    assert rc == 0, out
    assert "1 relative import(s)" in out
    assert "gone.json" not in out


def test_import_text_inside_a_string_is_not_counted(tmp_path, capsys):
    js = (
        "const doc = \"import a from '../data/gone.json'\";\n"
        "const re = /import\\('\\.\\.\\/data\\/gone\\.json'\\)/;\n"
        'import a from "../data/a.json";\n'
    )
    rc, out = _run(_bundle(tmp_path, js, data=("a.json",)), capsys)
    assert rc == 0, out
    assert "1 relative import(s)" in out


def test_comment_markers_inside_strings_and_regexes_do_not_hide_imports(tmp_path, capsys):
    # A `//` in a string or a regex literal is not a comment; treating it as
    # one would blank the import that follows on the same line.
    js = (
        "const u = 'https://x/'; import('../data/a.json');\n"
        "const r = /\\/\\//g; import('../data/b.json');\n"
        "const q = /['\"]/; import('../data/c.json');\n"
    )
    rc, out = _run(_bundle(tmp_path, js), capsys)
    assert rc == 1, out
    for name in ("a.json", "b.json", "c.json"):
        assert f"../data/{name}" in out


def test_dynamic_import_with_computed_specifier_fails_closed(tmp_path, capsys):
    # `import(`../data/${lang}.json`)` names a file nobody can check here;
    # passing it would be exactly the silence this gate exists to remove.
    js = "const m = await import(`../data/${lang}.json`, { with: { type: 'json' } });\n"
    rc, out = _run(_bundle(tmp_path, js, data=("a.json",)), capsys)
    assert rc == 1, out
    assert "cannot be checked" in out


def test_import_resolving_outside_the_bundle_fails(tmp_path, capsys):
    # The file exists on the CI disk but is not uploaded, so Pages 404s it.
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    js = 'import a from "../../outside.json" with { type: "json" };\n'
    rc, out = _run(_bundle(tmp_path, js), capsys)
    assert rc == 1, out
    assert "outside the bundle" in out


def test_bare_specifier_is_left_to_import_maps(tmp_path, capsys):
    js = 'import a from "pkg/a.json"; import b from "./../data/b.json";\n'
    rc, out = _run(_bundle(tmp_path, js, data=("b.json",)), capsys)
    assert rc == 0, out
    assert "1 relative import(s)" in out


def test_no_relative_json_import_is_vacuous_and_fails(tmp_path, capsys):
    rc, out = _run(_bundle(tmp_path, "export const x = 1;\n"), capsys)
    assert rc == 1, out
    assert "found no" in out


def _real_g2p_bundle(tmp_path: Path) -> Path:
    """Copy g2p src/ and data/ the way deploy-webassembly-demo.yml does."""
    bundle = tmp_path / "deploy"
    shutil.copytree(G2P / "src", bundle / "g2p/src")
    shutil.copytree(G2P / "data", bundle / "g2p/data")
    return bundle


def test_real_g2p_bundle_passes_and_counts_dynamic_imports(tmp_path, capsys):
    rc, out = _run(_real_g2p_bundle(tmp_path), capsys)
    assert rc == 0, out
    # sv_function_words (static) + cmudict_data, pinyin_single,
    # pinyin_phrases (dynamic) at minimum.
    count = int(out.split("(")[1].split(" ")[0])
    assert count >= 4, out


@pytest.mark.parametrize(
    "removed",
    ["cmudict_data.json", "pinyin_single.json", "pinyin_phrases.json"],
)
def test_real_g2p_bundle_missing_dynamic_target_fails(removed, tmp_path, capsys):
    bundle = _real_g2p_bundle(tmp_path)
    (bundle / "g2p/data" / removed).unlink()
    rc, out = _run(bundle, capsys)
    assert rc == 1, out
    assert removed in out
