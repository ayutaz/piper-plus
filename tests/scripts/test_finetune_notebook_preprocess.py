"""The Colab fine-tune notebook must not need eSpeak NG (Issue #993).

The notebook clones the pinned ``v2.0.0`` source. There, only ``--language ja``
(OpenJTalk) is phonemized with piper-plus' own G2P; any other single language
falls through to the eSpeak path, whose ``piper_phonemize`` is not installed on
Linux, so it stops with ``TypeError``. The ``espeak-ng`` apt package is used by
nothing.
"""

import ast
import json
import re
from pathlib import Path

import nbformat
import pytest


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/finetune.ipynb"
REMOVED_OPTIONS = ("--phoneme-type", "--tashkeel")
SETTINGS_MARKER = "PRIMARY_LANGUAGE ="


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells():
    return [
        "".join(cell["source"])
        for cell in notebook()["cells"]
        if cell["cell_type"] == "code"
    ]


def settings_cell():
    return next(cell for cell in code_cells() if SETTINGS_MARKER in cell)


def preprocess_argv():
    """Return the literal argv of the notebook's ``piper_train.preprocess`` call."""
    calls = [
        node
        for cell in code_cells()
        if "piper_train.preprocess" in cell
        for node in ast.walk(ast.parse(cell))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and node.args
        and isinstance(node.args[0], ast.List)
    ]
    assert len(calls) == 1, "Expected exactly one preprocess subprocess.run call"
    argv = calls[0].args[0].elts
    assert any(
        isinstance(arg, ast.Constant) and arg.value == "piper_train.preprocess"
        for arg in argv
    )
    return argv


def test_notebook_is_valid_nbformat_v4():
    parsed = nbformat.read(NOTEBOOK, as_version=nbformat.NO_CONVERT)
    nbformat.validate(parsed)
    assert parsed.nbformat == 4


def test_no_cell_installs_espeak_ng_or_piper_phonemize():
    install = re.compile(r"\binstall\b.*(espeak|piper[-_]phonemize)", re.IGNORECASE)
    for cell in code_cells():
        for line in cell.splitlines():
            assert not install.search(line), line


def test_build_essential_is_kept_for_monotonic_align():
    setup = next(cell for cell in code_cells() if "build_monotonic_align" in cell)
    assert re.search(r"apt-get install -y[^\n]*\bbuild-essential\b", setup)


def test_preprocess_passes_language_and_no_removed_option():
    argv = preprocess_argv()
    literals = [arg.value for arg in argv if isinstance(arg, ast.Constant)]
    for option in REMOVED_OPTIONS:
        assert option not in literals
    position = next(
        i
        for i, arg in enumerate(argv)
        if isinstance(arg, ast.Constant) and arg.value == "--language"
    )
    value = argv[position + 1]
    assert isinstance(value, ast.Name) and value.id == "PRIMARY_LANGUAGE"


def test_default_language_is_japanese():
    namespace = {}
    exec(compile(settings_cell(), "notebook-settings", "exec"), namespace)
    assert namespace["PRIMARY_LANGUAGE"] == "ja"


@pytest.mark.parametrize("language", ["en", "zh", "es", "fr", "pt", "ko", "sv"])
def test_non_japanese_language_stops_before_upload(language):
    source = settings_cell()
    assert 'PRIMARY_LANGUAGE = "ja"' in source
    source = source.replace(
        'PRIMARY_LANGUAGE = "ja"', f'PRIMARY_LANGUAGE = "{language}"'
    )
    with pytest.raises(ValueError, match="ja"):
        exec(compile(source, "notebook-settings", "exec"), {})
