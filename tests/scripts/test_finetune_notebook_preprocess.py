"""The Colab fine-tune notebook must not need eSpeak NG (Issues #993, #1007).

The notebook clones the training source at a fixed dev commit that contains
PR #1001, where ``piper_train.preprocess`` phonemizes ``ja`` and the single
languages ``en`` / ``zh`` / ``es`` / ``fr`` / ``pt`` / ``sv`` with piper-plus'
own G2P. The pinned public ``zs-v1`` base has no ``sv`` (its
``language_id_map`` is ja/en/zh/es/fr/pt), so ``sv`` stops in the settings cell
like any other unsupported language instead of after upload and
preprocessing. Neither ``espeak-ng`` nor ``piper-phonemize`` is installed.
"""

import ast
import json
import re
import subprocess
from pathlib import Path

import nbformat
import pytest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/finetune.ipynb"
TRAINING_GUIDE = ROOT / "docs/guides/training/training-guide.md"
REMOVED_OPTIONS = ("--phoneme-type", "--tashkeel")
SETTINGS_MARKER = "PRIMARY_LANGUAGE ="
# dev commit after PR #1001 (07a96cb0) whose dev push CI was green; see the
# notebook introduction for why a commit and not a release tag (Issue #1007).
SOURCE_COMMIT = "dd37074e73ec38e473e8595f4f3502b98c86492c"
NATIVE_PREPROCESS_COMMIT = "07a96cb02dcdda1152de34f10f793574f3c2e703"
SUPPORTED_LANGUAGES = ("ja", "en", "zh", "es", "fr", "pt")
LATIN_LANGUAGES = ("en", "es", "fr", "pt")
# --language of the base's multilingual path, in its language_id_map order.
BASE_LANGUAGE_ORDER = "ja-en-zh-es-fr-pt"


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells():
    return [
        "".join(cell["source"])
        for cell in notebook()["cells"]
        if cell["cell_type"] == "code"
    ]


def markdown():
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook()["cells"]
        if cell["cell_type"] == "markdown"
    )


def settings_cell():
    return next(cell for cell in code_cells() if SETTINGS_MARKER in cell)


def source_cell():
    return next(cell for cell in code_cells() if "SOURCE_COMMIT =" in cell)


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


def run_settings(language):
    source = settings_cell()
    assert 'PRIMARY_LANGUAGE = "ja"' in source
    source = source.replace(
        'PRIMARY_LANGUAGE = "ja"', f'PRIMARY_LANGUAGE = "{language}"'
    )
    namespace = {}
    exec(compile(source, "notebook-settings", "exec"), namespace)
    return namespace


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
    assert isinstance(value, ast.Name) and value.id == "PREPROCESS_LANGUAGE"


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_preprocess_language_matches_the_base_id_layout(language):
    """``ja`` goes through the base's 6-language path, the others stay single.

    The ``zs-v1`` base was trained on IDs with a pad between phonemes.
    ``--language ja`` (openjtalk) writes no pad while the aligned config keeps
    the base's ``multilingual`` type, so inference would feed padded IDs to a
    model fine-tuned on unpadded ones. The 6-language path would read
    ``en``/``es``/``fr``/``pt`` Latin text as English, so only ``ja`` uses it.
    """
    namespace = run_settings(language)
    expected = BASE_LANGUAGE_ORDER if language == "ja" else language
    assert namespace["PREPROCESS_LANGUAGE"] == expected
    assert namespace["PRIMARY_LANGUAGE"] == language


def test_base_language_order_is_the_base_language_id_map_order():
    # zs-v1 language_id_map: ja=0, en=1, zh=2, es=3, fr=4, pt=5
    namespace = run_settings("ja")
    assert namespace["PREPROCESS_LANGUAGE"].split("-") == list(
        namespace["SUPPORTED_LANGUAGES"]
    )
    assert tuple(BASE_LANGUAGE_ORDER.split("-")) == SUPPORTED_LANGUAGES


def test_inference_language_stays_the_primary_language():
    cell = next(c for c in code_cells() if "LANGUAGE_KEY =" in c)
    assigned = [
        node.value
        for node in ast.parse(cell).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "LANGUAGE_KEY" for t in node.targets
        )
    ]
    assert len(assigned) == 1
    assert isinstance(assigned[0], ast.Name) and assigned[0].id == "PRIMARY_LANGUAGE"


def test_source_is_pinned_to_the_commit_not_the_v2_0_0_tag_or_a_branch():
    # The introduction may still record what was verified with v2.0.0.
    for cell in code_cells():
        assert "v2.0.0" not in cell
        for line in cell.splitlines():
            if not line.lstrip().startswith("#"):
                assert "git clone" not in line, line
    pinned = [
        node.value.value
        for node in ast.parse(source_cell()).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "SOURCE_COMMIT" for t in node.targets
        )
        and isinstance(node.value, ast.Constant)
    ]
    assert pinned == [SOURCE_COMMIT]


def test_pinned_commit_contains_native_preprocessing():
    """Checked where the history is available (skipped in a shallow clone)."""
    has = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{SOURCE_COMMIT}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if has.returncode != 0:
        pytest.skip("pinned commit is not in this clone's history")
    ancestor = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "merge-base",
            "--is-ancestor",
            NATIVE_PREPROCESS_COMMIT,
            SOURCE_COMMIT,
        ],
        capture_output=True,
        check=False,
    )
    if ancestor.returncode == 128:
        pytest.skip("PR #1001 commit is not in this clone's history")
    assert ancestor.returncode == 0


def test_source_cell_fetches_the_commit_and_checks_head(monkeypatch):
    calls = []
    head = {"value": SOURCE_COMMIT}

    class Done:
        def __init__(self, stdout=""):
            self.stdout = stdout
            self.returncode = 0

    def fake_run(argv, **kwargs):
        calls.append([str(arg) for arg in argv])
        if "rev-parse" in argv:
            return Done(head["value"] + "\n")
        return Done()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("os.chdir", lambda path: calls.append(["chdir", str(path)]))
    source = source_cell()
    exec(compile(source, "notebook-source", "exec"), {})
    fetch = next(call for call in calls if "fetch" in call)
    assert "--depth" in fetch and fetch[fetch.index("--depth") + 1] == "1"
    assert fetch[-1] == SOURCE_COMMIT
    assert any("checkout" in call and "FETCH_HEAD" in call for call in calls)
    assert calls[-1][0] == "chdir"

    calls.clear()
    head["value"] = "0" * 40
    with pytest.raises(RuntimeError, match=SOURCE_COMMIT):
        exec(compile(source, "notebook-source", "exec"), {})
    assert not any(call[0] == "chdir" for call in calls)


def test_introduction_names_the_commit_in_japanese_and_english_notes():
    text = markdown()
    assert text.count(SOURCE_COMMIT) >= 2
    assert "#1001" in text


def test_default_language_is_japanese():
    namespace = {}
    exec(compile(settings_cell(), "notebook-settings", "exec"), namespace)
    assert namespace["PRIMARY_LANGUAGE"] == "ja"


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_supported_language_passes_settings(language):
    assert run_settings(language)["PRIMARY_LANGUAGE"] == language


@pytest.mark.parametrize(
    "language", ["ko", "sv", "pt-PT", "pt-BR", "de", "ja-en", "", "JA"]
)
def test_unsupported_language_stops_before_upload(language):
    with pytest.raises(ValueError, match=r"PRIMARY_LANGUAGE=.*'ja'"):
        run_settings(language)


def test_align_helper_comes_from_the_pinned_source_not_the_hf_bundle():
    cells = code_cells()
    assert not any("examples/prepare_single_speaker_finetune.py" in c for c in cells)
    helper = next(c for c in cells if "ALIGN_HELPER =" in c)
    assert re.search(
        r'ALIGN_HELPER = [^\n]*"[^"\n]*scripts/prepare_single_speaker_finetune\.py"',
        helper,
    )
    assert (ROOT / "scripts/prepare_single_speaker_finetune.py").is_file()


def test_latin_script_inference_needs_the_language():
    text = markdown()
    assert "#1006" in text
    assert "--language" in text
    guide = TRAINING_GUIDE.read_text(encoding="utf-8")
    assert "notebooks/finetune.ipynb" in guide
    section = guide[guide.index("notebooks/finetune.ipynb") :][:3000]
    assert "--language" in section
    for language in LATIN_LANGUAGES:
        assert f"`{language}`" in section


def test_inference_cell_passes_the_language():
    cell = next(c for c in code_cells() if "piper_train.infer_onnx" in c)
    assert "--language {LANGUAGE_KEY}" in cell
