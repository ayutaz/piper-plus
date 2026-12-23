"""scripts/check_feature_matrix.py: every feature has a true cell for every runtime.

Each test builds a toy repository (two runtimes, one CLI, one language table,
one env read) and breaks one thing; the gate must name it. The last test runs
the gate on the real repository.
"""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_feature_matrix.py"


@pytest.fixture(scope="module")
def gate():
    spec = importlib.util.spec_from_file_location("check_feature_matrix", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_feature_matrix"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("check_feature_matrix", None)


RUNTIMES = '''"""cross-runtime helper."""

RUNTIME_PATHS: list[tuple[str, str]] = [
    ("Toy core", "src/toy/"),
    ("Toy cli", "src/toycli/"),
]
'''

CORE = 'import os\n\n\ndef speed():\n    return os.environ.get("PIPER_PLUS_SPEED", "1")\n'
CLI = (
    "import argparse\n\n"
    "parser = argparse.ArgumentParser()\n"
    'parser.add_argument("--speed")\n'
)
LANGS = '_TABLE = [("ja", ".japanese", "JapanesePhonemizer")]\n'
TEST = (
    'FIXTURE = "speed_cases.json"\n\n\n'
    "def test_speed():\n"
    "    assert speed()\n"
)
CLI_TEST = 'def test_flag():\n    run(["--speed", "2"])\n'
JA_TEST = "def test_ja():\n    assert phonemize_ja('a')\n"


def matrix(
    *,
    max_gaps: int = 0,
    speed_cli: str = 'status = "implemented"\nvia = "Toy core"\nfiles = ["src/toycli/cli.py"]\ntests = ["src/toycli/test_cli.py"]\nrefs = ["--speed"]',
    ja_cli: str = 'status = "n/a"\nreason = "the CLI has no G2P entry"',
    speed_refs: str = '["speed"]',
    extra: str = "",
    env: str = '["PIPER_PLUS_SPEED"]',
    cli_flags: str = '["speed"]',
    language: str = '"ja"',
    exempt: str = "",
) -> str:
    return textwrap.dedent(
        """\
        schema_version = 1
        max_gaps = {max_gaps}

        [inventory]
        [inventory.env_exempt]
        {exempt}

        [[inventory.cli]]
        runtime = "Toy cli"
        path = "src/toycli/cli.py"

        [[inventory.languages]]
        path = "src/toy/langs.py"
        name = "_TABLE"

        [[feature]]
        key = "speed"
        label = "Speed"
        env = {env}
        cli_flags = {cli_flags}

        [feature.cells."Toy core"]
        status = "implemented"
        files = ["src/toy/core.py"]
        tests = ["src/toy/test_core.py"]
        refs = {speed_refs}

        [feature.cells."Toy cli"]
        {speed_cli}

        [[feature]]
        key = "lang_ja"
        label = "Japanese"
        language = {language}

        [feature.cells."Toy core"]
        status = "implemented"
        files = ["src/toy/langs.py"]
        tests = ["src/toy/test_ja.py"]
        refs = ["phonemize_ja"]

        [feature.cells."Toy cli"]
        {ja_cli}
        {extra}
        """
    ).format(
        max_gaps=max_gaps,
        speed_cli=speed_cli,
        ja_cli=ja_cli,
        speed_refs=speed_refs,
        extra=extra,
        env=env,
        cli_flags=cli_flags,
        language=language,
        exempt=exempt,
    )


def make_repo(root: Path, ledger: str | None = None, **files: str) -> Path:
    contents = {
        "scripts/cross_runtime_check.py": RUNTIMES,
        "src/toy/core.py": CORE,
        "src/toy/langs.py": LANGS,
        "src/toy/test_core.py": TEST,
        "src/toy/test_ja.py": JA_TEST,
        "src/toycli/cli.py": CLI,
        "src/toycli/test_cli.py": CLI_TEST,
        "docs/spec/feature-matrix.toml": ledger if ledger is not None else matrix(),
    }
    contents.update({k.replace("__", "/").replace("_DOT_", "."): v for k, v in files.items()})
    for rel, text in contents.items():
        if text is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def errors_of(gate, root: Path) -> list[str]:
    gate.parse_source.cache_clear()
    return gate.check(root)


def test_toy_repo_passes(gate, tmp_path):
    assert errors_of(gate, make_repo(tmp_path)) == []


def test_missing_cell_fails(gate, tmp_path):
    ledger = matrix().replace(
        '[feature.cells."Toy cli"]\nstatus = "n/a"\nreason = "the CLI has no G2P entry"\n', ""
    )
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("lang_ja has no cell for runtime 'Toy cli'" in e for e in errors), errors


def test_runtime_list_comes_from_runtime_paths(gate, tmp_path):
    runtimes = RUNTIMES.replace(
        '    ("Toy cli", "src/toycli/"),\n',
        '    ("Toy cli", "src/toycli/"),\n    ("Toy new", "src/toynew/"),\n',
    )
    errors = errors_of(gate, make_repo(tmp_path, scripts__cross_runtime_check_DOT_py=runtimes))
    assert sum("no cell for runtime 'Toy new'" in e for e in errors) == 2, errors


def test_cell_for_an_unknown_runtime_fails(gate, tmp_path):
    extra = '[feature.cells."Toy ghost"]\nstatus = "n/a"\nreason = "x"\n'
    errors = errors_of(gate, make_repo(tmp_path, matrix(extra=extra)))
    assert any("'Toy ghost', which is not a runtime" in e for e in errors), errors


def test_blank_reason_fails(gate, tmp_path):
    ledger = matrix(ja_cli='status = "n/a"\nreason = " "')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("lang_ja / Toy cli: a n/a cell needs a reason" in e for e in errors), errors


def test_unknown_status_fails(gate, tmp_path):
    ledger = matrix(ja_cli='status = "partial"\nreason = "x"')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("status 'partial'" in e for e in errors), errors


def test_missing_implementation_file_fails(gate, tmp_path):
    ledger = matrix().replace('files = ["src/toy/core.py"]', 'files = ["src/toy/gone.py"]')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("file src/toy/gone.py does not exist" in e for e in errors), errors


def test_missing_test_file_fails(gate, tmp_path):
    ledger = matrix().replace('tests = ["src/toy/test_core.py"]', 'tests = ["src/toy/test_gone.py"]')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("test src/toy/test_gone.py does not exist" in e for e in errors), errors


def test_implemented_without_tests_fails(gate, tmp_path):
    ledger = matrix(speed_cli='status = "implemented"\nfiles = ["src/toycli/cli.py"]')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("speed / Toy cli: an implemented cell names its tests" in e for e in errors), errors


def test_ref_only_in_a_comment_fails(gate, tmp_path):
    commented = "def test_speed():\n    # speed() is checked elsewhere\n    assert True\n"
    errors = errors_of(gate, make_repo(tmp_path, src__toy__test_core_DOT_py=commented))
    assert any("test_core.py references none of refs" in e for e in errors), errors


def test_fixture_ref_needs_a_path_literal(gate, tmp_path):
    ledger = matrix(speed_refs='["speed_cases.json"]')
    assert errors_of(gate, make_repo(tmp_path, ledger)) == []
    in_message = 'def test_speed():\n    assert x, "see speed_cases.json"\n'
    errors = errors_of(
        gate, make_repo(tmp_path, ledger, src__toy__test_core_DOT_py=in_message)
    )
    assert any("test_core.py references none of refs" in e for e in errors), errors


def test_file_without_a_test_declaration_fails(gate, tmp_path):
    helper = "def helper():\n    return speed()\n"
    errors = errors_of(gate, make_repo(tmp_path, src__toy__test_core_DOT_py=helper))
    assert any("test_core.py declares no test in code" in e for e in errors), errors


def test_via_must_reach_an_implemented_cell(gate, tmp_path):
    ledger = matrix(
        speed_cli='status = "implemented"\nvia = "Toy core"\nfiles = ["src/toycli/cli.py"]',
        ja_cli='status = "implemented"\nvia = "Toy core"\nfiles = ["src/toycli/cli.py"]',
    )
    assert errors_of(gate, make_repo(tmp_path, ledger)) == []
    broken = ledger.replace(
        '[feature.cells."Toy core"]\nstatus = "implemented"\nfiles = ["src/toy/langs.py"]\n'
        'tests = ["src/toy/test_ja.py"]\nrefs = ["phonemize_ja"]',
        '[feature.cells."Toy core"]\nstatus = "gap"\nreason = "no ja"',
    )
    errors = errors_of(gate, make_repo(tmp_path, broken.replace("max_gaps = 0", "max_gaps = 1")))
    assert any("lang_ja / Toy cli: via 'Toy core' is not an implemented cell" in e for e in errors), errors


def test_more_gaps_than_max_gaps_fails(gate, tmp_path):
    ledger = matrix(ja_cli='status = "gap"\nreason = "no G2P in the CLI"')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("1 gaps (gap cells + env_missing entries), max_gaps is 0" in e for e in errors), errors
    assert errors_of(gate, make_repo(tmp_path, ledger.replace("max_gaps = 0", "max_gaps = 1"))) == []


def test_fewer_gaps_than_max_gaps_asks_to_lower_it(gate, tmp_path):
    errors = errors_of(gate, make_repo(tmp_path, matrix(max_gaps=2)))
    assert any("lower max_gaps to 0" in e for e in errors), errors


def test_empty_ledger_fails(gate, tmp_path):
    errors = errors_of(gate, make_repo(tmp_path, "schema_version = 1\nmax_gaps = 0\n"))
    assert any("no [[feature]]" in e for e in errors), errors


def test_env_read_by_code_but_not_in_the_ledger_fails(gate, tmp_path):
    core = CORE + '\n\ndef quiet():\n    return os.getenv("PIPER_PLUS_QUIET")\n'
    errors = errors_of(gate, make_repo(tmp_path, src__toy__core_DOT_py=core))
    assert any("env PIPER_PLUS_QUIET is read by runtime code" in e for e in errors), errors


def test_env_named_in_a_comment_or_a_message_is_not_a_read(gate, tmp_path):
    core = CORE + '\n# PIPER_PLUS_QUIET is not read here\nMSG = "set PIPER_PLUS_QUIET to 1"\n'
    assert errors_of(gate, make_repo(tmp_path, src__toy__core_DOT_py=core)) == []


def test_env_read_in_a_test_is_not_inventory(gate, tmp_path):
    test = TEST + '\n\ndef test_env():\n    assert os.environ["PIPER_PLUS_ONLY_IN_TESTS"]\n'
    assert errors_of(gate, make_repo(tmp_path, src__toy__test_core_DOT_py=test)) == []


def test_exempt_env_needs_a_reason_and_must_be_read(gate, tmp_path):
    core = CORE + '\n\ndef child():\n    os.environ["PIPER_PLUS_CHILD"] = "x"\n'
    ledger = matrix(exempt='PIPER_PLUS_CHILD = "handed to a child process"')
    assert errors_of(gate, make_repo(tmp_path, ledger, src__toy__core_DOT_py=core)) == []
    errors = errors_of(gate, make_repo(tmp_path, ledger, src__toy__core_DOT_py=CORE))
    assert any("env_exempt] PIPER_PLUS_CHILD is read by no runtime code" in e for e in errors), errors


def test_runtime_reading_an_env_needs_an_implemented_cell(gate, tmp_path):
    cli = CLI + 'import os\nos.environ.get("PIPER_PLUS_SPEED")\n'
    ledger = matrix(speed_cli='status = "gap"\nreason = "the CLI ignores it"', max_gaps=1)
    errors = errors_of(gate, make_repo(tmp_path, ledger, src__toycli__cli_DOT_py=cli))
    assert any("(Toy cli) reads PIPER_PLUS_SPEED" in e for e in errors), errors


def test_implemented_cell_that_does_not_read_the_env_fails(gate, tmp_path):
    # The CLI implements the feature itself (no via) and does not read the env.
    cli_impl = (
        'status = "implemented"\nfiles = ["src/toycli/cli.py"]\n'
        'tests = ["src/toycli/test_cli.py"]\nrefs = ["--speed"]'
    )
    errors = errors_of(gate, make_repo(tmp_path, matrix(speed_cli=cli_impl)))
    assert any("speed / Toy cli does not read PIPER_PLUS_SPEED" in e for e in errors), errors


def test_env_missing_is_required_when_the_cell_does_not_read_the_env(gate, tmp_path):
    core_impl = matrix().replace(
        'refs = ["speed"]',
        'refs = ["speed"]\n[feature.cells."Toy core".env_missing]',
    )
    # The core reads it: an env_missing entry for it is stale.
    stale = core_impl.replace(
        '[feature.cells."Toy core".env_missing]',
        '[feature.cells."Toy core".env_missing]\nPIPER_PLUS_SPEED = "does not read it"',
    ).replace("max_gaps = 0", "max_gaps = 1")
    errors = errors_of(gate, make_repo(tmp_path, stale))
    assert any("lists PIPER_PLUS_SPEED in env_missing but reads it" in e for e in errors), errors
    # The core stops reading it: the cell must say so.
    no_read = "def speed():\n    return 1\n"
    cli = CLI + 'import os\nos.environ.get("PIPER_PLUS_SPEED")\n'
    errors = errors_of(
        gate,
        make_repo(tmp_path, matrix(), src__toy__core_DOT_py=no_read, src__toycli__cli_DOT_py=cli),
    )
    assert any("speed / Toy core does not read PIPER_PLUS_SPEED" in e for e in errors), errors
    # ... and env_missing with a reason counts as a gap.
    named = stale
    errors = errors_of(
        gate,
        make_repo(tmp_path, named, src__toy__core_DOT_py=no_read, src__toycli__cli_DOT_py=cli),
    )
    assert errors == [], errors
    errors = errors_of(
        gate,
        make_repo(
            tmp_path,
            named.replace("max_gaps = 1", "max_gaps = 0"),
            src__toy__core_DOT_py=no_read,
            src__toycli__cli_DOT_py=cli,
        ),
    )
    assert any("1 gaps (gap cells + env_missing entries), max_gaps is 0" in e for e in errors), errors


def test_env_elsewhere_names_a_file_that_reads_it(gate, tmp_path):
    no_read = "def speed():\n    return 1\n"
    cli = CLI + 'import os\nos.environ.get("PIPER_PLUS_SPEED")\n'
    ledger = matrix().replace(
        'refs = ["speed"]',
        'refs = ["speed"]\n[feature.cells."Toy core".env_elsewhere]\nPIPER_PLUS_SPEED = "src/toycli/cli.py"',
    )
    files = {"src__toy__core_DOT_py": no_read, "src__toycli__cli_DOT_py": cli}
    assert errors_of(gate, make_repo(tmp_path, ledger, **files)) == []
    wrong = ledger.replace('PIPER_PLUS_SPEED = "src/toycli/cli.py"', 'PIPER_PLUS_SPEED = "src/toy/langs.py"')
    errors = errors_of(gate, make_repo(tmp_path, wrong, **files))
    assert any("names src/toy/langs.py, whose code does not read PIPER_PLUS_SPEED" in e for e in errors), errors


def test_stale_env_fails(gate, tmp_path):
    ledger = matrix(env='["PIPER_PLUS_SPEED", "PIPER_PLUS_GONE"]')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("env PIPER_PLUS_GONE of speed is read by no runtime code" in e for e in errors), errors


def test_no_env_read_anywhere_fails(gate, tmp_path):
    ledger = matrix(env="[]")
    errors = errors_of(gate, make_repo(tmp_path, ledger, src__toy__core_DOT_py="def speed():\n    return 1\n"))
    assert any("no PIPER_PLUS_* env variable found" in e for e in errors), errors


def test_cli_flag_not_in_the_ledger_fails(gate, tmp_path):
    cli = CLI + 'parser.add_argument("--pitch")\n'
    errors = errors_of(gate, make_repo(tmp_path, src__toycli__cli_DOT_py=cli))
    assert any("--pitch is declared by Toy cli but no feature lists it" in e for e in errors), errors


def test_declared_flag_with_an_na_cell_fails(gate, tmp_path):
    ledger = matrix(speed_cli='status = "n/a"\nreason = "no CLI"')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("Toy cli CLI declares --speed" in e for e in errors), errors


def test_no_cli_flag_found_fails(gate, tmp_path):
    ledger = matrix(cli_flags="[]")
    errors = errors_of(gate, make_repo(tmp_path, ledger, src__toycli__cli_DOT_py="import argparse\n"))
    assert any("no CLI flag found" in e for e in errors), errors


def test_language_without_a_feature_fails(gate, tmp_path):
    langs = '_TABLE = [("ja", ".japanese", "J"), ("ko", ".korean", "K")]\n'
    errors = errors_of(gate, make_repo(tmp_path, src__toy__langs_DOT_py=langs))
    assert any("language code 'ko' is dispatched on" in e for e in errors), errors


def test_stale_language_feature_fails(gate, tmp_path):
    ledger = matrix(language='"xx"')
    errors = errors_of(gate, make_repo(tmp_path, ledger))
    assert any("language 'xx', which no dispatch table has" in e for e in errors), errors
    assert any("language code 'ja' is dispatched on" in e for e in errors), errors


def test_real_ledger_holds(gate):
    assert errors_of(gate, REPO_ROOT) == []


def test_real_ledger_covers_the_cross_runtime_features(gate):
    import tomllib

    ledger = tomllib.loads((REPO_ROOT / gate.MATRIX).read_text(encoding="utf-8"))
    keys = {f["key"] for f in ledger["feature"]}
    assert {
        "inline_phonemes",
        "raw_phonemes",
        "text_splitter",
        "streaming",
        "ssml",
        "phoneme_timing",
        "cli_language",
        "input_sanitize",
        "short_text",
        "ort_session",
        "voice_cloning",
        "custom_dict",
        "model_resolution",
    } <= keys
