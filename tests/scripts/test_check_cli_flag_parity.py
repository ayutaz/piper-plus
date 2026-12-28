"""Regression tests for structured CLI argument fixtures."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_cli_flag_parity.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_cli_flag_parity", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phoneme_silence_fixture_consumers_are_real_sources():
    gate = _load()
    contract = gate._load_contract()
    entry = next(flag for flag in contract["flags"] if flag["flag"] == "phoneme-silence")
    runtimes = {
        runtime["key"]: (runtime["label"], ROOT / runtime["path"])
        for runtime in contract["runtimes"]
    }

    assert gate._fixture_failures(entry, runtimes) == []


def test_missing_fixture_consumer_fails_closed():
    gate = _load()
    contract = gate._load_contract()
    entry = copy.deepcopy(next(flag for flag in contract["flags"] if flag["flag"] == "phoneme-silence"))
    runtimes = {
        runtime["key"]: (runtime["label"], ROOT / runtime["path"])
        for runtime in contract["runtimes"]
    }
    entry["fixture_test_paths"] = ["tests/scripts/missing_cli_test.py"]

    failures = gate._fixture_failures(entry, runtimes)
    assert any("fixture consumer test missing" in failure for failure in failures)


def test_stale_help_syntax_fails_closed(tmp_path):
    gate = _load()
    help_file = tmp_path / "csharp.txt"
    help_file.write_text("--phoneme-silence <phoneme> <seconds>\n", encoding="utf-8")
    entry = {
        "help_files": {"csharp": str(help_file)},
        "help_tokens": {"csharp": ["--phoneme-silence", "<phoneme>:<seconds>"]},
    }

    failures = gate._help_failures(entry)
    assert any("<phoneme>:<seconds>" in failure for failure in failures)


def _sentence_silence_entry(gate):
    contract = gate._load_contract()
    return copy.deepcopy(
        next(flag for flag in contract["flags"] if flag["flag"] == "sentence-silence")
    )


_COMMON = ["python_runtime", "rust", "go", "csharp", "cpp"]


def test_sentence_silence_defaults_match_contract():
    """Issue #1074: every runtime's default equals the contract default."""
    gate = _load()
    entry = _sentence_silence_entry(gate)

    assert entry["default"] == 0.2
    assert gate._default_failures(entry, _COMMON) == []


def test_default_mismatch_fails_closed(tmp_path):
    gate = _load()
    source = tmp_path / "const.py"
    source.write_text("DEFAULT_SENTENCE_SILENCE = 0.0\n", encoding="utf-8")
    entry = {
        "flag": "sentence-silence",
        "default": 0.2,
        "default_pins": [
            {
                "runtime": "python_runtime",
                "path": str(source),
                "pattern": r"^DEFAULT_SENTENCE_SILENCE\s*=\s*([0-9.]+)",
            }
        ],
    }

    failures = gate._default_failures(entry, ["python_runtime"])
    assert any("default is 0.0" in failure for failure in failures)


def test_default_pin_without_match_fails_closed(tmp_path):
    gate = _load()
    source = tmp_path / "const.py"
    source.write_text("SOMETHING_ELSE = 0.2\n", encoding="utf-8")
    entry = {
        "flag": "sentence-silence",
        "default": 0.2,
        "default_pins": [
            {
                "runtime": "python_runtime",
                "path": str(source),
                "pattern": r"^DEFAULT_SENTENCE_SILENCE\s*=\s*([0-9.]+)",
            }
        ],
    }

    failures = gate._default_failures(entry, ["python_runtime"])
    assert any("default pin not found" in failure for failure in failures)


def test_runtime_without_default_pin_fails_closed():
    gate = _load()
    entry = _sentence_silence_entry(gate)
    entry["default_pins"] = [pin for pin in entry["default_pins"] if pin["runtime"] != "go"]

    failures = gate._default_failures(entry, _COMMON)
    assert any("no default pin for runtime 'go'" in failure for failure in failures)


# ---------------------------------------------------------------------------
# Declaration-shape matching (Issues #1090 / #1019)
# ---------------------------------------------------------------------------
# contains_flag() used to be a substring search for the base name or its
# snake_case twin, so a comment, an unrelated identifier, or a snake_case-only
# declaration all counted as the hyphen-form flag being present.


# One declaration of ``--sentence-silence`` per runtime, in that runtime's idiom.
_HYPHEN_DECLARATIONS = {
    "argparse.py": (
        'parser.add_argument(\n'
        '    # seconds between sentences\n'
        '    "--sentence-silence",\n'
        '    "--sentence_silence",\n'
        '    type=float,\n'
        ')\n'
    ),
    "clap_implicit.rs": (
        "struct Cli {\n"
        "    /// Seconds between sentences\n"
        "    #[arg(long, default_value_t = 0.2)]\n"
        "    sentence_silence: f32,\n"
        "}\n"
    ),
    "clap_explicit.rs": (
        "struct Cli {\n"
        '    #[arg(long = "sentence-silence")]\n'
        "    pause: f32,\n"
        "}\n"
    ),
    "clap_alias.rs": (
        "struct Cli {\n"
        '    #[arg(long, visible_alias = "sentence-silence")]\n'
        "    pause: f32,\n"
        "}\n"
    ),
    "clap_multiline.rs": (
        "pub struct Cli {\n"
        "    #[arg(\n"
        "        long,\n"
        "        default_value_t = 0.2\n"
        "    )]\n"
        "    pub sentence_silence: f32,\n"
        "}\n"
    ),
    "flag.go": 'f.Float64Var(&sentenceSilence, "sentence-silence", 0.2, "silence")\n',
    "flag_p.go": 'pf.StringVarP(&s, "sentence-silence", "S", "", "silence")\n',
    "flag_plain.go": 'v := flag.Float64("sentence-silence", 0.2, "silence")\n',
    "system_commandline.cs": (
        'var o = new Option<float>("--sentence_silence", "--sentence-silence")\n'
    ),
    "system_commandline_alias.cs": (
        'var o = new Option<float>("--pause");\no.Aliases.Add("--sentence-silence");\n'
    ),
    "manual.cs": 'switch (arg) {\n    case "--sentence-silence":\n        break;\n}\n',
    "manual.cpp": (
        'if (arg == "--sentence_silence" ||\n'
        '    arg == "--sentence-silence") {\n}\n'
    ),
    "manual_reversed.cpp": 'if ("--sentence-silence" == arg) {\n}\n',
    "manual_strcmp.cpp": 'if (strcmp(argv[i], "--sentence-silence") == 0) {\n}\n',
    "bin.js": "switch (flag) {\n  case '--sentence-silence':\n    break;\n}\n",
    "bin_eq.js": 'if (flag === "--sentence-silence") {}\n',
}

# The same flag declared only as ``--sentence_silence``.
_SNAKE_ONLY_DECLARATIONS = {
    "argparse.py": 'parser.add_argument("--sentence_silence", type=float)\n',
    "clap.rs": (
        "struct Cli {\n"
        '    #[arg(long = "sentence_silence")]\n'
        "    sentence_silence: f32,\n"
        "}\n"
    ),
    "flag.go": 'f.Float64Var(&s, "sentence_silence", 0.2, "silence")\n',
    "system_commandline.cs": 'var o = new Option<float>("--sentence_silence")\n',
    "manual.cpp": 'if (arg == "--sentence_silence") {\n}\n',
    "bin.js": "switch (flag) {\n  case '--sentence_silence':\n    break;\n}\n",
}

# Sources that mention the flag only outside a declaration.
_NOT_DECLARED = {
    "comment.rs": (
        "// TODO: add sentence_silence later\n"
        "struct Cli {\n"
        "    /// Pass --sentence-silence to pad sentences\n"
        "    #[arg(long)]\n"
        "    pause: f32,\n"
        "}\n"
        "fn f(sentence_silence: f32) {}\n"
    ),
    "help.cpp": (
        'std::cerr << "--sentence-silence SECONDS" << std::endl;\n'
        'const char *kKnown[] = {"--sentence-silence"};\n'
        "float sentence_silence = 0.2f;\n"
    ),
    "usage.py": (
        '# parser.add_argument("--sentence-silence")\n'
        'HELP = "use --sentence-silence"\n'
        "sentence_silence = 0.2\n"
    ),
    "log.go": 'logger.Info("sentence-silence", "value", s)\n',
    "message.cs": 'LogError("--sentence-silence must be >= 0");\n',
    "help.js": "const HELP = `  --sentence-silence <s>`;\n",
}


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", sorted(_HYPHEN_DECLARATIONS))
def test_hyphen_declaration_is_found(tmp_path, name):
    gate = _load()
    path = _write(tmp_path, name, _HYPHEN_DECLARATIONS[name])

    assert gate.flag_status(path, "sentence-silence") == "ok"
    assert gate.contains_flag(path, "sentence-silence")


@pytest.mark.parametrize("name", sorted(_SNAKE_ONLY_DECLARATIONS))
def test_snake_case_only_declaration_is_reported(tmp_path, name):
    gate = _load()
    path = _write(tmp_path, name, _SNAKE_ONLY_DECLARATIONS[name])

    assert gate.flag_status(path, "sentence-silence") == "snake_only"
    assert not gate.contains_flag(path, "sentence-silence")


@pytest.mark.parametrize("name", sorted(_NOT_DECLARED))
def test_mention_outside_a_declaration_is_not_a_flag(tmp_path, name):
    gate = _load()
    path = _write(tmp_path, name, _NOT_DECLARED[name])

    assert gate.flag_status(path, "sentence-silence") == "missing"
    assert not gate.contains_flag(path, "sentence-silence")


def test_generic_flag_name_needs_a_declaration(tmp_path):
    """Issue #1019: ``language`` appears everywhere, so a substring match never failed."""
    gate = _load()
    source = _write(
        tmp_path,
        "main.cpp",
        'std::string language = "ja";\n'
        'auto it = config.language_id_map.find(language);\n'
        'if (arg == "--lang") {\n}\n',
    )

    assert gate.flag_status(source, "language") == "missing"


def test_unknown_source_kind_fails_closed(tmp_path):
    gate = _load()
    source = _write(tmp_path, "flags.txt", "--sentence-silence\n")

    with pytest.raises(ValueError, match="no declaration pattern"):
        gate.declared_flags(source)


def _runtime_path(key):
    gate = _load()
    contract = gate._load_contract()
    rel = next(r["path"] for r in contract["runtimes"] if r["key"] == key)
    return ROOT / rel


# Flags each current CLI declares, read from the sources (Issue #1090 survey).
_CURRENT_DECLARATIONS = {
    "python_runtime": {
        "sentence-silence", "language", "speaker-embedding", "json-input",
        "output-raw", "list-models", "output-file", "output-dir",
        "custom-dict", "output-timing", "timing-format", "no-warmup",
    },
    "python_train": {
        "language", "reference-audio", "speaker-embedding",
        "speaker-encoder-model", "list-models",
    },
    "rust": {
        "sentence-silence", "phoneme-silence", "language", "reference-audio",
        "speaker-embedding", "speaker-encoder-model", "custom-dict",
        "output-raw", "list-models", "timing", "stream", "output-timing",
        "timing-format", "json-input", "no-warmup",
    },
    "go": {
        "sentence-silence", "phoneme-silence", "language", "reference-audio",
        "speaker-embedding", "speaker-encoder-model", "custom-dict",
        "output-raw", "list-models", "output-timing", "timing-format",
        "json-input", "streaming",
    },
    "csharp": {
        "sentence-silence", "phoneme-silence", "language", "reference-audio",
        "speaker-embedding", "speaker-encoder-model", "custom-dict",
        "output-raw", "list-models", "output-timing", "timing-format",
        "json-input", "raw-phonemes", "streaming",
    },
    "cpp": {
        "sentence-silence", "phoneme-silence", "language", "reference-audio",
        "speaker-embedding", "speaker-encoder-model", "custom-dict",
        "output-raw", "list-models", "output-timing", "timing-format",
        "json-input", "raw-phonemes", "streaming",
    },
}


@pytest.mark.parametrize("key", sorted(_CURRENT_DECLARATIONS))
def test_current_runtime_declarations_are_found(key):
    gate = _load()
    declared = gate.declared_flags(_runtime_path(key))

    missing = _CURRENT_DECLARATIONS[key] - declared
    assert not missing, f"{key} declarations not recognised: {sorted(missing)}"


def test_npm_bin_declarations_are_found():
    gate = _load()
    declared = gate.declared_flags(ROOT / "src/wasm/openjtalk-web/bin/piper-cli.js")

    assert {"model", "config", "json-input", "output-file", "noise-scale"} <= declared


def test_rust_declares_the_contract_timing_flags_and_keeps_timing():
    """Issue #1084: Rust takes ``--output-timing`` / ``--timing-format`` and
    keeps ``--timing`` as a deprecated alias."""
    gate = _load()
    rust = _runtime_path("rust")

    for flag in ("output-timing", "timing-format", "json-input", "timing"):
        assert gate.flag_status(rust, flag) == "ok", flag


def test_python_runtime_declares_the_issue_1084_flags():
    gate = _load()
    python = _runtime_path("python_runtime")

    for flag in ("output-timing", "timing-format", "custom-dict", "no-warmup"):
        assert gate.flag_status(python, flag) == "ok", flag


def test_csharp_snake_only_flags_are_detected():
    gate = _load()
    csharp = _runtime_path("csharp")

    assert gate.flag_status(csharp, "espeak-data") == "snake_only"


# How each runtime's real CLI source loses its ``--language`` declaration.
# Each pattern matches the declaration only; the rest of the source, full of
# ``language`` identifiers, stays as it is (Issue #1019).
_DROP_LANGUAGE_DECLARATION = {
    "python_runtime": (r"([\"'])--language\1", r"\1--removed-flag\1"),
    "rust": (r"(?m)^(\s*(?:pub\s+)?)language(\s*:\s*Option<)", r"\1removed_flag\2"),
    "go": (r"(\.StringVar\(\s*&\w+\s*,\s*)\"language\"", r'\1"removed-flag"'),
    "csharp": (r"\"--language\"", '"--removed-flag"'),
    "cpp": (r"\"--language\"", '"--removed-flag"'),
}


def test_language_drop_table_covers_the_common_group():
    gate = _load()
    common = set(gate._load_contract()["groups"]["common"])

    assert set(_DROP_LANGUAGE_DECLARATION) == common


@pytest.mark.parametrize("key", sorted(_DROP_LANGUAGE_DECLARATION))
def test_removing_the_language_declaration_fails_the_gate(tmp_path, key):
    """Issue #1019: each real CLI fails the gate once ``--language`` is not declared.

    The mutated source still names ``language`` many times, so a substring
    check would keep passing; only the declaration match catches it.
    """
    import re

    gate = _load()
    source = _runtime_path(key)
    text = source.read_text(encoding="utf-8")
    pattern, replacement = _DROP_LANGUAGE_DECLARATION[key]
    mutated, count = re.subn(pattern, replacement, text)
    assert count >= 1, f"{key}: the --language declaration pattern no longer matches"
    assert "language" in mutated

    copy_path = tmp_path / source.name
    copy_path.write_text(mutated, encoding="utf-8")

    assert gate.flag_status(source, "language") == "ok"
    assert gate.flag_status(copy_path, "language") == "missing"


def test_contract_flags_pass_on_current_sources(capsys):
    gate = _load()

    assert gate.main([]) == 0, capsys.readouterr().err


def test_main_reports_snake_case_only_runtime(tmp_path, monkeypatch, capsys):
    gate = _load()
    source = _write(tmp_path, "main.cpp", 'if (arg == "--sentence_silence") {\n}\n')
    contract = tmp_path / "cli-flag-contract.toml"
    contract.write_text(
        "[[runtimes]]\n"
        'key = "cpp"\n'
        'label = "C++"\n'
        f"path = {str(source)!r}\n"
        "[groups]\n"
        'only = ["cpp"]\n'
        "[[flags]]\n"
        'flag = "sentence-silence"\n'
        'runtimes = "only"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(gate, "CONTRACT", contract)

    assert gate.main([]) == 1
    err = capsys.readouterr().err
    assert "--sentence_silence" in err
    assert "snake_case" in err


# ---------------------------------------------------------------------------
# Flags whose names drift between runtimes, and the skip allowlist (Issue #1090)
# ---------------------------------------------------------------------------

_ISSUE_1090_FLAGS = {
    "output-timing",
    "timing-format",
    "json-input",
    "raw-phonemes",
    "custom-dict",
    "output-raw",
    "list-models",
    "download-model",
    "model-dir",
    "no-warmup",
}


def _skips_by_pair(contract):
    return {(s["runtime"], s["flag"]): s for s in contract.get("skips", [])}


def test_contract_lists_the_issue_1090_flags():
    contract = _load()._load_contract()

    listed = {entry["flag"] for entry in contract["flags"]}
    assert _ISSUE_1090_FLAGS <= listed, sorted(_ISSUE_1090_FLAGS - listed)


def test_no_warmup_is_required_outside_the_documented_gaps():
    contract = _load()._load_contract()
    entry = next(e for e in contract["flags"] if e["flag"] == "no-warmup")

    assert entry["runtimes"] == "common"
    skipped = {runtime for runtime, flag in _skips_by_pair(contract) if flag == "no-warmup"}
    # Go runs the ORT warmup and declares --no-warmup (Issue #1081), so every
    # runtime CLI must carry the flag.
    assert skipped == set()


def test_issue_1084_skips_are_gone():
    """Rust and the Python runtime now declare these flags (Issue #1084)."""
    skips = _skips_by_pair(_load()._load_contract())

    for pair in [
        ("rust", "output-timing"),
        ("rust", "timing-format"),
        ("rust", "json-input"),
        ("python_runtime", "output-timing"),
        ("python_runtime", "timing-format"),
        ("python_runtime", "custom-dict"),
        ("python_runtime", "no-warmup"),
    ]:
        assert pair not in skips, pair


def test_renamed_flags_record_the_spelling_the_runtime_uses():
    skips = _skips_by_pair(_load()._load_contract())

    assert skips[("python_runtime", "model-dir")]["alternatives"] == [
        "data-dir",
        "download-dir",
    ]


def test_csharp_snake_case_only_flags_are_allowlisted():
    skips = _skips_by_pair(_load()._load_contract())

    for flag in ("espeak-data", "tashkeel-model"):
        assert skips[("csharp", flag)]["reason"]


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return repr(str(value)).replace("'", '"') if isinstance(value, str) else repr(value)


def _run_contract(tmp_path, monkeypatch, *, source_name, source, flags, skips=()):
    """Run main() on a one-runtime contract and return its exit code."""
    gate = _load()
    path = _write(tmp_path, source_name, source)
    lines = [
        "[[runtimes]]",
        'key = "only"',
        'label = "Only CLI"',
        f"path = {_toml_value(str(path))}",
        "[groups]",
        'only = ["only"]',
    ]
    for flag in flags:
        lines += ["[[flags]]", f"flag = {_toml_value(flag)}", 'runtimes = "only"']
    for skip in skips:
        lines.append("[[skips]]")
        lines += [f"{key} = {_toml_value(value)}" for key, value in skip.items()]
    contract = tmp_path / "cli-flag-contract.toml"
    contract.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(gate, "CONTRACT", contract)
    return gate.main([])


_CS_LEGACY = (
    'var model = new Option<string>("--model");\n'
    'var espeak = new Option<string>("--espeak_data");\n'
)


def test_unlisted_snake_case_only_declaration_fails(tmp_path, monkeypatch, capsys):
    """A flag outside [[flags]] that has only the snake_case form needs a skip."""
    code = _run_contract(
        tmp_path, monkeypatch, source_name="Program.cs", source=_CS_LEGACY, flags=["model"]
    )

    assert code == 1
    err = capsys.readouterr().err
    assert "--espeak_data" in err
    assert "[[skips]]" in err


def test_allowlisted_snake_case_only_declaration_passes(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="Program.cs",
        source=_CS_LEGACY,
        flags=["model"],
        skips=[{"runtime": "only", "flag": "espeak-data", "reason": "legacy no-op"}],
    )

    assert code == 0, capsys.readouterr().err


@pytest.mark.parametrize(
    "skip",
    [
        # Neither a contract flag nor a snake_case-only declaration.
        {"runtime": "only", "flag": "no-such-flag", "reason": "gone"},
        # The runtime now declares the hyphen form, so the snake skip is stale.
        {"runtime": "only", "flag": "model", "reason": "was snake only"},
    ],
    ids=["unknown-flag", "hyphen-form-now-declared"],
)
def test_stale_skip_fails(tmp_path, monkeypatch, capsys, skip):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="Program.cs",
        source='var model = new Option<string>("--model");\n',
        flags=[],
        skips=[skip],
    )

    assert code == 1
    assert "stale" in capsys.readouterr().err


def test_skip_without_reason_fails(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--model") {\n}\n',
        flags=["model", "output-timing"],
        skips=[{"runtime": "only", "flag": "output-timing", "reason": ""}],
    )

    assert code == 1
    assert "reason" in capsys.readouterr().err


_TIMING_SKIP = {
    "runtime": "only",
    "flag": "output-timing",
    "alternatives": ["timing"],
    "reason": "spelled --timing FORMAT",
}


def test_renamed_flag_alternative_is_accepted(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--timing") {\n}\n',
        flags=["output-timing"],
        skips=[_TIMING_SKIP],
    )

    assert code == 0, capsys.readouterr().err


def test_renamed_flag_alternative_must_be_declared(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--model") {\n}\n',
        flags=["output-timing"],
        skips=[_TIMING_SKIP],
    )

    assert code == 1
    assert "--timing" in capsys.readouterr().err


def test_renamed_flag_skip_goes_stale_once_the_contract_name_is_declared(
    tmp_path, monkeypatch, capsys
):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--timing" || arg == "--output-timing") {\n}\n',
        flags=["output-timing"],
        skips=[_TIMING_SKIP],
    )

    assert code == 1
    assert "stale" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# A skip goes stale once the runtime declares the flag, with or without
# `alternatives`; `declared_but_unsupported = true` marks the skips of a flag
# the runtime declares but does not implement (C++ --reference-audio).
# ---------------------------------------------------------------------------

_CPP_REFERENCE_AUDIO = 'if (arg == "--model" || arg == "--reference-audio") {\n}\n'


def test_plain_skip_goes_stale_once_the_flag_is_declared(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source=_CPP_REFERENCE_AUDIO,
        flags=["reference-audio"],
        skips=[{"runtime": "only", "flag": "reference-audio", "reason": "not implemented"}],
    )

    assert code == 1
    err = capsys.readouterr().err
    assert "stale" in err
    assert "now declares '--reference-audio'" in err
    assert "declared_but_unsupported" in err


def test_declared_but_unsupported_skip_passes(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source=_CPP_REFERENCE_AUDIO,
        flags=["reference-audio"],
        skips=[
            {
                "runtime": "only",
                "flag": "reference-audio",
                "declared_but_unsupported": True,
                "reason": "rejected as not implemented",
            }
        ],
    )

    out = capsys.readouterr()
    assert code == 0, out.err
    assert "declared but unsupported" in out.out


def test_declared_but_unsupported_needs_the_declaration(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--model") {\n}\n',
        flags=["reference-audio"],
        skips=[
            {
                "runtime": "only",
                "flag": "reference-audio",
                "declared_but_unsupported": True,
                "reason": "rejected as not implemented",
            }
        ],
    )

    assert code == 1
    err = capsys.readouterr().err
    assert "declared_but_unsupported" in err
    assert "does not declare '--reference-audio'" in err


def test_declared_but_unsupported_excludes_alternatives(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source='if (arg == "--output-timing" || arg == "--timing") {\n}\n',
        flags=["output-timing"],
        skips=[{**_TIMING_SKIP, "declared_but_unsupported": True}],
    )

    assert code == 1
    assert "both" in capsys.readouterr().err


def test_declared_but_unsupported_must_be_a_boolean(tmp_path, monkeypatch, capsys):
    code = _run_contract(
        tmp_path,
        monkeypatch,
        source_name="main.cpp",
        source=_CPP_REFERENCE_AUDIO,
        flags=["reference-audio"],
        skips=[
            {
                "runtime": "only",
                "flag": "reference-audio",
                "declared_but_unsupported": "yes",
                "reason": "rejected as not implemented",
            }
        ],
    )

    assert code == 1
    assert "true or false" in capsys.readouterr().err


def test_cpp_voice_cloning_skips_are_marked_declared_but_unsupported():
    """C++ declares --reference-audio (and rejects it) and --speaker-encoder-model."""
    skips = _skips_by_pair(_load()._load_contract())

    for flag in ("reference-audio", "speaker-encoder-model"):
        assert skips[("cpp", flag)].get("declared_but_unsupported") is True, flag


def test_language_resolution_rules_hold_on_the_contract():
    gate = _load()

    assert gate._language_resolution_failures(gate._load_contract()) == []


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda c: c.pop("language_resolution"), "[language_resolution] is missing"),
        (
            lambda c: c["language_resolution"].update(unknown_code="warn"),
            "unknown_code must be 'error'",
        ),
        (
            lambda c: c["language_resolution"].update(no_map="error"),
            "no_map must be 'warn-and-continue'",
        ),
        (
            lambda c: c["language_resolution"]["tests"].pop("cpp"),
            "has no test for 'cpp'",
        ),
        (
            lambda c: c["language_resolution"]["tests"].update(go="src/go/no_such_test.go"),
            "missing: src/go/no_such_test.go",
        ),
        (
            lambda c: c["language_resolution"]["tests"].update(npm="x.js"),
            "npm is not a `common` runtime",
        ),
    ],
)
def test_language_resolution_drift_fails(mutate, expected):
    """Issue #1019: the --language rules and a test per CLI stay in the contract."""
    gate = _load()
    contract = copy.deepcopy(gate._load_contract())
    mutate(contract)

    failures = gate._language_resolution_failures(contract)
    assert any(expected in failure for failure in failures), failures


def _jsonl_consumers(contract: dict) -> list[dict]:
    return contract["language_resolution"]["jsonl_language_id"]["consumers"]


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda c: c["language_resolution"].pop("jsonl_language_id"),
            "[language_resolution.jsonl_language_id] is missing",
        ),
        (
            lambda c: c["language_resolution"]["jsonl_language_id"].update(
                no_map_multi="feed-as-given"
            ),
            "no_map_multi must be 'feed-in-range-else-error'",
        ),
        (
            lambda c: c["language_resolution"]["jsonl_language_id"].update(
                fixture="tests/fixtures/onnx_io_kinds/no_such.json"
            ),
            "fixture missing",
        ),
        (
            lambda c: c["language_resolution"]["jsonl_language_id"].update(
                consumers=[r for r in _jsonl_consumers(c) if r["runtime"] != "wasm_npm"]
            ),
            "has no test for 'wasm_npm'",
        ),
        (
            lambda c: _jsonl_consumers(c).append(
                {"runtime": "go", "path": "src/go/no_such_test.go"}
            ),
            "go: missing 'src/go/no_such_test.go'",
        ),
        (
            lambda c: c["language_resolution"]["jsonl_language_id"].update(
                consumers=[
                    {**r, "path": "src/go/go.mod"} if r["runtime"] == "go" else r
                    for r in _jsonl_consumers(c)
                ]
            ),
            "go: src/go/go.mod does not read jsonl_language_id_cases.json",
        ),
    ],
)
def test_jsonl_language_id_drift_fails(mutate, expected):
    """[language_resolution.jsonl_language_id]: the rules, the shared cases and a
    test per CLI that runs them stay in the contract."""
    gate = _load()
    contract = copy.deepcopy(gate._load_contract())
    mutate(contract)

    failures = gate._language_resolution_failures(contract)
    assert any(expected in failure for failure in failures), failures


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("quiet", "warning"),
        ("empty_code", "error"),
        ("combined_codes", "ignore-unknown"),
        ("numeric_id_over_http", "fallback"),
        ("known_differences", []),
        # B-5: a map-less openjtalk model reads Japanese whatever --language says.
        ("no_map_openjtalk", "warn-and-continue"),
    ],
)
def test_language_resolution_second_stage_rules_are_pinned(key, value):
    """--quiet, empty codes, combined codes, HTTP ids and the known differences."""
    gate = _load()
    contract = copy.deepcopy(gate._load_contract())
    contract["language_resolution"][key] = value

    failures = gate._language_resolution_failures(contract)
    assert any(f"[language_resolution].{key} must be" in failure for failure in failures)


def test_speaker_and_output_timing_rules_hold_on_the_contract():
    gate = _load()
    contract = gate._load_contract()
    assert gate._speaker_resolution_failures(contract) == []
    assert gate._output_timing_failures(contract) == []


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda c: c.pop("speaker_resolution"), "[speaker_resolution] is missing"),
        (
            lambda c: c["speaker_resolution"].update(speaker_with_embedding="error"),
            "speaker_with_embedding must be 'both-fed'",
        ),
        (
            lambda c: c["speaker_resolution"].update(line_over_flag="flag"),
            "line_over_flag must be 'line'",
        ),
        (
            lambda c: c["speaker_resolution"].update(negative="ignored"),
            "negative must be 'out-of-range'",
        ),
        (
            lambda c: c["speaker_resolution"].pop("upper_bound"),
            "upper_bound must be 'num-speakers-above-1'",
        ),
        (
            lambda c: c["speaker_resolution"].update(
                fixture="tests/fixtures/onnx_io_kinds/no_such.json"
            ),
            "[speaker_resolution].fixture missing",
        ),
    ],
)
def test_speaker_resolution_drift_fails(mutate, expected):
    """B-2: --speaker with --speaker-embedding, the line over the flag and the
    negative id stay in the contract."""
    gate = _load()
    contract = copy.deepcopy(gate._load_contract())
    mutate(contract)

    failures = gate._speaker_resolution_failures(contract)
    assert any(expected in failure for failure in failures), failures


def test_output_timing_known_difference_is_pinned():
    """B-5: dropping the timing file name row fails the gate."""
    gate = _load()
    contract = copy.deepcopy(gate._load_contract())
    contract["output_timing"]["known_differences"] = []

    failures = gate._output_timing_failures(contract)
    assert any("per-runtime-timing-file-names" in failure for failure in failures), failures
