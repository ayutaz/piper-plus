"""Tests for scripts/check_streaming_api_contract.py (issue #1046).

The gate used to check only that every runtime in ``[meta].applies_to`` had a
non-empty ``function`` string. It never looked at the runtime sources, so the
contract named five functions that do not exist and the gate still passed, and
an empty ``applies_to`` passed too. These tests run the gate's ``main()``
against a throwaway repository, so they exercise the same entry point CI runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_streaming_api_contract as gate  # noqa: E402

ALL_RUNTIMES = ["python", "rust", "csharp", "go", "wasm-js", "c-api"]

# One source file per runtime that DEFINES the symbol the fake contract names.
SOURCES: dict[str, tuple[str, str, str]] = {
    # key: (path, symbol, source text)
    "python": (
        "src/py/api.py",
        "Engine.synthesize_stream",
        "class Engine:\n    def synthesize_stream(self, text):\n        yield b''\n",
    ),
    "rust": (
        "src/rs/streaming.rs",
        "split_sentences",
        "pub fn split_sentences(text: &str) -> Vec<String> {\n    vec![]\n}\n",
    ),
    "csharp": (
        "src/cs/Splitter.cs",
        "Splitter.SplitSentences",
        "public static class Splitter\n{\n"
        "    public static List<string> SplitSentences(string text) => new();\n}\n",
    ),
    "go": (
        "src/go/streaming.go",
        "Voice.SynthesizeStream",
        "package p\n\nfunc (v *Voice) SynthesizeStream(text string) error {\n\treturn nil\n}\n",
    ),
    "wasm-js": (
        "src/js/index.js",
        "Engine.synthesizeStreaming",
        "export class Engine {\n  async synthesizeStreaming(text, options = {}) {\n  }\n}\n",
    ),
    "c-api": (
        "src/c/api.h",
        "synth_streaming",
        "int synth_streaming(const char *text, void *user_data);\n",
    ),
}

KEY = {"wasm-js": "wasm_js", "c-api": "c_api"}


def _key(runtime: str) -> str:
    return KEY.get(runtime, runtime)


def _contract_text(
    applies_to: list[str],
    entry_points: dict[str, list[tuple[str, str]]],
) -> str:
    lines = [
        "[meta]",
        f"applies_to = {applies_to!r}".replace("'", '"'),
        'sentence_boundary_source = "docs/spec/text-splitter-contract.toml"',
        "",
        "[api_signatures]",
    ]
    for runtime in applies_to:
        key = _key(runtime)
        lines += [
            f"[api_signatures.{key}]",
            'function = "f(text)"',
            'return_type = "T"',
        ]
        for source, symbol in entry_points.get(runtime, []):
            lines += [
                f"[[api_signatures.{key}.entry_points]]",
                f'source = "{source}"',
                f'symbol = "{symbol}"',
            ]
    lines += [
        "[chunk]",
        "sample_rate = 22050",
        "bit_depth = 16",
        "channels = 1",
        'endianness = "little"',
        "[buffering]",
        'unit = "sentence"',
        "[is_final]",
        "exactly_one_per_stream = true",
        "[error_handling]",
        "[error_handling.cancellation]",
        "final_chunk_emitted = true",
    ]
    return "\n".join(lines) + "\n"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _default_entry_points() -> dict[str, list[tuple[str, str]]]:
    return {rt: [(path, symbol)] for rt, (path, symbol, _) in SOURCES.items()}


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A repository whose sources define every symbol the contract names."""
    _write(tmp_path, "docs/spec/text-splitter-contract.toml", "[meta]\n")
    for path, _symbol, text in SOURCES.values():
        _write(tmp_path, path, text)
    contract_path = tmp_path / "docs/spec/streaming-api-contract.toml"
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "CONTRACT_PATH", contract_path)

    def run(
        applies_to: list[str] | None = None,
        entry_points: dict[str, list[tuple[str, str]]] | None = None,
    ) -> int:
        contract_path.write_text(
            _contract_text(
                ALL_RUNTIMES if applies_to is None else applies_to,
                _default_entry_points() if entry_points is None else entry_points,
            ),
            encoding="utf-8",
        )
        return gate.main()

    return tmp_path, run


def test_a_contract_whose_symbols_all_exist_passes(fake_repo) -> None:
    _root, run = fake_repo
    assert run() == 0


def test_an_empty_applies_to_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(applies_to=[]) != 0
    assert "applies_to" in capsys.readouterr().err


def test_dropping_a_runtime_from_applies_to_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(applies_to=[rt for rt in ALL_RUNTIMES if rt != "go"]) != 0
    assert "applies_to" in capsys.readouterr().err


def test_a_runtime_without_entry_points_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    entry_points = _default_entry_points()
    del entry_points["rust"]
    assert run(entry_points=entry_points) != 0
    assert "rust" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", ALL_RUNTIMES)
def test_a_symbol_the_source_does_not_define_fails(fake_repo, capsys, runtime: str) -> None:
    root, run = fake_repo
    path, symbol, _text = SOURCES[runtime]
    _write(root, path, "\n")
    assert run() != 0
    assert symbol.split(".")[-1].split("::")[-1] in capsys.readouterr().err


def test_a_contract_naming_a_function_that_does_not_exist_fails(fake_repo, capsys) -> None:
    """The shape of #1046: the contract names an API the runtime never had."""
    _root, run = fake_repo
    entry_points = _default_entry_points()
    entry_points["go"] = [("src/go/streaming.go", "Synthesizer.SynthesizeStream")]
    assert run(entry_points=entry_points) != 0
    assert "Synthesizer" in capsys.readouterr().err


def test_a_missing_source_file_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    (root / SOURCES["c-api"][0]).unlink()
    assert run() != 0
    assert SOURCES["c-api"][0] in capsys.readouterr().err


# The symbol appears only in a comment or a string, written the way a
# definition would be written. None of these may satisfy the gate.
PROSE_ONLY: dict[str, list[str]] = {
    "python": [
        "# class Engine:\n#     def synthesize_stream(self, text): ...\n",
        'DOC = """\nclass Engine:\n    def synthesize_stream(self, text):\n        pass\n"""\n',
    ],
    "rust": [
        "// pub fn split_sentences(text: &str) -> Vec<String> {}\n",
        "/* pub fn split_sentences(text: &str) -> Vec<String> {} */\n",
        'const DOC: &str = "pub fn split_sentences(text: &str) -> Vec<String> {}";\n',
        'const DOC: &str = r#"\npub fn split_sentences(text: &str) {}\n"#;\n',
    ],
    "csharp": [
        "// public static class Splitter { public static List<string> SplitSentences(string text) }\n",
        "/// <see cref=\"Splitter.SplitSentences\"/> public static class Splitter\n",
        'const string Doc = "public static class Splitter { public static int SplitSentences(string t) }";\n',
        'const string Doc = @"\npublic static class Splitter\n{ public static int SplitSentences(string t) }\n";\n',
    ],
    "go": [
        "package p\n\n// func (v *Voice) SynthesizeStream(text string) error {\n",
        "package p\n\nconst doc = `\nfunc (v *Voice) SynthesizeStream(text string) error {\n`\n",
    ],
    "wasm-js": [
        "// export class Engine {\n//   async synthesizeStreaming(text, options = {}) {\n",
        "/**\n * class Engine\n *   synthesizeStreaming(text) {\n */\n",
        "const doc = `\nclass Engine {\n  synthesizeStreaming(text) {\n  }\n}\n`;\n",
    ],
    "c-api": [
        "/* int synth_streaming(const char *text, void *user_data); */\n",
        "// int synth_streaming(const char *text, void *user_data);\n",
        'static const char *doc =\n    "int synth_streaming(const char *text);";\n',
    ],
}


@pytest.mark.parametrize(
    ("runtime", "text"),
    [(rt, text) for rt, texts in PROSE_ONLY.items() for text in texts],
)
def test_a_symbol_only_in_a_comment_or_string_fails(
    fake_repo, capsys, runtime: str, text: str
) -> None:
    root, run = fake_repo
    _write(root, SOURCES[runtime][0], text)
    assert run() != 0
    assert SOURCES[runtime][0] in capsys.readouterr().err


def test_a_python_method_on_another_class_fails(fake_repo) -> None:
    root, run = fake_repo
    _write(
        root,
        SOURCES["python"][0],
        "class Engine:\n    pass\n\nclass Other:\n    def synthesize_stream(self):\n        pass\n",
    )
    assert run() != 0


def test_a_go_method_on_another_receiver_fails(fake_repo) -> None:
    root, run = fake_repo
    _write(
        root,
        SOURCES["go"][0],
        "package p\n\nfunc (s *Synth) SynthesizeStream(text string) error {\n\treturn nil\n}\n",
    )
    assert run() != 0


def test_the_real_contract_passes() -> None:
    """The contract in the repository names functions that exist on dev."""
    assert gate.main() == 0


# --- gate_source.strip_comments_and_strings edge cases ----------------------
#
# Each case is code that DOES define the symbol, next to a literal or comment
# that a naive scanner would mistake for the start of a string or comment and
# so hide the definition (a false failure on real source).

from gate_source import strip_comments_and_strings  # noqa: E402

STILL_DEFINED: list[tuple[str, str, str]] = [
    # A "//" inside a string must not cut the rest of the line.
    (".rs", "split_sentences", 'const U: &str = "http://x"; pub fn split_sentences() {}\n'),
    # A lifetime is not a char literal; '"' is.
    (".rs", "split_sentences", "fn a<'a>(x: &'a str) -> char { '\"' }\npub fn split_sentences() {}\n"),
    # C# verbatim string with a doubled quote.
    (".cs", "Splitter.SplitSentences",
     'public static class Splitter {\n  const string P = @"a""b";\n'
     "  public static int SplitSentences(string t) => 0;\n}\n"),
    # C++ raw string containing a quote and a comment opener.
    (".cpp", "synth_streaming", 'auto s = R"x(a " /* b)x";\nint synth_streaming(const char *t);\n'),
    # A '#' inside a Python string is not a comment.
    (".py", "synthesize_stream", 'X = "#"\ndef synthesize_stream():\n    pass\n'),
    # A quote inside a comment must not open a string.
    (".go", "AudioSink", "package p\n\n// don't \"panic\ntype AudioSink interface{}\n"),
]


@pytest.mark.parametrize(("suffix", "symbol", "text"), STILL_DEFINED)
def test_literals_and_comments_do_not_hide_real_definitions(
    suffix: str, symbol: str, text: str
) -> None:
    assert gate.symbol_defined(text, suffix, symbol)


def test_strip_keeps_line_structure() -> None:
    text = 'a = 1\n"""doc\nmore"""\nb = 2  # note\n'
    stripped = strip_comments_and_strings(text, ".py")
    assert stripped.count("\n") == text.count("\n")
    assert "doc" not in stripped
    assert "note" not in stripped
    assert "b = 2" in stripped
