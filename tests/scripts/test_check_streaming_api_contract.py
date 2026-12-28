"""Tests for scripts/check_streaming_api_contract.py (issue #1046).

The gate used to check only that every runtime in ``[meta].applies_to`` had a
non-empty ``function`` string. It never looked at the runtime sources, so the
contract named five functions that do not exist and the gate still passed, and
an empty ``applies_to`` passed too. These tests run the gate's ``main()``
against a throwaway repository, so they exercise the same entry point CI runs.

Issue #1127: the contract also named an AudioChunk with is_final / error_code
that no runtime had. [chunk.runtimes.<runtime>] now names, per runtime, the
type each streaming API really hands over and what it calls each field of
[chunk.fields]; the gate checks those names against the runtime's source.

Issue #1416: [iterator_cancel] pins piper_plus_synth_cancel, the C API call
that ends the synth_start / synth_next iterator early, its tests and the
wrappers that call it.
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

# The fake registry: one label per runtime of the fake contract, plus a
# runtime that has no streaming API (its consumer row is n/a).
LABEL = {
    "python": "Py runtime",
    "rust": "Rs core",
    "csharp": "Cs core",
    "go": "Go runtime",
    "wasm-js": "Js runtime",
    "c-api": "C API",
}
NO_STREAMING = "G2P only"


def _registry_text(labels: list[str]) -> str:
    rows = "".join(f'    ("{label}", "src/{i}/"),\n' for i, label in enumerate(labels))
    return f"CANONICAL_PATHS = []\nRUNTIME_PATHS = [\n{rows}]\n"


def _consumer_test(runtime: str) -> tuple[str, str]:
    """(path, text) of a consumer test that calls the runtime's entry point."""
    entry = SOURCES[runtime][1].split(".")[-1].split("::")[-1]
    path = f"tests/consumers/test_{_key(runtime)}.py"
    return path, f"def test_streams():\n    engine.{entry}('Hi. Bye.')\n"


def _consumer_rows(runtimes: list[str]) -> list[str]:
    lines: list[str] = []
    for runtime in runtimes:
        path, _text = _consumer_test(runtime)
        entry = SOURCES[runtime][1].split(".")[-1].split("::")[-1]
        lines += [
            "[[consumers]]",
            f'runtime = "{LABEL[runtime]}"',
            'status = "covered"',
            f'test = "{path}"',
            f'entry_points = ["{entry}"]',
        ]
    lines += [
        "[[consumers]]",
        f'runtime = "{NO_STREAMING}"',
        'status = "n/a"',
        'reason = "phonemizes only; no synthesis"',
    ]
    return lines

# [chunk.fields] of the fake contract.
CHUNK_FIELDS = ["audio", "sentence_index", "is_final"]

# One source file per runtime that DEFINES the chunk type the fake contract
# names, and the [chunk.runtimes.<runtime>] mapping for it.
#   key: (path, source text, {role: (name, builtin)}, {field: reason})
CHUNK_SOURCES: dict[str, tuple[str, str, dict[str, tuple[str, bool]], dict[str, str]]] = {
    "python": (
        "src/py/audio.py",
        "from dataclasses import dataclass\n\n@dataclass\nclass Chunk:\n"
        "    audio: bytes\n    index: int = 0\n",
        {"type": ("Chunk", False), "audio": ("Chunk.audio", False),
         "sentence_index": ("Chunk.index", False)},
        {"is_final": "the generator ends"},
    ),
    "rust": (
        "src/rs/chunk.rs",
        "pub struct Chunk<T> {\n    pub audio: Vec<i16>,\n    pub index: usize,\n"
        "    pub result: T,\n}\n",
        {"type": ("Chunk", False), "audio": ("Chunk.audio", False),
         "sentence_index": ("Chunk.index", False)},
        {"is_final": "next() returns None"},
    ),
    "csharp": (
        "src/cs/Chunk.cs",
        "public sealed record Chunk(int Index, short[] Audio);\n",
        {"type": ("Chunk", False), "audio": ("Chunk.Audio", False),
         "sentence_index": ("Chunk.Index", False)},
        {"is_final": "the enumeration ends"},
    ),
    "go": (
        "src/go/sink.go",
        "package p\n\ntype Sink interface {\n\tWriteAudio(samples []int16) error\n"
        "\tClose() error\n}\n",
        {"type": ("Sink", False), "audio": ("Sink.WriteAudio", False),
         "is_final": ("Sink.Close", False)},
        {"sentence_index": "not passed"},
    ),
    "wasm-js": (
        "src/js/chunk.js",
        "export function emit(onChunk, n) {\n  onChunk(new Float32Array(n));\n}\n",
        {"type": ("Float32Array", True)},
        {"audio": "the Float32Array is the samples",
         "sentence_index": "not passed", "is_final": "the Promise resolves"},
    ),
    "c-api": (
        "src/c/chunk.h",
        "typedef struct Chunk {\n    const float *samples;\n    int is_last;\n} Chunk;\n",
        {"type": ("Chunk", False), "audio": ("Chunk.samples", False),
         "is_final": ("Chunk.is_last", False)},
        {"sentence_index": "not passed"},
    ),
}


# Issue #1089: the fake CLIs that declare --streaming, the flag contract that
# lists them, and the inference-count tests each runtime needs.
#   cli key: (CLI source, source text, sentence-by-sentence call, test path)
CLI_SOURCES: dict[str, tuple[str, str, str, str]] = {
    "py_cli": (
        "src/py/cli.py",
        "import argparse\n\np = argparse.ArgumentParser()\n"
        "p.add_argument('--streaming', action='store_true')\n"
        "p.add_argument('--output-file')\n"
        "def run(engine, text, args):\n"
        "    if args.output_file:\n"
        "        p.error('--streaming cannot be combined with --output-file')\n"
        "    return engine.synthesize_stream(text)\n",
        "synthesize_stream",
        "tests/py/test_cli.py",
    ),
    "rs_cli": (
        "src/rs/main.rs",
        "struct Cli {\n    #[arg(long, alias = \"stream\")]\n    streaming: bool,\n}\n"
        "fn run(v: &mut Voice) {\n    v.synthesize_sentences(vec![]);\n}\n",
        "synthesize_sentences",
        "tests/rs/test_cli.rs",
    ),
}
FLAG_CONTRACT = "docs/spec/cli-flag-contract.toml"
SPLIT_FIXTURE = "tests/fixtures/text_splitter/contract.json"


# Issue #1416: the fake C API cancel, its test and the wrappers that call it.
#   role: (path, source text)
CANCEL_API = "synth_cancel"
CANCEL_CASES = ["CancelMidStream", "CancelTwice"]
CANCEL_SOURCES: dict[str, tuple[str, str]] = {
    "header": ("src/c/cancel.h", "API int synth_cancel(Engine *engine);\n"),
    "impl": (
        "src/c/cancel.cpp",
        "API int synth_cancel(Engine *engine) {\n    return engine ? 0 : 1;\n}\n",
    ),
    "test": (
        "src/c/tests/test_cancel.cpp",
        "TEST_F(CancelTest, CancelMidStream) {\n    EXPECT_EQ(synth_cancel(e), 0);\n}\n"
        "TEST_F(CancelTest, CancelTwice) {\n    synth_cancel(e);\n}\n",
    ),
    "kotlin": (
        "android/src/Wrapper.kt",
        "fun stream() {\n    try {\n    } finally {\n        Native.nativeSynthCancel(handle)\n"
        "    }\n}\n",
    ),
    "jni": (
        "android/src/jni.cpp",
        "extern \"C\" jint nativeSynthCancel(jlong h) {\n    return synth_cancel(engine(h));\n}\n",
    ),
}
CANCEL_CALLERS: list[tuple[str, str, str]] = [
    # (name, role in CANCEL_SOURCES, calls)
    ("kotlin", "kotlin", "nativeSynthCancel"),
    ("jni", "jni", CANCEL_API),
]

# [[iterator_cancel.runtimes]]: every runtime but the C API stops its stream
# early and has a test for it.  runtime: (path, entry, test case, source text)
RUNTIME_CANCEL: dict[str, tuple[str, str, str, str]] = {
    "python": ("src/py/test_cancel.py", "stream", "test_close_stops", "def test_close_stops():\n    stream()\n"),
    "rust": ("src/rs/test_cancel.rs", "stream", "drop_stops", "#[test]\nfn drop_stops() {\n    stream();\n}\n"),
    "csharp": (
        "src/cs/CancelTests.cs",
        "Stream",
        "Cancel_Stops",
        "public class T {\n    [Fact]\n    public void Cancel_Stops() { Stream(); }\n}\n",
    ),
    "go": ("src/go/cancel_test.go", "Stream", "TestCancelStops", "func TestCancelStops(t *testing.T) {\n\tStream()\n}\n"),
    "wasm-js": (
        "src/js/test-cancel.js",
        "stream",
        "stops on abort",
        'it("stops on abort", async () => {\n  await stream();\n});\n',
    ),
}


def _cancel_lines(
    *,
    final_chunk: str = "false",
    cases: list[str] | None = None,
    callers: list[tuple[str, str, str]] | None = None,
    runtimes: list[str] | None = None,
) -> list[str]:
    lines = [
        "[iterator_cancel]",
        f'api = "{CANCEL_API}"',
        'signature = "int synth_cancel(Engine *engine)"',
        f'declared_in = "{CANCEL_SOURCES["header"][0]}"',
        f'defined_in = "{CANCEL_SOURCES["impl"][0]}"',
        f"final_chunk = {final_chunk}",
        f'test = "{CANCEL_SOURCES["test"][0]}"',
        f"test_cases = {CANCEL_CASES if cases is None else cases!r}".replace("'", '"'),
    ]
    for name, role, calls in CANCEL_CALLERS if callers is None else callers:
        lines += [
            "[[iterator_cancel.callers]]",
            f'name = "{name}"',
            f'source = "{CANCEL_SOURCES[role][0]}"',
            f'calls = "{calls}"',
        ]
    for runtime in RUNTIME_CANCEL if runtimes is None else runtimes:
        path, entry, case, _text = RUNTIME_CANCEL[runtime]
        lines += [
            "[[iterator_cancel.runtimes]]",
            f'runtime = "{runtime}"',
            f'entry = "{entry}"',
            'how = "stop early"',
            f'test = "{path}"',
            f'test_cases = ["{case}"]',
        ]
    return lines


def _flag_contract_text(flag_runtimes: list[str]) -> str:
    lines = []
    for key, (path, _text, _calls, _test) in CLI_SOURCES.items():
        lines += ["[[runtimes]]", f'key = "{key}"', f'path = "{path}"']
    lines += ["[[flags]]", 'flag = "streaming"', f"runtimes = {flag_runtimes!r}".replace("'", '"')]
    return "\n".join(lines) + "\n"


def _count_test_path(runtime: str) -> str:
    return f"tests/count/{runtime}_test.txt"


def _count_test_text(runtime: str, *, fixture: bool = True) -> str:
    symbol = SOURCES[runtime][1]
    name = symbol.split(".")[-1].split("::")[-1]
    body = f"call {name}(text)\n"
    if fixture:
        body += "load ../../tests/fixtures/text_splitter/contract.json\n"
    return body


def _cli_lines(cli_runtimes: list[str], aliases: dict[str, list[str]] | None = None) -> list[str]:
    lines = [
        "[cli]",
        'flag = "streaming"',
        'meaning = "sentence by sentence"',
        'output = "raw PCM on stdout"',
        f'flag_contract = "{FLAG_CONTRACT}"',
        'rejects = ["output-file", "output-dir", "test-mode"]',
        'reject_message = "--streaming cannot be combined with --{flag}"',
    ]
    for key in cli_runtimes:
        path, _text, calls, test = CLI_SOURCES[key]
        lines += [
            f"[cli.runtimes.{key}]",
            f'source = "{path}"',
            f'calls = "{calls}"',
            f'test = "{test}"',
            'input = "--text by sentence"',
        ]
        if aliases and key in aliases:
            lines.append(f"deprecated_aliases = {aliases[key]!r}".replace("'", '"'))
    return lines


def _count_lines(runtimes: list[str], extra: list[str] | None = None) -> list[str]:
    lines = ["[inference_count]", f'fixture = "{SPLIT_FIXTURE}"']
    for runtime in runtimes:
        lines += [
            "[[inference_count.tests]]",
            f'runtime = "{runtime}"',
            f'path = "{_count_test_path(runtime)}"',
            f'entry = "{SOURCES[runtime][1]}"',
        ]
    return lines + (extra or [])


def _nonstream_test_path(runtime: str) -> str:
    return f"tests/nonstream/{runtime}_test.txt"


def _nonstream_entry(runtime: str) -> str:
    return f"synthesize_whole_{runtime.replace('-', '_')}"


def _nonstream_test_text(runtime: str, *, fixture: bool = True) -> str:
    body = f"call {_nonstream_entry(runtime)}(text)\n"
    if fixture:
        body += "load ../../tests/fixtures/text_splitter/contract.json\n"
    return body


def _nonstream_lines(runtimes: list[str], extra: list[str] | None = None) -> list[str]:
    lines = ["[non_streaming]", f'fixture = "{SPLIT_FIXTURE}"']
    for runtime in runtimes:
        lines += [
            "[[non_streaming.tests]]",
            f'runtime = "{runtime}"',
            f'path = "{_nonstream_test_path(runtime)}"',
            f'entry = "{_nonstream_entry(runtime)}"',
        ]
    return lines + (extra or [])


def _key(runtime: str) -> str:
    return KEY.get(runtime, runtime)


def _chunk_lines(
    applies_to: list[str],
    entry_points: dict[str, list[tuple[str, str]]],
    chunk_runtimes: dict[str, tuple[dict[str, tuple[str, bool]], dict[str, str]]],
    chunk_fields: list[str],
) -> list[str]:
    lines = ["[chunk.fields]"]
    lines += [f'{field} = "what {field} is"' for field in chunk_fields]
    for runtime in applies_to:
        if runtime not in chunk_runtimes:
            continue
        key = _key(runtime)
        names, absent = chunk_runtimes[runtime]
        eps = entry_points.get(runtime) or [("", "")]
        lines += [
            f"[chunk.runtimes.{key}]",
            f'api = "{eps[0][1]}"',
            'samples = "int16"',
            f"[chunk.runtimes.{key}.names]",
        ]
        source = CHUNK_SOURCES[runtime][0]
        for role, (name, builtin) in names.items():
            extra = ", builtin = true" if builtin else ""
            lines.append(f'{role} = {{ source = "{source}", name = "{name}"{extra} }}')
        lines.append(f"[chunk.runtimes.{key}.absent]")
        lines += [f'{field} = "{reason}"' for field, reason in absent.items()]
    return lines


def _default_chunk_runtimes() -> dict[str, tuple[dict[str, tuple[str, bool]], dict[str, str]]]:
    return {rt: (dict(names), dict(absent)) for rt, (_p, _t, names, absent) in CHUNK_SOURCES.items()}


def _contract_text(
    applies_to: list[str],
    entry_points: dict[str, list[tuple[str, str]]],
    chunk_runtimes: dict[str, tuple[dict[str, tuple[str, bool]], dict[str, str]]] | None = None,
    chunk_fields: list[str] | None = None,
    labels: dict[str, str] | None = None,
    consumers: list[str] | None = None,
    cli_lines: list[str] | None = None,
    count_lines: list[str] | None = None,
    cancel_lines: list[str] | None = None,
    nonstream_lines: list[str] | None = None,
) -> str:
    labels = {rt: LABEL[rt] for rt in applies_to} if labels is None else labels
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
        'unit = "sentence"',
        "sample_rate = 22050",
        "channels = 1",
    ]
    lines += _chunk_lines(
        applies_to,
        entry_points,
        _default_chunk_runtimes() if chunk_runtimes is None else chunk_runtimes,
        CHUNK_FIELDS if chunk_fields is None else chunk_fields,
    )
    lines += [
        "[buffering]",
        'unit = "sentence"',
        "[is_final]",
        "exactly_one_per_stream = true",
        "[error_handling]",
        "[error_handling.cancellation]",
        "final_chunk_emitted = true",
        "[runtime_labels]",
    ]
    lines += [f'{_key(rt)} = "{label}"' for rt, label in labels.items()]
    lines += _consumer_rows(ALL_RUNTIMES) if consumers is None else consumers
    lines += _cli_lines(list(CLI_SOURCES)) if cli_lines is None else cli_lines
    lines += _count_lines(ALL_RUNTIMES) if count_lines is None else count_lines
    lines += _cancel_lines() if cancel_lines is None else cancel_lines
    lines += _nonstream_lines(ALL_RUNTIMES) if nonstream_lines is None else nonstream_lines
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
    for path, text, _names, _absent in CHUNK_SOURCES.values():
        _write(tmp_path, path, text)
    _write(
        tmp_path,
        "scripts/runtime_registry.py",
        _registry_text([*LABEL.values(), NO_STREAMING]),
    )
    for runtime in ALL_RUNTIMES:
        _write(tmp_path, *_consumer_test(runtime))
    _write(tmp_path, FLAG_CONTRACT, _flag_contract_text(list(CLI_SOURCES)))
    for path, text, _calls, test in CLI_SOURCES.values():
        _write(tmp_path, path, text)
        _write(tmp_path, test, "run(['--streaming', '--output-file', 'x.wav'])\n")
    _write(tmp_path, SPLIT_FIXTURE, '{"split_cases": []}\n')
    for runtime in ALL_RUNTIMES:
        _write(tmp_path, _count_test_path(runtime), _count_test_text(runtime))
        _write(tmp_path, _nonstream_test_path(runtime), _nonstream_test_text(runtime))
    for path, text in CANCEL_SOURCES.values():
        _write(tmp_path, path, text)
    for path, _entry, _case, text in RUNTIME_CANCEL.values():
        _write(tmp_path, path, text)
    contract_path = tmp_path / "docs/spec/streaming-api-contract.toml"
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "CONTRACT_PATH", contract_path)

    def run(
        applies_to: list[str] | None = None,
        entry_points: dict[str, list[tuple[str, str]]] | None = None,
        chunk_runtimes=None,
        chunk_fields: list[str] | None = None,
        labels: dict[str, str] | None = None,
        consumers: list[str] | None = None,
        cli_lines: list[str] | None = None,
        count_lines: list[str] | None = None,
        cancel_lines: list[str] | None = None,
        nonstream_lines: list[str] | None = None,
    ) -> int:
        contract_path.write_text(
            _contract_text(
                ALL_RUNTIMES if applies_to is None else applies_to,
                _default_entry_points() if entry_points is None else entry_points,
                chunk_runtimes,
                chunk_fields,
                labels,
                consumers,
                cli_lines,
                count_lines,
                cancel_lines,
                nonstream_lines,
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
    """applies_to and [runtime_labels] disagree: one of them dropped Go."""
    _root, run = fake_repo
    labels = dict(LABEL)
    assert run(applies_to=[rt for rt in ALL_RUNTIMES if rt != "go"], labels=labels) != 0
    assert "[runtime_labels].go" in capsys.readouterr().err


def test_dropping_a_covered_runtime_from_the_contract_fails(fake_repo, capsys) -> None:
    """Go leaves applies_to and [runtime_labels], but its consumer test still
    proves it streams. The gate used to need MIN_RUNTIMES lowered; now the
    consumer row has to change to n/a with a reason."""
    _root, run = fake_repo
    applies_to = [rt for rt in ALL_RUNTIMES if rt != "go"]
    assert run(applies_to=applies_to) != 0
    err = capsys.readouterr().err
    assert LABEL["go"] in err and "covered" in err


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


# --- [chunk.runtimes]: the chunk each runtime really hands over (#1127) -----


def test_a_runtime_without_a_chunk_mapping_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    chunk_runtimes = _default_chunk_runtimes()
    del chunk_runtimes["go"]
    assert run(chunk_runtimes=chunk_runtimes) != 0
    assert "chunk.runtimes.go" in capsys.readouterr().err


def test_no_chunk_mapping_at_all_fails(fake_repo, capsys) -> None:
    """Zero names checked must not read as a pass."""
    _root, run = fake_repo
    assert run(chunk_runtimes={}) != 0
    assert "chunk.runtimes" in capsys.readouterr().err


def test_an_empty_chunk_fields_table_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    chunk_runtimes = {rt: ({"type": names["type"]}, {}) for rt, (names, _a) in
                      _default_chunk_runtimes().items()}
    assert run(chunk_runtimes=chunk_runtimes, chunk_fields=[]) != 0
    assert "chunk.fields" in capsys.readouterr().err


def test_a_field_neither_named_nor_absent_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    chunk_runtimes = _default_chunk_runtimes()
    del chunk_runtimes["rust"][1]["is_final"]
    assert run(chunk_runtimes=chunk_runtimes) != 0
    err = capsys.readouterr().err
    assert "chunk.runtimes.rust" in err and "is_final" in err


def test_a_field_both_named_and_absent_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    chunk_runtimes = _default_chunk_runtimes()
    chunk_runtimes["c-api"][1]["is_final"] = "no flag"
    assert run(chunk_runtimes=chunk_runtimes) != 0
    assert "is_final" in capsys.readouterr().err


def test_a_name_for_a_field_not_in_chunk_fields_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    chunk_runtimes = _default_chunk_runtimes()
    chunk_runtimes["c-api"][0]["error_code"] = ("Chunk.is_last", False)
    assert run(chunk_runtimes=chunk_runtimes) != 0
    assert "error_code" in capsys.readouterr().err


def test_a_field_that_no_runtime_implements_fails(fake_repo, capsys) -> None:
    """The shape of #1127: a field every runtime lacks is not part of the contract."""
    _root, run = fake_repo
    chunk_runtimes = _default_chunk_runtimes()
    for _names, absent in chunk_runtimes.values():
        absent["error_code"] = "not implemented"
    assert run(chunk_runtimes=chunk_runtimes, chunk_fields=[*CHUNK_FIELDS, "error_code"]) != 0
    assert "error_code" in capsys.readouterr().err


def test_a_chunk_api_that_is_not_an_entry_point_fails(fake_repo, capsys) -> None:
    root, _run = fake_repo
    contract = _contract_text(ALL_RUNTIMES, _default_entry_points()).replace(
        'api = "Voice.SynthesizeStream"', 'api = "Synthesizer.Stream"'
    )
    (root / "docs/spec/streaming-api-contract.toml").write_text(contract, encoding="utf-8")
    assert gate.main() != 0
    assert "Synthesizer.Stream" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", ALL_RUNTIMES)
def test_a_chunk_type_the_source_does_not_define_fails(fake_repo, capsys, runtime: str) -> None:
    root, run = fake_repo
    path = CHUNK_SOURCES[runtime][0]
    _write(root, path, "package p\n" if runtime == "go" else "\n")
    assert run() != 0
    assert path in capsys.readouterr().err


# A member name that the source spells differently (the field was renamed).
RENAMED_MEMBER: dict[str, tuple[str, str]] = {
    "python": ("    audio: bytes", "    samples: bytes"),
    "rust": ("pub index: usize", "pub position: usize"),
    "csharp": ("short[] Audio", "short[] Samples"),
    "go": ("\tClose() error", "\tFlush() error"),
    "c-api": ("int is_last", "int last"),
}


@pytest.mark.parametrize("runtime", sorted(RENAMED_MEMBER))
def test_a_member_the_type_does_not_declare_fails(fake_repo, capsys, runtime: str) -> None:
    root, run = fake_repo
    path, text, _names, _absent = CHUNK_SOURCES[runtime]
    old, new = RENAMED_MEMBER[runtime]
    assert old in text
    _write(root, path, text.replace(old, new))
    assert run() != 0
    assert path in capsys.readouterr().err


def test_a_member_on_another_type_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(
        root,
        CHUNK_SOURCES["rust"][0],
        "pub struct Chunk<T> {\n    pub index: usize,\n    pub result: T,\n}\n"
        "pub struct Other {\n    pub audio: Vec<i16>,\n}\n",
    )
    assert run() != 0
    assert "Chunk.audio" in capsys.readouterr().err


def test_a_member_only_in_a_comment_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(
        root,
        CHUNK_SOURCES["c-api"][0],
        "typedef struct Chunk {\n    const float *samples;\n    /* int is_last; */\n} Chunk;\n",
    )
    assert run() != 0
    assert "Chunk.is_last" in capsys.readouterr().err


def test_a_builtin_type_only_in_a_comment_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, CHUNK_SOURCES["wasm-js"][0], "// onChunk(new Float32Array(n));\n")
    assert run() != 0
    assert "Float32Array" in capsys.readouterr().err


def test_the_real_contract_maps_every_runtime() -> None:
    """Every runtime of the real contract names its chunk type in [chunk.runtimes]."""
    contract = gate.tomllib.loads(gate.CONTRACT_PATH.read_text(encoding="utf-8"))
    runtimes = contract["chunk"]["runtimes"]
    for runtime in contract["meta"]["applies_to"]:
        assert "type" in runtimes[runtime.replace("-", "_")]["names"], runtime
    assert "error_code" not in contract["chunk"]["fields"]


# --- [[consumers]] and [runtime_labels] (registry-derived runtimes) --------


def test_the_gate_keeps_no_runtime_list_of_its_own() -> None:
    """The runtimes come from scripts/runtime_registry.py and the contract."""
    assert not hasattr(gate, "RUNTIME_KEY_MAP")
    assert not hasattr(gate, "MIN_RUNTIMES")


def test_a_registry_runtime_without_a_consumer_row_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(
        root,
        "scripts/runtime_registry.py",
        _registry_text([*LABEL.values(), NO_STREAMING, "New runtime"]),
    )
    assert run() != 0
    assert "New runtime" in capsys.readouterr().err


def test_a_missing_consumer_row_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    rows = _consumer_rows(ALL_RUNTIMES)
    cut = rows.index(f'runtime = "{LABEL["rust"]}"') - 1
    assert run(consumers=rows[:cut] + rows[cut + 5 :]) != 0
    assert LABEL["rust"] in capsys.readouterr().err


def test_zero_consumer_rows_fail(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(consumers=[]) != 0
    assert "[[consumers]]" in capsys.readouterr().err


def test_a_consumer_test_that_does_not_call_the_entry_point_fails(
    fake_repo, capsys
) -> None:
    root, run = fake_repo
    path, _text = _consumer_test("go")
    _write(
        root,
        path,
        "def test_streams():\n    # engine.SynthesizeStream('Hi.')\n    split('Hi.')\n",
    )
    assert run() != 0
    assert "SynthesizeStream" in capsys.readouterr().err


def test_a_label_that_is_not_in_the_registry_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    labels = dict(LABEL)
    labels["go"] = "Go runtiem"
    assert run(labels=labels) != 0
    assert "Go runtiem" in capsys.readouterr().err


def test_a_mapped_runtime_whose_row_is_na_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    rows = _consumer_rows([rt for rt in ALL_RUNTIMES if rt != "c-api"])
    rows += ["[[consumers]]", f'runtime = "{LABEL["c-api"]}"', 'status = "n/a"', 'reason = "none"']
    assert run(consumers=rows) != 0
    assert "n/a" in capsys.readouterr().err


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


# --- Issue #1089: [cli] and [inference_count] ------------------------------


def test_a_cli_that_does_not_declare_the_flag_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, text, _calls, _test = CLI_SOURCES["py_cli"]
    _write(root, path, text.replace("--streaming", "--output-raw"))
    assert run() != 0
    assert "--streaming is not declared in src/py/cli.py" in capsys.readouterr().err


def test_a_streaming_flag_that_means_raw_pcm_fails(fake_repo, capsys) -> None:
    """The shape of #1089 in Go: --streaming declared, but no per-sentence synthesis."""
    root, run = fake_repo
    path, text, _calls, _test = CLI_SOURCES["py_cli"]
    _write(root, path, text.replace("engine.synthesize_stream(text)", "engine.raw_pcm(text)"))
    assert run() != 0
    assert "never calls 'synthesize_stream'" in capsys.readouterr().err


def test_a_call_only_in_a_comment_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, text, _calls, _test = CLI_SOURCES["rs_cli"]
    _write(
        root,
        path,
        text.replace("v.synthesize_sentences(vec![]);", "// v.synthesize_sentences(vec![]);"),
    )
    assert run() != 0
    assert "never calls 'synthesize_sentences'" in capsys.readouterr().err


def test_a_deprecated_alias_must_stay_declared(fake_repo, capsys) -> None:
    root, run = fake_repo
    assert run(cli_lines=_cli_lines(list(CLI_SOURCES), {"rs_cli": ["stream"]})) == 0
    path, text, _calls, _test = CLI_SOURCES["rs_cli"]
    _write(root, path, text.replace(', alias = \"stream\"', ""))
    assert run(cli_lines=_cli_lines(list(CLI_SOURCES), {"rs_cli": ["stream"]})) != 0
    assert "--stream is not declared" in capsys.readouterr().err


def test_a_cli_missing_from_the_flag_contract_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, FLAG_CONTRACT, _flag_contract_text(["py_cli"]))
    assert run() != 0
    assert "must name the same CLIs" in capsys.readouterr().err


def test_a_cli_test_that_never_passes_the_flag_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, CLI_SOURCES["py_cli"][3], "run([])\n")
    assert run() != 0
    assert "never passes --streaming" in capsys.readouterr().err


def test_a_refused_flag_the_cli_never_refuses_fails(fake_repo, capsys) -> None:
    """The shape of #1089 in C# and C++: -f declared, silently ignored under --streaming."""
    root, run = fake_repo
    path, text, _calls, _test = CLI_SOURCES["py_cli"]
    _write(root, path, text.replace("cannot be combined with", "ignores"))
    assert run() != 0
    assert "never says 'cannot be combined with'" in capsys.readouterr().err


def test_a_refused_flag_without_a_test_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, CLI_SOURCES["py_cli"][3], "run(['--streaming'])\n")
    assert run() != 0
    assert "never names --output-file" in capsys.readouterr().err


def test_a_refused_flag_spelled_with_underscores_counts(fake_repo) -> None:
    """The C++ CLI spells its flags --output_file; either spelling names the flag."""
    root, run = fake_repo
    _write(root, CLI_SOURCES["py_cli"][3], "run(['--streaming', '--output_file', 'x.wav'])\n")
    assert run() == 0


def test_a_refused_flag_the_cli_does_not_have_is_skipped(fake_repo) -> None:
    """--test-mode is only in some CLIs: a CLI without it has nothing to refuse."""
    _root, run = fake_repo
    assert run() == 0


def test_a_reject_source_other_than_the_streaming_source_is_read(fake_repo, capsys) -> None:
    """C++ refuses in cli_streaming.hpp, not in main.cpp."""
    root, run = fake_repo
    path, text, calls, test = CLI_SOURCES["py_cli"]
    _write(root, path, text.replace("cannot be combined with", "ignores"))
    _write(root, "src/py/refuse.py", "MSG = '--streaming cannot be combined with --{flag}'\n")
    lines = _cli_lines(list(CLI_SOURCES))
    at = lines.index("[cli.runtimes.py_cli]")
    lines.insert(at + 1, 'reject_source = "src/py/refuse.py"')
    assert run(cli_lines=lines) == 0


def test_a_stale_cli_runtime_key_fails(fake_repo, capsys) -> None:
    """Rust's output_dir (one WAV per sentence) was dropped in #1089."""
    _root, run = fake_repo
    lines = _cli_lines(list(CLI_SOURCES))
    lines.insert(lines.index("[cli.runtimes.rs_cli]") + 1, 'output_dir = "chunk_NNNN.wav"')
    assert run(cli_lines=lines) != 0
    assert "unknown key(s) ['output_dir']" in capsys.readouterr().err


def test_a_cli_runtime_without_input_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    lines = [ln for ln in _cli_lines(list(CLI_SOURCES)) if not ln.startswith("input =")]
    assert run(cli_lines=lines) != 0
    assert "'input' is empty" in capsys.readouterr().err


def test_an_empty_reject_list_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    lines = [ln for ln in _cli_lines(list(CLI_SOURCES)) if not ln.startswith("rejects")]
    assert run(cli_lines=lines) != 0
    assert "[cli].rejects is empty" in capsys.readouterr().err


def test_a_missing_cli_table_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cli_lines=[]) != 0
    assert "[cli]" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", ALL_RUNTIMES)
def test_a_runtime_without_an_inference_count_test_fails(fake_repo, capsys, runtime: str) -> None:
    _root, run = fake_repo
    others = [rt for rt in ALL_RUNTIMES if rt != runtime]
    assert run(count_lines=_count_lines(others)) != 0
    assert f"no valid test for {runtime!r}" in capsys.readouterr().err


def test_an_inference_count_test_without_the_fixture_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, _count_test_path("go"), _count_test_text("go", fixture=False))
    assert run() != 0
    assert "does not read tests/fixtures/text_splitter/contract.json" in capsys.readouterr().err


def test_a_fixture_free_test_needs_a_reason(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, _count_test_path("wasm-js"), _count_test_text("wasm-js", fixture=False))
    others = [rt for rt in ALL_RUNTIMES if rt != "wasm-js"]
    entry = [
        "[[inference_count.tests]]",
        'runtime = "wasm-js"',
        f'path = "{_count_test_path("wasm-js")}"',
        f'entry = "{SOURCES["wasm-js"][1]}"',
        "uses_fixture = false",
    ]
    assert run(count_lines=_count_lines(others, entry)) != 0
    assert "needs a 'reason'" in capsys.readouterr().err
    assert run(count_lines=_count_lines(others, [*entry, 'reason = "own splitter"'])) == 0


def test_an_inference_count_test_that_never_calls_the_entry_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, _count_test_path("rust"), "load text_splitter/contract.json\n")
    assert run() != 0
    assert "never calls 'split_sentences'" in capsys.readouterr().err


def test_an_inference_count_runtime_outside_applies_to_fails(fake_repo, capsys) -> None:
    # The runtimes come from [meta].applies_to / [runtime_labels] (the
    # registry), not from a key list of the gate's own (RUNTIME_KEY_MAP).
    root, run = fake_repo
    _write(root, "tests/count/kotlin_test.txt", _count_test_text("go"))
    extra = [
        "[[inference_count.tests]]",
        'runtime = "kotlin"',
        'path = "tests/count/kotlin_test.txt"',
        f'entry = "{SOURCES["go"][1]}"',
    ]
    assert run(count_lines=_count_lines(ALL_RUNTIMES, extra)) != 0
    assert "'kotlin' is not in [meta].applies_to" in capsys.readouterr().err


def test_every_applies_to_runtime_needs_an_inference_count_test(fake_repo, capsys) -> None:
    _root, run = fake_repo
    others = [rt for rt in ALL_RUNTIMES if rt != "c-api"]
    assert run(count_lines=_count_lines(others)) != 0
    assert "no valid test for 'c-api'" in capsys.readouterr().err


# --- Issue #1503: [non_streaming] -------------------------------------------
# The non-streaming entry points synthesize plain text sentence by sentence
# too. Before #1503 Rust / Go / C# / WASM synthesized the whole text as one
# utterance while Python and C++ went by sentence, and no test compared them.


@pytest.mark.parametrize("runtime", ALL_RUNTIMES)
def test_a_runtime_without_a_non_streaming_test_fails(fake_repo, capsys, runtime: str) -> None:
    _root, run = fake_repo
    others = [rt for rt in ALL_RUNTIMES if rt != runtime]
    assert run(nonstream_lines=_nonstream_lines(others)) != 0
    assert f"[non_streaming] has no valid test for {runtime!r}" in capsys.readouterr().err


def test_a_missing_non_streaming_table_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(nonstream_lines=[]) != 0
    assert "[non_streaming].fixture missing" in capsys.readouterr().err


def test_a_non_streaming_test_without_the_fixture_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, _nonstream_test_path("rust"), _nonstream_test_text("rust", fixture=False))
    assert run() != 0
    err = capsys.readouterr().err
    assert "[[non_streaming.tests]]" in err
    assert "does not read tests/fixtures/text_splitter/contract.json" in err


def test_a_non_streaming_test_that_never_calls_the_entry_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, _nonstream_test_path("csharp"), "load text_splitter/contract.json\n")
    assert run() != 0
    assert f"never calls {_nonstream_entry('csharp')!r}" in capsys.readouterr().err


def test_a_non_streaming_runtime_outside_applies_to_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    _write(root, "tests/nonstream/kotlin_test.txt", _nonstream_test_text("go"))
    extra = [
        "[[non_streaming.tests]]",
        'runtime = "kotlin"',
        'path = "tests/nonstream/kotlin_test.txt"',
        f'entry = "{_nonstream_entry("go")}"',
    ]
    assert run(nonstream_lines=_nonstream_lines(ALL_RUNTIMES, extra)) != 0
    assert "'kotlin' is not in [meta].applies_to" in capsys.readouterr().err


def test_the_real_contract_has_a_non_streaming_test_per_runtime() -> None:
    """Every runtime's non-streaming entry has a test over the split cases."""
    contract = gate.tomllib.loads(gate.CONTRACT_PATH.read_text(encoding="utf-8"))
    applies_to = contract["meta"]["applies_to"]
    errors, checked = gate.non_streaming_errors(contract, applies_to, gate.REPO_ROOT)
    assert errors == []
    assert checked >= len(applies_to)


# --- Issue #1416: [iterator_cancel] -----------------------------------------


def test_the_real_contract_pins_the_iterator_cancel() -> None:
    """The real contract names piper_plus_synth_cancel, its tests and callers."""
    contract = gate.tomllib.loads(gate.CONTRACT_PATH.read_text(encoding="utf-8"))
    errors, checked = gate.iterator_cancel_errors(contract, gate.REPO_ROOT)
    assert errors == []
    assert checked > 0


def test_a_cancel_the_header_does_not_declare_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, _text = CANCEL_SOURCES["header"]
    _write(root, path, "/* API int synth_cancel(Engine *engine); */\n")
    assert run() != 0
    assert f"is not declared in {path}" in capsys.readouterr().err


def test_a_cancel_the_implementation_does_not_define_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, _text = CANCEL_SOURCES["impl"]
    _write(root, path, "// API int synth_cancel(Engine *engine) {}\n")
    assert run() != 0
    assert f"is not declared in {path}" in capsys.readouterr().err


def test_a_missing_cancel_test_case_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cancel_lines=_cancel_lines(cases=[*CANCEL_CASES, "CancelNullEngine"])) != 0
    assert "no TEST / TEST_F named 'CancelNullEngine'" in capsys.readouterr().err


def test_a_cancel_test_case_only_in_a_comment_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, text = CANCEL_SOURCES["test"]
    old = "TEST_F(CancelTest, CancelTwice)"
    _write(root, path, text.replace(old, f"// {old}\nvoid f()"))
    assert run() != 0
    assert "no TEST / TEST_F named 'CancelTwice'" in capsys.readouterr().err


def test_an_empty_cancel_test_case_list_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cancel_lines=_cancel_lines(cases=[])) != 0
    assert "test_cases is empty" in capsys.readouterr().err


def test_a_cancel_test_that_never_calls_the_api_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, text = CANCEL_SOURCES["test"]
    _write(root, path, text.replace("synth_cancel(", "synth_next("))
    assert run() != 0
    assert f"never calls '{CANCEL_API}'" in capsys.readouterr().err


@pytest.mark.parametrize("role", ["kotlin", "jni"])
def test_a_caller_that_calls_only_in_a_comment_fails(fake_repo, capsys, role: str) -> None:
    root, run = fake_repo
    path, text = CANCEL_SOURCES[role]
    calls = next(c for _n, r, c in CANCEL_CALLERS if r == role)
    commented = "\n".join(
        f"// {line}" if f"{calls}(" in line and "fun " not in line and "jint " not in line else line
        for line in text.split("\n")
    )
    assert commented != text
    _write(root, path, commented)
    assert run() != 0
    assert f"{path} never calls {calls!r}" in capsys.readouterr().err


def test_a_caller_that_calls_only_in_a_string_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, _text = CANCEL_SOURCES["kotlin"]
    _write(root, path, 'fun stream() {\n    log("Native.nativeSynthCancel(handle)")\n}\n')
    assert run() != 0
    assert f"{path} never calls 'nativeSynthCancel'" in capsys.readouterr().err


def test_a_final_chunk_on_cancel_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cancel_lines=_cancel_lines(final_chunk="true")) != 0
    assert "final_chunk must be false" in capsys.readouterr().err


def test_an_empty_caller_list_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cancel_lines=_cancel_lines(callers=[])) != 0
    assert "callers is empty" in capsys.readouterr().err


def test_a_missing_iterator_cancel_table_fails(fake_repo, capsys) -> None:
    _root, run = fake_repo
    assert run(cancel_lines=[]) != 0
    assert "[iterator_cancel]" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", sorted(RUNTIME_CANCEL))
def test_a_runtime_without_a_cancel_test_fails(fake_repo, capsys, runtime: str) -> None:
    _root, run = fake_repo
    others = [r for r in RUNTIME_CANCEL if r != runtime]
    assert run(cancel_lines=_cancel_lines(runtimes=others)) != 0
    assert f"no valid entry for {runtime!r}" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", sorted(RUNTIME_CANCEL))
def test_a_cancel_test_case_the_runtime_test_does_not_declare_fails(
    fake_repo, capsys, runtime: str
) -> None:
    root, run = fake_repo
    path, _entry, case, text = RUNTIME_CANCEL[runtime]
    _write(root, path, text.replace(case, "renamed_case"))
    assert run() != 0
    assert f"declares no test named [{case!r}]" in capsys.readouterr().err


def test_a_runtime_cancel_test_only_in_a_comment_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, _entry, case, text = RUNTIME_CANCEL["wasm-js"]
    commented = "".join(f"// {line}\n" for line in text.splitlines())
    _write(root, path, commented + "stream();\n")
    assert run() != 0
    assert f"declares no test named [{case!r}]" in capsys.readouterr().err


def test_a_runtime_cancel_test_that_never_calls_the_entry_fails(fake_repo, capsys) -> None:
    root, run = fake_repo
    path, entry, _case, text = RUNTIME_CANCEL["go"]
    _write(root, path, text.replace("Stream()", "Other()"))
    assert run() != 0
    assert f"never calls {entry!r}" in capsys.readouterr().err


def test_a_cancel_runtime_outside_applies_to_fails(fake_repo, capsys) -> None:
    # Like [inference_count]: the runtimes come from [meta].applies_to /
    # [runtime_labels] (the registry), not from a key list of the gate's own.
    root, run = fake_repo
    _path, entry, case, text = RUNTIME_CANCEL["go"]
    _write(root, "src/kt/cancel_test.go", text)
    extra = [
        "[[iterator_cancel.runtimes]]",
        'runtime = "kotlin"',
        f'entry = "{entry}"',
        'how = "stop early"',
        'test = "src/kt/cancel_test.go"',
        f'test_cases = ["{case}"]',
    ]
    assert run(cancel_lines=_cancel_lines() + extra) != 0
    assert "'kotlin' is not in [meta].applies_to" in capsys.readouterr().err


def test_the_real_contract_has_a_cancel_test_for_every_runtime() -> None:
    contract = gate.tomllib.loads(gate.CONTRACT_PATH.read_text(encoding="utf-8"))
    runtimes = {e["runtime"] for e in contract["iterator_cancel"]["runtimes"]}
    assert runtimes == set(contract["meta"]["applies_to"]) - {"c-api"}
