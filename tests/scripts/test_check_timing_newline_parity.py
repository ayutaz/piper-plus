"""Self-tests for ``scripts/check_timing_newline_parity.py``.

The gate decides, per runtime, whether the code that writes timing output
forces LF. It used to match patterns anywhere in the file, so a comment that
still named the idiom kept it green after the code was gone, and for C++ it
looked at the ``timingFile`` stream only (Issue #1060). Each case below copies
the six real files into a temporary root, makes the change the issue
describes, and expects the gate to fail.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_timing_newline_parity.py"

FILES = {
    "python": "src/python_run/piper_plus/timing.py",
    "rust": "src/rust/piper-core/src/timing.rs",
    "go": "src/go/piperplus/timing.go",
    "js": "src/wasm/openjtalk-web/src/timing.js",
    "csharp": "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
    "cpp": "src/cpp/main.cpp",
    "cpp_writer": "src/cpp/cli_output_file.hpp",
}


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_timing_newline_parity", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for rel in FILES.values():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, dest)
    return tmp_path


def _run(gate, root: Path, capsys) -> tuple[int, str]:
    rc = gate.main(["--root", str(root)])
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def _edit(root: Path, runtime: str, old: str, new: str, count: int = 1) -> None:
    path = root / FILES[runtime]
    text = path.read_text(encoding="utf-8")
    assert text.count(old) >= count, (runtime, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def _write(root: Path, runtime: str, text: str) -> None:
    (root / FILES[runtime]).write_text(text, encoding="utf-8")


def test_the_repository_passes(gate, capsys) -> None:
    rc, out = _run(gate, REPO_ROOT, capsys)
    assert rc == 0, out


def test_a_copy_of_the_repository_passes(gate, repo: Path, capsys) -> None:
    rc, out = _run(gate, repo, capsys)
    assert rc == 0, out


# ---- C++: every ofstream, not only timingFile; the writer opens binary ----

_TIMING_WRITE = (
    'piper_plus::writeOutput("output-timing", runConfig.outputTimingGiven, '
    "timingFile.str());"
)


def test_cpp_an_ofstream_without_binary_fails(gate, repo: Path, capsys) -> None:
    _edit(
        repo,
        "cpp",
        _TIMING_WRITE,
        _TIMING_WRITE + "\n          std::ofstream audioFile(outputPath.string());",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "cpp" in out and "audioFile" in out, out


def test_cpp_a_stream_opened_later_without_binary_fails(
    gate, repo: Path, capsys
) -> None:
    _edit(
        repo,
        "cpp",
        _TIMING_WRITE,
        _TIMING_WRITE + "\n          std::ofstream extraFile;\n"
        "          extraFile.open(runConfig.outputTimingPath.value());",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "extraFile" in out, out


def test_cpp_without_a_timing_write_fails(gate, repo: Path, capsys) -> None:
    _edit(
        repo,
        "cpp",
        _TIMING_WRITE,
        "// " + _TIMING_WRITE + "\n          std::cout << timingFile.str();",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "outputTimingPath" in out, out


def test_cpp_a_binary_timing_ofstream_still_passes(gate, repo: Path, capsys) -> None:
    _edit(
        repo,
        "cpp",
        _TIMING_WRITE,
        "std::ofstream timingOut(runConfig.outputTimingPath.value(), std::ios::binary);\n"
        "          timingOut << timingFile.str();",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 0, out


def test_cpp_writer_without_o_binary_fails(gate, repo: Path, capsys) -> None:
    _edit(repo, "cpp_writer", "| _O_BINARY ", "")
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "_O_BINARY" in out and "cli_output_file.hpp" in out, out


def test_cpp_writer_o_binary_only_in_a_comment_fails(gate, repo: Path, capsys) -> None:
    _edit(repo, "cpp_writer", "| _O_BINARY ", "/* | _O_BINARY */ ")
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "_O_BINARY" in out, out


# ---- Python / Rust / Go / JS: LF must be a literal in code ----------------


@pytest.mark.parametrize(
    ("runtime", "text"),
    [
        (
            "python",
            '"""Rows are joined with "\\n" (LF)."""\n\n'
            '# sep = "\\n"\n'
            "def format_tsv(rows, sep):\n"
            "    return sep.join(rows)\n",
        ),
        (
            "rust",
            '//! Rows end in "\\n".\n'
            '/// write!(out, "{}\\n", row)\n'
            "pub fn format_tsv(rows: &[String], sep: &str) -> String {\n"
            "    rows.join(sep)\n"
            "}\n",
        ),
        (
            "go",
            "package piperplus\n\n"
            '// Rows end in "\\n".\n'
            "func FormatTSV(rows []string, sep string) string {\n"
            "\treturn strings.Join(rows, sep)\n"
            "}\n",
        ),
        (
            "js",
            '/** Rows end in "\\n". */\n'
            '// return rows.join("\\n")\n'
            "export function formatTsv(rows, sep) {\n"
            "  return rows.join(sep);\n"
            "}\n",
        ),
    ],
)
def test_lf_only_in_comments_fails(
    gate, repo: Path, capsys, runtime: str, text: str
) -> None:
    _write(repo, runtime, text)
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert f"{runtime} (" in out, out


def test_an_escaped_backslash_n_is_not_lf(gate, repo: Path, capsys) -> None:
    # "\\n" writes a backslash and an n, not a line feed.
    _write(
        repo,
        "go",
        "package piperplus\n\n"
        "func FormatTSV(rows []string) string {\n"
        '\treturn strings.Join(rows, "\\\\n")\n'
        "}\n",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "go (" in out, out


def test_js_os_eol_in_code_fails(gate, repo: Path, capsys) -> None:
    path = repo / FILES["js"]
    path.write_text(
        'import os from "node:os";\n'
        + path.read_text(encoding="utf-8").replace(
            'return rows.join("\\n") + "\\n";', "return rows.join(os.EOL) + os.EOL;"
        ),
        encoding="utf-8",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "js (" in out, out


def test_js_os_eol_in_a_comment_passes(gate, repo: Path, capsys) -> None:
    path = repo / FILES["js"]
    path.write_text(
        "// Not os.EOL: require('os') would make this platform-dependent.\n"
        + path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 0, out


# ---- C#: the NewLine pins and the ForceLf wrapping -------------------------


def test_csharp_writer_newline_only_in_a_comment_fails(
    gate, repo: Path, capsys
) -> None:
    _edit(
        repo,
        "csharp",
        '        writer.NewLine = "\\n";\n',
        '        // writer.NewLine = "\\n";\n',
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "csharp" in out and "NewLine" in out, out


def test_csharp_json_newline_only_in_a_comment_fails(gate, repo: Path, capsys) -> None:
    _edit(
        repo,
        "csharp",
        '[JsonSourceGenerationOptions(WriteIndented = true, NewLine = "\\n")]',
        '// [JsonSourceGenerationOptions(WriteIndented = true, NewLine = "\\n")]\n'
        "[JsonSourceGenerationOptions(WriteIndented = true)]",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "csharp" in out, out


def test_csharp_an_unwrapped_writer_fails(gate, repo: Path, capsys) -> None:
    # A space before the parenthesis used to hide the construction site.
    _edit(
        repo,
        "csharp",
        "        using var writer = ForceLf(\n"
        "            new StreamWriter(filePath, append: false, encoding: Utf8NoBom));",
        "        using var writer =\n"
        "            new StreamWriter (filePath, append: false, encoding: Utf8NoBom);",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert "ForceLf" in out, out


def test_csharp_a_writer_named_in_a_comment_is_not_counted(
    gate, repo: Path, capsys
) -> None:
    path = repo / FILES["csharp"]
    path.write_text(
        "// Never write `new StreamWriter(path)` without ForceLf.\n"
        "// Environment.NewLine is CRLF on Windows.\n"
        + path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 0, out


def test_csharp_environment_newline_in_code_fails(gate, repo: Path, capsys) -> None:
    _edit(
        repo,
        "csharp",
        '        writer.NewLine = "\\n";\n',
        '        writer.NewLine = "\\n";\n'
        "        writer.NewLine = Environment.NewLine;\n",
    )
    rc, out = _run(gate, repo, capsys)
    assert rc == 1
    assert re.search(r"Environment", out), out
