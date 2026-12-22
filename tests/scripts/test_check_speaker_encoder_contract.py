"""Tests for scripts/check_speaker_encoder_contract.py.

Issue #1060: the gate only checked that each per-runtime test FILE existed,
so emptying the Rust golden test and the Go test left it green. It then read
the runtime tables of ``docs/reference/speaker-encoder-contract.md`` with a
hand-written list of six runtimes, and a test passed when it read any ONE of
the fixture keys and called nothing of the runtime.

The rows now live in ``docs/spec/speaker-encoder-contract.toml``
(``[[consumers]]`` for the E2E layer, ``[[mel_consumers]]`` for mel parity),
one per runtime of ``scripts/runtime_registry.py``. A covered test calls the
runtime's entry points in code and names every required fixture key.

Each case copies the real files into a temporary repository, changes one
thing, and runs the gate as a script there, so the same test runs against the
gate before and after the change.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_MD = "docs/reference/speaker-encoder-contract.md"
CONTRACT = "docs/spec/speaker-encoder-contract.toml"
REGISTRY = "scripts/runtime_registry.py"
FIXTURE = "test/fixtures/speaker_encoder_golden.json"
SCRIPTS = (
    "scripts/check_speaker_encoder_contract.py",
    "scripts/platform_utils.py",
    "scripts/gate_source.py",
    "scripts/contract_consumers.py",
    REGISTRY,
)
RUST_GOLDEN = "src/rust/piper-core/tests/test_speaker_encoder_golden.rs"
GO_GOLDEN = "src/go/piperplus/speaker_encoder_test.go"
CS_GOLDEN = "src/csharp/PiperPlus.Core.Tests/SpeakerEncoderTests.cs"
PY_E2E = "test/test_speaker_encoder_e2e.py"
GO_E2E = "src/go/piperplus/speaker_encoder_e2e_test.go"

_MD_PATH = re.compile(r"`([\w./-]+\.(?:py|rs|go|cs|js|cpp))`")


def _toml_paths() -> set[str]:
    path = REPO_ROOT / CONTRACT
    if not path.exists():
        return set()
    contract = tomllib.loads(path.read_text(encoding="utf-8"))
    paths = {
        v
        for v in contract.get("reference", {}).values()
        if isinstance(v, str) and "/" in v
    }
    for key in ("consumers", "mel_consumers"):
        for row in contract.get(key, []):
            test = row.get("test")
            paths.update(test if isinstance(test, list) else [test] if test else [])
    return paths


def _listed_paths() -> list[str]:
    text = (REPO_ROOT / CONTRACT_MD).read_text(encoding="utf-8")
    paths = set(_MD_PATH.findall(text)) | _toml_paths()
    return sorted(p for p in paths if (REPO_ROOT / p).is_file())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    files = (*SCRIPTS, CONTRACT_MD, FIXTURE, *_listed_paths())
    if (REPO_ROOT / CONTRACT).exists():
        files = (*files, CONTRACT)
    for rel in files:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dest)
    return tmp_path


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / SCRIPTS[0])],
        capture_output=True,
        text=True,
        cwd=root,
        check=False,
    )


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _contract(root: Path) -> str:
    return (root / CONTRACT).read_text(encoding="utf-8")


def _drop_rows(text: str, array: str, runtime: str | None = None) -> str:
    """Remove the ``[[array]]`` rows (all, or the one for ``runtime``)."""
    blocks = re.split(rf"(?m)^(?=\[\[{array}\]\]$)", text)
    kept = [
        b
        for b in blocks
        if not b.startswith(f"[[{array}]]")
        or (runtime is not None and f'runtime = "{runtime}"' not in b)
    ]
    out = "".join(kept)
    assert out != text, f"no [[{array}]] row matched {runtime!r}"
    return out


# ------------------------------------------------------------------ baseline


def test_the_repository_passes(repo: Path) -> None:
    result = _run(repo)
    assert result.returncode == 0, result.stderr


def test_the_live_repository_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / SCRIPTS[0])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_gate_keeps_no_runtime_list_of_its_own() -> None:
    source = (REPO_ROOT / SCRIPTS[0]).read_text(encoding="utf-8")
    assert not re.search(r"(?m)^RUNTIMES\s*=", source)
    assert "check_consumers" in source


# --------------------------------------------------------- files gutted (#1060)


def test_emptying_the_rust_and_go_golden_tests_fails(repo: Path) -> None:
    # The reproduction in Issue #1060.
    _write(repo, RUST_GOLDEN, "")
    _write(repo, GO_GOLDEN, "")
    result = _run(repo)
    assert result.returncode == 1
    assert RUST_GOLDEN in result.stderr
    assert GO_GOLDEN in result.stderr


def test_test_declarations_left_only_in_comments_fail(repo: Path) -> None:
    _write(
        repo,
        RUST_GOLDEN,
        "//! Reads test/fixtures/speaker_encoder_golden.json (mel_filterbank).\n"
        "// #[test]\n"
        "// fn mel_filterbank_matches_fixture() {}\n"
        'const FIXTURE: &str = "speaker_encoder_golden.json";\n',
    )
    result = _run(repo)
    assert result.returncode == 1
    assert RUST_GOLDEN in result.stderr


def test_a_fixture_named_only_in_a_comment_and_a_message_fails(repo: Path) -> None:
    _write(
        repo,
        GO_GOLDEN,
        "package piperplus\n\n"
        'import "testing"\n\n'
        "// Loads speaker_encoder_golden.json and checks mel_filterbank.\n"
        "func TestHannWindow(t *testing.T) {\n"
        '\tt.Log("cannot load speaker_encoder_golden.json: mel_filterbank skipped")\n'
        "}\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert GO_GOLDEN in result.stderr


def test_an_e2e_test_that_names_the_gate_only_in_its_docstring_fails(
    repo: Path,
) -> None:
    _write(
        repo,
        PY_E2E,
        '"""Reads test/fixtures/speaker_encoder_golden.json["e2e_cosine_gate"]."""\n\n'
        "\n"
        "def test_e2e_cosine():\n"
        '    path = "test/fixtures/speaker_encoder_golden.json"\n'
        "    assert path\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert PY_E2E in result.stderr


def test_a_layer2_test_that_does_not_read_the_fixture_fails(repo: Path) -> None:
    _write(
        repo,
        GO_E2E,
        "package piperplus\n\n"
        'import "testing"\n\n'
        "// e2e_cosine_gate of speaker_encoder_golden.json\n"
        "func TestSpeakerEncoderE2ECosine(t *testing.T) {\n"
        '\tt.Skip("e2e_cosine_gate not active")\n'
        "}\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert GO_E2E in result.stderr


# -------------------------------------------- a key of the layer is missing

# A Go mel test that reads the fixture and calls the production front end,
# but names only one of the layer's keys. The old gate accepted any one key.
_GO_GOLDEN_ONE_KEY = (
    "package piperplus\n\n"
    'import (\n\t"os"\n\t"testing"\n)\n\n'
    "type oneKey struct {\n"
    '\tHann []float32 `json:"hann_window"`\n'
    "}\n\n"
    "func TestGoldenOneKey(t *testing.T) {\n"
    '\t_, _ = os.ReadFile("test/fixtures/speaker_encoder_golden.json")\n'
    "\t_ = createMelFilterbank()\n"
    "\t_ = resampleLinear(nil, 48000)\n"
    "\t_ = computeMelSpectrogram(nil)\n"
    "}\n"
)


def test_a_mel_test_that_names_only_one_fixture_key_fails(repo: Path) -> None:
    _write(repo, GO_GOLDEN, _GO_GOLDEN_ONE_KEY)
    result = _run(repo)
    assert result.returncode == 1
    assert GO_GOLDEN in result.stderr
    assert "mel_filterbank" in result.stderr
    assert "test_cases" in result.stderr


def test_a_mel_test_whose_other_keys_are_only_in_comments_fails(repo: Path) -> None:
    _write(
        repo,
        GO_GOLDEN,
        _GO_GOLDEN_ONE_KEY
        + "\n// mel_filterbank and test_cases are checked elsewhere\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "mel_filterbank" in result.stderr


# ---------------------------------------------- the entry is not called

_GO_E2E_NO_ENTRY = (
    "package piperplus\n\n"
    'import (\n\t"os"\n\t"testing"\n)\n\n'
    "type gateOnly struct {\n"
    '\tGate map[string]any `json:"e2e_cosine_gate"`\n'
    "}\n\n"
    "func TestSpeakerEncoderE2ECosineGate(t *testing.T) {\n"
    '\t_, _ = os.ReadFile("test/fixtures/speaker_encoder_golden.json")\n'
    "{call}"
    "}\n"
)


def test_an_e2e_test_that_does_not_call_the_entry_fails(repo: Path) -> None:
    _write(repo, GO_E2E, _GO_E2E_NO_ENTRY.replace("{call}", ""))
    result = _run(repo)
    assert result.returncode == 1
    assert "NewSpeakerEncoder" in result.stderr
    assert "EncodeFile" in result.stderr


def test_an_entry_called_only_in_a_comment_fails(repo: Path) -> None:
    _write(
        repo,
        GO_E2E,
        _GO_E2E_NO_ENTRY.replace(
            "{call}",
            '\t// enc, _ := NewSpeakerEncoder(path); enc.EncodeFile("ref.wav")\n'
            '\tt.Log("NewSpeakerEncoder(path) then EncodeFile(wav)")\n',
        ),
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "NewSpeakerEncoder" in result.stderr


def test_a_mel_test_that_stops_calling_the_production_front_end_fails(
    repo: Path,
) -> None:
    path = repo / CS_GOLDEN
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("ComputeMelSpectrogram(", "ComputeMelSpectrogramCopy("),
        encoding="utf-8",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "ComputeMelSpectrogram" in result.stderr


# --------------------------------------------------------- rows and registry


def test_a_runtime_row_removed_from_the_contract_fails(repo: Path) -> None:
    (repo / CONTRACT).write_text(
        _drop_rows(_contract(repo), "consumers", "C# Core"), encoding="utf-8"
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "'C# Core'" in result.stderr


def test_a_mel_row_removed_from_the_contract_fails(repo: Path) -> None:
    (repo / CONTRACT).write_text(
        _drop_rows(_contract(repo), "mel_consumers", "Go runtime"), encoding="utf-8"
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "'Go runtime'" in result.stderr


def test_a_runtime_added_to_the_registry_without_a_row_fails(repo: Path) -> None:
    path = repo / REGISTRY
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            '    ("Docker webui", "docker/webui/"),\n',
            '    ("Docker webui", "docker/webui/"),\n    ("Zig runtime", "src/zig/"),\n',
        ),
        encoding="utf-8",
    )
    assert "Zig runtime" in path.read_text(encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert "Zig runtime" in result.stderr


@pytest.mark.parametrize("array", ["consumers", "mel_consumers"])
def test_zero_rows_fail(repo: Path, array: str) -> None:
    (repo / CONTRACT).write_text(_drop_rows(_contract(repo), array), encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert f"[[{array}]]" in result.stderr


def test_a_row_naming_a_missing_test_fails(repo: Path) -> None:
    (repo / CONTRACT).write_text(
        _contract(repo).replace(
            f'"{CS_GOLDEN}"',
            '"src/csharp/PiperPlus.Core.Tests/SpeakerEncoderGoldenTests.cs"',
        ),
        encoding="utf-8",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "SpeakerEncoderGoldenTests.cs" in result.stderr


def test_a_layer_without_required_keys_fails(repo: Path) -> None:
    text = _contract(repo)
    new = re.sub(
        r'(?m)^required_keys = \["hann_window".*\]$', "required_keys = []", text
    )
    assert new != text
    (repo / CONTRACT).write_text(new, encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert "required_keys" in result.stderr


def test_a_gap_row_without_a_reason_fails(repo: Path) -> None:
    text = _contract(repo)
    new = re.sub(
        r'(?ms)(\[\[consumers\]\]\nruntime = "C API"\n.*?)^reason = ".*?"\n',
        r"\1",
        text,
        count=1,
    )
    assert new != text
    (repo / CONTRACT).write_text(new, encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert "needs a reason" in result.stderr


# ------------------------------------------------------ key exceptions

CPP_GOLDEN = "src/cpp/tests/test_speaker_encoder_golden.cpp"


def test_dropping_a_key_exception_fails(repo: Path) -> None:
    text = _contract(repo)
    new = re.sub(
        r"(?ms)^\[\[layers\.mel_consumers\.exceptions\]\]\n.*?(?=^\[)", "", text
    )
    assert new != text
    (repo / CONTRACT).write_text(new, encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert CPP_GOLDEN in result.stderr
    assert "test_cases" in result.stderr


def test_a_stale_key_exception_fails(repo: Path) -> None:
    path = repo / CPP_GOLDEN
    path.write_text(
        path.read_text(encoding="utf-8")
        + '\nstatic const char* kCases = "test_cases";\n',
        encoding="utf-8",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "remove the layer's exception" in result.stderr


# ------------------------------------------- gap rows


_GAP_ROW = (
    '\n[[mel_consumers]]\nruntime = "Rust core"\nstatus = "gap"\n'
    'test = "src/rust/piper-core/tests/test_speaker_encoder_golden.rs"\n'
    'reason = "the test checks a copy of the front end."\n'
)


def _with_gap_row(root: Path) -> None:
    text = _drop_rows(_contract(root), "mel_consumers", "Rust core")
    (root / CONTRACT).write_text(text + _GAP_ROW, encoding="utf-8")


def test_a_gap_row_with_a_reason_and_no_issue_passes(repo: Path) -> None:
    _with_gap_row(repo)
    result = _run(repo)
    assert result.returncode == 0, result.stderr
