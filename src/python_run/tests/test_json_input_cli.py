"""Integration tests for `python -m piper_plus --json-input` JSONL phoneme_ids path.

PR #511 Phase 2 で `src/python_run/piper_plus/__main__.py:260-317` に追加した
JSONL phoneme_ids 経路 (G2P を bypass する cross-runtime parity contract)
を CLI subprocess で end-to-end 検証する。 Rust / Go / C# / C++ / WASM の
類似テストと対称な coverage を担保する (cross-runtime parity 監査で本経路
の Python 単独 CLI test が欠落していたため Phase 2 で追加)。

test model `test/models/multilingual-test-medium.onnx` が存在しないと
collection 時点で SKIP される。
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"

# tests/fixtures/audio-corpus/parity/phoneme_ids.jsonl の 1 行目と一致。
# fixture が更新されたら本テストも更新するよう byte-for-byte で pin。
CANONICAL_IDS = [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2]


# Tests that run the real model skip when it is absent; the parser and
# auto-name tests below need no model and always run.
requires_model = pytest.mark.skipif(
    not MODEL.exists(),
    reason=f"test model not available at {MODEL}",
)

# Shared JSONL prosody fixtures (Issue #1086,
# docs/spec/inference-input-contract.toml [prosody_features.jsonl]).
PROSODY_CASES = REPO_ROOT / "tests" / "fixtures" / "phoneme_input" / (
    "jsonl_prosody_cases.json"
)
PROSODY_JSONL = REPO_ROOT / "tests" / "fixtures" / "audio-corpus" / "parity" / (
    "prosody_phoneme_ids.jsonl"
)


def _run_piper(args, stdin_text: str | bytes, *, binary: bool = False):
    """Spawn `python -m piper_plus <args>` with stdin piped."""
    kwargs = {
        "input": stdin_text,
        "capture_output": True,
        "timeout": 120,
        "check": False,
    }
    if not binary:
        kwargs["text"] = True
    return subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [sys.executable, "-m", "piper_plus", *args],
        **kwargs,
    )


def _read_wav_meta(path: Path) -> dict:
    with wave.open(str(path), "rb") as wf:
        return {
            "channels": wf.getnchannels(),
            "sample_width": wf.getsampwidth(),
            "sample_rate": wf.getframerate(),
            "frames": wf.getnframes(),
        }


@requires_model
def test_json_input_writes_valid_wav_file(tmp_path):
    """`--json-input` で 1 行 JSONL を受け、 `--output_file` に WAV を書く."""
    out = tmp_path / "out.wav"
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
    proc = _run_piper(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists(), proc.stderr
    meta = _read_wav_meta(out)
    assert meta["channels"] == 1
    assert meta["sample_width"] == 2
    assert meta["sample_rate"] == 22050
    assert meta["frames"] > 0


@requires_model
def test_json_input_to_stdout_sink(tmp_path):
    """`--output_file -` で stdout に RIFF/WAVE バイナリを書く.

    `__main__.py:269-273` の `config.output_file != "-"` 判定で
    single_output=None に落ち、 stdout sink ブランチに合流する。
    """
    line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
    proc = _run_piper(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            "-",
        ],
        stdin_text=(line + "\n").encode("utf-8"),
        binary=True,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert proc.stdout.startswith(b"RIFF"), (
        f"stdout must contain a WAV with a RIFF header; got {proc.stdout[:8]!r}"
    )
    assert proc.stdout[8:12] == b"WAVE"
    # data chunk size (44-byte standard header) と body の整合性を pin
    declared_size = struct.unpack_from("<I", proc.stdout, 40)[0]
    assert len(proc.stdout) - 44 == declared_size


@requires_model
def test_json_input_per_line_output_file_overrides_cli_flag(tmp_path):
    """JSONL の `output_file` field は CLI `--output_file` を上書きする contract.

    `__main__.py:292-295` (entry.output_file > output_dir > single_output) の
    precedence を Rust / Go / C# / C++ と対称に pin する。
    """
    cli_out = tmp_path / "should-not-be-written.wav"
    line_out = tmp_path / "per-line.wav"
    line = json.dumps(
        {
            "phoneme_ids": CANONICAL_IDS,
            "language_id": 0,
            "output_file": str(line_out),
        }
    )
    proc = _run_piper(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(cli_out),
        ],
        stdin_text=line + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert line_out.exists(), "per-line output_file must be honoured"
    meta = _read_wav_meta(line_out)
    assert meta["frames"] > 0


@requires_model
class TestJsonInputSpeakerEmbedding:
    """`--json-input` JSONL entries の `speaker_embedding` 受理 (zero-shot parity).

    Rust / Go / C# は JSONL の `speaker_embedding` field を抽出して
    `synthesize_ids_to_raw` に渡す。 Python が同 field を無視すると
    cross-runtime zero-shot parity matrix から脱落する (Issue: this gap).
    本テストは subprocess + PiperVoice.load monkeypatch で
    `__main__.py:288` の forward を pin する。
    """

    @staticmethod
    def _write_mock_sitecustomize(tmp_path: Path, kwargs_dump: Path) -> Path:
        """sitecustomize.py: PiperVoice.load を差し替え、 kwargs を JSON dump する."""
        site_dir = tmp_path / "sitepkg"
        site_dir.mkdir()
        helper = site_dir / "sitecustomize.py"
        helper.write_text(
            f"""
import json
from pathlib import Path

import piper_plus
from piper_plus.inference_config import InferenceConfig as _IC

_DUMP = Path(r{str(kwargs_dump)!r})


class _FakeConfig:
    sample_rate = 22050
    num_symbols = 256
    num_speakers = 1
    language_id_map = None


class _FakeVoice:
    def __init__(self):
        self.config = _FakeConfig()

    def synthesize_ids_to_raw(self, phoneme_ids, **kwargs):
        record = {{
            "phoneme_ids": list(phoneme_ids),
            "speaker_id": kwargs.get("speaker_id"),
            "language_id": kwargs.get("language_id"),
        }}
        emb = kwargs.get("speaker_embedding")
        if emb is None:
            record["speaker_embedding"] = None
        else:
            import numpy as _np
            arr = _np.asarray(emb)
            record["speaker_embedding"] = {{
                "is_ndarray": isinstance(emb, _np.ndarray),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "first": float(arr.reshape(-1)[0]) if arr.size else None,
            }}
        _DUMP.write_text(json.dumps(record))
        # 16-bit PCM zeros, 100 samples
        return b"\\x00\\x00" * 100


def _fake_load(model_path, config_path=None, use_cuda=False):
    return _FakeVoice()


piper_plus.PiperVoice.load = staticmethod(_fake_load)
# Re-bind the name imported into piper_plus.__main__ if already imported
try:
    import piper_plus.__main__ as _m
    _m.PiperVoice = piper_plus.PiperVoice
except Exception:
    pass
""",
            encoding="utf-8",
        )
        return site_dir

    def _run_with_mock(
        self, tmp_path: Path, line: str, out_file: Path
    ) -> tuple[subprocess.CompletedProcess, dict]:
        kwargs_dump = tmp_path / "kwargs.json"
        site_dir = self._write_mock_sitecustomize(tmp_path, kwargs_dump)

        # sitecustomize runs before `-m` puts the working directory on
        # sys.path, so the package root is listed explicitly. Without it the
        # import only worked while PYTHONPATH was empty (the trailing empty
        # entry stands for the working directory); otherwise the ImportError
        # in sitecustomize was swallowed and the real voice ran unmocked.
        env = {
            **dict(__import__("os").environ),
            "PYTHONPATH": __import__("os").pathsep.join(
                [
                    str(site_dir),
                    str(Path(__file__).resolve().parents[1]),
                    __import__("os").environ.get("PYTHONPATH", ""),
                ]
            ),
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "piper_plus",
                "--model",
                str(MODEL),
                "--config",
                str(CONFIG),
                "--json-input",
                "--output_file",
                str(out_file),
            ],
            input=line + "\n",
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )
        recorded = json.loads(kwargs_dump.read_text()) if kwargs_dump.exists() else {}
        return proc, recorded

    def test_speaker_embedding_field_extracted_from_jsonl(self, tmp_path):
        """JSONL entry の `speaker_embedding` (192-dim) が voice 呼び出しに forward される."""
        out = tmp_path / "out.wav"
        embedding = [0.0] * 192
        line = json.dumps(
            {
                "phoneme_ids": CANONICAL_IDS,
                "speaker_embedding": embedding,
            }
        )
        proc, recorded = self._run_with_mock(tmp_path, line, out)
        assert proc.returncode == 0, proc.stderr
        assert recorded.get("phoneme_ids") == CANONICAL_IDS
        emb_record = recorded.get("speaker_embedding")
        assert emb_record is not None, (
            "speaker_embedding field was not forwarded to voice call; "
            "JSON input path drops entry['speaker_embedding']"
        )
        assert emb_record["is_ndarray"] is True
        # flatten 後 192 要素であること (shape は (192,) または (1,192) を許容)
        flat_size = 1
        for d in emb_record["shape"]:
            flat_size *= d
        assert flat_size == 192, (
            f"expected 192 elements, got shape {emb_record['shape']}"
        )
        assert emb_record["first"] == 0.0

    def test_speaker_embedding_missing_field_uses_speaker_id(self, tmp_path):
        """speaker_embedding 未指定なら speaker_id 経路を維持 (後方互換)."""
        out = tmp_path / "out.wav"
        line = json.dumps(
            {
                "phoneme_ids": CANONICAL_IDS,
                "speaker_id": 0,
                "language_id": 0,
            }
        )
        proc, recorded = self._run_with_mock(tmp_path, line, out)
        assert proc.returncode == 0, proc.stderr
        assert recorded.get("speaker_id") == 0
        assert recorded.get("speaker_embedding") is None


@requires_model
def test_json_input_multi_line_directory_mode(tmp_path):
    """`--output_dir` mode で複数行 JSONL を受け、 1 行 1 WAV を書く."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    lines = [
        json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0}),
        json.dumps({"phoneme_ids": [1, 10, 2], "language_id": 0}),  # minimal
    ]
    proc = _run_piper(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_dir",
            str(out_dir),
        ],
        stdin_text="\n".join(lines) + "\n",
    )
    assert proc.returncode == 0, proc.stderr
    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 2, f"expected 2 WAVs, got {wavs}"
    for w in wavs:
        assert _read_wav_meta(w)["frames"] > 0


# ---------------------------------------------------------------------------
# Auto-generated output names must not collide (issue #696)
# ---------------------------------------------------------------------------


def test_output_dir_names_are_unique_under_a_coarse_clock(monkeypatch, tmp_path):
    """Two utterances finishing in the same clock tick must not overwrite.

    ``--output_dir`` names each file from a timestamp alone. On CPython 3.12
    for Windows ``time.monotonic()`` is backed by ``GetTickCount64`` with a
    ~15.6 ms resolution, so two short utterances routinely land in the same
    tick, the second file gets the first one's name, and the first output is
    gone -- with exit code 0 and a "Wrote ..." line for both.

    The clock is pinned to a single value here rather than relying on a real
    coarse platform: that reproduces the collision deterministically on every
    OS, which is what the Windows-only flake could not do.
    """
    from piper_plus import __main__ as cli

    monkeypatch.setattr(cli.time, "monotonic_ns", lambda: 332234000000)

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    names = {cli._auto_output_name(out_dir) for _ in range(5)}

    assert len(names) == 5, (
        f"expected 5 distinct names from one clock value, got {len(names)}: "
        f"{sorted(str(n) for n in names)}"
    )
    for name in names:
        assert name.parent == out_dir
        assert name.suffix == ".wav"


def test_auto_output_names_sort_in_creation_order(monkeypatch, tmp_path):
    """The names must still sort chronologically.

    The timestamp prefix is what makes ``sorted(out_dir.glob("*.wav"))`` line
    up with the input order, so the uniqueness suffix has to be zero-padded
    rather than appended as a bare integer -- otherwise index 10 sorts before
    index 2.
    """
    from piper_plus import __main__ as cli

    clock = {"t": 1000}
    monkeypatch.setattr(cli.time, "monotonic_ns", lambda: clock["t"])

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    names = [cli._auto_output_name(out_dir) for _ in range(12)]
    assert [str(n) for n in names] == sorted(str(n) for n in names), (
        "auto-generated names must sort in creation order; got "
        f"{[n.name for n in names]}"
    )


# ---------------------------------------------------------------------------
# prosody_features in JSONL (Issue #1086)
# ---------------------------------------------------------------------------


def _prosody_cases() -> dict:
    return json.loads(PROSODY_CASES.read_text(encoding="utf-8"))


def _case_ids(kind: str) -> list[str]:
    return [case["name"] for case in _prosody_cases()[kind]]


class TestParseProsodyFeatures:
    """Every case of jsonl_prosody_cases.json against the CLI's parser."""

    @pytest.mark.parametrize("name", _case_ids("valid"))
    def test_valid_case(self, name):
        from piper_plus.jsonl_input import parse_prosody_features

        case = next(c for c in _prosody_cases()["valid"] if c["name"] == name)
        rows = parse_prosody_features(json.loads(case["line"]))
        assert rows == case["expected"]

    @pytest.mark.parametrize("name", _case_ids("invalid"))
    def test_invalid_case(self, name):
        from piper_plus.jsonl_input import parse_prosody_features

        case = next(c for c in _prosody_cases()["invalid"] if c["name"] == name)
        with pytest.raises(ValueError) as excinfo:
            parse_prosody_features(json.loads(case["line"]))
        message = str(excinfo.value)
        assert case["error_code"] in message
        assert message.startswith("piper-plus: prosody_features: ")

    def test_text_line_ignores_field(self):
        """A `text` line (no phoneme_ids) does not validate prosody_features."""
        from piper_plus.jsonl_input import parse_prosody_features

        entry = {"text": "hello", "prosody_features": "not a list"}
        assert parse_prosody_features(entry) is None

    def test_bool_is_not_an_integer(self):
        from piper_plus.jsonl_input import parse_prosody_features

        entry = {"phoneme_ids": [1, 2], "prosody_features": [[0, 0, 0], [True, 0, 0]]}
        with pytest.raises(ValueError, match="invalid-element"):
            parse_prosody_features(entry)


def _write_mock_voice_site(tmp_path: Path, dump: Path) -> Path:
    """sitecustomize.py that swaps PiperVoice.load for a recorder."""
    site_dir = tmp_path / "sitepkg"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        f"""
import json
from pathlib import Path

import piper_plus

_DUMP = Path(r{str(dump)!r})


class _FakeConfig:
    sample_rate = 22050
    num_symbols = 256
    num_speakers = 1
    language_id_map = None


class _FakeVoice:
    def __init__(self):
        self.config = _FakeConfig()

    def synthesize_ids_to_raw(self, phoneme_ids, **kwargs):
        rows = kwargs.get("prosody_features")
        with _DUMP.open("a", encoding="utf-8") as f:
            f.write(json.dumps(None if rows is None else [list(r) for r in rows]))
            f.write("\\n")
        return b"\\x00\\x00" * 100


def _fake_load(model_path, config_path=None, use_cuda=False):
    return _FakeVoice()


piper_plus.PiperVoice.load = staticmethod(_fake_load)
""",
        encoding="utf-8",
    )
    return site_dir


def _run_cli_with_mock(tmp_path: Path, stdin_text: str):
    import os

    dump = tmp_path / "prosody-calls.jsonl"
    site_dir = _write_mock_voice_site(tmp_path, dump)
    # The CLI only checks that --model exists; the mocked load never reads it.
    model = tmp_path / "unused.onnx"
    model.write_bytes(b"")
    (tmp_path / "unused.onnx.json").write_text("{}", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [
                str(site_dir),
                str(Path(__file__).resolve().parents[1]),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    }
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [
            sys.executable,
            "-m",
            "piper_plus",
            "--model",
            str(tmp_path / "unused.onnx"),
            "--config",
            str(tmp_path / "unused.onnx.json"),
            "--json-input",
            "--output_dir",
            str(tmp_path / "out"),
        ],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    calls = (
        [json.loads(line) for line in dump.read_text("utf-8").splitlines()]
        if dump.exists()
        else []
    )
    return proc, calls


class TestJsonInputProsodyForwarding:
    """The CLI hands the decoded rows to synthesize_ids_to_raw (mocked voice)."""

    def test_rows_forwarded_for_every_form(self, tmp_path):
        expected = _prosody_cases()["valid"][0]["expected"]
        proc, calls = _run_cli_with_mock(
            tmp_path, PROSODY_JSONL.read_text(encoding="utf-8")
        )
        assert proc.returncode == 0, proc.stderr
        assert calls == [expected, expected, expected]

    def test_absent_field_forwards_none(self, tmp_path):
        line = json.dumps({"phoneme_ids": CANONICAL_IDS, "language_id": 0})
        proc, calls = _run_cli_with_mock(tmp_path, line + "\n")
        assert proc.returncode == 0, proc.stderr
        assert calls == [None]

    def test_invalid_line_fails_with_code(self, tmp_path):
        case = next(
            c
            for c in _prosody_cases()["invalid"]
            if c["error_code"] == "wrong-shape-time-dim"
        )
        proc, calls = _run_cli_with_mock(tmp_path, case["line"] + "\n")
        assert proc.returncode != 0
        assert "wrong-shape-time-dim" in proc.stderr
        assert calls == []


@requires_model
def test_json_input_prosody_audio_end_to_end(tmp_path):
    """prosody_phoneme_ids.jsonl: three forms -> identical audio, != no prosody.

    test/models/multilingual-test-medium.onnx declares the prosody_features
    input. With noise 0 the three lines (object / array / mixed with null)
    decode to the same rows and must write byte-identical audio; the same ids
    without prosody must sound different, which proves the rows reach ONNX.
    """
    lines = PROSODY_JSONL.read_text(encoding="utf-8").splitlines()
    plain = json.loads(lines[0])
    del plain["prosody_features"]
    stdin_text = "\n".join([*lines, json.dumps(plain)]) + "\n"

    out_dir = tmp_path / "out"
    proc = _run_piper(
        [
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_dir",
            str(out_dir),
            "--noise_scale",
            "0",
            "--noise_w",
            "0",
            "--length_scale",
            "1",
        ],
        stdin_text=stdin_text,
    )
    assert proc.returncode == 0, proc.stderr
    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 4, f"expected 4 WAVs, got {wavs}"

    def frames(path: Path) -> bytes:
        with wave.open(str(path), "rb") as wf:
            return wf.readframes(wf.getnframes())

    audio = [frames(w) for w in wavs]
    assert audio[0], "prosody audio must not be empty"
    assert audio[0] == audio[1] == audio[2], (
        "object / array / mixed-null forms must produce identical audio"
    )
    assert audio[0] != audio[3], (
        "audio with prosody must differ from the same ids without prosody"
    )
