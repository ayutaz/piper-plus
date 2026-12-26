"""``piper-plus`` CLI flags shared with the other runtimes (Issues #1084 / #1090).

``docs/spec/cli-flag-contract.toml`` requires the Python runtime CLI to
declare ``--no-warmup``, ``--custom-dict``, ``--output-timing`` and
``--timing-format`` with the meaning they have in the Rust / Go / C# / C++
CLIs:

- ``--no-warmup`` skips the ORT warmup, like ``PIPER_PLUS_DISABLE_WARMUP=1``.
- ``--custom-dict FILE`` (repeatable) rewrites the input text with a custom
  dictionary before G2P (docs/features/custom-dictionary.md).
- ``--output-timing FILE`` writes the phoneme timing in the format given by
  ``--timing-format json|tsv|srt`` (docs/features/phoneme-timing.md). With
  ``--output-dir`` each line gets its own file, ``<stem>_001<ext>``, ... as in
  the Go and C# CLIs.

The parser and text tests run ``piper_plus.__main__.main()`` in-process with
the ONNX inference stubbed out. The timing tests run ``python -m piper_plus``
against the test model, which has a ``durations`` output.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

import piper_plus.__main__ as cli  # noqa: E402
from piper_plus import PiperVoice  # noqa: E402
from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"

requires_model = pytest.mark.skipif(
    not MODEL.exists(), reason=f"test model not available at {MODEL}"
)

WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP"


def _make_voice() -> PiperVoice:
    config = PiperConfig(
        num_symbols=256,
        num_speakers=1,
        sample_rate=22050,
        length_scale=1.0,
        noise_scale=0.667,
        noise_w=0.8,
        phoneme_id_map={"_": [0], "^": [1], "$": [2]},
        phoneme_type=PhonemeType.MULTILINGUAL,
        num_languages=2,
        language_id_map={"ja": 0, "en": 1},
    )
    # Phonemization never touches the ONNX session.
    return PiperVoice(session=None, config=config)  # type: ignore[arg-type]


class _Recorder:
    """Stub out inference and record the phonemes the CLI synthesizes."""

    def __init__(self, voice: PiperVoice, monkeypatch: pytest.MonkeyPatch) -> None:
        self.phonemes: list[list[str]] = []

        def _phonemes_to_ids(phonemes: list[str]) -> list[int]:
            self.phonemes.append(list(phonemes))
            return [1, 0, 2]

        def _synthesize_ids_to_raw(phoneme_ids, **kwargs) -> bytes:
            return b"\x00\x00" * 8

        monkeypatch.setattr(voice, "phonemes_to_ids", _phonemes_to_ids)
        monkeypatch.setattr(voice, "synthesize_ids_to_raw", _synthesize_ids_to_raw)
        monkeypatch.setattr(PiperVoice, "load", staticmethod(lambda *a, **k: voice))


@pytest.fixture(autouse=True)
def _restore_warmup_env():
    # ``--no-warmup`` makes ``main()`` write PIPER_PLUS_DISABLE_WARMUP into
    # os.environ itself, outside monkeypatch, so put the old value back or
    # later tests in the same process would skip their warmup.
    before = os.environ.get(WARMUP_ENV)
    yield
    if before is None:
        os.environ.pop(WARMUP_ENV, None)
    else:
        os.environ[WARMUP_ENV] = before


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    # ``main()`` only checks that the path exists; PiperVoice.load is stubbed.
    model = tmp_path / "model.onnx"
    model.touch()
    return model


def _run_cli(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["piper-plus", *argv])
    cli.main()


def _run_piper(args: list[str], stdin_text: str = "") -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env[WARMUP_ENV] = "1"
    return subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [sys.executable, "-m", "piper_plus", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )


def _wav_ms(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnframes() / wav_file.getframerate() * 1000.0


# ---------------------------------------------------------------------------
# --no-warmup
# ---------------------------------------------------------------------------


class _Loaded(Exception):
    """Raised by the stubbed PiperVoice.load to stop main() after loading."""


def _capture_warmup_env(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    seen: list[str | None] = []

    def _load(*args, **kwargs):
        seen.append(os.environ.get(WARMUP_ENV))
        raise _Loaded

    monkeypatch.setattr(PiperVoice, "load", staticmethod(_load))
    return seen


def test_no_warmup_disables_the_warmup_when_the_model_loads(
    monkeypatch, tmp_path, model_file
):
    monkeypatch.delenv(WARMUP_ENV, raising=False)
    seen = _capture_warmup_env(monkeypatch)

    with pytest.raises(_Loaded):
        _run_cli(
            monkeypatch,
            ["-m", str(model_file), "--no-warmup", "hi", "-f", str(tmp_path / "o.wav")],
        )

    assert seen == ["1"]


def test_without_no_warmup_the_environment_is_left_alone(
    monkeypatch, tmp_path, model_file
):
    monkeypatch.delenv(WARMUP_ENV, raising=False)
    seen = _capture_warmup_env(monkeypatch)

    with pytest.raises(_Loaded):
        _run_cli(
            monkeypatch, ["-m", str(model_file), "hi", "-f", str(tmp_path / "o.wav")]
        )

    assert seen == [None]


def test_no_warmup_skips_the_warmup_inference(monkeypatch):
    """The value the CLI sets is the one the warmup reads."""
    from piper_plus.voice import _warmup_session

    monkeypatch.setenv(WARMUP_ENV, "1")
    session = MagicMock()
    _warmup_session(session)
    session.run.assert_not_called()


# ---------------------------------------------------------------------------
# --custom-dict
# ---------------------------------------------------------------------------


def _write_dict(path: Path, entries: dict) -> Path:
    path.write_text(
        json.dumps({"version": "2.0", "entries": entries}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("output_mode", ["file", "dir", "raw"])
def test_custom_dict_rewrites_the_text_before_g2p(
    monkeypatch, tmp_path, model_file, capsysbinary, output_mode
):
    voice = _make_voice()
    expected = voice.phonemize("ジーピーユーを使う")
    assert expected != voice.phonemize("GPUを使う")

    rec = _Recorder(voice, monkeypatch)
    dictionary = _write_dict(
        tmp_path / "dict.json", {"GPU": {"pronunciation": "ジーピーユー"}}
    )
    argv = ["-m", str(model_file), "--custom-dict", str(dictionary), "GPUを使う"]
    if output_mode == "file":
        argv += ["-f", str(tmp_path / "out.wav")]
    elif output_mode == "dir":
        argv += ["-d", str(tmp_path / "out")]
    else:
        argv += ["--output-raw"]
    _run_cli(monkeypatch, argv)

    assert rec.phonemes == expected


def test_custom_dict_is_repeatable(monkeypatch, tmp_path, model_file):
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)
    first = _write_dict(tmp_path / "a.json", {"GPU": "ジーピーユー"})
    second = _write_dict(tmp_path / "b.json", {"CPU": "シーピーユー"})

    _run_cli(
        monkeypatch,
        [
            "-m",
            str(model_file),
            "--custom-dict",
            str(first),
            "--custom-dict",
            str(second),
            "GPUとCPU",
            "-f",
            str(tmp_path / "out.wav"),
        ],
    )

    assert rec.phonemes == voice.phonemize("ジーピーユーとシーピーユー")


def test_custom_dict_follows_the_shared_matching_rules(
    monkeypatch, tmp_path, model_file
):
    """An ASCII key is replaced only at an ASCII letter/digit boundary."""
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)
    dictionary = _write_dict(tmp_path / "d.json", {"AI": "エーアイ"})

    _run_cli(
        monkeypatch,
        [
            "-m",
            str(model_file),
            "--custom-dict",
            str(dictionary),
            "AIとRAID",
            "-f",
            str(tmp_path / "out.wav"),
        ],
    )

    assert rec.phonemes == voice.phonemize("エーアイとRAID")


def test_custom_dict_does_not_need_piper_plus_g2p(monkeypatch, tmp_path, model_file):
    """The runtime dictionary is used, so the g2p package may be absent."""
    monkeypatch.setitem(sys.modules, "piper_plus_g2p", None)
    monkeypatch.setitem(sys.modules, "piper_plus_g2p.custom_dict", None)
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)
    dictionary = _write_dict(tmp_path / "d.json", {"GPU": "ジーピーユー"})

    _run_cli(
        monkeypatch,
        [
            "-m",
            str(model_file),
            "--custom-dict",
            str(dictionary),
            "GPUを使う",
            "-f",
            str(tmp_path / "out.wav"),
        ],
    )

    assert rec.phonemes == voice.phonemize("ジーピーユーを使う")


def test_invalid_custom_dict_is_an_error(monkeypatch, tmp_path, model_file, capsys):
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        _run_cli(
            monkeypatch,
            [
                "-m",
                str(model_file),
                "--custom-dict",
                str(broken),
                "GPU",
                "-f",
                str(tmp_path / "out.wav"),
            ],
        )

    assert excinfo.value.code != 0
    assert "broken.json" in capsys.readouterr().err
    assert rec.phonemes == []


def test_missing_custom_dict_is_an_error(monkeypatch, tmp_path, model_file, capsys):
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        _run_cli(
            monkeypatch,
            [
                "-m",
                str(model_file),
                "--custom-dict",
                str(tmp_path / "missing.json"),
                "GPU",
                "-f",
                str(tmp_path / "out.wav"),
            ],
        )

    assert excinfo.value.code != 0
    assert "missing.json" in capsys.readouterr().err
    assert rec.phonemes == []


# ---------------------------------------------------------------------------
# --output-timing / --timing-format
# ---------------------------------------------------------------------------


def test_timing_format_rejects_unknown_values(monkeypatch, model_file, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _run_cli(
            monkeypatch,
            [
                "-m",
                str(model_file),
                "--output-timing",
                "t.xml",
                "--timing-format",
                "xml",
                "hi",
            ],
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "--timing-format" in err and "invalid choice: 'xml'" in err


@pytest.mark.parametrize(
    ("mode_args", "mode_name"),
    [(["--output-raw"], "--output-raw"), (["--json-input"], "--json-input")],
)
def test_output_timing_rejects_modes_without_timing(
    monkeypatch, tmp_path, model_file, capsys, mode_args, mode_name
):
    voice = _make_voice()
    rec = _Recorder(voice, monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _run_cli(
            monkeypatch,
            [
                "-m",
                str(model_file),
                "--output-timing",
                str(tmp_path / "t.json"),
                *mode_args,
                "hi",
            ],
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert f"--output-timing cannot be combined with {mode_name}" in err
    assert rec.phonemes == []


def test_output_timing_needs_a_model_with_durations(
    monkeypatch, tmp_path, model_file, capsys
):
    """A model without a durations output: ``--output-timing`` writes the
    audio, makes no timing file, prints one ``piper-plus: durations:
    missing`` line and exits 0 (docs/spec/onnx-io-signature.toml
    [runtime_feed], the same in every runtime's CLI)."""
    voice = _make_voice()
    session = MagicMock()
    output = MagicMock()
    output.name = "output"
    session.get_outputs.return_value = [output]
    voice.session = session
    rec = _Recorder(voice, monkeypatch)
    # Inference of a graph with no durations output: audio, durations None.
    monkeypatch.setattr(
        voice,
        "_synthesize_ids_core",
        lambda phoneme_ids, **kwargs: (b"\x01\x00" * 8, None, list(phoneme_ids)),
    )

    _run_cli(
        monkeypatch,
        [
            "-m",
            str(model_file),
            "--output-timing",
            str(tmp_path / "t.json"),
            "hi",
            "-f",
            str(tmp_path / "out.wav"),
        ],
    )

    lines = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("piper-plus: durations: ")
    ]
    assert len(lines) == 1, lines
    assert lines[0].startswith("piper-plus: durations: missing")
    assert rec.phonemes != []
    assert not (tmp_path / "t.json").exists()
    assert (tmp_path / "out.wav").stat().st_size > 44
    # The filter that drops the library's durations warning is the run's
    # only: after main() returns, piper_plus.voice logs it again (an
    # in-process caller, or the next test, sees the warning).
    assert not [
        f
        for f in logging.getLogger("piper_plus.voice").filters
        if isinstance(f, cli._DropDurationsWarnings)
    ]


@requires_model
def test_output_timing_writes_json(tmp_path):
    wav = tmp_path / "out.wav"
    timing = tmp_path / "timing.json"
    proc = _run_piper(
        [
            "-m",
            str(MODEL),
            "-c",
            str(CONFIG),
            "-f",
            str(wav),
            "--output-timing",
            str(timing),
            "こんにちは。元気ですか。",
        ]
    )
    assert proc.returncode == 0, proc.stderr

    text = timing.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    data = json.loads(text)
    assert set(data) == {"phonemes", "total_duration_ms", "sample_rate"}
    assert data["sample_rate"] == 22050
    assert data["phonemes"], "timing must have phoneme entries"
    first = data["phonemes"][0]
    assert set(first) == {"phoneme", "start_ms", "end_ms", "duration_ms"}
    # total is the length of the WAV the caller receives (timing contract).
    assert data["total_duration_ms"] == pytest.approx(_wav_ms(wav), abs=0.01)
    ends = [p["end_ms"] for p in data["phonemes"]]
    assert ends == sorted(ends)
    assert ends[-1] <= data["total_duration_ms"]


@requires_model
@pytest.mark.parametrize(
    ("fmt", "check"),
    [
        ("tsv", lambda s: s.startswith("start_ms\tend_ms\tduration_ms\tphoneme\n")),
        ("srt", lambda s: s.startswith("1\n00:00:") and " --> " in s),
    ],
)
def test_timing_format_selects_the_formatter(tmp_path, fmt, check):
    timing = tmp_path / f"timing.{fmt}"
    proc = _run_piper(
        [
            "-m",
            str(MODEL),
            "-c",
            str(CONFIG),
            "-f",
            str(tmp_path / "out.wav"),
            "--output-timing",
            str(timing),
            "--timing-format",
            fmt,
            "こんにちは",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert check(timing.read_text(encoding="utf-8"))


@requires_model
def test_output_timing_with_output_dir_writes_one_file_per_line(tmp_path):
    out_dir = tmp_path / "wavs"
    timing = tmp_path / "timing.json"
    proc = _run_piper(
        [
            "-m",
            str(MODEL),
            "-c",
            str(CONFIG),
            "-d",
            str(out_dir),
            "--output-timing",
            str(timing),
        ],
        stdin_text="こんにちは\n\nさようなら\n",
    )
    assert proc.returncode == 0, proc.stderr

    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 2
    assert not timing.exists()
    for index, wav in enumerate(wavs, start=1):
        per_line = tmp_path / f"timing_{index:03d}.json"
        data = json.loads(per_line.read_text(encoding="utf-8"))
        assert data["total_duration_ms"] == pytest.approx(_wav_ms(wav), abs=0.01)
    assert not (tmp_path / "timing_003.json").exists()
