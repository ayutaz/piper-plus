"""``piper-plus --language`` selects the language that reads text input (#1006).

A single-language Latin-script model (``language_id_map = {"es": 0}``, as
``piper_train.preprocess`` builds for ``es`` / ``fr`` / ``pt`` / ``sv``)
must be phonemized with its own rules. Without a language the Python runtime
reads Latin text as English, so the CLI needs a way to pass the language.

The tests run ``piper_plus.__main__.main()`` in-process against a real
:class:`PiperVoice` whose ONNX inference is stubbed out, so the phonemes the
CLI produces are the ones the real G2P returns. No model file is needed.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

import piper_plus.__main__ as cli  # noqa: E402
from piper_plus import PiperVoice  # noqa: E402
from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.inference_config import InferenceConfig  # noqa: E402


# Words that the Spanish and English rules read differently ("j" is /x/ in
# Spanish, "ll" is /ʝ/, the final vowels are not reduced).
TEXT = "Hola jamón y llave"


def _make_voice(language_id_map: dict[str, int] | None) -> PiperVoice:
    config = PiperConfig(
        num_symbols=256,
        num_speakers=1,
        sample_rate=22050,
        length_scale=1.0,
        noise_scale=0.667,
        noise_w=0.8,
        phoneme_id_map={"_": [0], "^": [1], "$": [2]},
        phoneme_type=PhonemeType.MULTILINGUAL,
        num_languages=len(language_id_map) if language_id_map else 1,
        language_id_map=language_id_map,
    )
    # Phonemization never touches the ONNX session.
    return PiperVoice(session=None, config=config)  # type: ignore[arg-type]


class _Recorder:
    """Stub out inference and record what the CLI asked to synthesize."""

    def __init__(self, voice: PiperVoice, monkeypatch: pytest.MonkeyPatch) -> None:
        self.phonemes: list[list[str]] = []
        self.language_ids: list[int | None] = []

        def _phonemes_to_ids(phonemes: list[str]) -> list[int]:
            self.phonemes.append(list(phonemes))
            return [1, 0, 2]

        def _synthesize_ids_to_raw(phoneme_ids, **kwargs) -> bytes:
            self.language_ids.append(kwargs.get("language_id"))
            return b"\x00\x00" * 8

        monkeypatch.setattr(voice, "phonemes_to_ids", _phonemes_to_ids)
        monkeypatch.setattr(voice, "synthesize_ids_to_raw", _synthesize_ids_to_raw)
        monkeypatch.setattr(PiperVoice, "load", staticmethod(lambda *a, **k: voice))


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    # ``main()`` only checks that the path exists; PiperVoice.load is stubbed.
    model = tmp_path / "model.onnx"
    model.touch()
    return model


def _run_cli(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["piper-plus", *argv])
    cli.main()


def _expected(voice: PiperVoice, language_id: int | None) -> list[list[str]]:
    return voice.phonemize(TEXT, language_id=language_id)


# ---------------------------------------------------------------------------
# Text input routes --language through every synthesis path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_mode", ["file", "dir", "raw"])
def test_language_selects_spanish_rules(
    monkeypatch, tmp_path, model_file, capsysbinary, output_mode
):
    voice = _make_voice({"es": 0})
    spanish = _expected(voice, 0)
    english = _expected(voice, None)
    assert spanish != english, "test text must read differently in es and en"

    rec = _Recorder(voice, monkeypatch)
    argv = ["-m", str(model_file), "--language", "es", TEXT]
    if output_mode == "file":
        argv += ["-f", str(tmp_path / "out.wav")]
    elif output_mode == "dir":
        argv += ["-d", str(tmp_path / "out")]
    else:
        argv += ["--output-raw"]
    _run_cli(monkeypatch, argv)

    assert rec.phonemes == spanish
    assert rec.language_ids and set(rec.language_ids) == {0}


@pytest.mark.parametrize("output_mode", ["file", "dir", "raw"])
def test_without_language_keeps_english_default(
    monkeypatch, tmp_path, model_file, capsysbinary, output_mode
):
    voice = _make_voice({"es": 0})
    english = _expected(voice, None)

    rec = _Recorder(voice, monkeypatch)
    argv = ["-m", str(model_file), TEXT]
    if output_mode == "file":
        argv += ["-f", str(tmp_path / "out.wav")]
    elif output_mode == "dir":
        argv += ["-d", str(tmp_path / "out")]
    else:
        argv += ["--output-raw"]
    _run_cli(monkeypatch, argv)

    assert rec.phonemes == english
    assert rec.language_ids and set(rec.language_ids) == {None}


def test_language_writes_a_wav_file(monkeypatch, tmp_path, model_file):
    voice = _make_voice({"es": 0})
    _Recorder(voice, monkeypatch)
    out = tmp_path / "out.wav"
    _run_cli(
        monkeypatch, ["-m", str(model_file), "--language", "es", TEXT, "-f", str(out)]
    )
    with wave.open(str(out), "rb") as wav_file:
        assert wav_file.getframerate() == 22050
        assert wav_file.getnframes() > 0


def test_language_in_multilingual_map(monkeypatch, tmp_path, model_file):
    voice = _make_voice({"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5})
    rec = _Recorder(voice, monkeypatch)
    _run_cli(
        monkeypatch,
        [
            "-m",
            str(model_file),
            "--language",
            "es",
            TEXT,
            "-f",
            str(tmp_path / "o.wav"),
        ],
    )
    assert rec.phonemes == _expected(voice, 3)
    assert set(rec.language_ids) == {3}


def test_numeric_language_id_is_accepted(monkeypatch, tmp_path, model_file):
    """A numeric id is accepted like the C++ CLI's ``--language``."""
    voice = _make_voice({"ja": 0, "es": 1})
    rec = _Recorder(voice, monkeypatch)
    _run_cli(
        monkeypatch,
        ["-m", str(model_file), "--language", "1", TEXT, "-f", str(tmp_path / "o.wav")],
    )
    assert rec.phonemes == _expected(voice, 1)
    assert set(rec.language_ids) == {1}


# ---------------------------------------------------------------------------
# Unknown languages stop with a clear error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language_id_map", "value", "message"),
    [
        ({"es": 0}, "fr", "'fr' is not in this model's language_id_map"),
        ({"es": 0}, "7", "language id 7 is not in this model's language_id_map"),
        (None, "es", "the model config has no language_id_map"),
    ],
)
def test_unknown_language_errors(
    monkeypatch, tmp_path, model_file, capsys, language_id_map, value, message
):
    voice = _make_voice(language_id_map)
    rec = _Recorder(voice, monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _run_cli(
            monkeypatch,
            [
                "-m",
                str(model_file),
                "--language",
                value,
                TEXT,
                "-f",
                str(tmp_path / "o.wav"),
            ],
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert rec.phonemes == []
    assert not (tmp_path / "o.wav").exists()


def test_unknown_language_lists_available_codes(monkeypatch, model_file, capsys):
    voice = _make_voice({"es": 0, "pt": 1})
    _Recorder(voice, monkeypatch)
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, ["-m", str(model_file), "--language", "fr", TEXT])
    assert "available: es, pt" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# --json-input: --language is the default for lines without language_id
# ---------------------------------------------------------------------------


def test_json_input_uses_language_as_default(monkeypatch, tmp_path, model_file):
    voice = _make_voice({"ja": 0, "es": 1})
    rec = _Recorder(voice, monkeypatch)
    lines = [
        json.dumps({"phoneme_ids": [1, 0, 2], "output_file": str(tmp_path / "a.wav")}),
        json.dumps(
            {
                "phoneme_ids": [1, 0, 2],
                "language_id": 0,
                "output_file": str(tmp_path / "b.wav"),
            }
        ),
    ]
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines) + "\n"))
    _run_cli(monkeypatch, ["-m", str(model_file), "--json-input", "--language", "es"])
    assert rec.language_ids == [1, 0]


# ---------------------------------------------------------------------------
# InferenceConfig
# ---------------------------------------------------------------------------


def test_to_synthesize_args_carries_language_id():
    config = InferenceConfig(model_path="m.onnx", language_id=3)
    assert config.to_synthesize_args()["language_id"] == 3


def test_to_synthesize_args_omits_language_id_by_default():
    config = InferenceConfig(model_path="m.onnx")
    assert "language_id" not in config.to_synthesize_args()
