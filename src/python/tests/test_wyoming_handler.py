"""Tests for Wyoming Protocol TTS handler.

Tests the handler and helper functions in piper_wyoming without
requiring a real ONNX model or the wyoming package -- all external
dependencies are mocked.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Mock the wyoming package before importing piper_wyoming modules.
# The handler and __main__ import from wyoming at module level,
# so we inject stub modules into sys.modules first.
# ---------------------------------------------------------------------------


def _wyoming_stub_modules() -> dict[str, MagicMock]:
    """Minimal wyoming stub modules, by module name."""
    # Build a hierarchy of mock modules
    wyoming = MagicMock()

    # wyoming.info -- used by handler.py
    info_mod = MagicMock()
    info_mod.Attribution = type(
        "Attribution",
        (),
        {"__init__": lambda self, **kw: self.__dict__.update(kw)},
    )
    info_mod.TtsVoice = type(
        "TtsVoice",
        (),
        {"__init__": lambda self, **kw: self.__dict__.update(kw)},
    )
    info_mod.TtsProgram = type(
        "TtsProgram",
        (),
        {"__init__": lambda self, **kw: self.__dict__.update(kw)},
    )
    info_mod.Info = type(
        "Info",
        (),
        {"__init__": lambda self, **kw: self.__dict__.update(kw)},
    )
    info_mod.Describe = MagicMock()

    # wyoming.audio
    audio_mod = MagicMock()

    class _AudioStart:
        def __init__(self, *, rate=22050, width=2, channels=1):
            self.rate = rate
            self.width = width
            self.channels = channels

        def event(self):
            return SimpleNamespace(type="audio-start")

    class _AudioChunk:
        def __init__(self, *, audio=b"", rate=22050, width=2, channels=1):
            self.audio = audio
            self.rate = rate

        def event(self):
            return SimpleNamespace(type="audio-chunk")

    class _AudioStop:
        def event(self):
            return SimpleNamespace(type="audio-stop")

    audio_mod.AudioStart = _AudioStart
    audio_mod.AudioChunk = _AudioChunk
    audio_mod.AudioStop = _AudioStop

    # wyoming.tts
    tts_mod = MagicMock()

    class _SynthesizeVoice:
        def __init__(self, *, name=None, language=None):
            self.name = name
            self.language = language

    class _Synthesize:
        def __init__(self, *, text="", voice=None):
            self.text = text
            self.voice = voice

        def event(self):
            return SimpleNamespace(
                type="synthesize",
                data={"text": self.text},
                payload=b"",
            )

        @staticmethod
        def is_type(t):
            return t == "synthesize"

        @classmethod
        def from_event(cls, event):
            text = getattr(event, "data", {}).get("text", "")
            return cls(text=text)

    tts_mod.Synthesize = _Synthesize

    # wyoming.event
    event_mod = MagicMock()
    event_mod.Event = MagicMock()

    # wyoming.server
    server_mod = MagicMock()

    class _AsyncEventHandler:
        def __init__(self, reader, writer):
            self._reader = reader
            self._writer = writer

        async def write_event(self, event):  # pragma: no cover
            pass

    server_mod.AsyncEventHandler = _AsyncEventHandler
    server_mod.AsyncServer = MagicMock()

    # Wire up the module hierarchy
    wyoming.info = info_mod
    wyoming.audio = audio_mod
    wyoming.tts = tts_mod
    wyoming.event = event_mod
    wyoming.server = server_mod

    modules = {
        "wyoming": wyoming,
        "wyoming.info": info_mod,
        "wyoming.audio": audio_mod,
        "wyoming.tts": tts_mod,
        "wyoming.event": event_mod,
        "wyoming.server": server_mod,
    }
    return modules


# v2.0 改名で piper_wyoming.__main__ が `from piper_plus.api import PiperPlus` を行うため、
# subpackage `piper_plus.api` も stub する (only the PiperPlus class is used)。
def _piper_plus_stub_modules() -> dict[str, MagicMock]:
    pp = MagicMock()
    api = MagicMock()
    pp.api = api
    return {"piper_plus": pp, "piper_plus.api": api}


def _import_piper_wyoming(stubs: dict[str, object]):
    """Import ``piper_wyoming`` against *stubs* and keep the modules private.

    ``piper_wyoming`` binds the ``wyoming`` / ``piper_plus`` names at import.
    ``src/python/tests/test_wyoming_handler.py`` and
    ``docker/wyoming/test_integration.py`` stub them differently, so whichever
    file imported ``piper_wyoming`` first used to hand its stubs to the other
    when both ran in one process (``Info`` without ``event``, events without
    ``data``). Each file now imports its own copy of ``piper_wyoming`` with
    its own stubs and puts ``sys.modules`` back afterwards, so neither the
    stubs nor that copy reach other test modules. Tests use the returned
    modules instead of importing ``piper_wyoming`` again.
    """
    prefixes = ("wyoming", "piper_plus", "piper_wyoming")

    def _ours(name: str) -> bool:
        return any(name == p or name.startswith(p + ".") for p in prefixes)

    saved = {name: mod for name, mod in sys.modules.items() if _ours(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(stubs)
    try:
        main = importlib.import_module("piper_wyoming.__main__")
        handler = importlib.import_module("piper_wyoming.handler")
    finally:
        for name in [name for name in sys.modules if _ours(name)]:
            del sys.modules[name]
        sys.modules.update(saved)
    return main, handler


_WYOMING_MAIN, _WYOMING_HANDLER = _import_piper_wyoming(
    {**_wyoming_stub_modules(), **_piper_plus_stub_modules()}
)
PiperPlusEventHandler = _WYOMING_MAIN.PiperPlusEventHandler
build_info = _WYOMING_HANDLER.build_info
resolve_language = _WYOMING_HANDLER.resolve_language


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_piper_plus():
    """Create a mock PiperPlus instance."""
    tts = MagicMock()
    tts.sample_rate = 22050
    tts.languages = ["ja", "en", "zh", "es", "fr", "pt"]

    # Default synthesize() returns a plausible AudioResult
    result = MagicMock()
    result.sample_rate = 22050
    result.audio = np.zeros(4410, dtype=np.int16)  # ~0.2s silence
    tts.synthesize.return_value = result

    return tts


@pytest.fixture()
def make_handler(mock_piper_plus):
    """Factory for PiperPlusEventHandler instances with mock streams."""

    def _factory(*, default_language: str = "ja", speaker_id: int = 0):
        reader = AsyncMock(spec=asyncio.StreamReader)
        writer = MagicMock(spec=asyncio.StreamWriter)
        handler = PiperPlusEventHandler(
            reader,
            writer,
            tts=mock_piper_plus,
            default_language=default_language,
            speaker_id=speaker_id,
        )
        handler.write_event = AsyncMock()
        return handler

    return _factory


# ---------------------------------------------------------------------------
# TestWyomingHandler
# ---------------------------------------------------------------------------


class TestWyomingHandler:
    """Wyoming TTS handler behaviour."""

    @pytest.mark.unit
    def test_handler_creates_with_piper_plus(self, mock_piper_plus):
        """PiperPlusインスタンスで初期化されるべき."""
        reader = AsyncMock(spec=asyncio.StreamReader)
        writer = MagicMock(spec=asyncio.StreamWriter)
        handler = PiperPlusEventHandler(
            reader,
            writer,
            tts=mock_piper_plus,
            default_language="ja",
            speaker_id=0,
        )
        assert handler.tts is mock_piper_plus
        assert handler.default_language == "ja"
        assert handler.speaker_id == 0

    @pytest.mark.unit
    def test_resolve_language_returns_valid_code(self):
        """既知の言語コードで正しい値を返すべき."""
        # voice.language is set to a supported language
        event = SimpleNamespace(voice=SimpleNamespace(language="en", name=None))
        assert resolve_language(event) == "en"

        # voice.name is a bare language code
        event = SimpleNamespace(voice=SimpleNamespace(language=None, name="fr"))
        assert resolve_language(event) == "fr"

        # voice.name is "piper-plus-zh"
        event = SimpleNamespace(
            voice=SimpleNamespace(language=None, name="piper-plus-zh")
        )
        assert resolve_language(event) == "zh"

    @pytest.mark.unit
    def test_resolve_language_unknown_returns_none(self):
        """未知の言語コードでデフォルト値を返すべき."""
        # Unknown language code -> falls back to default
        event = SimpleNamespace(voice=SimpleNamespace(language="xx", name=None))
        assert resolve_language(event) == "ja"  # default

        # No voice at all
        event = SimpleNamespace(voice=None)
        assert resolve_language(event) == "ja"

        # Explicit default override
        event = SimpleNamespace(voice=None)
        assert resolve_language(event, default="en") == "en"

    @pytest.mark.unit
    def test_handler_processes_text(self, make_handler, mock_piper_plus):
        """テキスト入力でPCMバイト列を返すべき."""
        handler = make_handler()

        # Build a Synthesize-like event manually
        synth_obj = SimpleNamespace(
            text="Hello world",
            voice=SimpleNamespace(language="en", name=None),
        )
        event = SimpleNamespace(
            type="synthesize",
            data={"text": "Hello world"},
            payload=b"",
        )

        # Patch Synthesize.is_type and from_event on the handler's module
        wyoming_main = _WYOMING_MAIN

        orig_synthesize_cls = wyoming_main.Synthesize

        class _MockSynthesize:
            @staticmethod
            def is_type(t):
                return t == "synthesize"

            @classmethod
            def from_event(cls, ev):
                return synth_obj

        wyoming_main.Synthesize = _MockSynthesize
        wyoming_main.Describe = MagicMock()
        wyoming_main.Describe.is_type = MagicMock(return_value=False)

        try:
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(handler.handle_event(event))
            loop.close()
        finally:
            wyoming_main.Synthesize = orig_synthesize_cls

        assert result is True
        mock_piper_plus.synthesize.assert_called_once()
        call_args = mock_piper_plus.synthesize.call_args
        assert call_args[0][0] == "Hello world"

        # Should have written AudioStart, at least one AudioChunk, AudioStop
        event_types = [call.args[0].type for call in handler.write_event.call_args_list]
        assert "audio-start" in event_types
        assert "audio-stop" in event_types

    @pytest.mark.unit
    def test_handler_empty_text(self, make_handler, mock_piper_plus):
        """空テキストで空の応答を返すべき."""
        handler = make_handler()

        synth_obj = SimpleNamespace(
            text="",
            voice=SimpleNamespace(language="ja", name=None),
        )
        event = SimpleNamespace(
            type="synthesize",
            data={"text": ""},
            payload=b"",
        )

        wyoming_main = _WYOMING_MAIN

        orig_synthesize_cls = wyoming_main.Synthesize

        class _MockSynthesize:
            @staticmethod
            def is_type(t):
                return t == "synthesize"

            @classmethod
            def from_event(cls, ev):
                return synth_obj

        wyoming_main.Synthesize = _MockSynthesize
        wyoming_main.Describe = MagicMock()
        wyoming_main.Describe.is_type = MagicMock(return_value=False)

        try:
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(handler.handle_event(event))
            loop.close()
        finally:
            wyoming_main.Synthesize = orig_synthesize_cls

        assert result is True
        # synthesize should NOT be called for empty text
        mock_piper_plus.synthesize.assert_not_called()

        # Should still write AudioStart + AudioStop (empty audio)
        event_types = [call.args[0].type for call in handler.write_event.call_args_list]
        assert "audio-start" in event_types
        assert "audio-stop" in event_types

    @pytest.mark.unit
    def test_handler_passes_ssml_to_piper_plus_unchanged(
        self, make_handler, mock_piper_plus
    ):
        """SSML reaches PiperPlus.synthesize as it came (#1080).

        The handler does not split, strip or escape the text, so SSML is
        rendered by PiperPlus.synthesize (tests/fixtures/ssml/contract.json
        synthesis_cases; src/python_run/tests/test_piper_plus_api_ssml.py)
        and Wyoming follows the same rules without code of its own.
        """
        handler = make_handler()
        ssml = '<speak>Hello<break time="10ms"/>world. Next.</speak>'
        synth_obj = SimpleNamespace(
            text=ssml, voice=SimpleNamespace(language="en", name=None)
        )
        event = SimpleNamespace(type="synthesize", data={"text": ssml}, payload=b"")

        wyoming_main = _WYOMING_MAIN
        orig_synthesize_cls = wyoming_main.Synthesize

        class _MockSynthesize:
            @staticmethod
            def is_type(t):
                return t == "synthesize"

            @classmethod
            def from_event(cls, ev):
                return synth_obj

        wyoming_main.Synthesize = _MockSynthesize
        wyoming_main.Describe = MagicMock()
        wyoming_main.Describe.is_type = MagicMock(return_value=False)

        try:
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(handler.handle_event(event))
            loop.close()
        finally:
            wyoming_main.Synthesize = orig_synthesize_cls

        assert result is True
        mock_piper_plus.synthesize.assert_called_once()
        assert mock_piper_plus.synthesize.call_args[0][0] == ssml
        mock_piper_plus.synthesize_stream.assert_not_called()


# ---------------------------------------------------------------------------
# TestBuildInfo
# ---------------------------------------------------------------------------


class TestBuildInfo:
    """Tests for build_info() helper."""

    @pytest.mark.unit
    def test_build_info_default_languages(self):
        """デフォルトで6言語のvoiceが生成されるべき."""
        info = build_info()
        assert hasattr(info, "tts")
        program = info.tts[0]
        assert program.name == "piper-plus"
        assert len(program.voices) == 6

        voice_langs = {v.languages[0] for v in program.voices}
        assert voice_langs == {"ja", "en", "zh", "es", "fr", "pt"}

    @pytest.mark.unit
    def test_build_info_custom_languages(self):
        """カスタム言語リストで正しいvoice数になるべき."""
        info = build_info(languages=["ja", "en"])
        assert len(info.tts[0].voices) == 2

    @pytest.mark.unit
    def test_build_info_attribution(self):
        """attribution情報が正しく設定されるべき."""
        info = build_info()
        attr = info.tts[0].attribution
        assert attr.name == "piper-plus"
        assert "github.com" in attr.url

    @pytest.mark.unit
    def test_build_info_version_semantics(self):
        """TtsProgram.version はパッケージ __version__、TtsVoice.version は None であるべき.

        Wyoming 1.5.1 で Artifact.version (Optional[str]) が追加されたが、
        default 値を持たないため引数指定が実質必須。version 引数を渡さないと
        TypeError で Home Assistant 統合が停止する。

        version の意味論:
        - TtsProgram.version: サービスソフトウェアのバージョン → piper_wyoming.__version__
        - TtsVoice.version: voice モデル自身のバージョン → モデル管理していないため None

        rhasspy/wyoming-piper の慣習に準拠。HA UI で voice 一覧に同一値が
        並ぶ冗長表示を避ける目的もある。
        """
        __version__ = _WYOMING_HANDLER.__version__

        info = build_info()
        program = info.tts[0]
        # TtsProgram はサービス software のバージョン
        assert program.version == __version__
        # TtsVoice は voice モデル自身のバージョン (管理外のため None)
        for voice in program.voices:
            assert voice.version is None


# ---------------------------------------------------------------------------
# TestResolveLanguageEdgeCases
# ---------------------------------------------------------------------------


class TestResolveLanguageEdgeCases:
    """Edge cases for resolve_language()."""

    @pytest.mark.unit
    def test_voice_language_takes_priority_over_name(self):
        """voice.language が voice.name より優先されるべき."""
        event = SimpleNamespace(
            voice=SimpleNamespace(language="es", name="piper-plus-fr")
        )
        assert resolve_language(event) == "es"

    @pytest.mark.unit
    def test_unsupported_language_in_name_falls_to_default(self):
        """voice.name に未サポート言語がある場合デフォルトを返すべき."""
        event = SimpleNamespace(
            voice=SimpleNamespace(language=None, name="piper-plus-de")
        )
        assert resolve_language(event) == "ja"

    @pytest.mark.unit
    def test_empty_voice_name(self):
        """空のvoice.nameでデフォルトを返すべき."""
        event = SimpleNamespace(voice=SimpleNamespace(language=None, name=""))
        assert resolve_language(event) == "ja"


# ---------------------------------------------------------------------------
# TestWyomingMainSettings -- scales and env vars reach PiperPlus (#1071)
# ---------------------------------------------------------------------------

# The shared cases of docs/spec/inference-input-contract.toml: an explicit
# scale (flag or env var) is passed on as given, an unset one as None so that
# PiperPlus takes it from the model config's inference section.
_CONFIG_CASES_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests/fixtures/config/config_interpretation_cases.json"
)
_SCALE_CASES = json.loads(_CONFIG_CASES_PATH.read_text(encoding="utf-8"))["scales"][
    "cases"
]
_SCALE_FLAGS = {
    "noise_scale": ("--noise-scale", "PIPER_NOISE_SCALE", "noise_scale"),
    "length_scale": ("--length-scale", "PIPER_LENGTH_SCALE", "length_scale"),
    # PiperPlus names the third scale noise_scale_w.
    "noise_w": ("--noise-w", "PIPER_NOISE_W", "noise_scale_w"),
}
_WYOMING_ENV_VARS = (
    "PIPER_MODEL",
    "PIPER_LANGUAGE",
    "PIPER_SPEAKER_ID",
    "PIPER_DEVICE",
    "PIPER_PORT",
    "PIPER_NOISE_SCALE",
    "PIPER_LENGTH_SCALE",
    "PIPER_NOISE_W",
)


@pytest.fixture()
def run_main(monkeypatch):
    """Run ``piper_wyoming.__main__.main(argv)`` with PiperPlus and the
    server stubbed; return the PiperPlus call and the served URI."""
    for name in _WYOMING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    piper_plus_cls = MagicMock()
    piper_plus_cls.return_value.model_notice = None
    # The 6lang map, so main()'s --language check (Issue #1019) accepts the
    # languages these tests pass.
    piper_plus_cls.return_value.language_id_map = {
        "ja": 0,
        "en": 1,
        "zh": 2,
        "es": 3,
        "fr": 4,
        "pt": 5,
    }
    server_cls = MagicMock()
    monkeypatch.setattr(_WYOMING_MAIN, "PiperPlus", piper_plus_cls)
    monkeypatch.setattr(_WYOMING_MAIN, "AsyncServer", server_cls)
    monkeypatch.setattr(
        _WYOMING_MAIN, "asyncio", SimpleNamespace(run=lambda _coro: None)
    )
    download = MagicMock()
    pp = MagicMock()
    pp.download = download
    monkeypatch.setitem(sys.modules, "piper_plus", pp)
    monkeypatch.setitem(sys.modules, "piper_plus.download", download)

    def _run(argv: list[str]):
        # Through sys.argv, as `python -m piper_wyoming` runs it.
        monkeypatch.setattr(sys, "argv", ["piper_wyoming", *argv])
        _WYOMING_MAIN.main()
        piper_plus_cls.assert_called_once()
        server_cls.from_uri.assert_called_once()
        return piper_plus_cls.call_args, server_cls.from_uri.call_args.args[0]

    return _run


class TestWyomingMainSettings:
    """``main()`` passes the scales and the env vars on to PiperPlus."""

    @pytest.mark.unit
    @pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
    def test_scale_flags_pass_explicit_values_only(self, run_main, case):
        argv: list[str] = []
        for key, value in case["explicit"].items():
            argv += [_SCALE_FLAGS[key][0], str(value)]
        call, _uri = run_main(argv)
        for key, (_flag, _env, kwarg) in _SCALE_FLAGS.items():
            assert call.kwargs[kwarg] == case["explicit"].get(key)

    @pytest.mark.unit
    @pytest.mark.parametrize("case", _SCALE_CASES, ids=lambda c: c["name"])
    def test_scale_env_vars_pass_explicit_values_only(
        self, run_main, monkeypatch, case
    ):
        for key, value in case["explicit"].items():
            monkeypatch.setenv(_SCALE_FLAGS[key][1], str(value))
        call, _uri = run_main([])
        for key, (_flag, _env, kwarg) in _SCALE_FLAGS.items():
            assert call.kwargs[kwarg] == case["explicit"].get(key)

    @pytest.mark.unit
    def test_flag_wins_over_env_var(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_NOISE_SCALE", "0.9")
        call, _uri = run_main(["--noise-scale", "0.4"])
        assert call.kwargs["noise_scale"] == 0.4

    @pytest.mark.unit
    def test_blank_env_var_is_unset(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_NOISE_SCALE", "")
        monkeypatch.setenv("PIPER_NOISE_W", "  ")
        call, _uri = run_main([])
        assert call.kwargs["noise_scale"] is None
        assert call.kwargs["noise_scale_w"] is None

    @pytest.mark.unit
    def test_non_numeric_env_var_is_an_error(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_LENGTH_SCALE", "fast")
        with pytest.raises(SystemExit):
            run_main([])

    @pytest.mark.unit
    def test_other_env_vars_are_read(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_MODEL", "/app/models/voice.onnx")
        monkeypatch.setenv("PIPER_DEVICE", "gpu")
        monkeypatch.setenv("PIPER_PORT", "10300")
        call, uri = run_main([])
        assert call.args[0] == "/app/models/voice.onnx"
        assert call.kwargs["device"] == "gpu"
        assert uri == "tcp://0.0.0.0:10300"

    @pytest.mark.unit
    def test_language_and_speaker_env_vars(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_LANGUAGE", "en")
        monkeypatch.setenv("PIPER_SPEAKER_ID", "3")
        handler_kwargs: list[dict] = []
        monkeypatch.setattr(
            _WYOMING_MAIN,
            "partial",
            lambda _cls, **kwargs: handler_kwargs.append(kwargs),
        )
        run_main([])
        assert handler_kwargs[-1]["default_language"] == "en"
        assert handler_kwargs[-1]["speaker_id"] == 3

    @pytest.mark.unit
    def test_flags_win_over_language_and_speaker_env_vars(self, monkeypatch):
        monkeypatch.setenv("PIPER_LANGUAGE", "en")
        monkeypatch.setenv("PIPER_SPEAKER_ID", "3")
        args = _WYOMING_MAIN.parse_args(["--language", "fr", "--speaker-id", "1"])
        assert args.language == "fr"
        assert args.speaker_id == 1

    @pytest.mark.unit
    @pytest.mark.parametrize("code", ["pt-PT", "pt-br"])
    def test_pt_dialect_language_env_var(self, run_main, monkeypatch, code):
        """PIPER_LANGUAGE takes the pt dialect codes of --language (#1399)."""
        monkeypatch.setenv("PIPER_LANGUAGE", code)
        handler_kwargs: list[dict] = []
        monkeypatch.setattr(
            _WYOMING_MAIN,
            "partial",
            lambda _cls, **kwargs: handler_kwargs.append(kwargs),
        )
        run_main([])
        assert handler_kwargs[-1]["default_language"] == code

    @pytest.mark.unit
    def test_unsupported_language_env_var_is_an_error(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_LANGUAGE", "de")
        with pytest.raises(SystemExit):
            run_main([])

    @pytest.mark.unit
    def test_explicit_uri_wins_over_piper_port(self, run_main, monkeypatch):
        # The image's CMD passes --uri; PIPER_PORT must not replace it.
        monkeypatch.setenv("PIPER_PORT", "10300")
        _call, uri = run_main(["--uri", "tcp://0.0.0.0:10200"])
        assert uri == "tcp://0.0.0.0:10200"

    @pytest.mark.unit
    def test_port_flag_wins(self, run_main, monkeypatch):
        monkeypatch.setenv("PIPER_PORT", "10300")
        _call, uri = run_main(["--uri", "tcp://0.0.0.0:10200", "--port", "10400"])
        assert uri == "tcp://0.0.0.0:10400"

    @pytest.mark.unit
    def test_defaults_without_env(self, run_main):
        call, uri = run_main([])
        assert call.args[0] == "tsukuyomi"
        assert call.kwargs["device"] == "cpu"
        assert uri == "tcp://0.0.0.0:10200"


# ---------------------------------------------------------------------------
# Portuguese dialect codes (Issue #1399, docs/spec/pt-dialect-contract.toml)
# ---------------------------------------------------------------------------


_PT_CODES = ("pt", "pt-BR", "pt-br", "pt-PT", "pt-pt")


class TestPortugueseDialectCodes:
    """The five contract codes reach PiperPlus unchanged (it picks the G2P)."""

    @pytest.mark.unit
    @pytest.mark.parametrize("code", _PT_CODES)
    def test_voice_language_keeps_the_dialect_code(self, code):
        event = SimpleNamespace(voice=SimpleNamespace(language=code, name=None))
        assert resolve_language(event) == code

    @pytest.mark.unit
    @pytest.mark.parametrize("code", _PT_CODES)
    def test_voice_name_keeps_the_dialect_code(self, code):
        for name in (code, f"piper-plus-{code}"):
            event = SimpleNamespace(voice=SimpleNamespace(language=None, name=name))
            assert resolve_language(event) == code, name

    @pytest.mark.unit
    @pytest.mark.parametrize("code", ["PT-pt", "pt_PT", "pt-AO"])
    def test_other_spellings_are_not_dialect_codes(self, code):
        event = SimpleNamespace(voice=SimpleNamespace(language=code, name=None))
        assert resolve_language(event) == "ja"

    @pytest.mark.unit
    def test_describe_lists_european_portuguese_for_a_pt_model(
        self, make_handler, mock_piper_plus
    ):
        handler = make_handler()
        captured: dict = {}
        orig = _WYOMING_MAIN.build_info

        orig_describe = _WYOMING_MAIN.Describe

        def _build_info(languages=None):
            captured["languages"] = languages
            return MagicMock()

        _WYOMING_MAIN.build_info = _build_info
        _WYOMING_MAIN.Describe = MagicMock()
        _WYOMING_MAIN.Describe.is_type = MagicMock(return_value=True)
        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(
                handler.handle_event(SimpleNamespace(type="describe"))
            )
            loop.close()
        finally:
            _WYOMING_MAIN.build_info = orig
            _WYOMING_MAIN.Describe = orig_describe
        assert captured["languages"] == ["ja", "en", "zh", "es", "fr", "pt", "pt-PT"]

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("language", "language_id_map", "error"),
        [
            ("pt-PT", {"ja": 0, "pt": 5}, None),
            ("pt-pt", {"ja": 0, "pt": 5}, None),
            ("ja", {"ja": 0, "pt": 5}, None),
            ("es", {}, None),
            ("fr", {"ja": 0, "pt": 5}, "'fr' is not in this model's language_id_map"),
            ("pt-PT", {"ja": 0}, "'pt-PT' is not in this model's language_id_map"),
        ],
    )
    def test_check_default_language(self, language, language_id_map, error):
        problem = _WYOMING_HANDLER.check_default_language(language, language_id_map)
        if error is None:
            assert problem is None
        else:
            assert error in problem
            assert "available:" in problem


# ---------------------------------------------------------------------------
# main(): --language "" is no --language (Issue #1019 rule 8)
# ---------------------------------------------------------------------------


def _run_wyoming_main(monkeypatch, argv, language_id_map):
    """Run ``piper_wyoming.__main__.main`` up to the server start.

    Returns the handler keywords the server would be started with.
    """
    tts = MagicMock()
    tts.languages = sorted(language_id_map or {"ja": 0})
    tts.language_id_map = dict(language_id_map or {})
    monkeypatch.setattr(_WYOMING_MAIN, "PiperPlus", MagicMock(return_value=tts))
    server = MagicMock()
    monkeypatch.setattr(
        _WYOMING_MAIN, "AsyncServer", MagicMock(from_uri=MagicMock(return_value=server))
    )
    monkeypatch.setattr(_WYOMING_MAIN.asyncio, "run", MagicMock())
    download = SimpleNamespace(show_model_notice=lambda *_a, **_k: None)
    monkeypatch.setitem(sys.modules, "piper_plus.download", download)
    monkeypatch.setattr(sys, "argv", ["piper_wyoming", *argv])
    _WYOMING_MAIN.main()
    return server.run.call_args.args[0].keywords


@pytest.mark.unit
@pytest.mark.parametrize("language_id_map", [{"ja": 0, "en": 1}, {"en": 0}, None])
def test_main_empty_language_is_no_language(monkeypatch, caplog, language_id_map):
    caplog.set_level("WARNING")
    with_empty = _run_wyoming_main(
        monkeypatch, ["--model", "m.onnx", "--language", ""], language_id_map
    )
    without = _run_wyoming_main(monkeypatch, ["--model", "m.onnx"], language_id_map)
    assert with_empty["default_language"] == without["default_language"]
    assert not [r for r in caplog.records if "language_id_map" in r.getMessage()]


# ---------------------------------------------------------------------------
# main(): the startup --speaker-id and --language are checked (B-2)
# ---------------------------------------------------------------------------
# The shared cases tests/fixtures/onnx_io_kinds/invalid_input_cases.json
# (generated from the training-side canonical infer_onnx): a negative speaker
# id, or one >= the config's num_speakers when that is > 1, and a language
# the model's language_id_map lacks stop the server before it serves, with
# one "piper-plus: <field>: <code> (...)" line and exit 1 (a str SystemExit
# code). The Wyoming protocol has no error reply for a synthesize event, so
# a bad startup id would otherwise give empty audio on every request.
_INVALID_CASES = {
    c["id"]: c
    for c in json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "tests/fixtures/onnx_io_kinds/invalid_input_cases.json"
        ).read_text(encoding="utf-8")
    )["cases"]
}


def _main_until_server(monkeypatch, argv, *, config=None, language_id_map=None):
    """Run main(); return (PiperPlus class mock, server class mock)."""
    for name in _WYOMING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    tts = MagicMock()
    tts.model_notice = None
    tts.languages = sorted(language_id_map or {"ja": 0})
    tts.language_id_map = dict(language_id_map or {})
    tts.config = {} if config is None else config
    piper_plus_cls = MagicMock(return_value=tts)
    monkeypatch.setattr(_WYOMING_MAIN, "PiperPlus", piper_plus_cls)
    server_cls = MagicMock()
    monkeypatch.setattr(_WYOMING_MAIN, "AsyncServer", server_cls)
    monkeypatch.setattr(
        _WYOMING_MAIN, "asyncio", SimpleNamespace(run=lambda _coro: None)
    )
    download = SimpleNamespace(show_model_notice=lambda *_a, **_k: None)
    monkeypatch.setitem(sys.modules, "piper_plus.download", download)
    monkeypatch.setattr(sys, "argv", ["piper_wyoming", *argv])
    _WYOMING_MAIN.main()
    return piper_plus_cls, server_cls


def _assert_one_line(excinfo, case: dict) -> None:
    line = excinfo.value.code
    assert isinstance(line, str), line  # exit status 1
    assert line.startswith(case["expect"]["line_prefix"]), line
    assert "\n" not in line


class TestWyomingStartupInput:
    @pytest.mark.unit
    @pytest.mark.parametrize("source", ["flag", "env"])
    def test_negative_speaker_id_stops_before_the_model_loads(
        self, monkeypatch, source
    ):
        case = _INVALID_CASES["sid-flag-negative-text"]
        value = case["flags"]["speaker"]
        if source == "flag":
            argv = ["--model", "m.onnx", f"--speaker-id={value}"]
        else:
            argv = ["--model", "m.onnx"]
        piper_plus_cls = MagicMock()
        monkeypatch.setattr(_WYOMING_MAIN, "PiperPlus", piper_plus_cls)
        for name in _WYOMING_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        if source == "env":
            monkeypatch.setenv("PIPER_SPEAKER_ID", str(value))
        monkeypatch.setattr(sys, "argv", ["piper_wyoming", *argv])
        with pytest.raises(SystemExit) as excinfo:
            _WYOMING_MAIN.main()
        _assert_one_line(excinfo, case)
        piper_plus_cls.assert_not_called()

    @pytest.mark.unit
    def test_speaker_id_past_int64_is_out_of_range(self):
        """case sid-line-2p63: one past int64 is out-of-range, not an
        overflow when the id is fed."""
        case = _INVALID_CASES["sid-line-2p63"]
        line = _WYOMING_HANDLER.check_speaker_id(2**63)
        assert line is not None
        assert line.startswith(case["expect"]["line_prefix"])
        assert _WYOMING_HANDLER.check_speaker_id(2**63 - 1) is None

    @pytest.mark.unit
    def test_speaker_id_at_num_speakers_stops_before_serving(self, monkeypatch):
        case = _INVALID_CASES["sid-flag-at-num-speakers-text"]
        value = case["flags"]["speaker"]
        server_cls = MagicMock()
        monkeypatch.setattr(_WYOMING_MAIN, "AsyncServer", server_cls)
        with pytest.raises(SystemExit) as excinfo:
            _main_until_server(
                monkeypatch,
                ["--model", "m.onnx", f"--speaker-id={value}"],
                config={"num_speakers": 2},
            )
        _assert_one_line(excinfo, case)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("speaker_id", "config"),
        [(1, {"num_speakers": 2}), (1, {"num_speakers": 1}), (5, {})],
        ids=["below-num-speakers", "single-speaker-config", "no-num-speakers"],
    )
    def test_speaker_id_in_range_serves(self, monkeypatch, speaker_id, config):
        """The neighbours: below num_speakers, and no bound for a config
        with num_speakers 1 or none (case sid-line-single-speaker)."""
        _, server_cls = _main_until_server(
            monkeypatch,
            ["--model", "m.onnx", "--speaker-id", str(speaker_id)],
            config=config,
        )
        server_cls.from_uri.assert_called_once()

    @pytest.mark.unit
    def test_language_not_in_the_map_is_one_line(self, monkeypatch, capsys):
        case = _INVALID_CASES["lang-flag-unknown"]
        with pytest.raises(SystemExit) as excinfo:
            _main_until_server(
                monkeypatch,
                ["--model", "m.onnx", "--language", "fr"],
                language_id_map={"ja": 0, "en": 1},
            )
        _assert_one_line(excinfo, case)
        assert "'fr'" in excinfo.value.code
        assert "available: ja, en" in excinfo.value.code
        assert "usage:" not in capsys.readouterr().err
