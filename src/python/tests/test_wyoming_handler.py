"""Tests for Wyoming Protocol TTS handler.

Tests the handler and helper functions in piper_wyoming without
requiring a real ONNX model or the wyoming package -- all external
dependencies are mocked.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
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
