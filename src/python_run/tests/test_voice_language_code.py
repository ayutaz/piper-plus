"""Language codes on the library API (Issue #1399 / #1019).

``PiperVoice.phonemize`` / ``synthesize_stream_raw`` and ``PiperPlus``
take a language code (``language=``). The five Portuguese codes of
``docs/spec/pt-dialect-contract.toml`` ``[language_codes]`` read Portuguese
with their dialect (``pt`` / ``pt-BR`` / ``pt-br`` BR, ``pt-PT`` / ``pt-pt``
EU) and give the model the id of ``pt`` in its ``language_id_map``. A code
the map does not have raises :class:`LanguageNotInModelError` (a
``ValueError``); a model without a map reads the text with the code's rules
and gets no language id.

Expected phonemes come from the shared fixture
``tests/fixtures/g2p/pt_dialect_parity.json`` (tʃ / dʒ written as the
runtime's PUA codepoints by ``map_sequence``).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from piper_plus import PiperVoice
from piper_plus.config import PhonemeType, PiperConfig
from piper_plus.inference_config import (
    LanguageNotInModelError,
    resolve_language,
)
from piper_plus.phonemize.token_mapper import map_sequence


_REPO_ROOT = Path(__file__).resolve().parents[3]
_PT_FIXTURE = _REPO_ROOT / "tests/fixtures/g2p/pt_dialect_parity.json"
_CONTRACT = _REPO_ROOT / "docs/spec/pt-dialect-contract.toml"
_SIX_LANGS = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
_PT_CODES = {"pt": "br", "pt-BR": "br", "pt-br": "br", "pt-PT": "eu", "pt-pt": "eu"}


def _examples() -> list[dict]:
    fixture = json.loads(_PT_FIXTURE.read_text(encoding="utf-8"))
    return [ex for case in fixture["test_cases"] for ex in case["examples"]]


def _voice(language_id_map: dict[str, int] | None) -> PiperVoice:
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
    return PiperVoice(session=None, config=config)  # type: ignore[arg-type]


def test_pt_codes_match_the_contract():
    import tomllib

    contract = tomllib.loads(_CONTRACT.read_text(encoding="utf-8"))
    dialects = {"pt-BR": "br", "pt-PT": "eu"}
    assert {
        code: dialects[d] for code, d in contract["language_codes"].items()
    } == _PT_CODES


# ---------------------------------------------------------------------------
# resolve_language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_resolve_language_pt_codes_use_the_pt_id(code):
    selection = resolve_language(code, _SIX_LANGS)
    assert selection.language_id == 5
    assert selection.phonemizer_language == (
        "pt-PT" if _PT_CODES[code] == "eu" else "pt"
    )
    assert selection.warning is None


@pytest.mark.parametrize(
    "code",
    # Combinations are not codes of the map: the runtime takes one language
    # (rule 9 does not apply), so ja-en is an error like any unknown code.
    ["PT-pt", "PT-PT", "pt_PT", "pt-AO", "ko", "ja-en", "ja-pt-PT"],
)
def test_resolve_language_unknown_code_raises(code):
    with pytest.raises(LanguageNotInModelError) as excinfo:
        resolve_language(code, _SIX_LANGS)
    assert "available: ja, en, zh, es, fr, pt" in str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)


def test_resolve_language_numeric_id():
    assert resolve_language("3", _SIX_LANGS).language_id == 3
    assert resolve_language("3", _SIX_LANGS).phonemizer_language is None
    with pytest.raises(LanguageNotInModelError, match="language id 6"):
        resolve_language("6", _SIX_LANGS)


@pytest.mark.parametrize("language_id_map", [None, {}])
def test_resolve_language_without_map_warns(language_id_map):
    selection = resolve_language("pt-PT", language_id_map)
    assert selection.language_id is None
    assert selection.phonemizer_language == "pt-PT"
    assert "has no language_id_map" in selection.warning


# ---------------------------------------------------------------------------
# PiperVoice.phonemize / synthesize_stream_raw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_voice_phonemize_reads_the_code_dialect(code):
    voice = _voice(_SIX_LANGS)
    column = _PT_CODES[code]
    for ex in _examples():
        got = voice.phonemize(ex["word"], language=code)
        assert [list(s) for s in got] == [map_sequence(ex[column])], ex["word"]


def test_voice_phonemize_unknown_code_raises():
    with pytest.raises(LanguageNotInModelError, match="'ko'"):
        _voice(_SIX_LANGS).phonemize("noite", language="ko")


def test_voice_without_map_reads_the_code_rules():
    examples = _examples()
    voice = _voice(None)
    for ex in examples:
        got = voice.phonemize(ex["word"], language="pt-PT")
        assert [list(s) for s in got] == [map_sequence(ex["eu"])], ex["word"]


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_voice_stream_passes_the_pt_id_and_dialect(monkeypatch, code):
    voice = _voice(_SIX_LANGS)
    calls: list[tuple[list[str], int | None]] = []
    monkeypatch.setattr(voice, "phonemes_to_ids", lambda p: (calls.append(p), [1])[1])

    def _ids_to_raw(ids, **kwargs):
        calls[-1] = (list(calls[-1]), kwargs.get("language_id"))
        return b"\x00\x00"

    monkeypatch.setattr(voice, "synthesize_ids_to_raw", _ids_to_raw)
    ex = _examples()[0]
    list(voice.synthesize_stream_raw(ex["word"], language=code))
    assert calls == [(map_sequence(ex[_PT_CODES[code]]), 5)]


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_voice_ssml_passes_the_pt_id_and_dialect(monkeypatch, code):
    """SSML (one chunk, rendered by ``_render_ssml``) reads every segment in
    the code's dialect with the id of ``pt``, as plain text does."""
    voice = _voice(_SIX_LANGS)
    calls: list[tuple[list[str], int | None]] = []
    monkeypatch.setattr(voice, "phonemes_to_ids", lambda p: (calls.append(p), [1])[1])

    def _ids_to_raw(ids, **kwargs):
        calls[-1] = (list(calls[-1]), kwargs.get("language_id"))
        return b"\x00\x00"

    monkeypatch.setattr(voice, "synthesize_ids_to_raw", _ids_to_raw)
    ex = _examples()[0]
    ssml = f'<speak>{ex["word"]}<break time="10ms"/>{ex["word"]}</speak>'
    list(voice.synthesize_stream_raw(ssml, language=code))
    want = (map_sequence(ex[_PT_CODES[code]]), 5)
    assert calls == [want, want]


def test_explicit_language_id_wins_over_the_code_id():
    voice = _voice(_SIX_LANGS)
    seen: list[int | None] = []
    voice.phonemes_to_ids = lambda p: [1]  # type: ignore[method-assign]
    voice.synthesize_ids_to_raw = (  # type: ignore[method-assign]
        lambda ids, **kw: (seen.append(kw.get("language_id")), b"")[1]
    )
    list(voice.synthesize_stream_raw("noite", language="pt-PT", language_id=1))
    assert seen == [1]


# ---------------------------------------------------------------------------
# PiperPlus (piper_plus.api)
# ---------------------------------------------------------------------------


def _multilingual_config() -> dict:
    path = _REPO_ROOT / "test/models/multilingual-test-medium.onnx.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _piper_plus(tmp_path, config: dict):
    from piper_plus.api.api import PiperPlus

    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    onnx.write_bytes(b"fake")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales", "lid"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    session.get_providers.return_value = ["CPUExecutionProvider"]
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session", return_value=session),
        patch("piper_plus.api.api.warmup_session"),
    ):
        return PiperPlus(str(onnx), device="cpu")


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_piper_plus_pt_codes(tmp_path, monkeypatch, code):
    import numpy as np

    config = _multilingual_config()
    tts = _piper_plus(tmp_path, config)
    voice = _voice(config["language_id_map"])
    voice.config = PiperConfig.from_dict(config)
    fed: list[tuple[list[int], int | None]] = []

    def _engine(_session, ids, **kwargs):
        fed.append((list(ids), kwargs.get("language_id")))
        return np.zeros(4, dtype=np.int16)

    monkeypatch.setattr("piper_plus.api.api.engine_synthesize", _engine)
    column = _PT_CODES[code]
    for ex in _examples():
        tts.synthesize(ex["word"], language=code)
        want = voice.phonemes_to_ids(map_sequence(ex[column]))
        assert fed[-1] == (want, config["language_id_map"]["pt"]), ex["word"]


@pytest.mark.parametrize("code", sorted(_PT_CODES))
@pytest.mark.parametrize("entry", ["synthesize", "synthesize_stream"])
def test_piper_plus_ssml_pt_codes(tmp_path, monkeypatch, code, entry):
    """SSML through ``PiperPlus.synthesize`` / ``synthesize_stream`` (the
    ``_synthesize_ssml`` path over ``engine.synthesize``) reads every segment
    in the code's dialect and feeds the id of ``pt``."""
    import numpy as np

    config = _multilingual_config()
    tts = _piper_plus(tmp_path, config)
    voice = _voice(config["language_id_map"])
    voice.config = PiperConfig.from_dict(config)
    fed: list[tuple[list[int], int | None]] = []

    def _engine(_session, ids, **kwargs):
        fed.append((list(ids), kwargs.get("language_id")))
        return np.zeros(4, dtype=np.int16)

    monkeypatch.setattr("piper_plus.api.api.engine_synthesize", _engine)
    ex = _examples()[0]
    ssml = f'<speak>{ex["word"]}<break time="10ms"/>{ex["word"]}</speak>'
    if entry == "synthesize":
        tts.synthesize(ssml, language=code)
    else:
        list(tts.synthesize_stream(ssml, language=code))
    want = voice.phonemes_to_ids(map_sequence(ex[_PT_CODES[code]]))
    pt_id = config["language_id_map"]["pt"]
    assert fed == [(want, pt_id), (want, pt_id)]


def test_piper_plus_unknown_code_raises(tmp_path):
    tts = _piper_plus(tmp_path, _multilingual_config())
    with pytest.raises(LanguageNotInModelError, match="'ko'"):
        tts.synthesize("noite", language="ko")


# ---------------------------------------------------------------------------
# Rule 8: "" is no language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("language_id_map", [_SIX_LANGS, None])
def test_resolve_language_empty_code_selects_nothing(language_id_map):
    selection = resolve_language("", language_id_map)
    assert selection.language_id is None
    assert selection.phonemizer_language is None
    assert selection.warning is None


@pytest.mark.parametrize("language_id_map", [_SIX_LANGS, None])
def test_voice_phonemize_empty_code_is_no_code(language_id_map):
    voice = _voice(language_id_map)
    assert voice.phonemize("noite", language="") == voice.phonemize("noite")


def test_piper_plus_empty_code_is_no_code(tmp_path, monkeypatch):
    import numpy as np

    tts = _piper_plus(tmp_path, _multilingual_config())
    fed: list[tuple[list[int], int | None]] = []

    def _engine(_session, ids, **kwargs):
        fed.append((list(ids), kwargs.get("language_id")))
        return np.zeros(4, dtype=np.int16)

    monkeypatch.setattr("piper_plus.api.api.engine_synthesize", _engine)
    tts.synthesize("noite", language="")
    tts.synthesize("noite")
    assert fed[0] == fed[1]
