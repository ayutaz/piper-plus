"""HTTP SSML validation and streaming prefetch tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from piper_plus import http_server  # noqa: E402


def _client():
    voice = MagicMock()
    voice.config.sample_rate = 22050
    voice.config.language_id_map = None
    voice.synthesize_stream_raw.return_value = iter([b"\x01\x00", b"\x02\x00"])
    voice.synthesize.side_effect = lambda _text, wav, **_kwargs: wav.writeframes(
        b"\x01\x00"
    )
    return voice, TestClient(http_server.create_app(voice, synthesize_args={}))


def test_streaming_invalid_ssml_returns_400_before_audio_headers(monkeypatch):
    voice, client = _client()
    voice.synthesize_stream_raw.side_effect = http_server.SSMLInputError("bad SSML")

    response = client.post("/?streaming=true", content="<speak><broken>")

    assert response.status_code == 400
    assert response.json()["error"] == "bad SSML"
    voice.synthesize_stream_raw.assert_called_once()


def test_streaming_prefetch_exception_returns_fixed_500_and_logs(caplog):
    voice, client = _client()
    voice.synthesize_stream_raw.side_effect = RuntimeError("secret prefetch detail")

    with caplog.at_level("ERROR", logger="piper_plus.http_server"):
        response = client.post("/?streaming=true", content="<speak>hello</speak>")

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error"}
    assert "secret prefetch detail" not in response.text
    assert any(
        "Streaming synthesis failed before headers" in record.message
        for record in caplog.records
    )


def test_streaming_ssml_prefetches_one_pcm_chunk_and_parses_once(monkeypatch):
    voice, client = _client()
    parsed: list[str] = []
    monkeypatch.setattr(
        http_server.SSMLParser,
        "is_ssml",
        lambda text: parsed.append(text) or True,
    )

    with client.stream(
        "POST", "/?streaming=true", content="<speak>hello</speak>"
    ) as response:
        body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert body.startswith(b"RIFF")
    assert body.endswith(b"\x01\x00")
    assert parsed == ["<speak>hello</speak>"]
    voice.synthesize_stream_raw.assert_called_once()


def test_non_streaming_ssml_input_error_returns_400_before_wav(monkeypatch):
    voice, client = _client()
    voice.synthesize.side_effect = http_server.SSMLInputError("bad SSML")
    monkeypatch.setattr(http_server.SSMLParser, "is_ssml", lambda _text: True)

    response = client.post("/", content="<speak><broken>")

    assert response.status_code == 400
    assert response.json()["error"] == "bad SSML"
    assert not response.headers.get("content-type", "").startswith("audio/wav")
    voice.synthesize.assert_called_once()


def test_ssml_detection_uses_control_sanitized_text(monkeypatch):
    _voice, client = _client()
    seen: list[str] = []

    def detect(text: str) -> bool:
        seen.append(text)
        return True

    monkeypatch.setattr(http_server.SSMLParser, "is_ssml", detect)

    response = client.post("/?streaming=true", content="\x00<speak>hello</speak>")

    assert response.status_code == 200
    assert seen == ["<speak>hello</speak>"]
