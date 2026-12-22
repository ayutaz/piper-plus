"""Run piper-plus as a Wyoming TTS server.

Usage::

    uv run python -m piper_wyoming --model tsukuyomi --port 10200
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from functools import partial

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

from piper_plus.api import PiperPlus
from piper_wyoming.handler import (
    EUROPEAN_PORTUGUESE,
    LANGUAGE_CODES,
    SUPPORTED_LANGUAGES,
    build_info,
    check_default_language,
    resolve_language,
)


logger = logging.getLogger(__name__)

AUDIO_CHUNK_SIZE = 4096  # bytes per chunk


class PiperPlusEventHandler(AsyncEventHandler):
    """Wyoming event handler using PiperPlus for synthesis."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        tts: PiperPlus,
        default_language: str | None = "ja",
        speaker_id: int = 0,
    ) -> None:
        super().__init__(reader, writer)
        self.tts = tts
        self.default_language = default_language
        self.speaker_id = speaker_id

    async def handle_event(self, event: Event) -> bool:
        """Handle a Wyoming event.  Return True to keep connection open."""
        if Describe.is_type(event.type):
            languages = [
                lang for lang in self.tts.languages if lang in set(SUPPORTED_LANGUAGES)
            ]
            if "pt" in languages:
                # European Portuguese reads with the EU rules and pt's id.
                languages.append(EUROPEAN_PORTUGUESE)
            info = build_info(languages=languages)
            await self.write_event(info.event())
            return True

        if not Synthesize.is_type(event.type):
            return True

        synthesize = Synthesize.from_event(event)
        text = synthesize.text or ""
        if not text.strip():
            # Send empty audio for empty text
            await self.write_event(
                AudioStart(rate=self.tts.sample_rate, width=2, channels=1).event()
            )
            await self.write_event(AudioStop().event())
            return True

        language = resolve_language(synthesize, self.default_language)
        logger.info("Synthesizing: '%s' (lang=%s)", text[:80], language)

        try:
            # Run synthesis in a thread to avoid blocking the event loop
            result = await asyncio.to_thread(
                self.tts.synthesize,
                text,
                speaker_id=self.speaker_id,
                language=language,
            )
        except Exception:
            logger.exception("Synthesis failed")
            await self.write_event(
                AudioStart(rate=self.tts.sample_rate, width=2, channels=1).event()
            )
            await self.write_event(AudioStop().event())
            return True

        # Stream audio back
        await self.write_event(
            AudioStart(rate=result.sample_rate, width=2, channels=1).event()
        )

        audio_bytes = result.audio.tobytes()
        for i in range(0, len(audio_bytes), AUDIO_CHUNK_SIZE):
            chunk = audio_bytes[i : i + AUDIO_CHUNK_SIZE]
            await self.write_event(
                AudioChunk(
                    audio=chunk,
                    rate=result.sample_rate,
                    width=2,
                    channels=1,
                ).event()
            )

        await self.write_event(AudioStop().event())
        return True


def main() -> None:
    """Parse arguments and start the Wyoming server."""
    parser = argparse.ArgumentParser(
        description="piper-plus Wyoming Protocol TTS server"
    )
    parser.add_argument(
        "--model",
        default="tsukuyomi",
        help="Model name, alias, or path (default: tsukuyomi)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Config file path (auto-detected if omitted)",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10200",
        help="Server URI (default: tcp://0.0.0.0:10200)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port (shorthand; overrides port in --uri)",
    )
    parser.add_argument(
        "--speaker-id",
        type=int,
        default=0,
        help="Speaker ID (default: 0)",
    )
    parser.add_argument(
        "--language",
        default=None,
        # "" is no --language (Issue #1019 rule 8); the metavar keeps it out
        # of the help.
        choices=[*LANGUAGE_CODES, ""],
        metavar="{" + ",".join(LANGUAGE_CODES) + "}",
        help=(
            "Default language (default: ja). pt / pt-BR / pt-br read "
            "Brazilian and pt-PT / pt-pt European Portuguese; it must be in "
            "the model's language_id_map when it has one"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device: cpu, gpu, auto (default: cpu)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    # Build URI
    uri = args.uri
    if args.port is not None:
        uri = f"tcp://0.0.0.0:{args.port}"

    logger.info("Loading model: %s (device=%s)", args.model, args.device)
    tts = PiperPlus(args.model, config=args.config, device=args.device)
    logger.info("Model loaded. Languages: %s", tts.languages)
    # An explicit --language follows the piper-plus CLI rules (Issue #1019 /
    # #1399): not in the model's language_id_map is an error, a model
    # without a map warns. Without one the default is ja, or detection from
    # the text when the model's map has no ja.
    language_id_map = tts.language_id_map
    language: str | None = args.language or None
    if language is None:
        if check_default_language("ja", language_id_map) is None:
            language = "ja"
    elif (problem := check_default_language(language, language_id_map)) is not None:
        parser.error(problem)
    elif not language_id_map:
        logger.warning(
            "--language %r: the model config has no language_id_map; "
            "the model gets no language id",
            args.language,
        )
    # Usage notice for models with terms (docs/reference/model-resolution.md §9).
    # Imported here so that tests stubbing piper_plus need only piper_plus.api.
    from piper_plus.download import show_model_notice  # noqa: PLC0415

    show_model_notice(tts.model_notice)

    logger.info("Starting Wyoming TTS server: %s", uri)
    server = AsyncServer.from_uri(uri)

    handler_kwargs = {
        "tts": tts,
        "speaker_id": args.speaker_id,
        "default_language": language,
    }

    try:
        asyncio.run(server.run(partial(PiperPlusEventHandler, **handler_kwargs)))
    except KeyboardInterrupt:
        logger.info("Server stopped")


if __name__ == "__main__":
    main()
