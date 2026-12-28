"""Run piper-plus as a Wyoming TTS server.

Usage::

    uv run python -m piper_wyoming --model tsukuyomi --port 10200

Every option can also come from an environment variable (the docker image
sets them): ``PIPER_MODEL``, ``PIPER_LANGUAGE``, ``PIPER_SPEAKER_ID``,
``PIPER_DEVICE``, ``PIPER_PORT``, ``PIPER_NOISE_SCALE``,
``PIPER_LENGTH_SCALE`` and ``PIPER_NOISE_W``. A flag on the command line
wins over its variable; an empty variable counts as unset. A scale given by
neither is left to the model: the config's ``inference`` section, else
0.4 / 1.0 / 0.5 (``piper_plus.config.resolve_scales``, Issue #1071).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Mapping, Sequence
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
    check_speaker_id,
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


DEFAULT_PORT = 10200

# Scale flag -> environment variable read when the flag is not given.
SCALE_ENV_VARS = {
    "noise_scale": "PIPER_NOISE_SCALE",
    "length_scale": "PIPER_LENGTH_SCALE",
    "noise_w": "PIPER_NOISE_W",
}


def _env(environ: Mapping[str, str], name: str) -> str | None:
    """*name* from *environ*, ``None`` when unset or blank."""
    value = environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def build_parser(environ: Mapping[str, str] | None = None) -> argparse.ArgumentParser:
    """The server's argument parser; defaults come from *environ*."""
    env = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(
        description="piper-plus Wyoming Protocol TTS server"
    )
    parser.add_argument(
        "--model",
        default=_env(env, "PIPER_MODEL") or "tsukuyomi",
        help="Model name, alias, or path (default: $PIPER_MODEL, else tsukuyomi)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Config file path (auto-detected if omitted)",
    )
    parser.add_argument(
        "--uri",
        default=None,
        help=(
            "Server URI (default: tcp://0.0.0.0:$PIPER_PORT, "
            f"else tcp://0.0.0.0:{DEFAULT_PORT})"
        ),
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
        default=None,
        help="Speaker ID (default: $PIPER_SPEAKER_ID, else 0)",
    )
    parser.add_argument(
        "--language",
        default=_env(env, "PIPER_LANGUAGE"),
        # "" is no --language (Issue #1019 rule 8); the metavar keeps it out
        # of the help.
        choices=[*LANGUAGE_CODES, ""],
        metavar="{" + ",".join(LANGUAGE_CODES) + "}",
        help=(
            "Default language (default: $PIPER_LANGUAGE, else ja). pt / pt-BR / "
            "pt-br read Brazilian and pt-PT / pt-pt European Portuguese; it "
            "must be in the model's language_id_map when it has one"
        ),
    )
    parser.add_argument(
        "--device",
        default=_env(env, "PIPER_DEVICE") or "cpu",
        help="Device: cpu, gpu, auto (default: $PIPER_DEVICE, else cpu)",
    )
    for dest, env_var in SCALE_ENV_VARS.items():
        parser.add_argument(
            "--" + dest.replace("_", "-"),
            dest=dest,
            type=float,
            default=None,
            help=(
                f"{dest} for every request (default: ${env_var}, else the "
                "model config's inference section, else "
                "0.4 / 1.0 / 0.5 for noise_scale / length_scale / noise_w)"
            ),
        )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def parse_args(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> argparse.Namespace:
    """Parse *argv* and fill what it leaves out from *environ*.

    ``args.uri`` is the URI to serve on: ``--port`` over ``--uri`` over
    ``$PIPER_PORT`` over the default port. Scales given neither as a flag
    nor as a variable stay ``None`` so that ``PiperPlus`` reads the model
    config.
    """
    env = os.environ if environ is None else environ
    parser = build_parser(env)
    args = parser.parse_args(argv)

    # argparse checks `choices` only for a value given on the command line.
    if args.language is not None and args.language not in (*LANGUAGE_CODES, ""):
        parser.error(
            f"PIPER_LANGUAGE must be one of {', '.join(LANGUAGE_CODES)}, "
            f"got {args.language!r}"
        )

    if args.speaker_id is None:
        value = _env(env, "PIPER_SPEAKER_ID")
        try:
            args.speaker_id = int(value) if value is not None else 0
        except ValueError:
            parser.error(f"PIPER_SPEAKER_ID must be an integer, got {value!r}")

    for dest, env_var in SCALE_ENV_VARS.items():
        if getattr(args, dest) is not None:
            continue
        value = _env(env, env_var)
        if value is None:
            continue
        try:
            setattr(args, dest, float(value))
        except ValueError:
            parser.error(f"{env_var} must be a number, got {value!r}")

    if args.port is not None:
        args.uri = f"tcp://0.0.0.0:{args.port}"
    elif args.uri is None:
        value = _env(env, "PIPER_PORT")
        try:
            port = int(value) if value is not None else DEFAULT_PORT
        except ValueError:
            parser.error(f"PIPER_PORT must be an integer, got {value!r}")
        args.uri = f"tcp://0.0.0.0:{port}"
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and start the Wyoming server."""
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    uri = args.uri

    # The startup speaker id and language are checked before the server
    # serves: one "piper-plus: <field>: <code> (...)" line and exit 1
    # (docs/spec/inference-input-contract.toml [speaker_id],
    # [language_id.error_codes]). The sign is known before the model loads.
    if (problem := check_speaker_id(args.speaker_id)) is not None:
        raise SystemExit(problem)

    logger.info("Loading model: %s (device=%s)", args.model, args.device)
    # Unset scales stay None: PiperPlus takes them from the model config.
    tts = PiperPlus(
        args.model,
        config=args.config,
        device=args.device,
        noise_scale=args.noise_scale,
        length_scale=args.length_scale,
        noise_scale_w=args.noise_w,
    )
    logger.info("Model loaded. Languages: %s", tts.languages)
    if (problem := check_speaker_id(args.speaker_id, tts.config)) is not None:
        raise SystemExit(problem)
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
        raise SystemExit(problem)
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
