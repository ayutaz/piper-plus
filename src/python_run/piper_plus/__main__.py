import argparse
import itertools
import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, NoReturn

from . import PiperVoice
from .const import DEFAULT_SENTENCE_SILENCE
from .download import (
    VoiceNotFoundError,
    data_dirs_with_cwd,
    ensure_voice_exists,
    find_voice,
    get_voices,
    print_model_notice,
)
from .inference_config import (
    NO_LANGUAGE_MAP_WARNING_ATTR,
    InferenceConfig,
    LanguageNotInModelError,
    check_text_language_without_map,
    resolve_language,
)
from .input_checks import (
    LANGUAGE_ID_OUT_OF_RANGE_ERROR,
    check_speaker_id,
    config_num_speakers,
    config_num_symbols,
    default_config_path,
    invalid_onnx_error,
    iter_jsonl_lines,
    jsonl_where,
    load_config_json,
    model_missing_error,
    onnx_load_errors,
    parse_jsonl_line,
    parse_jsonl_phoneme_ids,
    parse_jsonl_speaker_embedding,
)
from .output_file import (
    ErrorLine,
    carries_stderr,
    ensure_output_dir,
    exit_quietly_on_closed_stream,
    is_std_stream,
    ort_run_failures,
    silence_diagnostics,
    write_output,
)
from .scales import check_scale_args


# Errors the CLI prints as one stderr line (docs/spec/onnx-io-signature.toml
# [runtime_feed.cli]): output wrong-dtype / missing, speaker_embedding
# wrong-dim and the --speaker-embedding file errors, the JSONL
# speaker_id / language_id codes, prosody_features.
_ERROR_LINE_PREFIX = "piper-plus: "
# --output-timing on a model whose durations are not usable
# (onnx-io-signature.toml durations_dtype_warning).
_DURATIONS_WARNING_PREFIX = "piper-plus: durations: "


_FILE = Path(__file__)
_DIR = _FILE.parent
_LOGGER = logging.getLogger(_FILE.stem)


def play_audio_file(file_path: str, sample_rate: int = 22050) -> None:
    """Play audio file using platform-specific command."""
    system = platform.system()

    try:
        if system == "Linux":
            # Try multiple Linux audio players
            for cmd in [
                ["aplay", file_path],
                ["play", file_path],
                ["ffplay", "-nodisp", "-autoexit", file_path],
            ]:
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    return
                except (subprocess.CalledProcessError, FileNotFoundError):
                    continue
            _LOGGER.warning(
                "No audio player found on Linux. Install aplay, sox, or ffmpeg."
            )

        elif system == "Darwin":  # macOS
            subprocess.run(["afplay", file_path], check=True)

        elif system == "Windows":
            # Reject paths containing single quotes to prevent PowerShell injection
            if "'" in file_path:
                raise ValueError(
                    f"File path contains invalid character (single quote): {file_path}"
                )
            # Use Windows Media Player (no shell=True for safety)
            subprocess.run(
                [
                    "powershell",
                    "-c",
                    f"(New-Object Media.SoundPlayer '{file_path}').PlaySync()",
                ],
                check=True,
            )
        else:
            _LOGGER.warning("Unsupported platform for audio playback: %s", system)

    except Exception as e:
        _LOGGER.error("Failed to play audio: %s", e)


# Monotonically increasing suffix for auto-generated output names.
#
# `time.monotonic_ns()` alone is not unique: on CPython 3.12 for Windows
# `time.monotonic()` is backed by GetTickCount64 with a ~15.6 ms resolution, so
# two short utterances routinely finish inside one tick. The second file then
# takes the first one's name and the first output is gone -- with exit code 0
# and a "Wrote ..." line for both, so nothing tells the caller (issue #696).
#
# The counter is zero-padded to keep names sorting in creation order, which is
# what makes `sorted(out_dir.glob("*.wav"))` line up with the input: an
# unpadded suffix would sort 10 before 2.
_auto_output_counter = itertools.count()


def _auto_output_name(output_dir: Path) -> Path:
    """Return a unique ``<timestamp>_<n>.wav`` path inside *output_dir*."""
    return output_dir / f"{time.monotonic_ns()}_{next(_auto_output_counter):04d}.wav"


TIMING_FORMATS = ("json", "tsv", "srt")

# Environment switch read by the ORT warmup (voice._warmup_session and
# piper_train.ort_utils.warmup_onnx_session); --no-warmup sets it.
_DISABLE_WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP"


def _load_custom_dict(paths: list[str]) -> Any:
    """Load ``--custom-dict`` files with the runtime dictionary.

    ``piper_plus.phonemize.japanese.CustomDictionary`` reads the JSON v1.0 /
    v2.0 files and applies them with the rules
    ``tests/fixtures/dictionary/apply_cases.json`` pins, so the CLI rewrites
    text exactly as the Rust, Go, C# and C++ CLIs do without needing the
    ``piper-plus-g2p`` package. Only the given files are loaded (no bundled
    defaults), as in the other CLIs; a missing, oversized or non-JSON file
    raises instead of being skipped.
    """
    from .phonemize.japanese import CustomDictionary

    dictionary = CustomDictionary()
    for path in paths:
        dictionary.load_dictionary(path)
    return dictionary


def _timing_path_for_line(path: str, line: int) -> str:
    """``timing.json`` -> ``timing_001.json`` for the *line*-th utterance.

    Same naming as the Go (``timingPathForLine``) and C#
    (``TimingPathForUtterance``) CLIs; a name of stdout / stderr (``-``,
    ``/dev/stdout``, ... of the output-file contract's ``[std_device]``) is
    kept as is.
    """
    if is_std_stream(path):
        return path
    stem, ext = os.path.splitext(path)
    return f"{stem}_{line:03d}{ext}"


def _write_timing(timing: Any, path: str, timing_format: str) -> None:
    """Write *timing* (a ``TimingResult``) to *path* in *timing_format*.

    By the output-file contract, after the WAV was written: a regular path
    is opened and truncated (symlink followed, no parent made), a std device
    name goes to its fd. A failure raises the ``output-timing`` error line.
    """
    from .timing import timing_to_json, timing_to_srt, timing_to_tsv

    if timing is None:
        raise RuntimeError("no phoneme timing: the model returned no aligned durations")
    if timing_format == "tsv":
        data = timing_to_tsv(timing)
    elif timing_format == "srt":
        data = timing_to_srt(timing)
    else:
        data = timing_to_json(timing) + "\n"
    write_output(path, data.encode("utf-8"), "output-timing")
    if not is_std_stream(path):
        _LOGGER.info("Wrote phoneme timing to %s", path)


def _durations_unavailable_warning(voice: Any, timing_path: str) -> str:
    """The stderr line of ``--output-timing`` for a timing file not written.

    ``piper-plus: durations: <code> (<reason>); no timing written to <path>``
    (``docs/spec/onnx-io-signature.toml`` ``[runtime_feed]``), one per timing
    file: ``wrong-dtype`` for a durations output that is not float32,
    ``missing`` for a graph without one, ``unavailable`` when the durations
    are float32 but none line up with this synthesis (SSML, or a length
    that does not match the phonemes).
    """
    declared = {o.name: getattr(o, "type", None) for o in voice.session.get_outputs()}
    if "durations" not in declared:
        reason = "missing (the model has no durations output)"
    elif not voice.has_duration_output:
        reason = (
            f"wrong-dtype (the model's durations output is {declared['durations']}, "
            "expected float32)"
        )
    else:
        reason = "unavailable (no durations line up with this synthesis)"
    where = "stdout" if timing_path == "-" else timing_path
    return f"{_DURATIONS_WARNING_PREFIX}{reason}; no timing written to {where}"


class _DropDurationsWarnings(logging.Filter):
    """Drops the library's per-synthesis ``piper-plus: durations:`` warning:
    with ``--output-timing`` the CLI's own line (one per timing file not
    written) replaces it."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(_DURATIONS_WARNING_PREFIX)


class _DropNoLanguageMapWarnings(logging.Filter):
    """Drops the library's no_map warning (``PiperVoice`` given a language
    code for a model without a ``language_id_map``): the CLI prints its own
    line, so stderr has one warning, not two ([language_resolution]
    ``library_no_map_warning``)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(record, NO_LANGUAGE_MAP_WARNING_ATTR, False)


def _wav_bytes(sample_rate: int, write_frames) -> bytes:
    """A whole mono 16-bit WAV made in memory by *write_frames(wav_file)*.

    The output file is written only after the synthesis succeeded
    (``[runtime_feed.cli]`` ``leave_output_on_failure = false``). The
    parameters are set first so an error raised before any frame is not
    masked by ``wave.Wave_write.close()``.
    """
    import io

    with io.BytesIO() as wav_io:
        with wave.open(wav_io, "wb") as wav_file:
            wav_file.setframerate(sample_rate)
            wav_file.setsampwidth(2)
            wav_file.setnchannels(1)
            write_frames(wav_file)
        return wav_io.getvalue()


def _takes_unmapped_language_ids(num_languages: Any) -> bool:
    """Whether a model without a ``language_id_map`` takes a JSONL line's
    ``language_id`` as an id in ``[0, num_languages)``.

    docs/spec/cli-flag-contract.toml ``[language_resolution]``: a model
    without a map and ``num_languages`` <= 1 (or none) treats an explicit
    language, a code or a numeric id, as ``no_map``: one warning, no id (the
    graph's ``lid`` gets 0). One without a map but ``num_languages`` > 1
    takes a line's id in ``[0, num_languages)`` as given; an id outside it
    stops the run (:func:`_check_unmapped_language_id`).
    """
    return (
        isinstance(num_languages, int)
        and not isinstance(num_languages, bool)
        and num_languages > 1
    )


def _check_unmapped_language_id(num_languages: int, language_id: int) -> int:
    """A JSONL line's ``language_id`` on a model without a ``language_id_map``
    whose ``num_languages`` is > 1 (:func:`_takes_unmapped_language_ids`).

    The id when it is in ``[0, num_languages)``; outside it raises
    :class:`LanguageNotInModelError` (``[language_resolution]`` unknown_code:
    "a numeric id outside the model's languages is the same error"), before
    any inference. The id is already an integer >= 0 (``parse_jsonl_id``).
    Cases: ``tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json``.
    """
    if language_id >= num_languages:
        raise LanguageNotInModelError(
            f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language id {language_id} is not "
            f"in this model's languages [0, {num_languages}); no language_id_map "
            "in the config)"
        )
    return language_id


def _stdin_lines():
    """``(line_number, line)`` of each non-blank stdin line, read as bytes so
    a line that is not UTF-8 is named (``piper-plus: jsonl: invalid-utf8``);
    line numbers count blank lines (``[JSONL line N]``)."""
    return iter_jsonl_lines(getattr(sys.stdin, "buffer", sys.stdin))


def _on_line(error: ValueError, where: str) -> ValueError:
    """*error*'s one line with ``[JSONL line N]`` (unless it has one)."""
    message = str(error)
    if message.endswith(f"[{where}]"):
        return ValueError(message)
    return ValueError(f"{message} [{where}]")


def _check_speaker_flag(speaker_id: int | None, num_speakers: Any) -> None:
    """``--speaker``: ``piper-plus: speaker_id: out-of-range (...)
    [--speaker]`` for a negative id, one past int64, or (when
    *num_speakers* is > 1) one ``>= num_speakers``."""
    if speaker_id is None:
        return
    try:
        check_speaker_id(speaker_id, num_speakers)
    except ValueError as e:
        raise ValueError(f"{e} [--speaker]") from None


def _config_path_of(config: InferenceConfig) -> Path:
    """The config.json the model is read with (``--config``, else the one
    beside the model, as :meth:`PiperVoice.load` looks)."""
    if config.config_path:
        return Path(config.config_path)
    return default_config_path(config.model_path)


def _check_phoneme_id_map(phoneme_id_map: Any, config: InferenceConfig) -> None:
    """Text input needs config.json's ``phoneme_id_map``:
    ``piper-plus: config: missing-field (...)`` without one."""
    if not phoneme_id_map:
        raise ValueError(
            "piper-plus: config: missing-field (phoneme_id_map; "
            f"{_config_path_of(config)} has none and text input needs it)"
        )


def _load_model(load, config: InferenceConfig, *, needs_phoneme_id_map=False):
    """``load()`` (the voice of the run), with the failures of the input
    files as one line (``inference-input-contract.toml`` ``[config_file]``,
    ``[model]``):

    * a model file onnxruntime cannot load:
      ``piper-plus: model: invalid-onnx (<path>: <reason>)``;
    * a config.json that is missing, unreadable or not a JSON object (the
      load reads it first, before the model):
      ``piper-plus: config: missing / unreadable / invalid-json (...)``;
    * a config.json without ``phoneme_id_map`` when the input is text:
      ``piper-plus: config: missing-field (...)``.

    Any other failure is raised as it is.
    """
    # PiperPlus (--streaming) names a config it cannot find with its own
    # ModelNotFoundError; the module is imported only when PiperPlus is.
    resolver = sys.modules.get("piper_plus.api._model_resolver")
    not_found = (resolver.ModelNotFoundError,) if resolver is not None else ()
    try:
        return load()
    except onnx_load_errors() as e:
        raise invalid_onnx_error(config.model_path, e) from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, *not_found) as e:
        if isinstance(e, ValueError) and str(e).startswith(_ERROR_LINE_PREFIX):
            raise
        # The config is read before the model: name what is wrong with it.
        model_config = load_config_json(_config_path_of(config))
        if needs_phoneme_id_map:
            _check_phoneme_id_map(model_config.get("phoneme_id_map"), config)
        raise


def _run_streaming(
    config: InferenceConfig,
    custom_dict: Any,
    parser: argparse.ArgumentParser,
    *,
    json_input: bool = False,
) -> None:
    """``--streaming``: write each sentence's PCM to stdout as it is made.

    :meth:`PiperPlus.synthesize_stream` synthesizes one sentence per step
    (text-splitter contract), so a sentence is on stdout before the next one
    is synthesized and the input is never synthesized whole (Issue #1089).
    The output is int16 little-endian mono PCM with no WAV header, as
    ``--output-raw``, and every chunk ends with ``--sentence-silence``.

    Text (the positional argument, ``--input-file`` lines or stdin lines) is
    streamed sentence by sentence; ``--custom-dict``, ``--volume`` and
    ``--speaker-embedding`` apply. With ``--json-input`` a stdin line with
    ``phoneme_ids`` is one chunk, read as the non-streaming ``--json-input``
    reads it, and a line with ``text`` is streamed sentence by sentence. An
    SSML (``<speak>``) input is one chunk, made by the non-streaming SSML
    path. Whitespace-only input makes no chunk.
    """

    import numpy as np

    from .api.api import PiperPlus
    from .jsonl_input import parse_jsonl_id, parse_prosody_features
    from .phonemize.ssml import SSMLParser
    from .text_sanitize import strip_control_chars

    tts = _load_model(
        lambda: PiperPlus(
            str(config.model_path),
            config=str(config.config_path) if config.config_path else None,
            device="gpu" if config.use_cuda else "cpu",
            download=False,
            noise_scale=config.noise_scale,
            length_scale=config.length_scale,
            noise_scale_w=config.noise_w,
        ),
        config,
        needs_phoneme_id_map=not json_input,
    )
    num_speakers = config_num_speakers(tts.config)
    num_symbols = config_num_symbols(tts.config)
    _check_speaker_flag(config.speaker_id, num_speakers)
    if not json_input:
        _check_phoneme_id_map(tts.config.get("phoneme_id_map"), config)
    language_id_map: dict[str, int] = tts.config.get("language_id_map") or {}
    language_by_id = {value: code for code, value in language_id_map.items()}
    # --language follows the same rules as the non-streaming path (Issue
    # #1019 / #1399): an unknown code or id stops the run, a model without a
    # map warns once and gets no id, and a Portuguese dialect code keeps its
    # dialect for the G2P.
    language_code: str | None = None
    warned_no_language_map = False
    if config.language is not None:
        try:
            selection = resolve_language(
                config.language, language_id_map, tts.config.get("num_languages")
            )
            if not json_input and not language_id_map:
                # no_map_unknown_text_code: text needs a G2P for the code.
                check_text_language_without_map(config.language)
        except LanguageNotInModelError as e:
            # One line, exit 1: piper-plus: language_id:
            # unknown-language-code / out-of-range (...).
            raise ValueError(f"{e} [--language]") from None
        if selection.warning is not None:
            print(f"Warning: --language: {selection.warning}", file=sys.stderr)
        warned_no_language_map = True
        config.language_id = selection.language_id
        language_code = selection.phonemizer_language
        if language_code is None and selection.language_id is not None:
            if not language_id_map:
                # A numeric id of a map-less model with num_languages > 1:
                # the text API takes it as the language (resolved the same
                # way), since there is no code for it.
                language_code = config.language
    if language_code is None:
        language_code = language_by_id.get(config.language_id)

    default_embedding = (
        np.asarray(config.speaker_embedding, dtype=np.float32)
        if config.speaker_embedding is not None
        else None
    )
    silence = bytes(int(config.sentence_silence * tts.sample_rate) * 2)
    out = sys.stdout.buffer

    def write(pcm: bytes) -> None:
        out.write(pcm)
        out.flush()

    def stream_text(
        text: str,
        *,
        speaker_id: int | None,
        language: str | None,
        speaker_embedding: Any,
    ) -> None:
        if custom_dict is not None:
            text = custom_dict.apply(text)
        if SSMLParser.is_ssml(strip_control_chars(text)):
            # One chunk, rendered (breaks, prosody) as the non-streaming
            # output renders <speak>; it already ends with the silence.
            ssml_audio = tts.synthesize_ssml(
                text,
                speaker_id=speaker_id or 0,
                language=language,
                speaker_embedding=speaker_embedding,
                sentence_silence=config.sentence_silence,
                volume=config.volume,
            ).audio
            if len(ssml_audio):
                write(ssml_audio.astype("<i2").tobytes())
            return
        for chunk in tts.synthesize_stream(
            text,
            speaker_id=speaker_id or 0,
            language=language,
            speaker_embedding=speaker_embedding,
        ):
            audio = chunk.audio
            if config.volume != 1.0:
                audio = np.clip(audio * config.volume, -32767, 32767)
            write(audio.astype("<i2").tobytes() + silence)

    def fail(message: str) -> NoReturn:
        print(f"Error: {message}", file=sys.stderr)
        sys.exit(1)

    def line_language(
        entry: dict, line_language_id: int | None, where: str, text_line: bool
    ) -> tuple[int | None, str | None]:
        """A line's ``(language_id, code)`` under the --language rules.

        ``language_id`` / ``language`` of a line follow the rules of
        ``--language`` (Issue #1019 rule 5), as the non-streaming
        ``--json-input`` reads them; a line without either (or with
        ``"language": ""``) takes the ``--language`` value.
        *line_language_id* is the line's ``language_id`` already checked by
        :func:`parse_jsonl_id` (an integer >= 0, ``None`` when absent or
        null). A *text_line* of a model without a map needs a G2P for its
        code, its own or ``--language``'s ([language_resolution]
        no_map_unknown_text_code: unknown-language-code otherwise); a
        phoneme_ids line's code needs none and stays no_map.
        """
        nonlocal warned_no_language_map
        if line_language_id is not None:
            num_languages = tts.config.get("num_languages", 1)
            if not language_id_map and _takes_unmapped_language_ids(num_languages):
                # No map but several languages: an id in [0, num_languages)
                # (LanguageNotInModelError, one line, outside it).
                kept = _check_unmapped_language_id(num_languages, line_language_id)
                # The id as the text API's language (no code names it).
                return kept, str(kept)
            # A map checks the id; without one (num_languages <= 1) it
            # warns once and gets no id.
            language = str(line_language_id)
        elif entry.get("language"):
            language = str(entry["language"])
        else:
            if text_line and not language_id_map and language_code:
                check_text_language_without_map(language_code)
            return config.language_id, language_code
        # An unknown code / id raises LanguageNotInModelError (one line).
        selection = resolve_language(language, language_id_map)
        if text_line and selection.warning is not None:
            check_text_language_without_map(language)
        if selection.warning is not None and not warned_no_language_map:
            print(f"Warning: {selection.warning} {where}", file=sys.stderr)
            warned_no_language_map = True
        code = selection.phonemizer_language
        if code is None:
            code = language_by_id.get(selection.language_id)
        return selection.language_id, code

    def stream_jsonl_line(line_number: int, line: str) -> None:
        where = jsonl_where(line_number)
        # piper-plus: jsonl: invalid-json / wrong-dtype (...) [JSONL line N]
        entry = parse_jsonl_line(line, where)
        if entry.get("output_file"):
            fail(
                "--streaming cannot be combined with output_file: the audio "
                f"goes to stdout [{where}]"
            )
        # A line with "text" (and no phoneme_ids) is streamed as text; any
        # other line is a phoneme_ids line.
        text_line = entry.get("phoneme_ids") is None and isinstance(
            entry.get("text"), str
        )
        try:
            # Checked as the line is read, before any synthesis, as the
            # non-streaming --json-input checks it.
            phoneme_ids = (
                None if text_line else parse_jsonl_phoneme_ids(entry, num_symbols)
            )
            prosody_rows = None if text_line else parse_prosody_features(entry)
            # [runtime_feed.jsonl_ids]: JSON integers >= 0; null / missing
            # is "not given".
            line_speaker_id = parse_jsonl_id(entry, "speaker_id")
            if line_speaker_id is not None:
                check_speaker_id(line_speaker_id, num_speakers)
            line_language_id = parse_jsonl_id(entry, "language_id")
            line_embedding = parse_jsonl_speaker_embedding(entry)
            language_id, language = line_language(
                entry, line_language_id, where, text_line
            )
        except ValueError as e:
            raise _on_line(e, where) from None
        speaker_id = (
            line_speaker_id if line_speaker_id is not None else config.speaker_id
        )
        # The line's embedding wins; null / absent takes --speaker-embedding.
        embedding = line_embedding if line_embedding is not None else default_embedding
        if phoneme_ids is not None:
            # The non-streaming --json-input reading, one chunk per line.
            ids_audio = tts.synthesize_ids(
                phoneme_ids,
                speaker_id=speaker_id or 0,
                language_id=language_id,
                speaker_embedding=embedding,
                prosody_features=prosody_rows,
                volume=config.volume,
            ).audio
            write(ids_audio.astype("<i2").tobytes() + silence)
            return
        stream_text(
            entry["text"],
            speaker_id=speaker_id,
            language=language,
            speaker_embedding=embedding,
        )

    if json_input:
        # A run that fails inside ONNX Runtime is one
        # "piper-plus: inference: run-failed" line (output-file contract).
        with ort_run_failures():
            for line_number, line in _stdin_lines():
                stream_jsonl_line(line_number, line)
        return

    def lines():
        if config.direct_text:
            yield config.direct_text
        elif config.input_files:
            for file_path in config.input_files:
                try:
                    with open(file_path, encoding="utf-8") as f:
                        for line in f:
                            yield line.strip()
                except Exception as e:
                    _LOGGER.error("Failed to read file %s: %s", file_path, e)
        else:
            for line in sys.stdin:
                yield line.strip()

    with ort_run_failures():
        for line in lines():
            stream_text(
                line,
                speaker_id=config.speaker_id,
                language=language_code,
                speaker_embedding=default_embedding,
            )


def main() -> None:
    """``python -m piper_plus``: a ``piper-plus: ...`` error (a non-float32 or
    missing audio output, a speaker embedding of the wrong width, a bad
    ``--speaker-embedding`` file, a bad JSONL speaker_id / language_id) ends
    the run with that one line on stderr and exit status 1, as the Rust, Go,
    C#, C++ and Node CLIs end it (no traceback;
    ``docs/spec/onnx-io-signature.toml`` ``[runtime_feed.cli]``).

    An output that cannot be written and a synthesis that fails inside ONNX
    Runtime are one ``piper-plus: <output-file|output-dir|output-timing|
    inference>: <code> (...)`` line with exit 1; a stdout / stderr reader that
    went away ends the run quietly with exit 0
    (``docs/spec/output-file-contract.toml``)."""
    try:
        _main()
    except ErrorLine as e:
        print(e.line, file=sys.stderr)
        sys.exit(1)
    except BrokenPipeError:
        exit_quietly_on_closed_stream()
    except ValueError as e:
        message = str(e)
        if not message.startswith(_ERROR_LINE_PREFIX):
            raise
        print(message.splitlines()[0], file=sys.stderr)
        sys.exit(1)
    finally:
        _remove_durations_warning_filters()


def _remove_durations_warning_filters() -> None:
    """Take off the filters of :func:`_main` (``--output-timing``'s and the
    no_map one), so an in-process caller of :func:`main` gets the library's
    ``piper-plus: durations:`` and no_map warnings again once the run is
    over."""
    voice_logger = logging.getLogger("piper_plus.voice")
    for log_filter in list(voice_logger.filters):
        if isinstance(log_filter, _DropDurationsWarnings | _DropNoLanguageMapWarnings):
            voice_logger.removeFilter(log_filter)


def _main() -> None:
    # The CLI prints its own no_map warning (once per run).
    logging.getLogger("piper_plus.voice").addFilter(_DropNoLanguageMapWarnings())
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to synthesize (optional, otherwise reads from stdin or file)",
    )
    parser.add_argument("-m", "--model", help="Path to Onnx model file")
    parser.add_argument("-c", "--config", help="Path to model config file")
    parser.add_argument(
        "-f",
        "--output-file",
        "--output_file",
        help="Path to output WAV file (default: stdout)",
    )
    parser.add_argument(
        "-d",
        "--output-dir",
        "--output_dir",
        help="Path to output directory (default: cwd)",
    )
    parser.add_argument(
        "--output-raw",
        "--output_raw",
        action="store_true",
        help="Stream raw audio to stdout",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help=(
            "Synthesize the input one sentence at a time and write each "
            "sentence's raw PCM (int16 little-endian, mono, no WAV header), "
            "followed by --sentence-silence, to stdout as soon as it is "
            "synthesized. An SSML (<speak>) input is one chunk; with "
            "--json-input a 'phoneme_ids' line is one chunk and a 'text' "
            "line is split into sentences. Takes precedence over "
            "--output-raw. Cannot be combined with --output-file, "
            "--output-dir, --output-timing or --auto-play"
        ),
    )
    parser.add_argument("-s", "--speaker", type=int, help="Id of speaker (default: 0)")
    parser.add_argument(
        "-l",
        "--language",
        metavar="LANG",
        help=(
            "Language of the text input: a code from the model config's "
            "language_id_map (e.g. es; pt, pt-BR, pt-br read Brazilian and "
            "pt-PT, pt-pt European Portuguese, all with the id of pt) or a "
            "numeric language id. Selects the rules that read Latin-script "
            "text and the model's language id; it is an error if the model "
            "has no such language. A model without a language_id_map gets a "
            "warning and only the rules. Also the default language_id for "
            "--json-input lines without language_id / language "
            "(default: Latin-script text is read as English, other scripts "
            "are detected per character)"
        ),
    )
    parser.add_argument(
        "--speaker-embedding",
        "--speaker_embedding",
        metavar="FILE",
        help=(
            "Path to speaker embedding file (.npy, float32) for zero-shot TTS. "
            "Its length must be the model's speaker_embedding width: the "
            "width the graph declares, else the config's speaker_embedding_dim"
        ),
    )
    parser.add_argument(
        "--length-scale",
        "--length_scale",
        type=float,
        help=(
            "Phoneme length (default: the model config's inference.length_scale, "
            "else 1.0)"
        ),
    )
    parser.add_argument(
        "--noise-scale",
        "--noise_scale",
        type=float,
        help=(
            "Generator noise (default: the model config's inference.noise_scale, "
            "else 0.4)"
        ),
    )
    parser.add_argument(
        "--noise-w",
        "--noise_w",
        type=float,
        help=(
            "Phoneme width noise (default: the model config's inference.noise_w, "
            "else 0.5)"
        ),
    )
    parser.add_argument("--cuda", action="store_true", help="Use GPU")
    parser.add_argument(
        "--sentence-silence",
        "--sentence_silence",
        type=float,
        default=DEFAULT_SENTENCE_SILENCE,
        help=f"Seconds of silence after each sentence (default: {DEFAULT_SENTENCE_SILENCE})",
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        action="append",
        help="Data directory to check for downloaded models (default: current directory)",
    )
    parser.add_argument(
        "--download-dir",
        "--download_dir",
        help="Directory to download voices into (default: first data dir)",
    )
    parser.add_argument(
        "--update-voices",
        action="store_true",
        help="Download latest voices.json during startup",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=1.0,
        help="Volume multiplier (0.1-2.0, default: 1.0)",
    )
    parser.add_argument(
        "--auto-play",
        action="store_true",
        help="Automatically play audio after generation",
    )
    parser.add_argument(
        "--input-file",
        action="append",
        help="Text file(s) to read (can be used multiple times)",
    )
    parser.add_argument(
        "--json-input",
        "--json_input",
        action="store_true",
        help=(
            "Read stdin as JSONL with one utterance per line. Each line must "
            "contain a 'phoneme_ids' (list[int]) field; optional fields: "
            "speaker_id, language_id, output_file, speaker_embedding "
            "(default: --speaker-embedding), prosody_features (one element "
            "per phoneme id, each "
            '{"a1":..,"a2":..,"a3":..}, [a1, a2, a3] or null). Used by '
            "cross-runtime parity tests; phonemization is bypassed. With "
            "--streaming a line may have 'text' instead of 'phoneme_ids' "
            "and has no output_file."
        ),
    )
    parser.add_argument(
        "--custom-dict",
        action="append",
        metavar="FILE",
        help=(
            "Custom dictionary (JSON v1.0 / v2.0) that rewrites words in the "
            "input text before G2P; repeatable. Same formats and matching "
            "rules as the other runtimes (docs/features/custom-dictionary.md). "
            "Not applied to --json-input phoneme_ids"
        ),
    )
    parser.add_argument(
        "--output-timing",
        metavar="FILE",
        help=(
            "Write phoneme timing to FILE ('-' for stdout) from the model's "
            "durations output. When the durations cannot be used (not "
            "float32, no durations output, or none that line up, e.g. SSML) "
            "the audio is still written, the timing file is not, and stderr "
            "gets one 'piper-plus: durations: <code> (...); no timing written "
            "to FILE' line per timing file. With --output-dir each input line gets "
            "FILE_001, FILE_002, ... (the suffix goes before the extension). "
            "Not available with --output-raw, --streaming or --json-input"
        ),
    )
    parser.add_argument(
        "--timing-format",
        choices=TIMING_FORMATS,
        default="json",
        help="Format of --output-timing: json, tsv or srt (default: json)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help=(
            "Skip the ORT warmup inference at startup "
            "(same as PIPER_PLUS_DISABLE_WARMUP=1)"
        ),
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to console"
    )
    parser.add_argument(
        "--list-models",
        nargs="?",
        const="",
        default=None,
        metavar="LANG",
        help="List available voice models (optionally filter by language)",
    )
    parser.add_argument(
        "--download-model",
        metavar="NAME",
        help="Download a voice model by name",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show version and exit",
    )
    args = parser.parse_args()
    check_scale_args(parser, args)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    # When -f or --output-timing names stderr, stderr carries that output and
    # nothing else but the error line of a failed run: no log, no warning, no
    # model usage notice (docs/spec/output-file-contract.toml [std_device]
    # nothing_else_on_that_stream). Decided from the start-up flags only, as
    # the Go and Rust CLIs do (a JSONL line's output_file is not looked at).
    diag = sys.stderr
    if carries_stderr(args.output_file, args.output_timing):
        diag = silence_diagnostics()
    _LOGGER.debug(args)

    # Handle --version
    if args.version:
        try:
            from . import __version__

            print(__version__)
        except (ImportError, AttributeError):
            version_file = Path(__file__).parent.parent.parent.parent / "VERSION"
            if version_file.exists():
                print(version_file.read_text().strip())
            else:
                print("unknown")
        sys.exit(0)

    def resolve_model_dirs() -> None:
        # The working directory is read only here, when a voice is listed,
        # downloaded or looked up, and not as a parse-time default, so that
        # --help / --version work from a deleted one (#784).
        args.data_dir = data_dirs_with_cwd(args.data_dir)
        if not args.download_dir:
            # Download to first data directory by default
            args.download_dir = args.data_dir[0]

    # Handle --list-models
    if args.list_models is not None:
        from .download import list_voices

        resolve_model_dirs()
        list_voices(args.download_dir, language_filter=args.list_models)
        sys.exit(0)

    # Handle --download-model
    if args.download_model:
        from .download import download_model

        resolve_model_dirs()
        try:
            onnx_path, _config_path = download_model(
                args.download_model,
                args.download_dir,
            )
            print_model_notice(args.download_model, onnx_path)
            print("Model downloaded successfully!", file=sys.stderr)
            print(f"Use with:  --model {onnx_path}", file=sys.stderr)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    # --model is required for synthesis
    if not args.model:
        parser.error("--model is required (or use --list-models / --download-model)")

    if args.streaming:
        # --streaming writes raw PCM to stdout; it has no file output and no
        # timing. Only options the user gave are refused (all default off).
        for flag, given in (
            ("--output-file", args.output_file),
            ("--output-dir", args.output_dir),
            ("--output-timing", args.output_timing),
            ("--auto-play", args.auto_play),
        ):
            if given:
                parser.error(f"--streaming cannot be combined with {flag}")

    if args.output_timing:
        for flag, given in (
            ("--output-raw", args.output_raw),
            ("--json-input", args.json_input),
        ):
            if given:
                parser.error(
                    f"--output-timing cannot be combined with {flag}: "
                    "that mode writes no timing"
                )

    custom_dict = None
    if args.custom_dict:
        try:
            custom_dict = _load_custom_dict(args.custom_dict)
        except (OSError, ValueError) as e:
            parser.error(f"--custom-dict: {e}")

    # Download voice if file doesn't exist
    model_arg = args.model
    model_path = Path(args.model)
    if not model_path.exists():
        resolve_model_dirs()
        # Load voice info
        voices_info = get_voices(args.download_dir, update_voices=args.update_voices)

        # Resolve aliases for backwards compatibility with old voice names
        aliases_info: dict[str, Any] = {}
        for voice_info in voices_info.values():
            for voice_alias in voice_info.get("aliases", []):
                aliases_info[voice_alias] = {"_is_alias": True, **voice_info}

        voices_info.update(aliases_info)
        try:
            ensure_voice_exists(
                args.model, args.data_dir, args.download_dir, voices_info
            )
        except VoiceNotFoundError:
            # One line, exit 1 (inference-input-contract.toml [model]).
            raise model_missing_error(
                args.model,
                "no such file and not a known model name; see --list-models "
                "or --download-model",
            ) from None
        args.model, args.config = find_voice(args.model, args.data_dir)

    # Usage notice for models with terms (docs/reference/model-resolution.md §9)
    print_model_notice(model_arg, args.model, stream=diag)

    # --speaker before the model loads: a negative id or one past int64 is
    # out-of-range (the bound of the config's num_speakers is checked once
    # the config is read, before any synthesis; also in --json-input, where
    # a line without speaker_id takes it).
    _check_speaker_flag(args.speaker, None)

    # Create inference config
    config = InferenceConfig.from_args(args)

    if args.no_warmup:
        # The switch the warmup reads (docs/spec/ort-session-contract.toml).
        os.environ[_DISABLE_WARMUP_ENV] = "1"

    if args.streaming:
        _run_streaming(config, custom_dict, parser, json_input=args.json_input)
        return

    # Load voice
    voice = _load_model(
        lambda: PiperVoice.load(
            config.model_path, config_path=config.config_path, use_cuda=config.use_cuda
        ),
        config,
    )
    num_speakers = voice.config.num_speakers
    _check_speaker_flag(config.speaker_id, num_speakers)
    if not args.json_input:
        _check_phoneme_id_map(voice.config.phoneme_id_map, config)

    # --output-timing with a model without usable durations is not refused
    # here: the audio is written and one "piper-plus: durations: ..." line
    # says no timing was written ([runtime_feed] R1).

    # Resolve --language through the model's language_id_map (issue #1006,
    # #1019 / #1399): an unknown code or id stops the run, a model without a
    # map warns once and gets no id.
    if config.language is not None:
        try:
            selection = resolve_language(
                config.language,
                voice.config.language_id_map,
                voice.config.num_languages,
            )
            if not args.json_input and not voice.config.language_id_map:
                # no_map_unknown_text_code: text needs a G2P for the code.
                check_text_language_without_map(config.language)
        except LanguageNotInModelError as e:
            # One line, exit 1: piper-plus: language_id:
            # unknown-language-code / out-of-range (...).
            raise ValueError(f"{e} [--language]") from None
        if selection.warning is not None:
            print(f"Warning: --language: {selection.warning}", file=diag)
        config.language_id = selection.language_id
        _LOGGER.debug(
            "Language: %s (language_id=%s)", config.language, config.language_id
        )

    # Validate volume range
    if config.volume < 0.1 or config.volume > 2.0:
        _LOGGER.warning(
            "Volume should be between 0.1 and 2.0. Using: %s", config.volume
        )

    synthesize_args = config.to_synthesize_args()

    # JSONL phoneme_ids stdin path (cross-runtime parity contract).
    # Bypasses G2P so the input matches Rust / Go / C# `--json-input` exactly.
    if getattr(args, "json_input", False):
        import numpy as np

        from .jsonl_input import parse_jsonl_id, parse_prosody_features
        from .voice import check_speaker_embedding_width

        sample_rate = voice.config.sample_rate
        default_embedding = (
            np.asarray(config.speaker_embedding, dtype=np.float32)
            if config.speaker_embedding is not None
            else None
        )
        output_dir = Path(config.output_dir) if config.output_dir else None
        if output_dir is not None:
            ensure_output_dir(config.output_dir)
        single_output = (
            config.output_file
            if config.output_file and config.output_file != "-"
            else None
        )

        wrote_any = False
        # A line's language_id / language follow the --language rules
        # (Issue #1019 rule 5); a model without a map warns once per run.
        warned_no_language_map = config.language is not None

        def _line_language_id(
            entry: dict, line_language_id: int | None, line_number: int
        ) -> int | None:
            # line_language_id: the line's language_id checked by
            # parse_jsonl_id (an integer >= 0, None when absent or null).
            # An id / code the model does not have raises
            # LanguageNotInModelError: piper-plus: language_id: out-of-range /
            # unknown-language-code (...).
            nonlocal warned_no_language_map
            if line_language_id is not None:
                num_languages = getattr(voice.config, "num_languages", 1)
                if not voice.config.language_id_map and (
                    _takes_unmapped_language_ids(num_languages)
                ):
                    # No map but several languages: an id in
                    # [0, num_languages).
                    return _check_unmapped_language_id(num_languages, line_language_id)
                # A map checks the id; without one (num_languages <= 1) it
                # warns once and gets no id.
                language = str(line_language_id)
            elif entry.get("language"):
                language = str(entry["language"])
            else:
                # No language, or "language": "" (Issue #1019 rule 8).
                return config.language_id
            selection = resolve_language(language, voice.config.language_id_map)
            if selection.warning is not None and not warned_no_language_map:
                print(
                    f"Warning: JSON input line {line_number}: {selection.warning}",
                    file=diag,
                )
                warned_no_language_map = True
            return selection.language_id

        num_symbols = voice.config.num_symbols or None
        # stdin as bytes: a line that is not UTF-8 is "piper-plus: jsonl:
        # invalid-utf8 (...) [JSONL line N]"; N counts blank lines.
        for line_number, line in _stdin_lines():
            where = jsonl_where(line_number)
            # piper-plus: jsonl: invalid-json / wrong-dtype (...) [JSONL line N]
            entry = parse_jsonl_line(line, where)
            # Every field is checked as the line is read, before short-text
            # padding, before the line is synthesized and whether or not the
            # model declares the input (Issue #1086, B-2): phoneme_ids
            # (JSON integers in [0, num_symbols)), prosody_features,
            # speaker_id / language_id ([runtime_feed.jsonl_ids]; the
            # speaker id below num_speakers when that is > 1), the language,
            # and speaker_embedding (a flat array of finite numbers, then the
            # model's width; [runtime_feed.jsonl_speaker_embedding]).
            try:
                phoneme_ids = parse_jsonl_phoneme_ids(entry, num_symbols)
                prosody_rows = parse_prosody_features(entry)
                line_speaker_id = parse_jsonl_id(entry, "speaker_id")
                if line_speaker_id is not None:
                    check_speaker_id(line_speaker_id, num_speakers)
                line_language_id = parse_jsonl_id(entry, "language_id")
                line_embedding = parse_jsonl_speaker_embedding(entry)
                language_id = _line_language_id(entry, line_language_id, line_number)
                width = getattr(voice, "speaker_embedding_dim", None)
                if line_embedding is not None and width:
                    check_speaker_embedding_width(line_embedding, width)
            except ValueError as e:
                raise _on_line(e, where) from None
            with ort_run_failures():
                raw_audio = voice.synthesize_ids_to_raw(
                    phoneme_ids,
                    speaker_id=(
                        line_speaker_id
                        if line_speaker_id is not None
                        else config.speaker_id
                    ),
                    language_id=language_id,
                    length_scale=config.length_scale,
                    noise_scale=config.noise_scale,
                    noise_w=config.noise_w,
                    volume=config.volume,
                    # The line's own embedding, else --speaker-embedding, as
                    # the --streaming JSONL reading does.
                    speaker_embedding=(
                        line_embedding
                        if line_embedding is not None
                        else default_embedding
                    ),
                    prosody_features=prosody_rows,
                )

            # A line's output_file and --output-file are output-file paths,
            # the files of --output-dir output-dir ones (output-file
            # contract [scope]).
            line_output = entry.get("output_file")
            subsystem = "output-file"
            if line_output:
                wav_path: str | Path | None = str(line_output)
            elif output_dir is not None:
                wav_path = _auto_output_name(output_dir)
                subsystem = "output-dir"
            elif single_output is not None and not wrote_any:
                wav_path = single_output
            else:
                wav_path = None  # write to stdout

            wav_data = _wav_bytes(
                sample_rate,
                lambda wav_file, frames=raw_audio: wav_file.writeframes(frames),
            )
            write_output("-" if wav_path is None else wav_path, wav_data, subsystem)
            if wav_path is not None and not is_std_stream(wav_path):
                _LOGGER.info("Wrote %s", wav_path)
            wrote_any = True
        return

    def apply_custom_dict(text: str) -> str:
        """Rewrite *text* with --custom-dict before G2P (no-op without one)."""
        if custom_dict is None:
            return text
        rewritten = custom_dict.apply(text)
        if rewritten != text:
            _LOGGER.debug("Custom dict: %r -> %r", text, rewritten)
        return rewritten

    if args.output_timing:
        # The durations warning of the synthesis (logged by piper_plus.voice)
        # is replaced by the CLI's line, so stderr has exactly one
        # ``piper-plus: durations:`` line per timing file not written.
        logging.getLogger("piper_plus.voice").addFilter(_DropDurationsWarnings())

    def render(text: str, timing_path: str | None) -> tuple[bytes, Any]:
        """The WAV of *text*, made in memory, and its timing (or None).

        Nothing is written here: the WAV is written only after the synthesis
        succeeded, so a failed run leaves no 0-byte / header-only WAV and
        truncates no existing file (``[runtime_feed.cli]``), and the timing
        only after the WAV (:func:`finish_timing`, output-file contract
        ``[timing]``). A run that fails inside ONNX Runtime raises the
        ``piper-plus: inference: run-failed`` line.
        """
        timing_holder: list[Any] = []

        def write_frames(wav_file: wave.Wave_write) -> None:
            if timing_path is None:
                voice.synthesize(text, wav_file, **synthesize_args)
                return
            _, timing = voice.synthesize_with_timing(text, wav_file, **synthesize_args)
            timing_holder.append(timing)

        with ort_run_failures():
            wav_data = _wav_bytes(voice.config.sample_rate, write_frames)
        return wav_data, (timing_holder[0] if timing_holder else None)

    def finish_timing(timing: Any, timing_path: str | None) -> None:
        """Write the timing of a WAV already written (or say why not)."""
        if timing_path is None:
            return
        if timing is None:
            # The durations are not usable (none, not float32, none that line
            # up): the audio is written, no timing file (an existing one is
            # left as it was), one line for this timing file, exit 0 — also
            # with --debug (docs/spec/onnx-io-signature.toml [runtime_feed]).
            print(_durations_unavailable_warning(voice, timing_path), file=diag)
            return
        _write_timing(timing, timing_path, args.timing_format)

    # Determine input source
    def read_input_lines():
        """Generator that yields input lines from files or stdin."""
        if config.direct_text:
            # Direct text input
            yield apply_custom_dict(config.direct_text)
        elif config.input_files:
            # Read from files
            for file_path in config.input_files:
                try:
                    with open(file_path, encoding="utf-8") as f:
                        for line in f:
                            yield apply_custom_dict(line.strip())
                except Exception as e:
                    _LOGGER.error("Failed to read file %s: %s", file_path, e)
        else:
            # Read from stdin
            for line in sys.stdin:
                yield apply_custom_dict(line.strip())

    if config.output_format == "raw":
        # Read line-by-line
        with ort_run_failures():
            for line in read_input_lines():
                if not line:
                    continue

                # Write raw audio to stdout as its produced
                audio_stream = voice.synthesize_stream_raw(line, **synthesize_args)
                for audio_bytes in audio_stream:
                    sys.stdout.buffer.write(audio_bytes)
                    sys.stdout.buffer.flush()
    elif config.output_dir:
        output_dir = Path(config.output_dir)
        ensure_output_dir(config.output_dir)

        # Read line-by-line
        line_number = 0
        for line in read_input_lines():
            if not line:
                continue
            line_number += 1

            timing_path = (
                _timing_path_for_line(args.output_timing, line_number)
                if args.output_timing
                else None
            )
            wav_data, timing = render(line, timing_path)
            wav_path = _auto_output_name(output_dir)
            write_output(wav_path, wav_data, "output-dir")
            _LOGGER.info("Wrote %s", wav_path)
            finish_timing(timing, timing_path)
    else:
        # Read entire input
        if config.direct_text:
            # Direct text input
            text = config.direct_text
        elif config.input_files:
            # Read all files
            text_parts = []
            for file_path in config.input_files:
                try:
                    with open(file_path, encoding="utf-8") as f:
                        text_parts.append(f.read())
                except Exception as e:
                    _LOGGER.error("Failed to read file %s: %s", file_path, e)
            text = "\n".join(text_parts)
        else:
            # Read from stdin
            text = sys.stdin.read()
        text = apply_custom_dict(text)

        wav_data, timing = render(text, args.output_timing)
        if (not config.output_file) or (config.output_file == "-"):
            # Write to stdout or auto-play
            if config.auto_play:
                # Create temporary file for auto-play
                with tempfile.NamedTemporaryFile(
                    suffix=".wav", delete=False
                ) as temp_file:
                    temp_path = temp_file.name
                    temp_file.write(wav_data)
                finish_timing(timing, args.output_timing)

                _LOGGER.info("Playing audio...")
                play_audio_file(temp_path, voice.config.sample_rate)

                # Clean up temp file
                try:
                    os.unlink(temp_path)
                except OSError:
                    # The audio has been played; a temp file that is already
                    # gone or cannot be removed does not fail the run.
                    pass
            else:
                # Write to stdout
                write_output("-", wav_data, "output-file")
                finish_timing(timing, args.output_timing)
        else:
            # Write to the path as given (a std device name goes to its fd),
            # then the timing (output-file contract).
            write_output(config.output_file, wav_data, "output-file")
            finish_timing(timing, args.output_timing)

            # Auto-play if requested (a file, not a stream)
            if config.auto_play and not is_std_stream(config.output_file):
                _LOGGER.info("Playing audio file: %s", config.output_file)
                play_audio_file(str(config.output_file), voice.config.sample_rate)


if __name__ == "__main__":
    main()
