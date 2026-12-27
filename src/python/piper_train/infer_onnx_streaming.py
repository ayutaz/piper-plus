#!/usr/bin/env python3

import argparse
import logging
import math
import os
import sys
import time

# from pathlib import Path  # noqa: F401 - May be used in future
import numpy as np

from .infer_onnx import (
    LANGUAGE_ID_OUT_OF_RANGE_ERROR,
    LanguageNotInModelError,
    check_unmapped_language_id,
    iter_jsonl_lines,
    parse_jsonl_id,
    parse_jsonl_phoneme_ids,
    parse_jsonl_prosody_features,
    parse_jsonl_speaker_embedding,
)
from .ort_import import import_onnxruntime
from .ort_utils import (
    build_conditioning_feed,
    check_audio_output_declared,
    check_flag_minimum,
    check_scales,
    check_speaker_id,
    config_num_speakers,
    config_num_symbols,
    create_session_options,
    declared_input_names,
    load_config_json,
    load_onnx_session,
    model_missing_error,
    parse_phoneme_type,
    resolve_scales,
    resolve_session_speaker_embedding_dim,
    run_and_read_outputs,
    warmup_onnx_session,
)
from .output_file import exit_quietly_on_closed_stream


onnxruntime = import_onnxruntime()

_LOGGER = logging.getLogger("piper_train.infer_onnx")

# Output names of export_onnx_streaming's encoder ("g" only for a model with
# speaker or language conditioning) and decoder; read by name, not position.
ENCODER_OUTPUT_NAMES = ("z", "y_mask")
ENCODER_CONDITIONING_OUTPUT = "g"


# One fixed scale for every chunk. The batch tools (infer_onnx, the runtimes)
# peak-normalise each inference, which needs the whole utterance before the
# first sample is written; here the decoder output is written chunk by chunk,
# and normalising each chunk to its own peak made every chunk full scale.
MAX_WAV_VALUE = 32767.0


def float_to_int16_fixed_scale(audio: np.ndarray) -> np.ndarray:
    """float audio (trained on [-1, 1]) -> int16 with a fixed scale and clip."""
    return np.clip(audio * MAX_WAV_VALUE, -MAX_WAV_VALUE, MAX_WAV_VALUE).astype(
        np.int16
    )


class SpeechStreamer:
    """
    Stream speech in real time.

    Args:
        encoder_path: path to encoder ONNX model
        decoder_path: path to decoder ONNX model
        sample_rate: output sample rate
        chunk_size: number of mel frames to decode in each steps (time in secs = chunk_size * 256)
        chunk_padding: number of mel frames to be concatinated to the start and end of the current chunk to reduce decoding artifacts  # noqa: E501
        config: the model's config.json (dict) or None; its optional
            ``speaker_embedding_dim`` gives the width of a dynamic
            ``speaker_embedding`` axis of the encoder

    Raises ``ValueError`` starting with ``piper-plus: speaker_embedding:``
    (``dim-unknown`` / ``config-dim-mismatch`` / ``invalid-config-dim``)
    when the encoder's ``speaker_embedding`` width cannot be resolved, with
    ``piper-plus: output: missing`` when the decoder has no ``output``
    output, and ``ValueError`` when the encoder has no ``z`` / ``y_mask``
    output.
    """

    def __init__(
        self,
        encoder_path,
        decoder_path,
        sample_rate,
        chunk_size=45,
        chunk_padding=10,
        config=None,
    ):
        sess_options = create_session_options()
        # A path that is not there: piper-plus: model: missing; a file ONNX
        # Runtime cannot load: piper-plus: model: invalid-onnx (ValueError).
        for path in (encoder_path, decoder_path):
            if not os.path.exists(path):
                raise model_missing_error(path)
        _LOGGER.debug("Loading encoder model from %s", encoder_path)
        self.encoder = load_onnx_session(
            lambda: onnxruntime.InferenceSession(
                encoder_path, sess_options=sess_options
            ),
            encoder_path,
        )
        _LOGGER.debug("Loading decoder model from %s", decoder_path)
        self.decoder = load_onnx_session(
            lambda: onnxruntime.InferenceSession(
                decoder_path, sess_options=sess_options
            ),
            decoder_path,
        )

        # The speaker_embedding width is fixed here, at load (the rule of PR
        # #1418): the encoder's static width, else config.json
        # speaker_embedding_dim; no 192 is guessed.
        self.speaker_embedding_dim = resolve_session_speaker_embedding_dim(
            self.encoder, config
        )
        # Outputs are read by name (docs/spec/onnx-io-signature.toml
        # [runtime_feed]); a graph without them is refused here, at load.
        encoder_outputs = {o.name for o in self.encoder.get_outputs()}
        missing = [n for n in ENCODER_OUTPUT_NAMES if n not in encoder_outputs]
        if missing:
            raise ValueError(
                f"the encoder has no {missing} output (outputs: "
                f"{sorted(encoder_outputs)}); expected an export_onnx_streaming "
                "encoder.onnx"
            )
        check_audio_output_declared(self.decoder)
        self.decoder_input_names = declared_input_names(self.decoder)

        # Warmup encoder only (decoder requires encoder output as input). The
        # encoder has no "output" audio tensor, so its outputs are not read.
        warmup_onnx_session(
            self.encoder,
            read_audio_output=False,
            speaker_embedding_dim=self.speaker_embedding_dim,
        )

        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.chunk_padding = chunk_padding

    def encoder_infer(self, enc_input) -> dict[str, np.ndarray]:
        """Run the encoder; its outputs by name (``z``, ``y_mask`` [, ``g``])."""
        ENC_START = time.perf_counter()
        names = [o.name for o in self.encoder.get_outputs()]
        enc_output = dict(zip(names, self.encoder.run(names, enc_input), strict=True))
        ENC_INFER = time.perf_counter() - ENC_START
        _LOGGER.debug(f"Encoder inference {round(ENC_INFER * 1000)}")
        wav_length = enc_output["z"].shape[2] * 256
        enc_rtf = round(ENC_INFER / (wav_length / self.sample_rate), 2)
        _LOGGER.debug(f"Encoder RTF {enc_rtf}")
        return enc_output

    def decoder_infer(self, z, y_mask, g=None):
        # Only the inputs the decoder declares; "output" read by name (a
        # non-float32 one raises "piper-plus: output: wrong-dtype").
        dec_input = {"z": z, "y_mask": y_mask}
        if g is not None and "g" in self.decoder_input_names:
            dec_input["g"] = g
        DEC_START = time.perf_counter()
        audio, _durations = run_and_read_outputs(self.decoder, dec_input)
        audio = audio.squeeze()
        DEC_INFER = time.perf_counter() - DEC_START
        _LOGGER.debug(f"Decoder inference {round(DEC_INFER * 1000)}")
        dec_rtf = round(DEC_INFER / (len(audio) / self.sample_rate), 2)
        _LOGGER.debug(f"Decoder RTF {dec_rtf}")
        return audio

    def chunk(self, enc_output: dict[str, np.ndarray]):
        z, y_mask = enc_output["z"], enc_output["y_mask"]
        g = enc_output.get(ENCODER_CONDITIONING_OUTPUT)
        dec_args = [] if g is None else [g]
        n_frames = z.shape[2]
        if n_frames <= (self.chunk_size + (2 * self.chunk_padding)):
            # Too short to stream: decode it whole. (This is a generator, so
            # the audio has to be yielded; a return value would be dropped.)
            yield self.decoder_infer(z, y_mask, *dec_args)
            return
        split_at = [
            i * self.chunk_size for i in range(1, math.ceil(n_frames / self.chunk_size))
        ]
        chunks = list(
            zip(
                np.split(z, split_at, axis=2),
                np.split(y_mask, split_at, axis=2),
                strict=False,
            )
        )
        for idx, (z_chunk, y_mask_chunk) in enumerate(chunks):
            # Per chunk: the last chunk has no end padding to cut.
            wav_start_pad = wav_end_pad = None
            if idx > 0:
                prev_z, prev_y_mask = chunks[idx - 1]
                start_zpad = prev_z[:, :, -self.chunk_padding :]
                start_ypad = prev_y_mask[:, :, -self.chunk_padding :]
                z_chunk = np.concatenate([start_zpad, z_chunk], axis=2)
                y_mask_chunk = np.concatenate([start_ypad, y_mask_chunk], axis=2)
                wav_start_pad = start_zpad.shape[2] * 256
            if (idx + 1) < len(chunks):
                next_z, next_y_mask = chunks[idx + 1]
                end_zpad = next_z[:, :, : self.chunk_padding]
                end_ypad = next_y_mask[:, :, : self.chunk_padding]
                z_chunk = np.concatenate([z_chunk, end_zpad], axis=2)
                y_mask_chunk = np.concatenate([y_mask_chunk, end_ypad], axis=2)
                wav_end_pad = -(end_zpad.shape[2] * 256)
            audio = self.decoder_infer(z_chunk, y_mask_chunk, *dec_args)
            yield audio[wav_start_pad:wav_end_pad]

    def stream(self, encoder_input):
        start_time = time.perf_counter()
        has_shown_latency = False
        _LOGGER.debug("Starting synthesis")
        enc_output = self.encoder_infer(encoder_input)
        for wav in self.chunk(enc_output):
            if len(wav) == 0:
                continue
            if not has_shown_latency:
                LATENCY = round((time.perf_counter() - start_time) * 1000)
                _LOGGER.debug(f"Latency {LATENCY}")
                has_shown_latency = True
            yield float_to_int16_fixed_scale(wav).tobytes()
        _LOGGER.debug("Synthesis done!")


def build_encoder_input(
    utt: dict,
    encoder,
    scales: np.ndarray,
    speaker_embedding_dim: int | None = None,
    num_speakers: int | None = None,
    num_symbols: int | None = None,
) -> dict:
    """Encoder feed for one JSONL utterance, for the inputs the encoder declares.

    Same JSONL fields and rules as ``piper_train.infer_onnx``:
    ``phoneme_ids``; ``speaker_id`` / ``language_id`` (a JSON integer >= 0,
    ``null`` or absent = not given; ``parse_jsonl_id``, so ``"1"`` / ``true``
    / ``1.7`` raise ``piper-plus: <key>: wrong-dtype`` and a negative one
    ``piper-plus: <key>: out-of-range``, as does a ``speaker_id`` >=
    ``num_speakers`` when that is > 1); ``prosody_features`` (contract
    ``[prosody_features.jsonl]``; zeros when absent); ``phoneme_ids`` (JSON
    integers, else ``piper-plus: phoneme_ids: wrong-dtype``; ``[]`` is
    ``empty``; a negative id, or one >= ``num_symbols`` when that is given,
    ``out-of-range``);
    ``speaker_embedding`` (a flat array of finite numbers whether or not the
    encoder declares the input, else ``piper-plus: speaker_embedding:
    wrong-dtype``).
    ``sid`` / ``lid`` / ``speaker_embedding`` / mask are fed by
    ``build_conditioning_feed`` (docs/spec/onnx-io-signature.toml
    [runtime_feed]): each only when the encoder declares it, the ids or 0,
    the line's embedding (exactly ``speaker_embedding_dim`` values, the width
    resolved when the encoder loaded, else
    ``piper-plus: speaker_embedding: wrong-dim``) or zeros of that width.

    ``encoder`` is the encoder session (only ``get_inputs()`` is read).
    Every error is a ``ValueError`` raised before the encoder runs.
    """
    phoneme_ids = parse_jsonl_phoneme_ids(utt, num_symbols)
    rows = parse_jsonl_prosody_features(utt)
    speaker_id = parse_jsonl_id(utt, "speaker_id")
    if speaker_id is not None:
        check_speaker_id(speaker_id, num_speakers)
    language_id = parse_jsonl_id(utt, "language_id")
    speaker_embedding = parse_jsonl_speaker_embedding(utt)
    text = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
    feed = {
        "input": text,
        "input_lengths": np.array([text.shape[1]], dtype=np.int64),
        "scales": scales,
    }
    feed.update(
        build_conditioning_feed(
            encoder,
            speaker_id=speaker_id,
            language_id=language_id,
            speaker_embedding=speaker_embedding,
            speaker_embedding_dim=speaker_embedding_dim,
        )
    )
    if "prosody_features" in declared_input_names(encoder):
        if rows is None:
            feed["prosody_features"] = np.zeros((1, text.shape[1], 3), dtype=np.int64)
        else:
            feed["prosody_features"] = np.expand_dims(np.array(rows, dtype=np.int64), 0)
    return feed


def main():
    """Main entry point"""
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(prog="piper_train.infer_onnx_streaming")
    parser.add_argument(
        "--encoder", required=True, help="Path to encoder model (.onnx)"
    )
    parser.add_argument(
        "--decoder", required=True, help="Path to decoder  model (.onnx)"
    )
    parser.add_argument("--sample-rate", type=int, default=22050)
    # No argparse default: an omitted flag takes --config's ``inference``
    # section, then 0.4 / 1.0 / 0.5 (ort_utils.resolve_scales, Issue #1071).
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Noise scale (default: config inference.noise_scale, else 0.4)",
    )
    parser.add_argument(
        "--noise-scale-w",
        type=float,
        default=None,
        help="Noise width (default: config inference.noise_w, else 0.5)",
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="Length scale (default: config inference.length_scale, else 1.0)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="config.json of the model (inference scales, phoneme_type, "
        "language_id_map / num_languages: what a line's language_id is "
        "checked against, and speaker_embedding_dim: the width of a dynamic "
        "speaker_embedding axis)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=45,
        help="Number of mel frames to decode at each step",
    )
    parser.add_argument(
        "--chunk-padding",
        type=int,
        default=5,
        help="Number of mel frames to add to the start and end of the current chunk to reduce decoding artifacts",  # noqa: E501
    )

    args = parser.parse_args()

    config = None
    if args.config:
        try:
            config = load_config_json(args.config)
        except ValueError as e:
            # piper-plus: config: invalid-json (<path>: <reason>)
            raise SystemExit(str(e)) from None
        try:
            parse_phoneme_type(config)
        except ValueError as e:
            raise SystemExit(f"{e} [{args.config}]") from None
    noise_scale, length_scale, noise_scale_w = resolve_scales(
        config.get("inference") if config else None,
        noise_scale=args.noise_scale,
        length_scale=args.length_scale,
        noise_w=args.noise_scale_w,
    )
    # docs/spec/inference-input-contract.toml [scales] and the integer
    # flags: one line, exit 1, before the models load.
    try:
        check_scales(noise_scale, length_scale, noise_scale_w)
        check_flag_minimum("--sample-rate", args.sample_rate, 1)
        check_flag_minimum("--chunk-size", args.chunk_size, 1)
        check_flag_minimum("--chunk-padding", args.chunk_padding, 0)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    try:
        streamer = SpeechStreamer(
            encoder_path=os.fspath(args.encoder),
            decoder_path=os.fspath(args.decoder),
            sample_rate=args.sample_rate,
            chunk_size=args.chunk_size,
            chunk_padding=args.chunk_padding,
            config=config,
        )
    except ValueError as e:
        if str(e).startswith("piper-plus: "):
            raise SystemExit(str(e)) from None
        raise

    output_buffer = sys.stdout.buffer
    language_id_map = (config or {}).get("language_id_map") or None
    # A line's language_id under --config (docs/spec/cli-flag-contract.toml
    # [language_resolution], as piper_train.infer_onnx reads it; cases:
    # tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json): an id the
    # map lacks stops the run; a config without a map and num_languages <= 1
    # warns once and lid gets 0; without a map but num_languages N > 1, an id
    # outside [0, N) stops the run (check_unmapped_language_id). Without
    # --config the id goes to the encoder unchecked.
    warned_no_language_map = False

    num_symbols = config_num_symbols(config)
    # The binary stream, so bytes that are not UTF-8 name their line; line
    # numbers are physical (blank lines count), as piper_train.infer_onnx.
    lines = iter_jsonl_lines(getattr(sys.stdin, "buffer", sys.stdin))
    while True:
        try:
            line_number, utt = next(lines)
        except StopIteration:
            break
        except ValueError as e:
            # piper-plus: jsonl: invalid-utf8 / invalid-json / wrong-dtype (...)
            # [JSONL line N]
            raise SystemExit(str(e)) from None
        try:
            language_id = parse_jsonl_id(utt, "language_id")
        except ValueError as e:
            raise SystemExit(f"{e} [JSONL line {line_number}]") from None
        if language_id is not None and language_id_map is not None:
            if language_id not in language_id_map.values():
                available = ", ".join(
                    code
                    for code, _ in sorted(language_id_map.items(), key=lambda kv: kv[1])
                )
                raise SystemExit(
                    f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language_id {language_id} "
                    "is not in this model's language_id_map; available: "
                    f"{available}) [JSONL line {line_number}]"
                )
        elif language_id is not None and config is not None:
            try:
                kept = check_unmapped_language_id(config, language_id)
            except LanguageNotInModelError as e:
                raise SystemExit(f"{e} [JSONL line {line_number}]") from None
            if kept is None:
                if not warned_no_language_map:
                    _LOGGER.warning(
                        "JSONL language_id %d: the model config has no "
                        "language_id_map, so no language id is selected",
                        language_id,
                    )
                    warned_no_language_map = True
                utt = {**utt, "language_id": None}
        scales = np.array(
            [noise_scale, length_scale, noise_scale_w],
            dtype=np.float32,
        )
        try:
            encoder_input = build_encoder_input(
                utt,
                streamer.encoder,
                scales,
                speaker_embedding_dim=streamer.speaker_embedding_dim,
                num_speakers=config_num_speakers(config),
                num_symbols=num_symbols,
            )
        except ValueError as e:
            raise SystemExit(f"{e} [JSONL line {line_number}]") from None

        stream = streamer.stream(encoder_input)
        try:
            for wav_chunk in stream:
                output_buffer.write(wav_chunk)
                output_buffer.flush()
        except BrokenPipeError:
            # The stdout reader went away (EPIPE, `| head -c 10`): stop,
            # print nothing, exit 0 (docs/spec/output-file-contract.toml
            # [std_device] broken_pipe).
            exit_quietly_on_closed_stream()
        except ValueError as e:
            # The decoder's "output" (wrong-dtype): one line, exit 1.
            if str(e).startswith("piper-plus: "):
                raise SystemExit(f"{e} [JSONL line {line_number}]") from None
            raise


def denoise(
    audio: np.ndarray, bias_spec: np.ndarray, denoiser_strength: float
) -> np.ndarray:
    audio_spec, audio_angles = transform(audio)

    a = bias_spec.shape[-1]
    b = audio_spec.shape[-1]
    repeats = max(1, math.ceil(b / a))
    bias_spec_repeat = np.repeat(bias_spec, repeats, axis=-1)[..., :b]

    audio_spec_denoised = audio_spec - (bias_spec_repeat * denoiser_strength)
    audio_spec_denoised = np.clip(audio_spec_denoised, a_min=0.0, a_max=None)
    audio_denoised = inverse(audio_spec_denoised, audio_angles)

    return audio_denoised


def stft(x, fft_size, hopsamp):
    """Compute and return the STFT of the supplied time domain signal x.
    Args:
        x (1-dim Numpy array): A time domain signal.
        fft_size (int): FFT size. Should be a power of 2, otherwise DFT will be used.
        hopsamp (int):
    Returns:
        The STFT. The rows are the time slices and columns are the frequency bins.
    """
    window = np.hanning(fft_size)
    fft_size = int(fft_size)
    hopsamp = int(hopsamp)
    return np.array(
        [
            np.fft.rfft(window * x[i : i + fft_size])
            for i in range(0, len(x) - fft_size, hopsamp)
        ]
    )


def istft(X, fft_size, hopsamp):
    """Invert a STFT into a time domain signal.
    Args:
        X (2-dim Numpy array): Input spectrogram. The rows are the time slices and columns are the frequency bins.  # noqa: E501
        fft_size (int):
        hopsamp (int): The hop size, in samples.
    Returns:
        The inverse STFT.
    """
    fft_size = int(fft_size)
    hopsamp = int(hopsamp)
    window = np.hanning(fft_size)
    time_slices = X.shape[0]
    len_samples = int(time_slices * hopsamp + fft_size)
    x = np.zeros(len_samples)
    for n, i in enumerate(range(0, len(x) - fft_size, hopsamp)):
        x[i : i + fft_size] += window * np.real(np.fft.irfft(X[n]))
    return x


def inverse(magnitude, phase):
    recombine_magnitude_phase = np.concatenate(
        [magnitude * np.cos(phase), magnitude * np.sin(phase)], axis=1
    )

    x_org = recombine_magnitude_phase
    n_b, n_f, n_t = x_org.shape  # pylint: disable=unpacking-non-sequence
    x = np.empty([n_b, n_f // 2, n_t], dtype=np.complex64)
    x.real = x_org[:, : n_f // 2]
    x.imag = x_org[:, n_f // 2 :]
    inverse_transform = []
    for y in x:
        y_ = istft(y.T, fft_size=1024, hopsamp=256)
        inverse_transform.append(y_[None, :])

    inverse_transform = np.concatenate(inverse_transform, 0)

    return inverse_transform


def transform(input_data):
    x = input_data
    real_part = []
    imag_part = []
    for y in x:
        y_ = stft(y, fft_size=1024, hopsamp=256).T
        real_part.append(y_.real[None, :, :])  # pylint: disable=unsubscriptable-object
        imag_part.append(y_.imag[None, :, :])  # pylint: disable=unsubscriptable-object
    real_part = np.concatenate(real_part, 0)
    imag_part = np.concatenate(imag_part, 0)

    magnitude = np.sqrt(real_part**2 + imag_part**2)
    phase = np.arctan2(imag_part.data, real_part.data)

    return magnitude, phase


if __name__ == "__main__":
    main()
