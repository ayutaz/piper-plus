#!/usr/bin/env python3
"""piper-plus WebUI - Gradio-based interface for text-to-speech synthesis."""

import argparse
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime

from piper_plus_g2p.base import Phonemizer
from piper_plus_g2p.ssml import SSMLParser
from piper_train.infer_onnx import (
    LanguageNotInModelError,
    check_text_language_without_map,
    ids_have_bos_eos,
    prepare_short_text_input,
    resolve_hop_size,
    resolve_language_id,
    text_to_phoneme_ids_and_prosody,
    trim_short_text_output,
)
from piper_train.model_manager import print_model_notice
from piper_train.ort_utils import (
    build_conditioning_feed,
    check_scales,
    check_speaker_id,
    config_num_speakers,
    create_session_with_cache,
    load_config_json,
    load_onnx_session,
    parse_phoneme_type,
    resolve_scales,
    resolve_session_speaker_embedding_dim,
    run_and_read_outputs,
    warmup_onnx_session,
)


# The image installs piper_train + piper_plus_g2p but not the piper_plus
# runtime, so the Dockerfiles copy ``piper_plus/text_splitter.py`` (it has no
# dependencies) next to this file. Outside the image the package is imported.
try:
    from piper_plus.text_splitter import split_sentences
except ImportError:
    from piper_plus_text_splitter import split_sentences


# Languages exposed in the WebUI dropdown.
#
# Kept in sync with `docker/python-inference/inference.py:SUPPORTED_LANGUAGES`
# and the canonical 6-lang multilingual training set documented in CLAUDE.md
# (ja=0, en=1, zh=2, es=3, fr=4, pt=5).
#
# Why this list is 6 and not 8 (G2P-supported languages):
#   piper_plus_g2p ships phonemizers for 8 languages (adds ko + sv), but the
#   only trained checkpoints we ship — 6lang base / Tsukuyomi-chan FT / CSS10
#   JA — have no language embedding for ko/sv. Selecting an unsupported
#   language in the UI would (a) phonemize with the correct G2P, then (b)
#   silently fall back to `lid=0` (Japanese) in `synthesize()` and (c) drop
#   any unique-to-that-language phonemes that are not in the model's
#   phoneme_id_map as "Unknown phoneme" warnings. The audio that comes out
#   is neither Swedish nor Japanese — just confusing. We hide these
#   languages from the UI rather than ship that footgun. Re-add `ko` / `sv`
#   here once a checkpoint with those language ids is published.
#
# `pt-PT` reads European Portuguese with the model's `pt` language id
# (docs/spec/pt-dialect-contract.toml, Issue #1399); `pt` is Brazilian.
SAMPLE_TEXTS = {
    "ja": "こんにちは、今日はとても良い天気ですね。散歩に出かけましょう。",
    "en": "Hello, how are you today? The weather is beautiful, let's go for a walk.",
    "zh": "你好，今天天气非常好。我们一起去散步吧。",
    "es": "Hola, ¿cómo estás hoy? El clima es hermoso, vamos a dar un paseo.",
    "fr": "Bonjour, comment allez-vous aujourd'hui? Il fait beau, allons nous promener.",
    "pt": "Olá, como você está hoje? O tempo está lindo, vamos dar um passeio.",
    "pt-PT": "Olá, como está hoje? Está um dia lindo, vamos dar um passeio.",
}


def on_language_change(language: str) -> str:
    """Return sample text for the selected language."""
    return SAMPLE_TEXTS.get(language, "")


_session_cache: dict[str, onnxruntime.InferenceSession] = {}
_speaker_embedding_dim_cache: dict[str, int | None] = {}
_config_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()


def _get_session(model_path: str) -> onnxruntime.InferenceSession:
    """Return a cached InferenceSession, creating one if needed.

    The width of the ``speaker_embedding`` input is resolved here, when the
    model loads (docs/spec/inference-input-contract.toml
    [speaker_embedding.resolution], the rule of PR #1418): the graph's
    static axis, checked against config.json ``speaker_embedding_dim``; a
    dynamic axis needs that key (no 192 / 256 is assumed). Raises
    ``ValueError`` (``piper-plus: speaker_embedding: dim-unknown`` /
    ``config-dim-mismatch`` / ``invalid-config-dim``) and caches nothing
    then. The warmup feeds the resolved width. A file ONNX Runtime cannot
    load raises ``ValueError`` ``piper-plus: model: invalid-onnx``.
    """
    config = _get_config(model_path)
    with _cache_lock:
        if model_path not in _session_cache:
            session = load_onnx_session(
                lambda: create_session_with_cache(
                    model_path, device="cpu", intra_op_threads=1
                ),
                model_path,
            )
            dim = resolve_session_speaker_embedding_dim(session, config)
            warmup_onnx_session(session, speaker_embedding_dim=dim)
            _session_cache[model_path] = session
            _speaker_embedding_dim_cache[model_path] = dim
            # Usage notice for models with terms (docs/reference/model-resolution.md §9)
            print_model_notice(model_path)
        return _session_cache[model_path]


def _get_speaker_embedding_dim(model_path: str) -> int | None:
    """Width of the model's ``speaker_embedding`` input (None: no input)."""
    _get_session(model_path)
    with _cache_lock:
        return _speaker_embedding_dim_cache.get(model_path)


def _get_config(model_path: str) -> dict | None:
    """Return a cached config dict, loading from disk if needed.

    An unsupported ``phoneme_type`` (espeak, text, ...) raises ``ValueError``
    (Issue #1082).
    """
    with _cache_lock:
        if model_path not in _config_cache:
            config = load_config(model_path)
            if config is None:
                return None
            parse_phoneme_type(config)
            _config_cache[model_path] = config
        return _config_cache[model_path]


def model_scales(model_path: str | None) -> tuple[float, float, float]:
    """``(noise_scale, length_scale, noise_w)`` the sliders start at.

    config.json's ``inference`` section of the model, else 0.4 / 1.0 / 0.5
    (Issue #1071). The sliders always pass a value, so what the user sees is
    what the model gets.
    """
    try:
        config = load_config(model_path) if model_path else None
    except ValueError:
        # A config.json that cannot be read: the fallback values here;
        # synthesize() shows the "piper-plus: config: ..." line.
        config = None
    return resolve_scales(config.get("inference") if config else None)


def audio_float_to_int16(
    audio: np.ndarray, max_wav_value: float = 32767.0
) -> np.ndarray:
    """Normalize audio and convert to int16 range."""
    audio_norm = audio * (max_wav_value / max(0.01, np.max(np.abs(audio))))
    audio_norm = np.clip(audio_norm, -max_wav_value, max_wav_value)
    audio_norm = audio_norm.astype("int16")
    return audio_norm


def find_models(model_dir: str) -> list[str]:
    """Find all ONNX models in the given directory."""
    model_dir_path = Path(model_dir)
    models = sorted(model_dir_path.glob("**/*.onnx"))
    return [str(m) for m in models]


def load_config(model_path: str) -> dict | None:
    """Load config.json associated with a model (``None``: there is none).

    A file that cannot be read or is not a JSON object raises ``ValueError``
    ``piper-plus: config: unreadable / invalid-json (<path>: ...)``
    (docs/spec/inference-input-contract.toml [config_file]).
    """
    model_p = Path(model_path)
    for config_path in [
        model_p.with_suffix(".onnx.json"),
        model_p.parent / "config.json",
    ]:
        if config_path.exists():
            return load_config_json(config_path)
    return None


_SHORT_TEXT_THRESHOLD = 10

# Silence after every plain-text sentence: PiperVoice's default
# sentence_silence (DEFAULT_SENTENCE_SILENCE, docs/spec/streaming-api-contract.toml
# [non_streaming] default_sentence_silence). The UI has no sentence_silence
# setting.
_SENTENCE_SILENCE = 0.2

# Silence after an SSML document: the same default (docs/spec/ssml-contract.toml
# [synthesis]); tests replace this value.
_SSML_SENTENCE_SILENCE = _SENTENCE_SILENCE


def _strip_control_chars(text: str) -> str:
    """Strip control characters by docs/spec/input-sanitize-contract.toml.

    SSML detection reads the cleaned text, so ``\\u001c<speak>...`` is SSML,
    as in ``PiperVoice``. The image installs piper_plus_g2p (from the source
    tree, with piper_train) and not the piper_plus runtime;
    ``Phonemizer._strip_control_chars`` implements the rule and uses no
    instance state.
    """
    return Phonemizer._strip_control_chars(None, text)  # type: ignore[arg-type]


def _is_short_text(text: str, threshold: int = _SHORT_TEXT_THRESHOLD) -> bool:
    """Check if text is short (excluding whitespace); SSML never is (#1092).

    SSML is detected by docs/spec/ssml-contract.toml [detection]
    (``SSMLParser.is_ssml``).
    """
    if SSMLParser.is_ssml(text):
        return False
    return sum(1 for c in text if not c.isspace()) <= threshold


def _build_session_inputs(
    session,
    phoneme_ids: list[int],
    prosody_features_data: list,
    speaker_id: int,
    language: str,
    language_id_map: dict,
    noise_scale: float,
    length_scale: float,
    noise_scale_w: float,
    speaker_embedding_dim: int | None = None,
) -> dict:
    """Build the ONNX input feed from the inputs the graph declares.

    docs/spec/onnx-io-signature.toml [runtime_feed]: ``sid`` / ``lid``
    whenever declared; the WebUI takes no embedding, so ``speaker_embedding``
    is zeros of ``speaker_embedding_dim`` (the width resolved when the model
    loaded, ``_get_speaker_embedding_dim``, Issue #1082; without it a dynamic
    axis is ``piper-plus: speaker_embedding: dim-unknown``) and
    ``speaker_embedding_mask``, only when declared, is 0 (Issue #426 models
    then use ``emb_g(sid)``). The current zero-shot exports declare
    ``speaker_embedding`` without the mask and get no mask.

    ``lid`` is ``resolve_language_id``: the five pt dialect codes use the id
    of ``pt`` and a code the map lacks raises ``LanguageNotInModelError``
    (Issues #1399, #1019); no map or a combination such as ja-en is 0.
    """
    input_names = {inp.name for inp in session.get_inputs()}

    text_array = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
    text_lengths = np.array([text_array.shape[1]], dtype=np.int64)
    scales = np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32)

    language_id = None
    if "lid" in input_names:
        language_id = resolve_language_id(language, language_id_map)

    inputs: dict = {
        "input": text_array,
        "input_lengths": text_lengths,
        "scales": scales,
        **build_conditioning_feed(
            session,
            speaker_id=int(speaker_id),
            language_id=language_id,
            speaker_embedding_dim=speaker_embedding_dim,
        ),
    }

    if "prosody_features" in input_names:
        if prosody_features_data:
            prosody_array = []
            for pf in prosody_features_data:
                if pf is None:
                    prosody_array.append([0, 0, 0])
                else:
                    prosody_array.append([pf["a1"], pf["a2"], pf["a3"]])
            prosody_np = np.expand_dims(np.array(prosody_array, dtype=np.int64), 0)
        else:
            prosody_np = np.zeros((1, text_array.shape[1], 3), dtype=np.int64)
        inputs["prosody_features"] = prosody_np

    return inputs


def _synthesize_utterance(
    text: str,
    *,
    session,
    phoneme_id_map: dict,
    language_id_map: dict,
    sample_rate: int,
    hop_size: int,
    speaker_id: int,
    language: str,
    noise_scale: float,
    length_scale: float,
    noise_scale_w: float,
    phoneme_type: str | None = None,
    speaker_embedding_dim: int | None = None,
    skip_empty: bool = False,
) -> np.ndarray:
    """Synthesize one utterance (plain text or one SSML segment) to int16.

    ``skip_empty`` (SSML segments) returns no audio when no phoneme ID can be
    made, so the segment's break and the document silence stay, as a
    punctuation-only segment never fails in ``PiperVoice._render_ssml``.

    Runs the short-text steps of PiperVoice (docs/spec/short-text-contract.toml,
    issue #1078): Strategy B always; Strategy A and the post-trims only when
    the IDs are bracketed by BOS/EOS. ``phoneme_type`` is config.json's,
    parsed by ``parse_phoneme_type``; ``speaker_embedding_dim`` is the width
    resolved when the model loaded (Issue #1082).
    """
    phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
        text,
        phoneme_id_map,
        language=language,
        language_id_map=language_id_map,
        phoneme_type=phoneme_type,
    )
    if skip_empty and not phoneme_ids:
        return np.zeros(0, dtype=np.int16)

    plan = prepare_short_text_input(
        phoneme_ids,
        prosody_features_data,
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_scale_w=noise_scale_w,
        has_bos_eos=ids_have_bos_eos(phoneme_ids, phoneme_id_map),
    )

    inputs = _build_session_inputs(
        session=session,
        phoneme_ids=plan.phoneme_ids,
        prosody_features_data=plan.prosody_features,
        speaker_id=speaker_id,
        language=language,
        language_id_map=language_id_map,
        noise_scale=plan.noise_scale,
        length_scale=plan.length_scale,
        noise_scale_w=plan.noise_scale_w,
        speaker_embedding_dim=speaker_embedding_dim,
    )

    # Outputs by name ([runtime_feed]); a non-float32 audio output raises
    # "piper-plus: output: wrong-dtype", a graph without "output" raises
    # "piper-plus: output: missing", and non-float32 durations are dropped
    # with a warning.
    audio, durations = run_and_read_outputs(session, inputs)
    audio = audio_float_to_int16(audio.squeeze())
    return trim_short_text_output(
        audio, durations, plan, hop_size=hop_size, sample_rate=sample_rate
    )


def _synthesize_ssml(
    segments: list,
    *,
    sample_rate: int,
    length_scale: float,
    sentence_silence: float,
    synthesize_utterance,
) -> np.ndarray:
    """Render parsed SSML by the rules of ``PiperVoice._render_ssml`` (#1080).

    docs/spec/ssml-contract.toml ``[synthesis]``: *segments* come from
    ``piper_plus_g2p.ssml.SSMLParser.parse``; each segment's text is synthesized at
    ``length_scale * rate`` (no short-text Strategy C per segment), a
    ``<break>`` adds ``round(sample_rate * break_ms / 1000)`` zero samples
    (Python's round, half to even), and when anything was output and
    ``sentence_silence > 0``, ``round(sentence_silence * sample_rate)`` zero
    samples end the document.
    """
    parts: list[np.ndarray] = []
    for segment in segments:
        if segment.text:
            parts.append(
                np.asarray(
                    synthesize_utterance(
                        segment.text,
                        length_scale=length_scale * segment.rate,
                        skip_empty=True,
                    ),
                    dtype=np.int16,
                )
            )
        if segment.break_ms > 0:
            parts.append(
                np.zeros(round(sample_rate * segment.break_ms / 1000), dtype=np.int16)
            )
    if parts and sentence_silence > 0:
        parts.append(np.zeros(round(sentence_silence * sample_rate), dtype=np.int16))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


def synthesize(
    text: str,
    model_path: str,
    speaker_id: int,
    language: str,
    noise_scale: float | None,
    length_scale: float | None,
    noise_scale_w: float | None,
) -> tuple[int, np.ndarray] | None:
    """Synthesize text (plain or SSML) to speech.

    Control characters are stripped first (input-sanitize-contract). SSML
    (``SSMLParser.is_ssml``) is rendered segment by segment by
    :func:`_synthesize_ssml`, so ``<break>`` and ``<prosody rate>`` take
    effect. Plain text is split into sentences (text-splitter-contract),
    each sentence is phonemized and run once, in order, and every sentence,
    the last one included, is followed by ``trunc(_SENTENCE_SILENCE *
    sample_rate)`` zero samples (docs/spec/streaming-api-contract.toml
    ``[non_streaming]``, Issue #1503). SSML over the size limit is shown as a
    Gradio error.
    """
    if not text.strip() or not model_path:
        return None

    text = _strip_control_chars(text)
    if not text.strip():
        return None
    is_ssml = SSMLParser.is_ssml(text)
    segments = None
    if is_ssml:
        try:
            segments = SSMLParser.parse(text)
        except ValueError as exc:
            # Over [size_limit] of docs/spec/ssml-contract.toml.
            raise gr.Error(str(exc)) from exc

    if _is_short_text(text):
        gr.Warning(
            "Short text may produce degraded audio quality. "
            "Consider using a longer sentence.\n"
            "短いテキストは音声品質が低下する可能性があります。"
            "より長い文章をお試しください。"
        )

    # Every error of the input, the model or its config is one
    # "piper-plus: <field>: <code> (...)" line in a Gradio error, before the
    # model runs (docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
    try:
        config = _get_config(model_path)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    if config is None:
        raise gr.Error(
            f"piper-plus: config: missing ({model_path}: no config.json beside "
            "the model)"
        )

    phoneme_id_map = config.get("phoneme_id_map")
    if not phoneme_id_map:
        raise gr.Error(
            f"piper-plus: config: missing-field (phoneme_id_map; the config of "
            f"{model_path} has none and text input needs it)"
        )

    # The speaker id: an empty field is speaker 0; negative, or >=
    # num_speakers when the config gives more than one, is out-of-range
    # (docs/spec/inference-input-contract.toml [speaker_id]): onnxruntime
    # would read a negative id from the end of the speaker table.
    try:
        speaker_id = check_speaker_id(
            0 if speaker_id is None else speaker_id, config_num_speakers(config)
        )
    except ValueError as e:
        raise gr.Error(str(e)) from None

    # load_config_json has checked the types ([config_file.wrong_dtype] of
    # docs/spec/inference-input-contract.toml): ``audio`` is an object and
    # ``sample_rate`` an integer of at least 1, or either is absent or null,
    # which is the same as absent (22050). A null map is no map.
    audio_config = config.get("audio") or {}
    configured_rate = audio_config.get("sample_rate")
    sample_rate = int(22050 if configured_rate is None else configured_rate)
    hop_size = resolve_hop_size(config)

    language_id_map = config.get("language_id_map") or {}
    # A language the model does not have stops here with the available codes
    # instead of being read with the Japanese language id (Issue #1019). A
    # model without a map ({} included) still needs a G2P for the code: one
    # no G2P reads is "unknown-language-code" too (docs/spec/
    # cli-flag-contract.toml [language_resolution] no_map_unknown_text_code).
    try:
        resolve_language_id(language, language_id_map)
        if not language_id_map and language:
            check_text_language_without_map(language)
    except LanguageNotInModelError as e:
        raise gr.Error(str(e)) from None

    # A slider value wins; None (a direct call) takes config.json's
    # ``inference`` section, else 0.4 / 1.0 / 0.5 (Issue #1071). SSML
    # segments scale the resolved length_scale by their rate.
    noise_scale, length_scale, noise_scale_w = resolve_scales(
        config.get("inference"),
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_w=noise_scale_w,
    )
    try:
        # [scales] ranges; NaN and infinities are out of range.
        check_scales(noise_scale, length_scale, noise_scale_w)
    except ValueError as e:
        raise gr.Error(str(e)) from None
    phoneme_type = parse_phoneme_type(config)

    # The speaker_embedding width is resolved when the model loads; a model
    # whose width cannot be resolved is a Gradio error before any run.
    try:
        session = _get_session(model_path)
        speaker_embedding_dim = _get_speaker_embedding_dim(model_path)
    except ValueError as e:
        raise gr.Error(str(e)) from e

    def synthesize_utterance(
        utterance: str, *, length_scale: float, skip_empty: bool = False
    ) -> np.ndarray:
        return _synthesize_utterance(
            utterance,
            session=session,
            phoneme_id_map=phoneme_id_map,
            language_id_map=language_id_map,
            sample_rate=sample_rate,
            hop_size=hop_size,
            speaker_id=speaker_id,
            language=language,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            phoneme_type=phoneme_type,
            speaker_embedding_dim=speaker_embedding_dim,
            skip_empty=skip_empty,
        )

    # The model's own errors ("piper-plus: output: missing" / "piper-plus:
    # output: wrong-dtype") are the same one-line Gradio error.
    try:
        if segments is not None:
            audio = _synthesize_ssml(
                segments,
                sample_rate=sample_rate,
                length_scale=length_scale,
                sentence_silence=_SSML_SENTENCE_SILENCE,
                synthesize_utterance=synthesize_utterance,
            )
        else:
            silence = np.zeros(int(_SENTENCE_SILENCE * sample_rate), dtype=np.int16)
            parts: list[np.ndarray] = []
            for sentence in split_sentences(text):
                parts.append(
                    np.asarray(
                        synthesize_utterance(sentence, length_scale=length_scale),
                        dtype=np.int16,
                    )
                )
                parts.append(silence)
            if not parts:
                return None
            audio = np.concatenate(parts)
    except ValueError as e:
        if str(e).startswith("piper-plus: "):
            raise gr.Error(str(e)) from None
        raise
    return (sample_rate, audio)


def create_ui(model_dir: str, output_dir: str):
    """Create the Gradio UI."""
    models = find_models(model_dir)
    model_choices = models if models else ["No models found"]
    # Sliders start at the first model's config.json ``inference`` values.
    initial_noise, initial_length, initial_noise_w = model_scales(
        models[0] if models else None
    )

    with gr.Blocks(title="piper-plus") as demo:
        gr.Markdown("# piper-plus")

        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Text",
                    placeholder="Enter text to synthesize...",
                    info=(
                        "Tip: Very short text (10 chars or less) may produce "
                        "degraded audio. Use longer sentences for best quality. "
                        "/ 短いテキスト(10文字以下)は音声品質が低下する場合があります。"
                    ),
                    lines=3,
                    value=SAMPLE_TEXTS["ja"],
                )
                model_dropdown = gr.Dropdown(
                    choices=model_choices,
                    label="Model",
                    value=model_choices[0] if models else None,
                )
                # Choices must stay in sync with `SAMPLE_TEXTS` above and
                # `docker/python-inference/inference.py:SUPPORTED_LANGUAGES`.
                language = gr.Radio(
                    choices=list(SAMPLE_TEXTS.keys()),
                    label="Language",
                    value="ja",
                )
                speaker_id = gr.Number(label="Speaker ID", value=0, precision=0)

                with gr.Accordion("Advanced", open=False):
                    noise_scale = gr.Slider(
                        0.0, 1.0, value=initial_noise, label="Noise Scale"
                    )
                    length_scale = gr.Slider(
                        0.1, 3.0, value=initial_length, label="Length Scale"
                    )
                    noise_scale_w = gr.Slider(
                        0.0, 1.0, value=initial_noise_w, label="Noise Scale W"
                    )

                btn = gr.Button("Synthesize", variant="primary")

            with gr.Column():
                audio_output = gr.Audio(label="Output", type="numpy")

        language.change(
            fn=on_language_change,
            inputs=[language],
            outputs=[text_input],
        )
        # Another model: its own config.json ``inference`` values.
        model_dropdown.change(
            fn=model_scales,
            inputs=[model_dropdown],
            outputs=[noise_scale, length_scale, noise_scale_w],
        )

        btn.click(
            fn=synthesize,
            inputs=[
                text_input,
                model_dropdown,
                speaker_id,
                language,
                noise_scale,
                length_scale,
                noise_scale_w,
            ],
            outputs=audio_output,
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="piper-plus WebUI")
    parser.add_argument(
        "--model-dir", default="/models", help="Directory containing ONNX models"
    )
    parser.add_argument(
        "--output-dir", default="/output", help="Directory for output files"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = create_ui(args.model_dir, args.output_dir)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
