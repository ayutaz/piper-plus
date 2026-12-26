#!/usr/bin/env python3
"""piper-plus WebUI - Gradio-based interface for text-to-speech synthesis."""

import argparse
import json
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime

from piper_plus_g2p.base import Phonemizer
from piper_plus_g2p.ssml import SSMLParser
from piper_train.infer_onnx import (
    LanguageNotInModelError,
    ids_have_bos_eos,
    prepare_short_text_input,
    resolve_hop_size,
    resolve_language_id,
    text_to_phoneme_ids_and_prosody,
    trim_short_text_output,
)
from piper_train.model_manager import print_model_notice
from piper_train.ort_utils import create_session_with_cache, warmup_onnx_session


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
_config_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()


def _get_session(model_path: str) -> onnxruntime.InferenceSession:
    """Return a cached InferenceSession, creating one if needed."""
    with _cache_lock:
        if model_path not in _session_cache:
            session = create_session_with_cache(
                model_path, device="cpu", intra_op_threads=1
            )
            warmup_onnx_session(session)
            _session_cache[model_path] = session
            # Usage notice for models with terms (docs/reference/model-resolution.md §9)
            print_model_notice(model_path)
        return _session_cache[model_path]


def _get_config(model_path: str) -> dict | None:
    """Return a cached config dict, loading from disk if needed."""
    with _cache_lock:
        if model_path not in _config_cache:
            config = load_config(model_path)
            if config is None:
                return None
            _config_cache[model_path] = config
        return _config_cache[model_path]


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
    """Load config.json associated with a model."""
    model_p = Path(model_path)
    for config_path in [
        model_p.with_suffix(".onnx.json"),
        model_p.parent / "config.json",
    ]:
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                return json.load(f)
    return None


_SHORT_TEXT_THRESHOLD = 10

# Silence after an SSML document: PiperVoice's default sentence_silence
# (DEFAULT_SENTENCE_SILENCE, docs/spec/ssml-contract.toml [synthesis]). The UI
# has no sentence_silence setting; tests replace this value.
_SSML_SENTENCE_SILENCE = 0.2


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
) -> dict:
    """Build the ONNX input feed for `session.run(None, ...)`.

    Mirrors the dynamic-input-detection contract used by
    `src/python_run/piper_plus/voice.py:200-208` and
    `docker/python-inference/inference.py`. MB-iSTFT-VITS2 / Voice-Cloning
    exports declare `speaker_embedding` + `speaker_embedding_mask`
    unconditionally (PR #320); feeding zero embedding + mask=0 routes the
    model to `emb_g(sid)` (`vits/models.py:1015-1037`). Without this,
    ONNX Runtime rejects the call with "Required inputs missing"
    (Issue #426).
    """
    input_specs = {inp.name: inp for inp in session.get_inputs()}
    has_prosody = "prosody_features" in input_specs
    has_sid = "sid" in input_specs
    has_lid = "lid" in input_specs
    # PR #320 declares speaker_embedding AND speaker_embedding_mask as a
    # pair. Feeding only one to ORT would either raise "Required inputs
    # missing" or "Unexpected input". Require both to be declared together
    # so a malformed export fails with a clear error here rather than a
    # cryptic ORT error downstream.
    has_speaker_embedding = "speaker_embedding" in input_specs
    has_speaker_embedding_mask = "speaker_embedding_mask" in input_specs
    if has_speaker_embedding != has_speaker_embedding_mask:
        raise RuntimeError(
            f"Malformed ONNX export: speaker_embedding="
            f"{has_speaker_embedding} but speaker_embedding_mask="
            f"{has_speaker_embedding_mask}. PR #320 contract requires "
            "both inputs to be declared together."
        )

    text_array = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
    text_lengths = np.array([text_array.shape[1]], dtype=np.int64)
    scales = np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32)

    inputs: dict = {
        "input": text_array,
        "input_lengths": text_lengths,
        "scales": scales,
    }

    if has_sid:
        inputs["sid"] = np.array([int(speaker_id)], dtype=np.int64)

    if has_lid:
        # The five pt dialect codes use the id of "pt"; a code the map lacks
        # raises LanguageNotInModelError (Issues #1399, #1019). No map or a
        # combination such as ja-en: 0, as before.
        language_id = resolve_language_id(language, language_id_map)
        inputs["lid"] = np.array(
            [0 if language_id is None else language_id], dtype=np.int64
        )

    if has_prosody and prosody_features_data:
        prosody_array = []
        for pf in prosody_features_data:
            if pf is None:
                prosody_array.append([0, 0, 0])
            else:
                prosody_array.append([pf["a1"], pf["a2"], pf["a3"]])
        inputs["prosody_features"] = np.expand_dims(
            np.array(prosody_array, dtype=np.int64), 0
        )

    if has_speaker_embedding:
        try:
            emb_dim = int(input_specs["speaker_embedding"].shape[1])
        except (TypeError, ValueError):
            # PiperVoice's CAM++ 192 (issue #1078); a 256-dim ECAPA-TDNN
            # export declares its size in the graph.
            emb_dim = 192
        inputs["speaker_embedding"] = np.zeros((1, emb_dim), dtype=np.float32)
        inputs["speaker_embedding_mask"] = np.array([[0]], dtype=np.int64)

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
    skip_empty: bool = False,
) -> np.ndarray:
    """Synthesize one utterance (plain text or one SSML segment) to int16.

    ``skip_empty`` (SSML segments) returns no audio when no phoneme ID can be
    made, so the segment's break and the document silence stay, as a
    punctuation-only segment never fails in ``PiperVoice._render_ssml``.

    Runs the short-text steps of PiperVoice (docs/spec/short-text-contract.toml,
    issue #1078): Strategy B always; Strategy A and the post-trims only when
    the IDs are bracketed by BOS/EOS.
    """
    phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
        text, phoneme_id_map, language=language, language_id_map=language_id_map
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
    )

    output_names = [o.name for o in session.get_outputs()]
    outputs = session.run(None, inputs)
    audio = outputs[0].squeeze(0)
    audio = audio_float_to_int16(audio.squeeze())
    durations = (
        outputs[output_names.index("durations")]
        if "durations" in output_names and len(outputs) == len(output_names)
        else None
    )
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
    noise_scale: float,
    length_scale: float,
    noise_scale_w: float,
) -> tuple[int, np.ndarray] | None:
    """Synthesize text (plain or SSML) to speech.

    Control characters are stripped first (input-sanitize-contract). SSML
    (``SSMLParser.is_ssml``) is rendered segment by segment by
    :func:`_synthesize_ssml`, so ``<break>`` and ``<prosody rate>`` take
    effect; plain text is one utterance. SSML over the size limit is shown
    as a Gradio error.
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

    config = _get_config(model_path)
    if config is None:
        raise gr.Error("config.json not found for selected model")

    phoneme_id_map = config.get("phoneme_id_map")
    if not phoneme_id_map:
        raise gr.Error("phoneme_id_map not found in config.json")

    audio_config = config.get("audio", {})
    sample_rate = int(audio_config.get("sample_rate", 22050))
    hop_size = resolve_hop_size(config)

    language_id_map = config.get("language_id_map", {})
    # A language the model does not have stops here with the available codes
    # instead of being read with the Japanese language id (Issue #1019).
    try:
        resolve_language_id(language, language_id_map)
    except LanguageNotInModelError as e:
        raise gr.Error(str(e)) from None

    session = _get_session(model_path)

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
            skip_empty=skip_empty,
        )

    if segments is not None:
        audio = _synthesize_ssml(
            segments,
            sample_rate=sample_rate,
            length_scale=length_scale,
            sentence_silence=_SSML_SENTENCE_SILENCE,
            synthesize_utterance=synthesize_utterance,
        )
        return (sample_rate, audio)

    return (sample_rate, synthesize_utterance(text, length_scale=length_scale))


def create_ui(model_dir: str, output_dir: str):
    """Create the Gradio UI."""
    models = find_models(model_dir)
    model_choices = models if models else ["No models found"]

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
                    noise_scale = gr.Slider(0.0, 1.0, value=0.4, label="Noise Scale")
                    length_scale = gr.Slider(0.1, 3.0, value=1.0, label="Length Scale")
                    noise_scale_w = gr.Slider(
                        0.0, 1.0, value=0.5, label="Noise Scale W"
                    )

                btn = gr.Button("Synthesize", variant="primary")

            with gr.Column():
                audio_output = gr.Audio(label="Output", type="numpy")

        language.change(
            fn=on_language_change,
            inputs=[language],
            outputs=[text_input],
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
