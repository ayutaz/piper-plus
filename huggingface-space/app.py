#!/usr/bin/env python3
"""
piper-plus Gradio Demo for Hugging Face Spaces
Supports multilingual text-to-speech using a single ONNX model
"""

import json
import logging
import os
import threading
from pathlib import Path

import fetch_nltk_data
import gradio as gr
import nltk
import numpy as np
import onnxruntime


# NLTK data required by the English phonemizer, from the pinned nltk_data
# commit with sha256 checks (#1076) instead of whatever nltk.download serves
# the day the Space starts. A directory NLTK_DATA already names is reused, and
# zips there that match the pin are not fetched again. This must run before
# importing modules that transitively load g2p-en.
_NLTK_DATA = os.environ.get("NLTK_DATA", "").split(os.pathsep)[0] or str(
    Path(__file__).resolve().parent / "nltk_data"
)
if fetch_nltk_data.main(["--dest", _NLTK_DATA]) != 0:
    raise RuntimeError(f"could not fetch the pinned NLTK data into {_NLTK_DATA}")
if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)

import zero_shot  # noqa: E402

# Download models if not present
from download_models import download_models  # noqa: E402

from piper_plus.text_sanitize import strip_control_chars  # noqa: E402
from piper_train.infer_onnx import text_to_phoneme_ids_and_prosody  # noqa: E402
from piper_train.ort_utils import (  # noqa: E402
    build_conditioning_feed,
    parse_phoneme_type,
    resolve_scales,
    resolve_session_speaker_embedding_dim,
    run_and_read_outputs,
)


# Ensure models are downloaded
download_models()


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configurations
# A single multilingual model handles all languages; the "language" field
# controls which phonemizer is used for text input.
MODELS = {
    "Multilingual (Japanese)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "ja",
    },
    "Multilingual (English)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "en",
    },
    "Multilingual (Chinese)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "zh",
    },
    "Multilingual (Spanish)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "es",
    },
    "Multilingual (French)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "fr",
    },
    "Multilingual (Portuguese)": {
        "path": "models/multilingual-test-medium.onnx",
        "config": "models/multilingual-test-medium.onnx.json",
        "language": "pt",
    },
}

# Sample texts shown when the user switches language/model
SAMPLE_TEXTS = {
    "ja": "こんにちは、今日はとても良い天気ですね。散歩に出かけましょう。",
    "en": "Hello, how are you today? The weather is beautiful, let's go for a walk.",
    "zh": "你好，今天天气非常好。我们一起去散步吧。",
    "es": "Hola, ¿cómo estás hoy? El clima es hermoso, vamos a dar un paseo.",
    "fr": "Bonjour, comment allez-vous aujourd'hui? Il fait beau, allons nous promener.",
    "pt": "Olá, como você está hoje? O tempo está lindo, vamos dar um passeio.",
}

_session_cache: dict[str, onnxruntime.InferenceSession] = {}
_session_lock = threading.Lock()


def _get_session(model_path: str) -> onnxruntime.InferenceSession:
    """Return a cached InferenceSession, creating one if needed."""
    with _session_lock:
        if model_path not in _session_cache:
            sess_options = onnxruntime.SessionOptions()
            sess_options.inter_op_num_threads = 1
            sess_options.intra_op_num_threads = 1
            _session_cache[model_path] = onnxruntime.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        return _session_cache[model_path]


def load_model_config(config_path: str) -> dict:
    """Load model configuration from JSON file.

    An unsupported ``phoneme_type`` (espeak, text, ...) raises ``ValueError``
    (Issue #1082).
    """
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    parse_phoneme_type(config)
    return config


def model_scales(model_name: str) -> tuple[float, float, float]:
    """``(length_scale, noise_scale, noise_w)`` the sliders start at.

    config.json's ``inference`` section of the model, else 1.0 / 0.4 / 0.5
    (Issue #1071). Ordered like the sliders.
    """
    config_path = MODELS.get(model_name, {}).get("config")
    inference = None
    if config_path and Path(config_path).exists():
        with open(config_path, encoding="utf-8") as f:
            inference = json.load(f).get("inference")
    noise_scale, length_scale, noise_w = resolve_scales(inference)
    return length_scale, noise_scale, noise_w


def _synthesize_utterance(
    text: str,
    *,
    model: onnxruntime.InferenceSession,
    config: dict,
    language: str,
    speaker_id: int,
    length_scale: float,
    noise_scale: float,
    noise_w: float,
    skip_empty: bool = False,
    speaker_embedding_dim: int | None = None,
) -> np.ndarray:
    """Synthesize one utterance (plain text or one SSML segment) to int16.

    ``skip_empty`` (SSML segments) returns no audio when no phoneme ID can be
    made, so the segment's break and the document silence stay; plain text
    with no ID is an error. ``speaker_embedding_dim`` is the width resolved
    when the model was loaded (``resolve_session_speaker_embedding_dim``).
    """
    # Convert text to phoneme IDs and prosody features
    phoneme_id_map = config.get("phoneme_id_map", {})
    language_id_map = config.get("language_id_map", {})
    phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
        text,
        phoneme_id_map,
        language=language,
        language_id_map=language_id_map,
        phoneme_type=parse_phoneme_type(config),
    )

    if not phoneme_ids:
        if skip_empty:
            return np.zeros(0, dtype=np.int16)
        raise gr.Error("Failed to convert text to phonemes")

    # Prepare inputs
    text_array = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
    text_lengths = np.array([text_array.shape[1]], dtype=np.int64)
    scales = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)

    # Run inference
    try:
        # sid / lid / speaker_embedding / mask as the graph declares them
        # (docs/spec/onnx-io-signature.toml [runtime_feed]); this tab takes
        # no reference audio, so a zero-shot model gets the zero embedding.
        inputs = {
            "input": text_array,
            "input_lengths": text_lengths,
            "scales": scales,
            **build_conditioning_feed(
                model,
                speaker_id=speaker_id,
                language_id=language_id_map.get(language, 0),
                speaker_embedding_dim=speaker_embedding_dim,
            ),
        }
        input_names_set = {inp.name for inp in model.get_inputs()}

        # Add prosody_features if the model requires them
        if "prosody_features" in input_names_set:
            if prosody_features_data:
                prosody_array = []
                for pf in prosody_features_data:
                    if pf is None:
                        prosody_array.append([0, 0, 0])
                    else:
                        prosody_array.append([pf["a1"], pf["a2"], pf["a3"]])
                inputs["prosody_features"] = np.expand_dims(
                    np.array(prosody_array, dtype=np.int64), 0
                )
            else:
                # Fallback: zero-filled prosody
                num_phonemes = text_array.shape[1]
                inputs["prosody_features"] = np.zeros(
                    (1, num_phonemes, 3), dtype=np.int64
                )

        # Read by name; a non-float32 audio output is refused
        # ("piper-plus: output: wrong-dtype").
        audio, _durations = run_and_read_outputs(model, inputs)

        # Remove batch and channel dimensions
        audio = audio.squeeze()

        # Convert to int16
        return np.clip(audio * 32767, -32768, 32767).astype(np.int16)

    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise gr.Error(f"Failed to generate speech: {e!s}") from e


def synthesize_speech(
    text: str,
    model_name: str,
    speaker_id: int = 0,
    length_scale: float | None = None,
    noise_scale: float | None = None,
    noise_w: float | None = None,
) -> tuple[int, np.ndarray]:
    """Generate speech from text (plain or SSML) using the selected model.

    Control characters are stripped first (docs/spec/input-sanitize-contract.toml).
    SSML (``<speak>``, docs/spec/ssml-contract.toml) is rendered segment by
    segment by ``zero_shot.render_ssml_segments``, so ``<break>`` and
    ``<prosody rate>`` take effect; plain text is one utterance.

    A scale left ``None`` comes from config.json's ``inference`` section,
    else 0.4 / 1.0 / 0.5 (Issue #1071); SSML segments scale the resolved
    length_scale by their rate.
    """

    text = strip_control_chars(text)
    if not text.strip():
        raise gr.Error("Please enter some text")

    if model_name not in MODELS:
        raise gr.Error("Invalid model selected")

    try:
        segments = zero_shot.parse_ssml(text)
    except zero_shot.ZeroShotInputError as e:
        raise gr.Error(str(e)) from e

    model_info = MODELS[model_name]
    language = model_info["language"]
    try:
        config = load_model_config(model_info["config"])
    except ValueError as e:
        raise gr.Error(str(e)) from e
    noise_scale, length_scale, noise_w = resolve_scales(
        config.get("inference"),
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_w=noise_w,
    )

    # Get cached ONNX session
    try:
        model = _get_session(model_info["path"])
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise gr.Error(f"Failed to load model: {e!s}") from e
    # Width of the speaker_embedding input, checked when the model loads
    # (docs/spec/inference-input-contract.toml [speaker_embedding.resolution]):
    # the graph's static width, else config.json speaker_embedding_dim;
    # "piper-plus: speaker_embedding: dim-unknown" (no 192 is guessed) /
    # "config-dim-mismatch" / "invalid-config-dim" otherwise.
    try:
        speaker_embedding_dim = resolve_session_speaker_embedding_dim(model, config)
    except ValueError as e:
        logger.error(str(e))
        raise gr.Error(str(e)) from e

    sample_rate = config.get("audio", {}).get("sample_rate", 22050)

    def synthesize_segment(
        segment_text: str, scale: float, *, skip_empty: bool = True
    ) -> np.ndarray:
        return _synthesize_utterance(
            segment_text,
            model=model,
            config=config,
            language=language,
            speaker_id=speaker_id,
            length_scale=scale,
            noise_scale=noise_scale,
            noise_w=noise_w,
            skip_empty=skip_empty,
            speaker_embedding_dim=speaker_embedding_dim,
        )

    if segments is not None:
        return sample_rate, zero_shot.render_ssml_segments(
            segments,
            sample_rate=sample_rate,
            length_scale=length_scale,
            synthesize_segment=synthesize_segment,
        )
    return sample_rate, synthesize_segment(text, length_scale, skip_empty=False)


def synthesize_zero_shot_ui(
    text: str,
    language: str,
    reference: tuple[int, np.ndarray] | None,
    length_scale: float,
    noise_scale: float,
    noise_w: float,
) -> tuple[int, np.ndarray]:
    """Generate speech in the voice of the uploaded or recorded reference."""

    if not text.strip():
        raise gr.Error("Please enter some text")
    if reference is None:
        raise gr.Error("Please upload or record a reference audio clip")

    try:
        return zero_shot.get_engine().synthesize(
            text,
            language,
            reference,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w=noise_w,
        )
    except zero_shot.ZeroShotInputError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:
        logger.exception("Zero-shot synthesis failed")
        raise gr.Error(
            "Loading the zero-shot model or generating speech failed. "
            "Please try again later."
        ) from e


def on_model_change(model_name: str) -> str:
    """Return sample text for the selected model's language."""
    model_info = MODELS.get(model_name, {})
    language = model_info.get("language", "ja")
    return SAMPLE_TEXTS.get(language, "")


def on_model_change_scales(model_name: str) -> tuple[float, float, float]:
    """Slider values (length, noise, noise_w) from the selected model's config."""
    return model_scales(model_name)


def on_zero_shot_language_change(language: str) -> str:
    """Return a sample text the zero-shot model can speak in ``language``."""
    return zero_shot.SAMPLE_TEXTS.get(language, "")


def _build_zero_shot_tab() -> None:
    """Zero-shot tab: synthesize in the voice of a reference clip."""
    gr.Markdown("""
        This tab uses the public
        [zs-v1 base](https://huggingface.co/ayousanz/piper-plus-base/tree/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1)
        with the CAM++ speaker encoder. Its quality is not approved, and an
        unseen speaker is reproduced only partially.

        - Only use voices you have the speaker's consent to use.
        - The reference clip is used for this request only and is not stored.
        - Text whose phonemes the model never learned (for example the
          Portuguese nasal vowel "ã" or the French "ɥ" in "nuit"), or with
          letters outside the six languages, is rejected instead of being
          dropped.
        """)

    with gr.Row():
        with gr.Column(scale=2):
            language = gr.Dropdown(
                choices=list(zero_shot.LANGUAGES),
                label="Language",
                value="ja",
            )
            text_input = gr.Textbox(
                label="Text to synthesize",
                placeholder="Enter text here...",
                value=zero_shot.SAMPLE_TEXTS["ja"],
                lines=3,
            )
            reference = gr.Audio(
                label="Reference audio (3-30 seconds)",
                sources=["upload", "microphone"],
                type="numpy",
            )
            # Start at the zs-v1 config's inference values (Issue #1071).
            zs_noise, zs_length, zs_noise_w = zero_shot.default_scales()
            length_scale = gr.Slider(
                label="Speed (Lower = faster speech)",
                minimum=0.5,
                maximum=2.0,
                value=zs_length,
                step=0.1,
            )
            noise_scale = gr.Slider(
                label="Expressiveness",
                minimum=0.0,
                maximum=1.0,
                value=zs_noise,
                step=0.01,
            )
            noise_w = gr.Slider(
                label="Phoneme Duration Variance",
                minimum=0.0,
                maximum=1.0,
                value=zs_noise_w,
                step=0.01,
            )
            synthesize_btn = gr.Button("Generate Speech", variant="primary")

        with gr.Column(scale=2):
            audio_output = gr.Audio(label="Generated Speech", type="numpy")

    language.change(
        fn=on_zero_shot_language_change,
        inputs=[language],
        outputs=[text_input],
    )
    synthesize_btn.click(
        fn=synthesize_zero_shot_ui,
        inputs=[text_input, language, reference, length_scale, noise_scale, noise_w],
        outputs=audio_output,
    )


def create_interface():
    """Create Gradio interface"""
    with gr.Blocks(title="piper-plus Demo") as interface:
        gr.Markdown("""
            # piper-plus Demo

            High-quality multilingual text-to-speech synthesis supporting Japanese, English,
            Chinese, Spanish, French, and Portuguese.

            This demo uses a single multilingual ONNX model for fast CPU inference.
            The **Zero-shot** tab speaks in the voice of a reference clip.
            """)

        with gr.Tabs():
            with gr.Tab("Multilingual TTS"):
                with gr.Row():
                    with gr.Column(scale=2):
                        model_dropdown = gr.Dropdown(
                            choices=list(MODELS.keys()),
                            label="Select Model",
                            value=next(iter(MODELS.keys())),
                        )

                        text_input = gr.Textbox(
                            label="Text to synthesize",
                            placeholder="Enter text here...",
                            value=SAMPLE_TEXTS["ja"],
                            lines=3,
                        )

                        # Advanced Settings without Accordion (flattened)
                        gr.Markdown("### Advanced Settings")

                        speaker_id = gr.Number(
                            label="Speaker ID (for multi-speaker models)",
                            value=0,
                            precision=0,
                            minimum=0,
                            maximum=10,
                        )

                        # Start at the model config's inference values
                        # (Issue #1071); a model change updates them.
                        init_length, init_noise, init_noise_w = model_scales(
                            next(iter(MODELS.keys()))
                        )
                        length_scale = gr.Slider(
                            label="Speed (Lower = faster speech)",
                            minimum=0.5,
                            maximum=2.0,
                            value=init_length,
                            step=0.1,
                        )

                        noise_scale = gr.Slider(
                            label="Expressiveness",
                            minimum=0.0,
                            maximum=1.0,
                            value=init_noise,
                            step=0.01,
                        )

                        noise_w = gr.Slider(
                            label="Phoneme Duration Variance",
                            minimum=0.0,
                            maximum=1.0,
                            value=init_noise_w,
                            step=0.01,
                        )

                    synthesize_btn = gr.Button("Generate Speech", variant="primary")

                with gr.Column(scale=2):
                    audio_output = gr.Audio(
                        label="Generated Speech",
                        type="numpy",
                        autoplay=True,
                    )

                    gr.Markdown("""
                        ### Tips:
                        - Select the language matching your input text
                        - All modes use the same multilingual ONNX model
                        - Adjust speed for faster/slower speech
                        - Higher expressiveness = more natural variation
                        - Chinese, Spanish, French, Portuguese require piper_train installed
                        """)

                # Examples
                gr.Examples(
                    examples=[
                        [
                            "こんにちは、世界！今日はいい天気ですね。",
                            "Multilingual (Japanese)",
                        ],
                        [
                            "おはようございます。本日の会議は午後3時から始まります。",
                            "Multilingual (Japanese)",
                        ],
                        [
                            "Hello world! This is a text to speech demo.",
                            "Multilingual (English)",
                        ],
                        [
                            "Welcome to piper-plus. Enjoy high quality speech synthesis.",
                            "Multilingual (English)",
                        ],
                        ["你好，世界！今天天气很好。", "Multilingual (Chinese)"],
                        [
                            "¡Hola, mundo! Bienvenido a piper-plus.",
                            "Multilingual (Spanish)",
                        ],
                        [
                            "Bonjour le monde! Bienvenue sur piper-plus.",
                            "Multilingual (French)",
                        ],
                        [
                            "Olá, mundo! Bem-vindo ao piper-plus.",
                            "Multilingual (Portuguese)",
                        ],
                    ],
                    inputs=[text_input, model_dropdown],
                )

                # Event handlers
                model_dropdown.change(
                    fn=on_model_change,
                    inputs=[model_dropdown],
                    outputs=[text_input],
                )
                model_dropdown.change(
                    fn=on_model_change_scales,
                    inputs=[model_dropdown],
                    outputs=[length_scale, noise_scale, noise_w],
                )

                synthesize_btn.click(
                    fn=synthesize_speech,
                    inputs=[
                        text_input,
                        model_dropdown,
                        speaker_id,
                        length_scale,
                        noise_scale,
                        noise_w,
                    ],
                    outputs=audio_output,
                )

            with gr.Tab("Zero-shot"):
                _build_zero_shot_tab()

    return interface


def create_minimal_interface():
    """Create a minimal fallback interface if main interface fails"""
    with gr.Blocks(title="piper-plus Demo") as interface:
        gr.Markdown("# piper-plus Demo")

        text_input = gr.Textbox(
            label="Text to synthesize",
            placeholder="Enter text here...",
            lines=3,
        )

        model_dropdown = gr.Dropdown(
            choices=list(MODELS.keys()),
            label="Select Model",
            value=next(iter(MODELS.keys())),
        )

        synthesize_btn = gr.Button("Generate Speech", variant="primary")

        audio_output = gr.Audio(
            label="Generated Speech",
            type="numpy",
        )

        synthesize_btn.click(
            # Scales from the model's config.json inference section.
            fn=lambda text, model: synthesize_speech(text, model, 0),
            inputs=[text_input, model_dropdown],
            outputs=audio_output,
        )

    return interface


# Create and launch the app
# Move interface creation inside main block to avoid context issues
interface = None

if __name__ == "__main__":
    # Create and launch interface
    interface = create_interface()
    # Launch with minimal configuration for Hugging Face Spaces
    interface.launch()
