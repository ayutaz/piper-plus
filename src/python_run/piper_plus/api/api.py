"""PiperPlus -- high-level Python API for multilingual neural TTS."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from piper_plus.api._model_resolver import (
    MODEL_ALIASES,
    resolve_model,
)
from piper_plus.api.audio import AudioResult
from piper_plus.api.engine import (
    create_ort_session,
    get_language_id_map,
    get_sample_rate,
    get_speaker_id_map,
    load_config,
    synthesize as engine_synthesize,
    warmup_session,
)
from piper_plus.config import PiperConfig, parse_phoneme_type, resolve_scales
from piper_plus.const import DEFAULT_SENTENCE_SILENCE
from piper_plus.download import get_model_notice
from piper_plus.phonemize.ssml import SSMLParser, is_ssml_envelope
from piper_plus.scales import validate_scales
from piper_plus.text_sanitize import strip_control_chars
from piper_plus.text_splitter import split_sentences
from piper_plus.voice import (
    SILENCE_PAD_MS,
    PiperVoice,
    _phonemizer,
    _select_language,
    is_short_text,
)


logger = logging.getLogger(__name__)


def _config_or(config: dict, key: str, default):
    """``config[key]``, else *default* when the key is absent or null."""
    value = config.get(key)
    return default if value is None else value


class PiperPlus:
    """High-level text-to-speech engine.

    SSML input (``<speak>...``) is rendered as SSML, by the same rules as
    :class:`~piper_plus.voice.PiperVoice` (``docs/spec/ssml-contract.toml``
    ``[synthesis]``): ``<break>`` adds silence, ``<prosody rate>`` scales the
    speech, the tags are not read, and the document ends with
    ``DEFAULT_SENTENCE_SILENCE`` seconds of silence. SSML over the size limit
    raises :class:`~piper_plus.phonemize.ssml.SSMLInputError`.

    Uses ``piper_plus.engine`` for ONNX inference and the G2P and phoneme ID
    layout of :class:`~piper_plus.voice.PiperVoice` (no ``piper_train``
    dependency).

    Example::

        tts = PiperPlus("tsukuyomi")
        result = tts.synthesize("Hello, world!")
        result.save("hello.wav")
        print(f"Duration: {result.duration:.2f}s")

    The experimental ``base`` / ``zero-shot-base-zs-v1`` aliases select a
    pinned graph and matching config. ``synthesize``, ``synthesize_stream``
    and ``tts_to_file`` take a precomputed ``speaker_embedding`` for a
    zero-shot model; computing one from reference audio is the public bundle
    example's job.

    Args:
        model: Model file path, alias (``"tsukuyomi"``),
            or HuggingFace repo ID (``"ayousanz/piper-plus-tsukuyomi-chan"``).
        config: Explicit config.json path.  Auto-detected when *None*.
        device: Inference device: ``"cpu"``, ``"gpu"``, or ``"auto"``.
        download: Whether to download the model if not found locally.
        cache_dir: Override the default model cache directory.
        noise_scale: Controls phoneme-level variability.
        length_scale: Controls speaking speed.
        noise_scale_w: Controls stochastic duration variability.
            A scale left ``None`` comes from the model config's
            ``inference`` section, else 0.4 / 1.0 / 0.5
            (:func:`piper_plus.config.resolve_scales`).
    """

    # Silence after an SSML document, as PiperVoice's default sentence_silence
    # (docs/spec/ssml-contract.toml [synthesis]). Internal: tests set it to run
    # the fixture's synthesis_cases.
    _ssml_sentence_silence: float = DEFAULT_SENTENCE_SILENCE
    # Silence after every sentence of plain text in synthesize(), as
    # PiperVoice's default sentence_silence (docs/spec/streaming-api-contract
    # .toml [non_streaming]).
    _sentence_silence: float = DEFAULT_SENTENCE_SILENCE

    def __init__(
        self,
        model: str,
        *,
        config: str | None = None,
        device: str = "auto",
        download: bool = True,
        cache_dir: Path | None = None,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> None:
        # Resolve model path
        onnx_path, config_path = resolve_model(
            model, config=config, download=download, cache_dir=cache_dir
        )
        self._onnx_path = onnx_path
        self._config_path = config_path
        self._model_notice = get_model_notice(model, onnx_path)

        # Load config via engine helper (no piper_train dependency)
        self._config: dict = load_config(config_path)
        # An unsupported phoneme_type fails before the model is loaded
        # (Issue #1082); the speaker_embedding width is resolved when the
        # PiperVoice below is built.
        parse_phoneme_type(self._config)

        phoneme_id_map = self._config.get("phoneme_id_map")
        if phoneme_id_map is None:
            # Absent or null: the CLI names it (config: missing-field).
            raise KeyError("phoneme_id_map")
        self._phoneme_id_map: dict[str, list[int]] = phoneme_id_map
        # A checked key whose value is null is the absent key
        # ([config_file.wrong_dtype]; load_config refused the other types).
        self._language_id_map: dict[str, int] = get_language_id_map(self._config)
        self._speaker_id_map: dict[str, int] = get_speaker_id_map(self._config)
        self._sample_rate: int = get_sample_rate(self._config)

        # Inference scales: the arguments given, else the config's
        # ``inference`` section, else 0.4 / 1.0 / 0.5 (Issue #1071).
        self.noise_scale, self.length_scale, self.noise_scale_w = resolve_scales(
            self._config.get("inference"),
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_w=noise_scale_w,
        )

        # Determine language string for phonemizer
        if self._language_id_map:
            self._language = "-".join(sorted(self._language_id_map.keys()))
        else:
            self._language = "ja"

        # Create ORT session via engine (no piper_train dependency)
        effective_device = device
        if device == "auto":
            effective_device = "cpu"
            try:
                import onnxruntime as _ort  # noqa: PLC0415

                if "CUDAExecutionProvider" in _ort.get_available_providers():
                    effective_device = "gpu"
            except Exception:
                pass

        logger.info("Loading model from %s", onnx_path)
        self._session = create_ort_session(str(onnx_path), device=effective_device)
        logger.info("Loaded model (providers: %s)", self._session.get_providers())

        # Detect model capabilities from input names
        input_names = {inp.name for inp in self._session.get_inputs()}
        self._has_prosody = "prosody_features" in input_names
        self._has_sid = "sid" in input_names
        self._has_lid = "lid" in input_names

        # PiperVoice over the same session gives the G2P and the ID layout
        # (issue #1078); inference stays with piper_plus.api.engine. Building
        # it resolves the speaker_embedding width from the graph and the
        # config, so an unresolvable width fails the load here
        # (``piper-plus: speaker_embedding: dim-unknown`` and the others).
        self._voice = PiperVoice(
            session=self._session,
            config=PiperConfig.from_dict(
                {
                    **self._config,
                    # A null count is the absent one.
                    "num_symbols": _config_or(
                        self._config, "num_symbols", len(self._phoneme_id_map)
                    ),
                    "num_speakers": _config_or(
                        self._config, "num_speakers", len(self._speaker_id_map) or 1
                    ),
                    "audio": {
                        **(self._config.get("audio") or {}),
                        "sample_rate": self._sample_rate,
                    },
                }
            ),
        )

        # Warmup via engine
        warmup_session(self._session, self._config)

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        """Audio sample rate of the loaded model (Hz)."""
        return self._sample_rate

    @property
    def languages(self) -> list[str]:
        """List of supported language codes."""
        if self._language_id_map:
            return sorted(self._language_id_map.keys())
        return [self._language]

    @property
    def language_id_map(self) -> dict[str, int]:
        """Language code to ID mapping of the model (empty without one)."""
        return dict(self._language_id_map)

    @property
    def speakers(self) -> dict[str, int]:
        """Speaker name to ID mapping (empty for single-speaker models)."""
        return dict(self._speaker_id_map)

    @property
    def config(self) -> dict:
        """Raw model config dictionary."""
        return dict(self._config)

    @property
    def model_notice(self) -> list[str] | None:
        """Usage notice for the loaded model, or ``None`` when it has none.

        The Tsukuyomi-chan model requires the credit "Piper Plus:つくよみちゃん"
        on generated audio. ``PiperPlus`` never prints this; applications
        should show it to their users (docs/reference/model-resolution.md §9).
        """
        return list(self._model_notice) if self._model_notice else None

    # ------------------------------------------------------------------
    # Core synthesis
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
    ) -> AudioResult:
        """Synthesize speech from text.

        Plain text is split into sentences (the shared splitter) and each
        sentence is inferred once; the audio is every sentence's audio
        followed by ``DEFAULT_SENTENCE_SILENCE`` seconds of silence, the last
        sentence included (``docs/spec/streaming-api-contract.toml``
        ``[non_streaming]``), as :meth:`PiperVoice.synthesize
        <piper_plus.voice.PiperVoice.synthesize>` renders it. SSML is one
        unit.

        Args:
            text: Input text to synthesize.
            speaker_id: Speaker ID for multi-speaker models (default 0).
            language: Override language code: a key of the model's
                ``language_id_map``, or a Portuguese code of
                ``docs/spec/pt-dialect-contract.toml`` (``pt`` / ``pt-BR`` /
                ``pt-br`` Brazilian, ``pt-PT`` / ``pt-pt`` European, all
                with the id of ``pt``).  When *None*, the language is
                auto-detected from the text for multilingual models.
            speaker_embedding: Speaker embedding (the model's width) for
                a zero-shot model, fed with ``speaker_embedding_mask`` = 1
                when the graph declares the mask.
                *None* (default) keeps the speaker_id conditioning. A model
                without a ``speaker_embedding`` input ignores it, as
                :class:`~piper_plus.voice.PiperVoice` does.

        Returns:
            :class:`AudioResult` containing the generated audio.

        Raises:
            ValueError: If scale parameters are out of valid range, or
                *language* is not in the model's ``language_id_map``
                (:class:`~piper_plus.inference_config.LanguageNotInModelError`).
            SSMLInputError: If SSML input is over the size limit or contains
                forbidden XML (a ``ValueError``).
        """
        _select_language(self._voice, None, language)
        text = strip_control_chars(text)
        if not text or not text.strip():
            return AudioResult(
                audio=np.array([], dtype=np.int16), sample_rate=self.sample_rate
            )

        self._validate_scales()

        if SSMLParser.is_ssml(text):
            return AudioResult(
                audio=self._synthesize_ssml(
                    text,
                    speaker_id=speaker_id,
                    language=language,
                    speaker_embedding=speaker_embedding,
                ),
                sample_rate=self._sample_rate,
            )

        # Plain text goes sentence by sentence, as PiperVoice.synthesize does
        # (docs/spec/streaming-api-contract.toml [non_streaming], Issue
        # #1503): each streamed sentence, then the sentence silence, after
        # the last sentence too.
        silence = np.zeros(
            int(self._sentence_silence * self._sample_rate), dtype=np.int16
        )
        parts: list[np.ndarray] = []
        for chunk in self._sentence_audio(
            text,
            self._sentences(text),
            speaker_id=speaker_id,
            language=language,
            speaker_embedding=speaker_embedding,
        ):
            if len(chunk) == 0:
                # No phoneme ids, no inference: nothing to follow with silence.
                continue
            parts.append(chunk)
            parts.append(silence)
        audio_int16 = np.concatenate(parts) if parts else np.array([], dtype=np.int16)
        return AudioResult(audio=audio_int16, sample_rate=self._sample_rate)

    def _validate_scales(self) -> None:
        """Check the three scales against the contract range.

        ``docs/spec/inference-input-contract.toml`` ``[scales]``: noise_scale
        and noise_w in [0, 5], length_scale in (0, 5]. Raises ``ValueError``
        whose message starts with ``piper-plus: scales: <code>``.
        """
        validate_scales(
            noise_scale=self.noise_scale,
            length_scale=self.length_scale,
            noise_w=self.noise_scale_w,
        )

    def synthesize_stream(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
    ) -> Iterator[AudioResult]:
        """Synthesize speech sentence-by-sentence, yielding chunks.

        Splits *text* at sentence boundaries and yields one
        :class:`AudioResult` per sentence.  Useful for streaming
        playback or real-time applications.

        Args:
            text: Input text to synthesize.
            speaker_id: Speaker ID for multi-speaker models.
            language: Override language code.
            speaker_embedding: Speaker embedding for a zero-shot model, fed
                to every sentence (see :meth:`synthesize`).

        Yields:
            :class:`AudioResult` for each sentence.
        """
        # An unknown language raises before the first chunk.
        _select_language(self._voice, None, language)
        # Strip before splitting, so a control character after "." does not
        # hide the sentence boundary.
        text = strip_control_chars(text)
        self._validate_scales()
        # Keep SSML markup intact as one synthesis unit (the SSML envelope
        # rule of #1080), matching the canonical PiperVoice streaming path.
        # Plain text uses the shared cross-runtime splitter below.
        sentences = self._sentences(text)
        if not sentences:
            return

        for audio_int16 in self._sentence_audio(
            text,
            sentences,
            speaker_id=speaker_id,
            language=language,
            speaker_embedding=speaker_embedding,
        ):
            yield AudioResult(audio=audio_int16, sample_rate=self._sample_rate)

    @staticmethod
    def _sentences(text: str) -> list[str]:
        """The synthesis units of *text*: the whole SSML envelope, else the
        sentences of the shared splitter (text-splitter-contract.toml)."""
        return [text] if is_ssml_envelope(text) else split_sentences(text)

    def _sentence_audio(
        self,
        text: str,
        sentences: list[str],
        *,
        speaker_id: int,
        language: str | None,
        speaker_embedding: np.ndarray | None,
    ) -> Iterator[np.ndarray]:
        """The audio of each of *sentences* (of *text*), one inference each.

        Strategy C is decided on the whole *text* and wraps every sentence,
        as PiperVoice.synthesize_stream_raw does. Shared by :meth:`synthesize`
        and :meth:`synthesize_stream`, so the non-streaming audio is the
        streamed sentences, each followed by the sentence silence.
        """
        short = is_short_text(text)
        for sentence in sentences:
            if SSMLParser.is_ssml(sentence):
                # Rendered as SSML (no Strategy C padding), as PiperVoice does.
                yield self._synthesize_ssml(
                    sentence,
                    speaker_id=speaker_id,
                    language=language,
                    speaker_embedding=speaker_embedding,
                )
                continue
            audio_int16 = self._synthesize_raw(
                sentence,
                speaker_id=speaker_id,
                language=language,
                speaker_embedding=speaker_embedding,
            )
            if short:
                audio_int16 = self._pad_short_text_silence(audio_int16)
            yield audio_int16

    def tts_to_file(
        self,
        text: str,
        path: str | Path,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
    ) -> AudioResult:
        """Synthesize text and save directly to a WAV file.

        Args:
            text: Input text to synthesize.
            path: Output WAV file path.
            speaker_id: Speaker ID for multi-speaker models.
            language: Override language code.
            speaker_embedding: Speaker embedding for a zero-shot model (see
                :meth:`synthesize`).

        Returns:
            :class:`AudioResult` for the generated audio.
        """
        result = self.synthesize(
            text,
            speaker_id=speaker_id,
            language=language,
            speaker_embedding=speaker_embedding,
        )
        result.save(path)
        return result

    def synthesize_ids(
        self,
        phoneme_ids: Sequence[int],
        *,
        speaker_id: int = 0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        prosody_features: Sequence[Sequence[int]] | None = None,
        volume: float = 1.0,
    ) -> AudioResult:
        """Synthesize speech from phoneme IDs, skipping G2P.

        The IDs are read as :meth:`PiperVoice.synthesize_ids_to_raw
        <piper_plus.voice.PiperVoice.synthesize_ids_to_raw>` reads them (the
        CLI's ``--json-input`` ``phoneme_ids`` lines), with this instance's
        ``noise_scale`` / ``length_scale`` / ``noise_scale_w``.

        Args:
            phoneme_ids: Model phoneme IDs, BOS first and EOS last.
            speaker_id: Speaker ID for multi-speaker models (default 0).
            language_id: ``language_id_map`` value fed as ``lid``. *None*
                feeds 0 to a model with a ``lid`` input.
            speaker_embedding: Speaker embedding for a zero-shot model (see
                :meth:`synthesize`).
            prosody_features: One ``[a1, a2, a3]`` row per ID, fed when the
                model has a ``prosody_features`` input. *None* feeds zeros.
            volume: Gain applied before the int16 conversion (default 1.0).

        Returns:
            :class:`AudioResult` containing the generated audio.

        Raises:
            ValueError: If *prosody_features* is not one 3-value row per ID,
                or a scale is out of range (``piper-plus: scales: <code>``).
        """
        self._validate_scales()
        pcm = self._voice.synthesize_ids_to_raw(
            list(phoneme_ids),
            speaker_id=speaker_id,
            length_scale=self.length_scale,
            noise_scale=self.noise_scale,
            noise_w=self.noise_scale_w,
            volume=volume,
            language_id=language_id,
            speaker_embedding=speaker_embedding,
            prosody_features=prosody_features,
        )
        return AudioResult(
            audio=np.frombuffer(pcm, dtype=np.int16).copy(),
            sample_rate=self._sample_rate,
        )

    def synthesize_ssml(
        self,
        ssml: str,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
        sentence_silence: float = DEFAULT_SENTENCE_SILENCE,
        volume: float = 1.0,
    ) -> AudioResult:
        """Synthesize an SSML (``<speak>``) document as one piece of audio.

        The document is rendered as :class:`~piper_plus.voice.PiperVoice`
        renders SSML: ``<break>`` adds silence, ``<prosody rate>`` scales
        ``length_scale``, the tags are not read, and *sentence_silence*
        seconds of silence follow the audio. Scales are this instance's.

        Args:
            ssml: An SSML document (``<speak>...</speak>``).
            speaker_id: Speaker ID for multi-speaker models (default 0).
            language: Language code (see :meth:`synthesize`) fed as ``lid``
                and used to read the text (``pt-PT`` reads European
                Portuguese).
            speaker_embedding: Speaker embedding for a zero-shot model (see
                :meth:`synthesize`).
            sentence_silence: Seconds of silence after the document.
            volume: Gain applied before the int16 conversion (default 1.0).

        Returns:
            :class:`AudioResult` containing the generated audio.

        Raises:
            ValueError: If *ssml* is not an SSML document, *language* is not
                in the model's ``language_id_map``, as :meth:`synthesize`
                raises
                (:class:`~piper_plus.inference_config.LanguageNotInModelError`),
                or a scale is out of range (``piper-plus: scales: <code>``).
        """
        language_id, phonemizer_language = _select_language(self._voice, None, language)
        ssml = strip_control_chars(ssml)
        if not SSMLParser.is_ssml(ssml):
            raise ValueError("synthesize_ssml needs an SSML <speak> document")
        self._validate_scales()
        # The code (not only its id) selects the G2P, so a Portuguese dialect
        # code keeps its dialect (docs/spec/pt-dialect-contract.toml).
        code_kwargs = {"language": language} if phonemizer_language else {}
        pcm = b"".join(
            self._voice.synthesize_stream_raw(
                ssml,
                speaker_id=speaker_id,
                length_scale=self.length_scale,
                noise_scale=self.noise_scale,
                noise_w=self.noise_scale_w,
                sentence_silence=sentence_silence,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
                **code_kwargs,
            )
        )
        return AudioResult(
            audio=np.frombuffer(pcm, dtype=np.int16).copy(),
            sample_rate=self._sample_rate,
        )

    # ------------------------------------------------------------------
    # Class methods
    # ------------------------------------------------------------------

    @staticmethod
    def list_models() -> dict[str, dict[str, str]]:
        """Return dictionary of built-in model aliases.

        Returns:
            Mapping from alias name to model metadata (repo_id, files).
        """
        return dict(MODEL_ALIASES)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _pad_short_text_silence(self, audio: np.ndarray) -> np.ndarray:
        """Strategy C: SILENCE_PAD_MS of silence before and after *audio*.

        ``docs/spec/short-text-contract.toml`` ``[ssml_injection]``, the same
        audio-level padding as ``PiperVoice`` (issue #1078). Empty audio
        stays empty.
        """
        if len(audio) == 0:
            return audio
        pad = np.zeros(self._sample_rate * SILENCE_PAD_MS // 1000, dtype=audio.dtype)
        return np.concatenate([pad, audio, pad])

    def _synthesize_ssml(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render SSML by PiperVoice's rules over ``engine.synthesize``.

        ``PiperVoice._render_ssml`` parses the document and lays out the
        segments and silences; each segment's text is synthesized here, at
        ``length_scale * rate``, with the language ID resolved as in
        :meth:`_synthesize_raw`. Every segment gets *speaker_embedding*
        (``[runtime_feed]`` of ``docs/spec/onnx-io-signature.toml``: the
        caller's embedding with mask 1, refused with ``piper-plus:
        speaker_embedding: wrong-dim`` at another width), as plain text does.
        """
        # The code (not only its id) selects the G2P, so a Portuguese dialect
        # code keeps its dialect (docs/spec/pt-dialect-contract.toml).
        language_id, phonemizer_language = _select_language(self._voice, None, language)

        def synthesize_segment(
            segment_text: str, phoneme_ids: list[int], rows, length_scale: float
        ) -> bytes:
            if not phoneme_ids:
                return b""
            if rows is None:
                prosody: list[dict | None] = [None] * len(phoneme_ids)
            else:
                prosody = [{"a1": a1, "a2": a2, "a3": a3} for a1, a2, a3 in rows]
            audio = engine_synthesize(
                self._session,
                phoneme_ids,
                config=self._config,
                speaker_id=speaker_id,
                language_id=self._resolve_language_id(
                    language, self._detect_language_id(segment_text)
                ),
                noise_scale=self.noise_scale,
                length_scale=length_scale,
                noise_w=self.noise_scale_w,
                prosody_features=prosody,
                speaker_embedding=speaker_embedding,
            )
            return np.asarray(audio, dtype=np.int16).tobytes()

        pcm = self._voice._render_ssml(
            text,
            synthesize_segment=synthesize_segment,
            base_length_scale=self.length_scale,
            language_id=language_id,
            sentence_silence=self._ssml_sentence_silence,
            phonemizer_language=phonemizer_language,
        )
        return np.frombuffer(pcm, dtype=np.int16).copy()

    def _resolve_language_id(
        self, language: str | None, detected: int | None
    ) -> int | None:
        """The ``lid`` fed to the model: *language*, else *detected*, else 0.

        *language* is resolved as :meth:`synthesize` resolves it, so an alias
        (``pt-PT`` / ``pt-BR``) gets the id of ``pt``.
        """
        if not self._has_lid:
            return None
        requested_id, _ = _select_language(self._voice, None, language)
        if requested_id is not None:
            return requested_id
        if detected is not None:
            return detected
        return 0

    def _synthesize_raw(
        self,
        text: str,
        *,
        speaker_id: int = 0,
        language: str | None = None,
        speaker_embedding: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run the full phonemize -> inference pipeline.

        Returns int16 PCM audio as a 1-D numpy array.

        Phonemization is :meth:`_phonemize` (PiperVoice's G2P and ID
        layout); inference is ``piper_plus.api.engine.synthesize``.
        """
        phoneme_ids, prosody_features_data, lid = self._phonemize(
            text, language=language
        )

        if not phoneme_ids:
            return np.array([], dtype=np.int16)

        language_id = self._resolve_language_id(language, lid)

        # Delegate to engine.synthesize
        t0 = time.perf_counter()
        audio_int16 = engine_synthesize(
            self._session,
            phoneme_ids,
            config=self._config,
            speaker_id=speaker_id,
            language_id=language_id,
            noise_scale=self.noise_scale,
            length_scale=self.length_scale,
            noise_w=self.noise_scale_w,
            prosody_features=prosody_features_data,
            speaker_embedding=speaker_embedding,
        )
        elapsed = time.perf_counter() - t0

        audio_duration = len(audio_int16) / self._sample_rate
        rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
        logger.debug(
            "Synthesized %.2fs audio in %.3fs (RTF=%.2f)",
            audio_duration,
            elapsed,
            rtf,
        )

        return audio_int16

    def _phonemize(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> tuple[list[int], list[dict | None], int | None]:
        """Convert text to phoneme IDs, prosody data, and detected language ID.

        The G2P and the ID layout are those of ``PiperVoice`` (issue #1078):
        ``^ … $`` with no PAD for an ``openjtalk`` model (a Japanese question
        ends with its marker), ``BOS, PAD, (id, PAD)…, EOS`` for a
        multilingual one (a Japanese question ends with ``PAD, ?``), and the
        A1/A2/A3 rows of each ID, as ``piper_train.preprocess`` wrote the
        training data. The whole *text* is one utterance (``synthesize``
        and ``synthesize_stream`` pass one sentence at a time). *language* (a code, see :meth:`synthesize`)
        selects the language that reads Latin-script text, as ``language``
        does for ``PiperVoice``.

        Returns:
            (phoneme_ids, prosody_features, detected_language_id)
        """
        language_id, phonemizer_language = _select_language(self._voice, None, language)
        phonemes = _phonemizer(self._voice, language_id, phonemizer_language)(text)
        phoneme_ids, rows = self._voice._phonemes_to_ids_and_prosody(phonemes)
        if rows is None:
            prosody_features: list[dict | None] = [None] * len(phoneme_ids)
        else:
            prosody_features = [{"a1": a1, "a2": a2, "a3": a3} for a1, a2, a3 in rows]
        return phoneme_ids, prosody_features, self._detect_language_id(text)

    def _detect_language_id(self, text: str) -> int | None:
        """``language_id_map`` ID of the script most of *text* is written in.

        ``None`` for a model without a ``lid`` input. Text with no detected
        character gets English's ID (0 when the map has no ``en``).
        """
        if not (self._has_lid and self._language_id_map):
            return None
        from piper_plus.phonemize.multilingual import (  # noqa: PLC0415
            UnicodeLanguageDetector,
        )

        try:
            detector = UnicodeLanguageDetector(
                list(self._language_id_map.keys()), default_latin_language="en"
            )
            context_has_kana = detector.has_kana(text)
            counts: dict[str, int] = {}
            for ch in text:
                lang = detector.detect_char(ch, context_has_kana=context_has_kana)
                if lang is not None:
                    counts[lang] = counts.get(lang, 0) + 1
        except Exception:
            return 0
        if not counts:
            return self._language_id_map.get("en", 0)
        dominant = max(counts, key=lambda k: counts[k])
        return self._language_id_map.get(dominant, 0)
