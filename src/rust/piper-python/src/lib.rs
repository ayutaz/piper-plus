//! Python bindings for Piper-Plus TTS inference
//!
//! PyO3 + numpy で PiperVoice の全機能を Python に公開する。
//! GIL は推論中に解放し、マルチスレッド Python からの利用を可能にする。

use std::path::Path;

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyString};

// ---------------------------------------------------------------------------
// Error conversion: PiperError -> PyErr
// ---------------------------------------------------------------------------

/// The Python exception class a `PiperError` becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PyErrKind {
    Value,
    Io,
    Runtime,
}

/// Prefix of the contract error messages (`piper-plus: <field>: <code>`).
const CONTRACT_ERROR_PREFIX: &str = "piper-plus: ";

/// The exception class and message for a `PiperError` (no GIL needed, so
/// the mapping can be tested without an interpreter).
///
/// - Config / validation 系 -> ValueError
/// - IO / WAV 系 -> IOError
/// - その他 (推論・モデルロード) -> RuntimeError
///
/// A contract message (a reason starting with `piper-plus: `, e.g.
/// `piper-plus: speaker_embedding: wrong-dim (...)` or
/// `piper-plus: output: wrong-dtype (...)`) is passed on as it is, without
/// the `invalid argument: ` / `inference failed: ` of the Rust `Display`,
/// so the Python message starts with the code as in every other runtime.
/// Every contract message is a `ValueError`, as in the Python runtime (B-2
/// D16): `InvalidArgument` (`speaker_id: out-of-range`,
/// `speaker_embedding: wrong-dim`, ...), `Inference` (`output: missing` /
/// `output: wrong-dtype`), `ModelLoad` (the load-time `speaker_embedding`
/// width errors `dim-unknown` / `config-dim-mismatch` /
/// `invalid-config-dim`, `model: invalid-onnx` / `model: missing`) and
/// `UnsupportedLanguage` (`language_id: unknown-language-code`, whose
/// Display is the line itself).
fn py_error_parts(err: &piper_core::PiperError) -> (PyErrKind, String) {
    use piper_core::PiperError as E;
    match err {
        E::InvalidArgument { reason } if reason.starts_with(CONTRACT_ERROR_PREFIX) => {
            (PyErrKind::Value, reason.clone())
        }
        E::Inference(message) if message.starts_with(CONTRACT_ERROR_PREFIX) => {
            (PyErrKind::Value, message.clone())
        }
        E::ModelLoad(message) if message.starts_with(CONTRACT_ERROR_PREFIX) => {
            (PyErrKind::Value, message.clone())
        }
        E::ConfigNotFound { .. }
        | E::InvalidConfig { .. }
        | E::UnsupportedLanguage { .. }
        | E::UnknownPhoneme { .. }
        | E::PhonemeIdNotFound { .. } => (PyErrKind::Value, err.to_string()),
        E::AudioOutput(_) | E::WavWrite(_) => (PyErrKind::Io, err.to_string()),
        _ => (PyErrKind::Runtime, err.to_string()),
    }
}

/// PiperError を Python 例外に変換する ([`py_error_parts`])。
///
/// Rust の orphan rule により `impl From<PiperError> for PyErr` は直接書けない
/// (両方とも外部クレートの型) ため、変換関数として提供する。
fn piper_err_to_pyerr(err: piper_core::PiperError) -> PyErr {
    let (kind, message) = py_error_parts(&err);
    match kind {
        PyErrKind::Value => PyValueError::new_err(message),
        PyErrKind::Io => PyIOError::new_err(message),
        PyErrKind::Runtime => PyRuntimeError::new_err(message),
    }
}

/// Check the synthesis scales against the contract ranges (#1084,
/// `docs/spec/inference-input-contract.toml` `[scales]`) before the GIL is
/// released. An out-of-range, NaN or infinite scale raises `ValueError`
/// whose message starts `piper-plus: scales: <code>`.
///
/// `scales` are the values inference will use: the caller's, with the ones
/// it left out taken from the config's `inference` section, else 0.4 / 1.0 /
/// 0.5 (`piper_core::config::resolve_scales`, Issue #1071).
fn check_scales(scales: piper_core::config::Scales) -> PyResult<()> {
    piper_core::scales::validate_scales(scales.noise_scale, scales.length_scale, scales.noise_w)
        .map_err(|e| match e {
            piper_core::PiperError::InvalidArgument { reason } => PyValueError::new_err(reason),
            other => piper_err_to_pyerr(other),
        })
}

/// `speaker_embedding` as the Python caller gave it
/// (`docs/spec/inference-input-contract.toml` `[speaker_embedding.api]`,
/// B-2 D1 / D16), checked before the GIL is released.
///
/// `None` is "not given". Anything else must be a flat sequence (a list, a
/// tuple, a 1-D NumPy array) of numbers that are finite as float32, else
/// `ValueError` `piper-plus: speaker_embedding: wrong-dtype`: a value that is
/// not a sequence (`"abc"`, `123`, a dict), an element that is not a number
/// (`"0.5"`, `True` / NumPy bool, `None`, a nested list) and a NaN / inf.
/// An empty sequence has the right type and is the engine's `wrong-dim`.
fn speaker_embedding_arg(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f32>>> {
    let Some(value) = value.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let wrong = |what: String| {
        PyValueError::new_err(format!(
            "piper-plus: speaker_embedding: wrong-dtype ({what}; expected a flat sequence of \
             finite numbers)"
        ))
    };
    let type_name = |v: &Bound<'_, PyAny>| {
        v.get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "object".to_string())
    };
    let not_a_sequence = value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
        || value.is_instance_of::<PyDict>();
    let items = match value.try_iter() {
        Ok(items) if !not_a_sequence => items,
        _ => return Err(wrong(format!("got {}", type_name(value)))),
    };
    let mut out = Vec::new();
    for (index, item) in items.enumerate() {
        let item = item?;
        let name = type_name(&item);
        let is_bool = item.is_instance_of::<PyBool>() || name == "bool" || name == "bool_";
        let number = if is_bool || item.is_instance_of::<PyString>() {
            None
        } else {
            item.extract::<f64>().ok()
        };
        match number {
            Some(v) if (v as f32).is_finite() => out.push(v as f32),
            Some(v) => {
                return Err(wrong(format!(
                    "element {index} is {v}, not finite as float32"
                )));
            }
            None => return Err(wrong(format!("element {index} is {name}"))),
        }
    }
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// Send wrapper for raw pointer (GIL release support)
// ---------------------------------------------------------------------------

/// Wrapper around a raw mutable pointer that implements `Send`.
///
/// SAFETY: This is safe to use with `py.detach` because that function
/// only releases the Python GIL -- the closure still executes on the **same**
/// OS thread that holds `&mut self`.  No cross-thread data race can occur.
/// The wrapper must NOT be stored or sent to another thread outside of
/// `detach`.
struct SendPtr<T>(*mut T);

// SAFETY: SendPtr is only used within py.detach which runs the
// closure on the same OS thread.  The Send impl exists solely to satisfy
// the Ungil bound.
unsafe impl<T> Send for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Dereference the pointer as a mutable reference.
    ///
    /// SAFETY: Caller must guarantee the pointer is valid and that no
    /// other references to the same data exist.
    #[allow(clippy::mut_from_ref)]
    unsafe fn as_mut(&self) -> &mut T {
        unsafe { &mut *self.0 }
    }
}

// ---------------------------------------------------------------------------
// SynthesisResult
// ---------------------------------------------------------------------------

/// Result of a TTS synthesis operation.
///
/// Contains the generated audio samples and timing information.
/// Audio can be accessed as numpy arrays (int16 or float32) or saved to WAV.
// pyo3 0.29: `#[pyclass]` + `Clone` に対する `FromPyObject` の自動 derive は
// opt-in へ移行中で、 明示しないと deprecation 警告が出る
// (CI は `cargo clippy -- -D warnings` なので警告は fail になる)。
// SynthesisResult は戻り値専用 (`PyResult<SynthesisResult>` /
// `PyResult<Vec<SynthesisResult>>`) で、 Python から引数として渡る経路が無い。
// よって使われない抽出経路を増やさない `skip_from_py_object` を選ぶ。
#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct SynthesisResult {
    /// Duration of the generated audio in seconds.
    #[pyo3(get)]
    audio_seconds: f64,

    /// Time spent on ONNX inference in seconds.
    #[pyo3(get)]
    infer_seconds: f64,

    /// Sample rate of the audio (e.g. 22050).
    #[pyo3(get)]
    sample_rate: u32,

    /// Real-time factor (infer_seconds / audio_seconds).
    /// Values below 1.0 mean faster than real-time.
    #[pyo3(get)]
    real_time_factor: f64,

    /// Raw PCM samples (int16), kept for numpy conversion.
    samples: Vec<i16>,
}

#[allow(clippy::useless_conversion, clippy::needless_question_mark)]
#[pymethods]
impl SynthesisResult {
    /// Return audio as a numpy int16 array (cloning the internal buffer).
    ///
    /// The array contains raw PCM samples suitable for direct playback
    /// or WAV encoding.  The internal buffer is preserved so that
    /// :meth:`audio_float32`, :meth:`save_wav`, or a second call to this
    /// method remain valid.  For a zero-copy alternative, see
    /// :meth:`take_audio_int16`.
    fn audio_int16<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i16>> {
        self.samples.clone().into_pyarray(py)
    }

    /// Move the internal int16 buffer into a numpy array without copying.
    ///
    /// This is more efficient than :meth:`audio_int16` because it avoids
    /// cloning the samples vector.  After calling this method the internal
    /// buffer is empty -- subsequent calls to :meth:`audio_int16`,
    /// :meth:`audio_float32`, or :meth:`save_wav` will return/use an
    /// empty array.
    fn take_audio_int16<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<i16>> {
        std::mem::take(&mut self.samples).into_pyarray(py)
    }

    /// Return audio as a numpy float32 array, normalized to [-1.0, 1.0].
    ///
    /// Useful for downstream audio processing libraries that expect
    /// floating-point samples.
    fn audio_float32<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let floats: Vec<f32> = self.samples.iter().map(|&s| s as f32 / 32768.0).collect();
        floats.into_pyarray(py)
    }

    /// Save audio to a WAV file.
    ///
    /// Args:
    ///     path: Output file path (e.g. "output.wav").
    fn save_wav(&self, path: &str) -> PyResult<()> {
        piper_core::audio::write_wav(Path::new(path), self.sample_rate, &self.samples)
            .map_err(piper_err_to_pyerr)
    }

    fn __repr__(&self) -> String {
        format!(
            "SynthesisResult(audio_seconds={:.3}, infer_seconds={:.3}, sample_rate={}, rtf={:.3}, samples={})",
            self.audio_seconds,
            self.infer_seconds,
            self.sample_rate,
            self.real_time_factor,
            self.samples.len(),
        )
    }
}

/// Build a Python SynthesisResult from the core SynthesisResult.
impl From<piper_core::SynthesisResult> for SynthesisResult {
    fn from(r: piper_core::SynthesisResult) -> Self {
        Self {
            audio_seconds: r.audio_seconds,
            infer_seconds: r.infer_seconds,
            sample_rate: r.sample_rate,
            real_time_factor: r.real_time_factor(),
            samples: r.audio,
        }
    }
}

// ---------------------------------------------------------------------------
// PiperVoice
// ---------------------------------------------------------------------------

/// A loaded TTS voice model.
///
/// Wraps the Rust `PiperVoice` and exposes text-to-speech synthesis to Python.
///
/// Example:
///     >>> voice = PiperVoice("model.onnx")
///     >>> result = voice.synthesize("Hello, world!")
///     >>> result.save_wav("hello.wav")
///     >>> audio = result.audio_float32()   # numpy array
#[pyclass]
struct PiperVoice {
    inner: piper_core::PiperVoice,
}

#[allow(clippy::useless_conversion, clippy::needless_question_mark)]
#[pymethods]
impl PiperVoice {
    /// Load a voice model from files.
    ///
    /// Args:
    ///     model_path: Path to ONNX model file.
    ///     config_path: Optional path to config.json. If omitted, the loader
    ///         searches for ``{model}.onnx.json`` or ``config.json`` in the
    ///         model directory.
    ///     device: Device string -- ``"cpu"``, ``"cuda"``, or ``"auto"``.
    ///         Currently only CPU is implemented; GPU selection is accepted
    ///         but falls back to CPU with a warning.
    ///
    /// Raises:
    ///     ValueError: If the config is missing or invalid, or the model file is
    ///         missing or not an ONNX model (``piper-plus: model: missing`` /
    ///         ``invalid-onnx``).
    ///     RuntimeError: If the ONNX model fails to load otherwise.
    #[new]
    #[pyo3(signature = (model_path, config_path=None, device="cpu"))]
    fn new(model_path: &str, config_path: Option<&str>, device: &str) -> PyResult<Self> {
        let cfg = config_path.map(Path::new);
        let inner = piper_core::PiperVoice::load(Path::new(model_path), cfg, device)
            .map_err(piper_err_to_pyerr)?;
        Ok(Self { inner })
    }

    /// Synthesize text to audio.
    ///
    /// Returns a :class:`SynthesisResult` containing the generated PCM samples
    /// and timing information.  The audio can be retrieved as a numpy array
    /// via :meth:`SynthesisResult.audio_int16` or
    /// :meth:`SynthesisResult.audio_float32`.
    ///
    /// Plain text is split into sentences and synthesized one sentence at a
    /// time (one inference per sentence); every sentence, the last one
    /// included, is followed by 0.2 s of silence. A ``<speak>`` document is
    /// one unit. :meth:`synthesize_batch` and :meth:`synthesize_to_file`
    /// synthesize each text the same way.
    ///
    /// The GIL is released during ONNX inference so other Python threads
    /// can run concurrently.
    ///
    /// Args:
    ///     text: Input text to synthesize.
    ///     speaker_id: Speaker index for multi-speaker models (default: None). A negative
    ///         id, or one >= the config's ``num_speakers`` when it is above 1, raises
    ///         ValueError ``piper-plus: speaker_id: out-of-range`` before inference.
    ///     speaker_embedding: Speaker embedding for zero-shot TTS (default: None): a flat
    ///         sequence of finite numbers (else ValueError ``piper-plus: speaker_embedding:
    ///         wrong-dtype``). Its length must equal the model's ``speaker_embedding``
    ///         width, else ``wrong-dim``.
    ///         May be given together with speaker_id: a model that declares ``sid`` gets
    ///         both (``sid`` = speaker_id, else 0), the embedding and mask 1.
    ///     language: Language code override (e.g. ``"ja"``, ``"en"``).
    ///         If omitted, the phonemizer auto-detects the language.
    ///         ``"pt"`` / ``"pt-BR"`` / ``"pt-br"`` read Brazilian and
    ///         ``"pt-PT"`` / ``"pt-pt"`` European Portuguese (all use the
    ///         model's ``"pt"`` language ID). A code the model's
    ///         ``language_id_map`` lacks, or, for a model without one, a
    ///         code no G2P reads (e.g. ``"xx"``), raises ValueError
    ///         (``piper-plus: language_id: unknown-language-code (...)``).
    ///         ``""`` is the same as omitting it.
    ///     noise_scale: Noise scale for VITS stochastic synthesis. ``None`` (default)
    ///         takes the config's ``inference`` section, else 0.4.
    ///     length_scale: Duration scale -- values > 1.0 produce slower speech.
    ///         ``None`` (default) takes the config's ``inference`` section, else 1.0.
    ///     noise_w: Noise weight for duration predictor. ``None`` (default) takes the
    ///         config's ``inference`` section (``noise_w``, else ``noise_scale_w``), else 0.5.
    ///
    /// Returns:
    ///     SynthesisResult with audio samples and timing metadata.
    ///
    /// Raises:
    ///     ValueError: If the text produces unknown phonemes, a scale is out
    ///         of range (noise_scale / noise_w in [0, 5], length_scale in (0, 5],
    ///         NaN / inf rejected; message ``piper-plus: scales: <code>``), or
    ///         another input or the model's output breaks the contract (a message
    ///         ``piper-plus: <field>: <code> (...)``, e.g. ``speaker_id: out-of-range``,
    ///         ``output: missing``).
    ///     RuntimeError: If ONNX inference fails otherwise.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, speaker_id=None, speaker_embedding=None, language=None, noise_scale=None, length_scale=None, noise_w=None))]
    fn synthesize(
        &mut self,
        py: Python<'_>,
        text: &str,
        speaker_id: Option<i64>,
        speaker_embedding: Option<Bound<'_, PyAny>>,
        language: Option<&str>,
        noise_scale: Option<f32>,
        length_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> PyResult<SynthesisResult> {
        let speaker_embedding = speaker_embedding_arg(speaker_embedding.as_ref())?;
        check_scales(
            self.inner
                .config()
                .resolve_scales(noise_scale, length_scale, noise_w),
        )?;

        // Copy parameters into owned values for the closure (text is &str,
        // language is Option<&str> -- we need owned copies to move into
        // detach).
        let text_owned = text.to_string();
        let language_owned = language.map(|s| s.to_string());

        // SAFETY: We wrap the raw pointer in SendPtr to satisfy the Ungil
        // bound required by detach.  This is safe because
        // detach only releases the GIL -- the closure still runs on
        // the same OS thread that holds &mut self, so no data race occurs.
        let inner_ptr = SendPtr(&mut self.inner as *mut piper_core::PiperVoice);

        let result = py.detach(move || {
            let inner = unsafe { inner_ptr.as_mut() };
            let params = synthesis_params(
                inner.config(),
                speaker_id,
                speaker_embedding,
                language_owned,
                (noise_scale, length_scale, noise_w),
            );
            inner.synthesize_with_params(&text_owned, &params)
        });

        Ok(result.map_err(piper_err_to_pyerr)?.into())
    }

    /// Synthesize multiple texts in a single call.
    ///
    /// This is more efficient than calling :meth:`synthesize` in a loop
    /// because the GIL is released once for the entire batch rather than
    /// once per text.
    ///
    /// The GIL is released during ONNX inference so other Python threads
    /// can run concurrently.
    ///
    /// Args:
    ///     texts: List of input texts to synthesize.
    ///     speaker_id: Speaker index for multi-speaker models (default: None). A negative
    ///         id, or one >= the config's ``num_speakers`` when it is above 1, raises
    ///         ValueError ``piper-plus: speaker_id: out-of-range`` before inference.
    ///     speaker_embedding: Speaker embedding for zero-shot TTS (default: None): a flat
    ///         sequence of finite numbers (else ValueError ``piper-plus: speaker_embedding:
    ///         wrong-dtype``). Its length must equal the model's ``speaker_embedding``
    ///         width, else ``wrong-dim``.
    ///         May be given together with speaker_id: a model that declares ``sid`` gets
    ///         both (``sid`` = speaker_id, else 0), the embedding and mask 1.
    ///     language: Language code override (e.g. ``"ja"``, ``"en"``).
    ///         If omitted, the phonemizer auto-detects each text's language.
    ///         ``"pt"`` / ``"pt-BR"`` / ``"pt-br"`` read Brazilian and
    ///         ``"pt-PT"`` / ``"pt-pt"`` European Portuguese (all use the
    ///         model's ``"pt"`` language ID). A code the model's
    ///         ``language_id_map`` lacks, or, for a model without one, a
    ///         code no G2P reads (e.g. ``"xx"``), raises ValueError
    ///         (``piper-plus: language_id: unknown-language-code (...)``).
    ///         ``""`` is the same as omitting it.
    ///     noise_scale: Noise scale for VITS stochastic synthesis. ``None`` (default)
    ///         takes the config's ``inference`` section, else 0.4.
    ///     length_scale: Duration scale -- values > 1.0 produce slower speech.
    ///         ``None`` (default) takes the config's ``inference`` section, else 1.0.
    ///     noise_w: Noise weight for duration predictor. ``None`` (default) takes the
    ///         config's ``inference`` section (``noise_w``, else ``noise_scale_w``), else 0.5.
    ///
    /// Returns:
    ///     List of SynthesisResult, one per input text, in the same order.
    ///
    /// Raises:
    ///     ValueError: If any text produces unknown phonemes, or a scale is out
    ///         of range (checked once, before any text is synthesized).
    ///     RuntimeError: If ONNX inference fails.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (texts, speaker_id=None, speaker_embedding=None, language=None, noise_scale=None, length_scale=None, noise_w=None))]
    fn synthesize_batch(
        &mut self,
        py: Python<'_>,
        texts: Vec<String>,
        speaker_id: Option<i64>,
        speaker_embedding: Option<Bound<'_, PyAny>>,
        language: Option<String>,
        noise_scale: Option<f32>,
        length_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> PyResult<Vec<SynthesisResult>> {
        let speaker_embedding = speaker_embedding_arg(speaker_embedding.as_ref())?;
        check_scales(
            self.inner
                .config()
                .resolve_scales(noise_scale, length_scale, noise_w),
        )?;
        let inner_ptr = SendPtr(&mut self.inner as *mut piper_core::PiperVoice);

        let results = py.detach(move || {
            let inner = unsafe { inner_ptr.as_mut() };
            let params = synthesis_params(
                inner.config(),
                speaker_id,
                speaker_embedding,
                language,
                (noise_scale, length_scale, noise_w),
            );
            let mut out = Vec::with_capacity(texts.len());
            for text in &texts {
                let r = inner.synthesize_with_params(text, &params)?;
                out.push(r);
            }
            Ok::<_, piper_core::PiperError>(out)
        });

        Ok(results
            .map_err(piper_err_to_pyerr)?
            .into_iter()
            .map(SynthesisResult::from)
            .collect())
    }

    /// Synthesize text and save directly to a WAV file.
    ///
    /// This is a convenience method combining :meth:`synthesize` and
    /// :meth:`SynthesisResult.save_wav`.
    ///
    /// The GIL is released during ONNX inference.
    ///
    /// Args:
    ///     text: Input text to synthesize.
    ///     output_path: Path for the output WAV file.
    ///     speaker_id: Speaker index for multi-speaker models (default: None). A negative
    ///         id, or one >= the config's ``num_speakers`` when it is above 1, raises
    ///         ValueError ``piper-plus: speaker_id: out-of-range`` before inference.
    ///     speaker_embedding: Speaker embedding for zero-shot TTS (default: None): a flat
    ///         sequence of finite numbers (else ValueError ``piper-plus: speaker_embedding:
    ///         wrong-dtype``). Its length must equal the model's ``speaker_embedding``
    ///         width, else ``wrong-dim``.
    ///     noise_scale: Noise scale for VITS stochastic synthesis. ``None`` (default)
    ///         takes the config's ``inference`` section, else 0.4.
    ///     noise_w: Noise weight for duration predictor. ``None`` (default) takes the
    ///         config's ``inference`` section (``noise_w``, else ``noise_scale_w``), else 0.5.
    ///
    /// Returns:
    ///     SynthesisResult with audio metadata (the WAV file is also written).
    ///
    /// Raises:
    ///     ValueError: If noise_scale or noise_w is out of range ([0, 5]).
    ///     IOError: If the WAV file cannot be written.
    ///     RuntimeError: If ONNX inference fails.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (text, output_path, speaker_id=None, speaker_embedding=None, noise_scale=None, noise_w=None))]
    fn synthesize_to_file(
        &mut self,
        py: Python<'_>,
        text: &str,
        output_path: &str,
        speaker_id: Option<i64>,
        speaker_embedding: Option<Bound<'_, PyAny>>,
        noise_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> PyResult<SynthesisResult> {
        let speaker_embedding = speaker_embedding_arg(speaker_embedding.as_ref())?;
        // synthesize_to_file has no length_scale argument; it comes from the
        // config's `inference` section, else 1.0.
        check_scales(
            self.inner
                .config()
                .resolve_scales(noise_scale, None, noise_w),
        )?;
        let text_owned = text.to_string();
        let output_owned = output_path.to_string();

        let inner_ptr = SendPtr(&mut self.inner as *mut piper_core::PiperVoice);

        let result = py.detach(move || {
            let inner = unsafe { inner_ptr.as_mut() };
            // No length_scale argument: it comes from the config's
            // `inference` section, else 1.0.
            let params = synthesis_params(
                inner.config(),
                speaker_id,
                speaker_embedding,
                None,
                (noise_scale, None, noise_w),
            );
            let r = inner.synthesize_with_params(&text_owned, &params)?;
            piper_core::audio::write_wav(Path::new(&output_owned), r.sample_rate, &r.audio)?;
            Ok::<_, piper_core::PiperError>(r)
        });

        Ok(result.map_err(piper_err_to_pyerr)?.into())
    }

    /// The sample rate of the loaded model (e.g. 22050).
    #[getter]
    fn sample_rate(&self) -> u32 {
        self.inner.config().audio.sample_rate
    }

    /// The number of speakers in the model.
    ///
    /// Returns 1 for single-speaker models.
    #[getter]
    fn num_speakers(&self) -> usize {
        self.inner.config().num_speakers
    }

    /// The number of languages supported by the model.
    ///
    /// Returns 1 for monolingual models, >1 for multilingual models.
    #[getter]
    fn num_languages(&self) -> usize {
        self.inner.config().num_languages
    }

    /// List of available language codes (e.g. ``["ja", "en", "zh"]``).
    ///
    /// Returns an empty list for monolingual models that do not declare
    /// a ``language_id_map`` in their config.
    #[getter]
    fn languages(&self) -> Vec<String> {
        let mut langs: Vec<String> = self
            .inner
            .config()
            .language_id_map
            .keys()
            .cloned()
            .collect();
        langs.sort();
        langs
    }

    /// List of valid speaker IDs.
    ///
    /// For models with a ``speaker_id_map``, returns the mapped IDs sorted
    /// numerically.  For models without a map, returns ``[0]`` through
    /// ``[num_speakers - 1]``.
    #[getter]
    fn speaker_ids(&self) -> Vec<i64> {
        let config = self.inner.config();
        if config.speaker_id_map.is_empty() {
            (0..config.num_speakers as i64).collect()
        } else {
            let mut ids: Vec<i64> = config.speaker_id_map.values().copied().collect();
            ids.sort();
            ids
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PiperVoice(sample_rate={}, speakers={}, languages={})",
            self.inner.config().audio.sample_rate,
            self.inner.config().num_speakers,
            self.inner.config().num_languages,
        )
    }
}

// ---------------------------------------------------------------------------
// Module initialization
// ---------------------------------------------------------------------------

/// Piper-Plus: high-quality neural text-to-speech with 7-language support.
///
/// Quick start::
///
///     import piper_plus
///
///     voice = piper_plus.PiperVoice("model.onnx")
///     result = voice.synthesize("Hello, world!")
///     result.save_wav("hello.wav")
///
/// Classes:
///     PiperVoice -- Load a model and synthesize speech.
///     SynthesisResult -- Audio samples and timing metadata.
#[pymodule]
fn piper_plus(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PiperVoice>()?;
    m.add_class::<SynthesisResult>()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests: unsafe invariants and error mapping
// ---------------------------------------------------------------------------
//
// These tests guard the two non-trivial pieces of unsafe / FFI logic in this
// crate:
//
//   1. `SendPtr<T>` -- a hand-rolled `unsafe impl Send` wrapper used to
//      satisfy PyO3's `Ungil` bound when releasing the GIL via
//      `py.detach`.  If the `Send` bound regresses (e.g. an `*mut T`
//      field is accidentally replaced by a non-`Send` type) the wrapper would
//      silently lose its GIL-release capability.  These tests pin the
//      contract at compile time + run time.
//
//   2. `piper_err_to_pyerr` -- maps `piper_core::PiperError` variants to the
//      correct Python exception class.  The five `PyValueError` arms
//      (ConfigNotFound / InvalidConfig / UnsupportedLanguage / UnknownPhoneme
//      / PhonemeIdNotFound), the two `PyIOError` arms (AudioOutput /
//      WavWrite), and the catch-all `PyRuntimeError` fallback are all
//      exercised below.  A miscategorised error would surface in Python as
//      the wrong exception type, breaking user `try/except` blocks.
//
// PyO3 0.24 requires a Python interpreter for any type introspection on
// `PyErr`, so the `auto-initialize` feature is enabled in `[dev-dependencies]`
// (Cargo.toml).  The cdylib (production wheel) keeps `extension-module` only
// and is unaffected.
/// The synthesis parameters of a binding call. `scales` are
/// `(noise_scale, length_scale, noise_w)` as the Python caller gave them: a
/// `None` takes the config's `inference` section, else 0.4 / 1.0 / 0.5, and
/// a given value wins even when it equals the fallback
/// (`piper_core::config::resolve_scales`, Issue #1071).
fn synthesis_params(
    config: &piper_core::VoiceConfig,
    speaker_id: Option<i64>,
    speaker_embedding: Option<Vec<f32>>,
    language_override: Option<String>,
    scales: (Option<f32>, Option<f32>, Option<f32>),
) -> piper_core::SynthesisParams {
    piper_core::SynthesisParams {
        speaker_id,
        speaker_embedding,
        language_override,
        ..Default::default()
    }
    .with_scales(config.resolve_scales(scales.0, scales.1, scales.2))
}

#[cfg(test)]
mod tests {
    use super::{PyErrKind, SendPtr, piper_err_to_pyerr, py_error_parts, synthesis_params};

    // -----------------------------------------------------------------
    // Scales (Issue #1071): None = config `inference` section > fallback.
    // Cases: tests/fixtures/config/config_interpretation_cases.json
    // (piper-core/tests/test_config_interpretation.rs runs all of them).
    // -----------------------------------------------------------------

    #[test]
    fn test_unset_scales_come_from_the_config_inference_section()
    -> Result<(), Box<dyn std::error::Error>> {
        let zs_v1 = piper_core::VoiceConfig::from_json_str(
            r#"{"inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8}}"#,
        )?;
        let scales = |p: piper_core::SynthesisParams| (p.noise_scale, p.length_scale, p.noise_w);
        assert_eq!(
            scales(synthesis_params(
                &zs_v1,
                None,
                None,
                None,
                (None, None, None)
            )),
            (0.667, 1.0, 0.8)
        );
        // An explicit value wins, even one equal to the fallback.
        assert_eq!(
            scales(synthesis_params(
                &zs_v1,
                None,
                None,
                None,
                (Some(0.4), None, Some(0.5))
            )),
            (0.4, 1.0, 0.5)
        );
        let legacy =
            piper_core::VoiceConfig::from_json_str(r#"{"inference": {"noise_scale_w": 0.9}}"#)?;
        assert_eq!(
            scales(synthesis_params(
                &legacy,
                Some(3),
                None,
                Some("ja".into()),
                (None, None, None)
            )),
            (0.4, 1.0, 0.9)
        );
        Ok(())
    }
    use pyo3::Python;
    use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};

    // -----------------------------------------------------------------
    // SendPtr: unsafe Send invariants
    // -----------------------------------------------------------------

    /// `SendPtr<T>` must implement `Send` at compile time.
    ///
    /// Regression guard: if someone removes the `unsafe impl Send` (or
    /// changes the wrapped type to something that breaks auto-trait
    /// derivation in a future Rust release), this will fail to compile.
    #[test]
    fn test_send_ptr_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SendPtr<i32>>();
        assert_send::<SendPtr<u8>>();
        // Even non-Send inner types: Send is asserted unconditionally for
        // any T because the wrapper's contract is "raw pointer, caller is
        // responsible for invariants".
        assert_send::<SendPtr<std::cell::RefCell<i32>>>();
        assert_send::<SendPtr<*mut u8>>();
    }

    /// A `SendPtr` value can actually move across an `std::thread::spawn`
    /// boundary -- run-time confirmation that the trait bound is honoured.
    ///
    /// This mirrors what `py.detach` does internally: the closure
    /// (which captures `SendPtr`) must be `Send` to be scheduled.
    #[test]
    fn test_send_ptr_can_cross_thread_boundary() {
        // Use `Box::into_raw` so the underlying allocation is `'static` and
        // safely outlives the spawned thread (avoids a borrow-of-stack
        // hazard if `join` were elided).  The closure captures `SendPtr`
        // by move; the bare `*mut i64` field is *not* `Send`, but the
        // wrapper is, which is exactly what we want to validate.
        let leaked: *mut i64 = Box::into_raw(Box::new(12345_i64));
        let ptr = SendPtr(leaked);
        let handle = std::thread::spawn(move || {
            // SAFETY: `leaked` is exclusively owned and not freed until
            // after `join` below.
            unsafe { *ptr.as_mut() }
        });
        let observed = handle.join().expect("spawned thread panicked");
        assert_eq!(observed, 12345);
        // SAFETY: reclaim the allocation so it is freed exactly once.
        let _reclaimed = unsafe { Box::from_raw(leaked) };
    }

    /// `SendPtr::as_mut` should yield a usable `&mut T`, and a manually
    /// constructed `Box::leak` pointer should be reclaimable via
    /// `Box::from_raw` without UB after the wrapper is dropped.
    #[test]
    fn test_send_ptr_drop_safety() {
        let leaked: *mut Vec<u32> = Box::into_raw(Box::new(vec![1, 2, 3]));
        let ptr = SendPtr(leaked);
        // SAFETY: `leaked` is a valid, uniquely owned pointer; nothing else
        // aliases it for the duration of this block.
        unsafe {
            let r = ptr.as_mut();
            r.push(4);
            assert_eq!(r, &mut vec![1, 2, 3, 4]);
        }
        // Dropping the wrapper must NOT free the pointee (it's just a raw
        // pointer wrapper, not an owning smart pointer).  We can still
        // safely reclaim the box afterwards.  We use `let _ = ` rather
        // than `drop(ptr)` because `SendPtr` deliberately does *not*
        // implement `Drop` (that's part of the contract under test);
        // clippy::drop_non_drop flags `drop()` on non-Drop types.
        let _ = ptr;
        // SAFETY: `leaked` is still the only pointer, and we never freed it.
        let reclaimed = unsafe { Box::from_raw(leaked) };
        assert_eq!(*reclaimed, vec![1, 2, 3, 4]);
        // `reclaimed` is dropped here, freeing the original allocation.
    }

    /// `SendPtr::as_mut` should round-trip a written value through the raw
    /// pointer -- guards against accidental copy-by-value bugs in the
    /// dereference helper.
    #[test]
    fn test_send_ptr_as_mut_dereferences_correctly() {
        let mut storage: i32 = 0;
        let ptr = SendPtr(&mut storage as *mut i32);
        // SAFETY: storage outlives this scope; ptr is the only access path.
        unsafe {
            *ptr.as_mut() = 42;
        }
        assert_eq!(storage, 42);
    }

    // -----------------------------------------------------------------
    // piper_err_to_pyerr: PiperError -> PyErr mapping
    // -----------------------------------------------------------------
    //
    // The actual mapping (per src/lib.rs):
    //   ConfigNotFound | InvalidConfig | UnsupportedLanguage |
    //   UnknownPhoneme | PhonemeIdNotFound       -> PyValueError
    //   AudioOutput(io::Error) | WavWrite(_)     -> PyIOError
    //   _ (everything else, incl. InvalidArgument, Inference, Streaming,
    //     ModelLoad, Phonemize, ...)             -> PyRuntimeError
    //
    // Every test below acquires the GIL via `Python::attach`; this
    // requires the `pyo3/auto-initialize` dev-dependency feature.

    /// `AudioOutput(std::io::Error)` should map to `PyIOError`.  This is
    /// the variant the user-facing task description calls "Io".
    #[test]
    fn test_piper_err_to_pyerr_io_error_maps_to_py_io_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing.wav");
        let err = piper_core::PiperError::AudioOutput(io_err);
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyIOError>(py),
                "AudioOutput should map to PyIOError, got: {}",
                py_err
            );
        });
    }

    /// `WavWrite(_)` is the second IOError-producing variant.
    #[test]
    fn test_piper_err_to_pyerr_wav_write_maps_to_py_io_error() {
        let err = piper_core::PiperError::WavWrite("disk full".to_string());
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyIOError>(py),
                "WavWrite should map to PyIOError, got: {}",
                py_err
            );
        });
    }

    /// `ConfigNotFound` is the canonical validation-style error and must
    /// produce `PyValueError`.
    #[test]
    fn test_piper_err_to_pyerr_config_not_found_maps_to_py_value_error() {
        let err = piper_core::PiperError::ConfigNotFound {
            path: "/tmp/missing.json".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyValueError>(py),
                "ConfigNotFound should map to PyValueError, got: {}",
                py_err
            );
        });
    }

    /// `InvalidConfig` -> `PyValueError`.
    #[test]
    fn test_piper_err_to_pyerr_invalid_config_maps_to_py_value_error() {
        let err = piper_core::PiperError::InvalidConfig {
            reason: "missing audio.sample_rate".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyValueError>(py),
                "InvalidConfig should map to PyValueError, got: {}",
                py_err
            );
        });
    }

    /// `UnsupportedLanguage` -> `PyValueError`.
    #[test]
    fn test_piper_err_to_pyerr_unsupported_language_maps_to_py_value_error() {
        let err = piper_core::PiperError::UnsupportedLanguage {
            code: "xx".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyValueError>(py),
                "UnsupportedLanguage should map to PyValueError, got: {}",
                py_err
            );
        });
    }

    /// `UnknownPhoneme` -> `PyValueError`.
    #[test]
    fn test_piper_err_to_pyerr_unknown_phoneme_maps_to_py_value_error() {
        let err = piper_core::PiperError::UnknownPhoneme {
            phoneme: "ʈʃ".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyValueError>(py),
                "UnknownPhoneme should map to PyValueError, got: {}",
                py_err
            );
        });
    }

    /// `PhonemeIdNotFound` -> `PyValueError`.  Final branch of the explicit
    /// ValueError match arm.
    #[test]
    fn test_piper_err_to_pyerr_phoneme_id_not_found_maps_to_py_value_error() {
        let err = piper_core::PiperError::PhonemeIdNotFound {
            phoneme: "_PAD_".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyValueError>(py),
                "PhonemeIdNotFound should map to PyValueError, got: {}",
                py_err
            );
        });
    }

    /// `InvalidArgument` without a contract code (`piper-plus: ...`) falls
    /// through to `PyRuntimeError`; one with a code is a `ValueError`
    /// (`py_error_parts_passes_contract_messages_through`). Pin the actual
    /// behaviour so any future re-categorisation is intentional.
    #[test]
    fn test_piper_err_to_pyerr_invalid_argument_maps_to_py_runtime_error() {
        let err = piper_core::PiperError::InvalidArgument {
            reason: "speaker_id out of range".to_string(),
        };
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyRuntimeError>(py),
                "InvalidArgument falls through to PyRuntimeError (NOT \
                 PyValueError -- there is no explicit match arm).  \
                 Got: {}",
                py_err
            );
        });
    }

    /// `Inference(...)` is the canonical runtime-style failure (ONNX
    /// execution error).  `PiperError::Runtime` does not exist as a
    /// variant; `Inference` is its semantic equivalent.
    #[test]
    fn test_piper_err_to_pyerr_runtime_error_maps_to_py_runtime_error() {
        let err = piper_core::PiperError::Inference("ORT session failed".to_string());
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyRuntimeError>(py),
                "Inference should map to PyRuntimeError, got: {}",
                py_err
            );
        });
    }

    /// `Streaming(...)` represents a synthesis-pipeline failure (the
    /// closest analogue to a hypothetical `Synthesis` variant).  Falls
    /// through to `PyRuntimeError`.
    #[test]
    fn test_piper_err_to_pyerr_synthesis_error_maps_correctly() {
        let err = piper_core::PiperError::Streaming("sentence boundary failure".to_string());
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyRuntimeError>(py),
                "Streaming should map to PyRuntimeError, got: {}",
                py_err
            );
        });
    }

    /// Catch-all "unknown" runtime variant such as `ModelLoad` should also
    /// fall through to `PyRuntimeError` -- guards the `_` fallback arm.
    #[test]
    fn test_piper_err_to_pyerr_unknown_error_maps_to_py_runtime_error() {
        let err = piper_core::PiperError::ModelLoad("opaque ORT failure".to_string());
        let py_err = piper_err_to_pyerr(err);
        Python::attach(|py| {
            assert!(
                py_err.is_instance_of::<PyRuntimeError>(py),
                "ModelLoad (fallback _) should map to PyRuntimeError, got: {}",
                py_err
            );
        });
    }

    /// Contract messages reach Python as they are (no `invalid argument: ` /
    /// `inference failed: ` in front), all as ValueError (B-2 D16). Other
    /// messages keep the old mapping.
    /// Pure function: runs without a Python interpreter.
    #[test]
    fn py_error_parts_passes_contract_messages_through() {
        let wrong_dim =
            "piper-plus: speaker_embedding: wrong-dim (got 193 values, the model expects 192)";
        assert_eq!(
            py_error_parts(&piper_core::PiperError::InvalidArgument {
                reason: wrong_dim.to_string()
            }),
            (PyErrKind::Value, wrong_dim.to_string())
        );
        let speaker_id =
            "piper-plus: speaker_id: wrong-dtype (expected a JSON integer >= 0, got \"1\")";
        assert_eq!(
            py_error_parts(&piper_core::PiperError::InvalidArgument {
                reason: speaker_id.to_string()
            }),
            (PyErrKind::Value, speaker_id.to_string())
        );
        for message in [
            "piper-plus: output: wrong-dtype (output \"output\" is f16, expected f32)",
            "piper-plus: output: missing (the model has no output named \"output\")",
        ] {
            // ValueError, as the Python runtime (B-2 D16).
            assert_eq!(
                py_error_parts(&piper_core::PiperError::Inference(message.to_string())),
                (PyErrKind::Value, message.to_string())
            );
        }
        // A speaker id outside the model's speakers (refused by the engine
        // before the session runs) and a language code the map lacks: the
        // coded line, ValueError.
        let out_of_range = piper_core::config::check_speaker_id(2, 2).unwrap_err();
        let (kind, message) = py_error_parts(&out_of_range);
        assert_eq!(kind, PyErrKind::Value);
        assert!(
            message.starts_with("piper-plus: speaker_id: out-of-range"),
            "{message}"
        );
        let config = piper_core::VoiceConfig::from_json_str(
            r#"{"num_languages": 2, "language_id_map": {"ja": 0, "en": 1}}"#,
        )
        .unwrap();
        let unknown = config.resolve_language_id("fr").unwrap_err();
        let (kind, message) = py_error_parts(&unknown);
        assert_eq!(kind, PyErrKind::Value);
        assert!(
            message.starts_with("piper-plus: language_id: unknown-language-code ('fr'"),
            "{message}"
        );
        // A code no G2P reads, for a model without a map (the text entry
        // points: `[language_resolution]` no_map_unknown_text_code):
        // ValueError with the same coded line.
        let map_less = piper_core::VoiceConfig::from_json_str("{}").unwrap();
        let unknown = map_less.resolve_text_language_id("xx").unwrap_err();
        let (kind, message) = py_error_parts(&unknown);
        assert_eq!(kind, PyErrKind::Value);
        assert!(
            message.starts_with("piper-plus: language_id: unknown-language-code ('xx'"),
            "{message}"
        );
        // The load-time width errors: ValueError, as the Python runtime.
        let dim_unknown = "piper-plus: speaker_embedding: dim-unknown (the model's \
                           speaker_embedding input has a dynamic width; set \
                           speaker_embedding_dim in config.json)";
        assert_eq!(
            py_error_parts(&piper_core::PiperError::ModelLoad(dim_unknown.to_string())),
            (PyErrKind::Value, dim_unknown.to_string())
        );
        // Without the prefix: the Rust Display, as before.
        assert_eq!(
            py_error_parts(&piper_core::PiperError::InvalidArgument {
                reason: "speaker_id out of range".to_string()
            }),
            (
                PyErrKind::Runtime,
                "invalid argument: speaker_id out of range".to_string()
            )
        );
        assert_eq!(
            py_error_parts(&piper_core::PiperError::Inference(
                "ORT session failed".into()
            )),
            (
                PyErrKind::Runtime,
                "inference failed: ORT session failed".to_string()
            )
        );
        assert_eq!(
            py_error_parts(&piper_core::PiperError::WavWrite("disk full".into())).0,
            PyErrKind::Io
        );
        assert_eq!(
            py_error_parts(&piper_core::PiperError::InvalidConfig { reason: "x".into() }).0,
            PyErrKind::Value
        );
    }

    /// B-7 (`docs/spec/inference-input-contract.toml`
    /// `[config_file.wrong_dtype]`): a config.json value of the wrong type is
    /// a `ValueError` whose message is the contract line, with the path of
    /// the config read after it (as `PiperVoice(model, config)` gives it).
    #[test]
    fn test_config_dtype_error_is_a_value_error_with_the_line() -> std::io::Result<()> {
        let path = std::env::temp_dir().join(format!(
            "piper-python-b7-config-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, r#"{"num_speakers": "2"}"#)?;
        let result = piper_core::VoiceConfig::load(&path);
        let _ = std::fs::remove_file(&path);
        let want = format!(
            "piper-plus: config: wrong-dtype (num_speakers is string, expected integer) [{}]",
            path.display()
        );
        assert_eq!(
            result.err().map(|e| py_error_parts(&e)),
            Some((PyErrKind::Value, want))
        );

        assert_eq!(
            piper_core::VoiceConfig::from_json_str("[]")
                .err()
                .map(|e| py_error_parts(&e)),
            Some((
                PyErrKind::Value,
                "piper-plus: config: invalid-json (the top level is array, expected an object)"
                    .to_string()
            ))
        );
        Ok(())
    }

    /// The Python-side error message must preserve the original
    /// `Display` rendering of the `PiperError` -- regression guard against
    /// silently losing context (e.g. via `format!("{:?}", err)` -> Debug).
    #[test]
    fn test_piper_err_to_pyerr_preserves_display_message() {
        let err = piper_core::PiperError::ConfigNotFound {
            path: "/var/tmp/no-such.json".to_string(),
        };
        let expected = err.to_string();
        let py_err = piper_err_to_pyerr(err);
        // PyErr's Display prints `<ExceptionName>: <message>`; check the
        // message portion contains our original text.
        let rendered = py_err.to_string();
        assert!(
            rendered.contains(&expected),
            "PyErr rendering '{}' should contain original PiperError \
             Display '{}'",
            rendered,
            expected,
        );
    }
}
