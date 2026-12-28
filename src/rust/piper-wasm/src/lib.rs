//! WASM phonemizer for Piper Plus TTS.
//!
//! Provides `WasmPhonemizer` — a wasm-bindgen API wrapping piper-core's
//! `MultilingualPhonemizer` with bundled NAIST-JDIC dictionary.
//! Replaces the Emscripten OpenJTalk WASM + JS label parsing pipeline.
//!
//! # Feature gates
//!
//! Each language can be individually enabled/disabled via Cargo features:
//! - `ja` — Japanese (enables `piper-plus/naist-jdic`, bundles ~30 MB dictionary)
//! - `ja-external` — Japanese without bundled dictionary (enables `piper-plus/japanese`).
//!   Use `setJapaneseDictionary()` at runtime to load the dictionary from external bytes.
//! - `zh` — Chinese (enables `piper-plus-g2p/chinese`). Pinyin dictionaries must be
//!   loaded at runtime via `setChineseDictionary()`.
//! - `zh-external` — Chinese with runtime dictionary loading (same as `zh` but
//!   semantically indicates external dict loading, like `ja-external`).
//!   Use `setChineseDictionary()` to load pinyin JSON dictionaries.
//! - `en` — English (enables `piper-plus-g2p/english`). The CMU dictionary is not
//!   bundled: EN starts as passthrough until `setEnglishDictionary()` is called.
//! - `ko` — Korean (rule-based, no dictionary needed)
//! - `es` — Spanish (rule-based, no dictionary needed)
//! - `fr` — French (rule-based, no dictionary needed)
//! - `pt` — Portuguese (rule-based, no dictionary needed)
//! - `sv` — Swedish (rule-based, no dictionary needed)
//! - `multilingual` — All languages with bundled JA dictionary + EN/ZH G2P
//! - `multilingual-external` — All languages with `ja-external` + `en` + `zh-external`
//!
//! **EN** uses `PassthroughPhonemizer` (character-level tokenization) until
//! the CMU dictionary JSON (~3.7 MB) is handed over with
//! `setEnglishDictionary()`; it is not bundled into the binary. English text
//! on its own is phonemized by the JS-side `@piper-plus/g2p` package, which
//! ships the same dictionary. The browser package passes that copy here for
//! models with zh and en, because digits and Latin words inside Chinese text
//! are split into an English segment by this crate (Issue #847).
//!
//! All features are off by default. For a JA-only WASM build:
//! ```sh
//! wasm-pack build --no-default-features --features ja
//! ```
//!
//! For a build without the bundled dictionary (external dict loading):
//! ```sh
//! wasm-pack build --no-default-features --features ja-external
//! ```
//!
//! When a language feature is disabled, that language falls back to
//! `PassthroughPhonemizer` (character-level tokenization).

use std::collections::HashMap;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Structured WASM error support
// ---------------------------------------------------------------------------
// Error codes exposed on the JavaScript `Error.code` property so callers can
// programmatically distinguish error types without parsing message strings.

/// Failed to parse the config.json supplied to the constructor.
const ERROR_CONFIG_PARSE: &str = "CONFIG_PARSE_ERROR";
/// Phonemization pipeline failed (G2P, token-mapping, etc.).
const ERROR_PHONEMIZE: &str = "PHONEMIZE_ERROR";
/// A required language is not present in the model configuration.
const ERROR_UNSUPPORTED_LANGUAGE: &str = "UNSUPPORTED_LANGUAGE";
/// The input text is empty or whitespace-only.
const ERROR_EMPTY_INPUT: &str = "EMPTY_INPUT";
/// Catch-all for unexpected / internal failures.
#[allow(dead_code)]
const ERROR_INTERNAL: &str = "INTERNAL_ERROR";

/// Create a JavaScript `Error` object with an additional `.code` property.
///
/// This preserves backward compatibility (JS `catch` still works, `.message`
/// is still set) while allowing programmatic error handling via `err.code`.
fn create_wasm_error(code: &str, message: &str) -> JsValue {
    let error = js_sys::Error::new(message);
    js_sys::Reflect::set(&error, &"code".into(), &code.into()).ok();
    error.into()
}

/// Called automatically when the WASM module is instantiated.
/// Sets up the panic hook for better error messages in the browser console.
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
    // Initialize wasm-logger only once (safe to call multiple times).
    wasm_logger::init(wasm_logger::Config::default());
    log::info!("piper-wasm v{} initialized", env!("CARGO_PKG_VERSION"));
}

/// Get the API version string.
#[wasm_bindgen(js_name = getApiVersion)]
pub fn get_api_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// ---------------------------------------------------------------------------
// SSML support (parity with Python / Rust / C# / Go runtimes)
// ---------------------------------------------------------------------------
// piper-core's `SsmlParser` is feature-gate-free so it remains accessible
// even with `default-features = false`. Exposing it here closes the SSML
// gap between WASM and the other runtimes — TTS bundles iterate the
// returned segments to insert silence (`break_ms`) and adjust
// `length_scale` (`rate`).

use piper_plus::ssml::SsmlParser as CoreSsmlParser;

/// Detect whether `text` is an SSML document (begins with `<speak`).
///
/// Mirrors `piper_plus_g2p.ssml.is_ssml` (Python),
/// `piper_plus::ssml::SsmlParser::is_ssml` (Rust),
/// `SsmlParser.IsSsml` (C#), and `ssml.IsSSML` (Go).
#[wasm_bindgen(js_name = isSsml)]
pub fn is_ssml(text: &str) -> bool {
    CoreSsmlParser::is_ssml(text)
}

/// Parse SSML text into a JSON-encoded array of segments.
///
/// Each segment is an object with fields `{text, breakMs, rate}`:
///   - `text`: text to phonemize (may be empty for silence-only break segments)
///   - `breakMs`: trailing silence in milliseconds (0 = none)
///   - `rate`: length_scale multiplier from `<prosody rate="...">` (1.0 = unchanged,
///             > 1.0 = slower, < 1.0 = faster)
///
/// Returns plain text wrapped as a single segment when the input is not SSML
/// or fails to parse — same fallback semantics as the other 4 runtimes.
///
/// Throws a `RangeError` when the SSML input has more than
/// `MAX_SSML_CODE_POINTS` (100000) Unicode code points, like the JS parser
/// in `@piper-plus/g2p` (`docs/spec/ssml-contract.toml` `[size_limit]`,
/// #1080). Plain text is not size-checked.
///
/// ```js
/// const json = parseSsml('<speak>hi<break time="500ms"/>there</speak>');
/// const segments = JSON.parse(json);
/// // [{text: "hi", breakMs: 500, rate: 1.0},
/// //  {text: "there", breakMs: 0, rate: 1.0}]
/// ```
#[wasm_bindgen(js_name = parseSsml)]
pub fn parse_ssml(text: &str) -> Result<String, JsValue> {
    let segments = CoreSsmlParser::try_parse(text)
        .map_err(|e| JsValue::from(js_sys::RangeError::new(&e.to_string())))?;
    let json_segments: Vec<serde_json::Value> = segments
        .into_iter()
        .map(|s| {
            serde_json::json!({
                "text": s.text,
                "breakMs": s.break_ms,
                "rate": s.rate,
            })
        })
        .collect();
    serde_json::to_string(&json_segments)
        .map_err(|e| create_wasm_error(ERROR_INTERNAL, &format!("SSML JSON encode failed: {e}")))
}

use piper_plus::config::{PhonemeType, VoiceConfig};
#[cfg(any(feature = "zh", feature = "zh-external"))]
use piper_plus_g2p::chinese::ChinesePhonemizer;
#[cfg(feature = "en")]
use piper_plus_g2p::english::EnglishPhonemizer;
#[cfg(feature = "fr")]
use piper_plus_g2p::french::FrenchPhonemizer;
#[cfg(any(feature = "ja", feature = "ja-external"))]
use piper_plus_g2p::japanese::JapanesePhonemizer;
#[cfg(feature = "ko")]
use piper_plus_g2p::korean::KoreanPhonemizer;
use piper_plus_g2p::multilingual::{MultilingualPhonemizer, PassthroughPhonemizer};
#[cfg(feature = "pt")]
use piper_plus_g2p::portuguese::PortuguesePhonemizer;
#[cfg(feature = "es")]
use piper_plus_g2p::spanish::SpanishPhonemizer;
#[cfg(feature = "sv")]
use piper_plus_g2p::swedish::SwedishPhonemizer;
use piper_plus_g2p::{PhonemeIdMap, Phonemizer, PiperEncoder, ProsodyInfo, UnknownTokenMode};

/// Phonemization result returned to JavaScript.
///
/// Contains `phoneme_ids` (ready for ONNX inference),
/// `prosody_features` (flattened `[N*3]` array of A1/A2/A3 values) and
/// `dropped_symbols` (symbols missing from the model's phoneme ID map).
#[wasm_bindgen]
#[derive(Debug)]
pub struct PhonemizeResult {
    phoneme_ids: Vec<i32>,
    prosody_features: Vec<i32>,
    dropped_symbols: Vec<String>,
}

#[wasm_bindgen]
impl PhonemizeResult {
    /// phoneme_ids as Int32Array in JavaScript.
    /// Values are in the 0–1000 range so i32 is sufficient.
    #[wasm_bindgen(getter, js_name = phonemeIds)]
    pub fn phoneme_ids(&self) -> Vec<i32> {
        self.phoneme_ids.clone()
    }

    /// Prosody features as Int32Array (flattened [N*3]: a1,a2,a3 repeating).
    #[wasm_bindgen(getter, js_name = prosodyFeatures)]
    pub fn prosody_features(&self) -> Vec<i32> {
        self.prosody_features.clone()
    }

    /// Number of phoneme IDs.
    #[wasm_bindgen(getter, js_name = phonemeCount)]
    pub fn phoneme_count(&self) -> usize {
        self.phoneme_ids.len()
    }

    /// Symbols the model's phoneme ID map lacks, which were left out of
    /// `phonemeIds` (each listed once). Includes whitespace and punctuation
    /// the model does not map; callers decide which ones matter.
    #[wasm_bindgen(getter, js_name = droppedSymbols)]
    pub fn dropped_symbols(&self) -> Vec<String> {
        self.dropped_symbols.clone()
    }
}

/// WASM-compatible 8-language phonemizer with bundled Japanese dictionary.
///
/// Usage from JavaScript:
/// ```js
/// import init, { WasmPhonemizer } from './piper_plus_wasm.js';
/// await init();
/// const phonemizer = new WasmPhonemizer(JSON.stringify(config));
/// const result = phonemizer.phonemize("こんにちは");
/// console.log(result.phonemeIds);       // Int32Array
/// console.log(result.prosodyFeatures);  // Int32Array
/// phonemizer.free(); // optional explicit cleanup
/// ```
#[wasm_bindgen]
pub struct WasmPhonemizer {
    backend: Backend,
    phoneme_id_map: PhonemeIdMap,
    encoder: PiperEncoder,
    /// The codes of the model's `language_id_map`, in the order
    /// `getSupportedLanguages()` returns them.
    languages: Vec<String>,
    /// Whether the config has a (non-empty) `language_id_map`. Without one a
    /// language code no G2P reads is an error, and every other code is read
    /// ([`WasmPhonemizer::check_language`]).
    has_language_map: bool,
}

/// The phonemizer config.json's `phoneme_type` selects (#1082), as the
/// Python runtime (`PiperVoice`) and piper-core choose it.
enum Backend {
    /// `multilingual`, its legacy alias `bilingual`, or no `phoneme_type`:
    /// the languages of `language_id_map`, ids in the multilingual training
    /// layout (`BOS, PAD, (id, PAD)..., EOS`).
    Multilingual(Box<MultilingualPhonemizer>),
    /// `openjtalk`: a single-language Japanese model. The Japanese
    /// phonemizer reads the whole text, Latin letters and digits included
    /// (OpenJTalk reads them itself), and ignores the language hint; the ids
    /// are in the openjtalk layout ([`openjtalk_ids`]).
    OpenJTalk(Box<dyn Phonemizer>),
}

impl std::fmt::Debug for WasmPhonemizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmPhonemizer")
            .field("phoneme_id_map_len", &self.phoneme_id_map.len())
            .finish()
    }
}

/// Helper: create a phonemizer for the given language code.
///
/// When a language feature is enabled, the dedicated phonemizer is used.
/// When disabled (or for unknown languages), falls back to `PassthroughPhonemizer`.
/// EN and ZH start as passthrough and are upgraded via `setEnglishDictionary()`
/// and `setChineseDictionary()`.
fn create_phonemizer(lang: &str) -> Result<Box<dyn Phonemizer>, String> {
    match lang {
        "ja" => {
            #[cfg(feature = "ja")]
            {
                JapanesePhonemizer::new_bundled()
                    .map(|p| Box::new(p) as Box<dyn Phonemizer>)
                    .map_err(|e| format!("JA init error: {e}"))
            }
            #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
            {
                // External dict mode: start with passthrough, replaced by setJapaneseDictionary()
                Ok(Box::new(PassthroughPhonemizer::new("ja")))
            }
            #[cfg(all(not(feature = "ja"), not(feature = "ja-external")))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("ja")))
            }
        }
        "ko" => {
            #[cfg(feature = "ko")]
            {
                Ok(Box::new(KoreanPhonemizer::new()))
            }
            #[cfg(not(feature = "ko"))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("ko")))
            }
        }
        "es" => {
            #[cfg(feature = "es")]
            {
                Ok(Box::new(SpanishPhonemizer::new()))
            }
            #[cfg(not(feature = "es"))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("es")))
            }
        }
        "fr" => {
            #[cfg(feature = "fr")]
            {
                Ok(Box::new(FrenchPhonemizer::new()))
            }
            #[cfg(not(feature = "fr"))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("fr")))
            }
        }
        "pt" => {
            #[cfg(feature = "pt")]
            {
                Ok(Box::new(PortuguesePhonemizer::new()))
            }
            #[cfg(not(feature = "pt"))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("pt")))
            }
        }
        "sv" => {
            #[cfg(feature = "sv")]
            {
                Ok(Box::new(SwedishPhonemizer::new()))
            }
            #[cfg(not(feature = "sv"))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("sv")))
            }
        }
        "zh" => {
            #[cfg(feature = "zh")]
            {
                // zh feature: dictionaries are bundled but ChinesePhonemizer requires
                // JSON dict bytes -- not yet available at bundle time.
                // For now, start with passthrough; caller can use setChineseDictionary().
                Ok(Box::new(PassthroughPhonemizer::new("zh")))
            }
            #[cfg(all(not(feature = "zh"), feature = "zh-external"))]
            {
                // External dict mode: start with passthrough, replaced by setChineseDictionary()
                Ok(Box::new(PassthroughPhonemizer::new("zh")))
            }
            #[cfg(all(not(feature = "zh"), not(feature = "zh-external")))]
            {
                Ok(Box::new(PassthroughPhonemizer::new("zh")))
            }
        }
        // EN needs the CMU dictionary, which is not bundled: it starts as
        // passthrough and is replaced by setEnglishDictionary() (`en` feature).
        // Unknown languages also fall back to character-level tokenization.
        other => Ok(Box::new(PassthroughPhonemizer::new(other))),
    }
}

#[wasm_bindgen]
impl WasmPhonemizer {
    /// Create a new phonemizer from a config.json string.
    ///
    /// The config must contain `phoneme_id_map`. A `phoneme_type`
    /// `openjtalk` config is a Japanese-only model, which reads every text
    /// with the Japanese phonemizer (#1082). Otherwise the phonemizer uses
    /// the languages of `language_id_map`, or, without one,
    /// `VoiceConfig::phonemizer_languages` (the six trained languages, or
    /// ja / en for a bilingual config).
    ///
    /// # Errors
    ///
    /// Returns a JavaScript `Error` with a `.code` property:
    /// - `CONFIG_PARSE_ERROR` — invalid JSON or missing required fields
    /// - `UNSUPPORTED_LANGUAGE` — a language in `language_id_map` could not be initialised
    /// - `INTERNAL_ERROR` — unexpected failure
    #[wasm_bindgen(constructor)]
    pub fn new(config_json: &str) -> Result<WasmPhonemizer, JsValue> {
        // The same reading and type checks as every other config entry
        // (`docs/spec/inference-input-contract.toml` `[config_file]`): the
        // message is the contract line (`piper-plus: config: invalid-json` /
        // `wrong-dtype` / `out-of-range` / `unsupported-phoneme-type`).
        let config = VoiceConfig::from_json_str(config_json)
            .map_err(|e| create_wasm_error(ERROR_CONFIG_PARSE, &e.to_string()))?;

        // Schema validation (MS3-2)
        config
            .validate()
            .map_err(|e| create_wasm_error(ERROR_CONFIG_PARSE, &format!("Invalid config: {e}")))?;

        let encoder = PiperEncoder::new(config.phoneme_id_map.clone(), UnknownTokenMode::Skip)
            .map_err(|e| {
                create_wasm_error(
                    ERROR_CONFIG_PARSE,
                    &format!("Failed to create encoder: {e}"),
                )
            })?;

        // phoneme_type "openjtalk" (#1082): Japanese only, whatever the
        // language_id_map says (piper_train.preprocess writes none for it).
        if config.phoneme_type == PhonemeType::OpenJTalk {
            let japanese = create_phonemizer("ja").map_err(|e| {
                create_wasm_error(
                    ERROR_UNSUPPORTED_LANGUAGE,
                    &format!(
                        "Failed to initialise the Japanese phonemizer (phoneme_type openjtalk): {e}"
                    ),
                )
            })?;
            return Ok(WasmPhonemizer {
                backend: Backend::OpenJTalk(japanese),
                phoneme_id_map: config.phoneme_id_map,
                encoder,
                languages: vec!["ja".to_string()],
                has_language_map: !config.language_id_map.is_empty(),
            });
        }

        // A config without language_id_map still loads, with the languages
        // piper-core's PiperVoice and the Python runtime use for it
        // (`docs/spec/onnx-io-signature.toml` [runtime_feed]
        // config_gates_load = false).
        let languages = config.phonemizer_languages();

        let mut phonemizers: HashMap<String, Box<dyn Phonemizer>> = HashMap::new();
        for lang in &languages {
            let phonemizer = create_phonemizer(lang.as_str()).map_err(|e| {
                create_wasm_error(
                    ERROR_UNSUPPORTED_LANGUAGE,
                    &format!("Failed to initialise phonemizer for language '{lang}': {e}"),
                )
            })?;
            phonemizers.insert(lang.clone(), phonemizer);
        }

        let default_latin = if languages.contains(&"en".to_string()) {
            "en".to_string()
        } else {
            languages
                .first()
                .cloned()
                .unwrap_or_else(|| "en".to_string())
        };

        // `pt-PT` / `pt-pt` read European Portuguese with the model's `pt`
        // (Issue #1399). Added after `default_latin`, so auto-detection never
        // picks it; `getSupportedLanguages()` keeps the model's codes.
        let model_languages = languages.clone();
        #[cfg(feature = "pt")]
        let (languages, phonemizers) = {
            let (mut languages, mut phonemizers) = (languages, phonemizers);
            piper_plus_g2p::language_code::register_portuguese_dialects(
                &mut languages,
                &mut phonemizers,
            );
            (languages, phonemizers)
        };

        let mut multilingual = MultilingualPhonemizer::new(languages, default_latin, phonemizers);

        // `sv` on a multilingual config without language_id_map is read only
        // for the code `sv`, as piper-core's PiperVoice and the Python
        // runtime read it (#1442, `VoiceConfig::code_only_languages`). Not in
        // `getSupportedLanguages()`.
        for lang in config.code_only_languages() {
            let phonemizer = create_phonemizer(lang).map_err(|e| {
                create_wasm_error(
                    ERROR_UNSUPPORTED_LANGUAGE,
                    &format!("Failed to initialise phonemizer for language '{lang}': {e}"),
                )
            })?;
            multilingual.add_named_language(lang, phonemizer);
        }

        Ok(WasmPhonemizer {
            backend: Backend::Multilingual(Box::new(multilingual)),
            phoneme_id_map: config.phoneme_id_map,
            encoder,
            languages: model_languages,
            has_language_map: !config.language_id_map.is_empty(),
        })
    }

    /// Phonemize text and return phoneme IDs + prosody features.
    ///
    /// `language` is an optional language code (e.g. `"es"`, `"zh"`). When
    /// given, the text is split by script and its Latin parts are read as
    /// that language (Japanese: the whole text goes to OpenJTalk). Without
    /// it (or with `""`), the language of each part is detected from its
    /// script.
    ///
    /// Portuguese takes the codes of `docs/spec/pt-dialect-contract.toml`
    /// `[language_codes]`: `pt` / `pt-BR` / `pt-br` read Brazilian and
    /// `pt-PT` / `pt-pt` European Portuguese; all five need `pt` in the
    /// model's `language_id_map` (Issue #1399).
    ///
    /// With `phoneme_type` `openjtalk` the whole text always goes to the
    /// Japanese phonemizer and `language` is neither checked nor used, as in
    /// the Python runtime (such a model has no `language_id_map`).
    ///
    /// # Errors
    ///
    /// Returns a JavaScript `Error` with a `.code` property:
    /// - `EMPTY_INPUT` — text is empty or whitespace-only
    /// - `UNSUPPORTED_LANGUAGE` — `language` is not in the model's
    ///   `language_id_map` (Issue #1019), or, for a config without one, is a
    ///   code no G2P reads (`xx`)
    /// - `PHONEMIZE_ERROR` — the G2P pipeline failed
    pub fn phonemize(
        &self,
        text: &str,
        language: Option<String>,
    ) -> Result<PhonemizeResult, JsValue> {
        if text.trim().is_empty() {
            return Err(create_wasm_error(
                ERROR_EMPTY_INPUT,
                "Input text is empty or contains only whitespace. \
                 Provide at least one non-whitespace character.",
            ));
        }
        // An empty language is no language: auto-detection (Issue #1399).
        let language = piper_plus_g2p::language_code::specified(language.as_deref());
        if let Some(code) = language {
            self.check_language(code)
                .map_err(|message| create_wasm_error(ERROR_UNSUPPORTED_LANGUAGE, &message))?;
        }

        let multilingual = match &self.backend {
            Backend::Multilingual(multilingual) => multilingual,
            Backend::OpenJTalk(japanese) => {
                let (tokens, prosody) = japanese.phonemize_with_prosody(text).map_err(|e| {
                    create_wasm_error(
                        ERROR_PHONEMIZE,
                        &format!("Phonemization failed for the provided text: {e}"),
                    )
                })?;
                let (ids, rows, dropped_symbols) =
                    openjtalk_ids(&tokens, &prosody, &self.phoneme_id_map);
                return Ok(PhonemizeResult {
                    phoneme_ids: ids.iter().map(|&id| id as i32).collect(),
                    prosody_features: rows.iter().flatten().copied().collect(),
                    dropped_symbols,
                });
            }
        };

        // Step 1: phonemize → raw tokens + prosody
        // With a language hint the text is split by script and the Latin
        // parts are read as the hinted language, as Python's
        // MultilingualPhonemizer does: es/fr/pt/sv cannot be told apart from
        // English by Unicode, and English inside Chinese text goes through
        // the ZH-EN loanword table. Japanese keeps the whole text, because
        // OpenJTalk reads Latin letters itself (EN here is a letter-by-letter
        // passthrough unless setEnglishDictionary() was called).
        let result = match language {
            Some("ja") => multilingual.phonemize_with_language_hint(text, "ja"),
            Some(hint) => multilingual.phonemize_with_language(text, hint),
            None => multilingual.phonemize_with_prosody(text),
        };
        let (tokens, prosody_list) = result.map_err(|e| {
            create_wasm_error(
                ERROR_PHONEMIZE,
                &format!("Phonemization failed for the provided text: {e}"),
            )
        })?;

        // Step 2: encode tokens → IDs with BOS/EOS/PAD + prosody alignment
        let dropped_symbols = self.encoder.dropped_symbols(&tokens);
        let eos = multilingual.last_eos();
        let (final_ids, final_prosody_features) = self
            .encoder
            .encode_with_prosody_and_eos(&tokens, &prosody_list, Some(&eos))
            .map_err(|e| create_wasm_error(ERROR_PHONEMIZE, &format!("Encoding failed: {e}")))?;

        // Step 3: flatten prosody to [N*3]
        let flat_prosody: Vec<i32> = final_prosody_features
            .iter()
            .flat_map(|pf| [pf[0], pf[1], pf[2]])
            .collect();

        // Downcast i64 → i32: phoneme IDs are in the 0–1000 range,
        // so i32 is sufficient and avoids BigInt64Array on the JS side.
        let phoneme_ids_i32: Vec<i32> = final_ids.iter().map(|&id| id as i32).collect();

        Ok(PhonemizeResult {
            phoneme_ids: phoneme_ids_i32,
            prosody_features: flat_prosody,
            dropped_symbols,
        })
    }

    /// Detect the primary language of the given text (`"ja"` for every
    /// text with `phoneme_type` `openjtalk`).
    #[wasm_bindgen(js_name = detectLanguage)]
    pub fn detect_language(&self, text: &str) -> String {
        match &self.backend {
            Backend::Multilingual(multilingual) => {
                multilingual.detect_primary_language(text).to_string()
            }
            Backend::OpenJTalk(_) => "ja".to_string(),
        }
    }

    /// Get the list of supported languages.
    ///
    /// Returns the language codes from the model's `language_id_map`
    /// (e.g. `["ja", "en", "zh", ...]`), `["ja"]` with `phoneme_type`
    /// `openjtalk`, or the fallback languages when the config has no
    /// `language_id_map` (`VoiceConfig::phonemizer_languages`).
    #[wasm_bindgen(js_name = getSupportedLanguages)]
    pub fn get_supported_languages(&self) -> Vec<String> {
        self.languages.clone()
    }

    /// Load an external Japanese dictionary from serialized bytes.
    ///
    /// This replaces the initial PassthroughPhonemizer for Japanese with a
    /// full JapanesePhonemizer backed by the provided NAIST-JDIC dictionary.
    ///
    /// The `dict_data` should be a bincode-serialized `Dictionary` blob,
    /// typically fetched from a CDN and cached in IndexedDB.
    ///
    /// # Errors
    ///
    /// Returns `CONFIG_PARSE_ERROR` if the dictionary bytes are invalid.
    #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
    #[wasm_bindgen(js_name = setJapaneseDictionary)]
    pub fn set_japanese_dictionary(&mut self, dict_data: &[u8]) -> Result<(), JsValue> {
        let ja_phonemizer =
            JapanesePhonemizer::new_from_serialized_dict(dict_data).map_err(|e| {
                create_wasm_error(
                    ERROR_CONFIG_PARSE,
                    &format!("Failed to load Japanese dictionary: {e}"),
                )
            })?;
        match &mut self.backend {
            Backend::Multilingual(multilingual) => {
                multilingual.replace_phonemizer("ja", Box::new(ja_phonemizer));
            }
            Backend::OpenJTalk(japanese) => *japanese = Box::new(ja_phonemizer),
        }
        Ok(())
    }

    /// Load external Chinese pinyin dictionaries from JSON bytes.
    ///
    /// This replaces the initial PassthroughPhonemizer for Chinese with a
    /// full ChinesePhonemizer backed by the provided pinyin dictionaries.
    ///
    /// - `single_json` — JSON bytes for single-character pinyin dict
    ///   (e.g. `{"19968": "yi1", "19969": "ding1,zheng4", ...}`)
    /// - `phrase_json` — JSON bytes for phrase pinyin dict
    ///   (e.g. `{"一丁不識": [["yī"], ["dīng"], ...], ...}`)
    ///
    /// Typically fetched from a CDN and cached in IndexedDB.
    ///
    /// # Errors
    ///
    /// Returns `CONFIG_PARSE_ERROR` if the dictionary JSON is invalid.
    #[cfg(any(feature = "zh", feature = "zh-external"))]
    #[wasm_bindgen(js_name = setChineseDictionary)]
    pub fn set_chinese_dictionary(
        &mut self,
        single_json: &[u8],
        phrase_json: &[u8],
    ) -> Result<(), JsValue> {
        let zh_phonemizer =
            ChinesePhonemizer::from_json_bytes(single_json, phrase_json).map_err(|e| {
                create_wasm_error(
                    ERROR_CONFIG_PARSE,
                    &format!("Failed to load Chinese dictionary: {e}"),
                )
            })?;
        // An openjtalk model reads Chinese characters in Japanese.
        if let Backend::Multilingual(multilingual) = &mut self.backend {
            multilingual.replace_phonemizer("zh", Box::new(zh_phonemizer));
        }
        Ok(())
    }

    /// Load the CMU pronunciation dictionary from JSON bytes.
    ///
    /// This replaces the initial PassthroughPhonemizer for English with the
    /// full `EnglishPhonemizer` (CMU dictionary + g2p_en normalization) that
    /// the Rust, C++ and Swift runtimes use. English segments then read
    /// numbers and words as Python does, instead of character by character;
    /// the browser package needs this for digits and Latin words inside
    /// Chinese text, which this phonemizer splits into an English segment
    /// (Issue #847).
    ///
    /// - `cmudict_json` — JSON bytes in the format of `cmudict_data.json`
    ///   (`{"hello": "HH AH0 L OW1", ...}`), e.g. the copy shipped in
    ///   `@piper-plus/g2p`.
    ///
    /// # Errors
    ///
    /// Returns `CONFIG_PARSE_ERROR` if the dictionary JSON is invalid.
    #[cfg(feature = "en")]
    #[wasm_bindgen(js_name = setEnglishDictionary)]
    pub fn set_english_dictionary(&mut self, cmudict_json: &[u8]) -> Result<(), JsValue> {
        let en_phonemizer = EnglishPhonemizer::from_json_bytes(cmudict_json).map_err(|e| {
            create_wasm_error(
                ERROR_CONFIG_PARSE,
                &format!("Failed to load English dictionary: {e}"),
            )
        })?;
        // An openjtalk model reads Latin letters in Japanese.
        if let Backend::Multilingual(multilingual) = &mut self.backend {
            multilingual.replace_phonemizer("en", Box::new(en_phonemizer));
        }
        Ok(())
    }

    /// Toggle ZH-EN code-switching dispatch (TICKET-04 W2, Issue #384).
    ///
    /// When enabled (default-on with `chinese` feature), English segments
    /// adjacent to Chinese (`[zh, en, *]` / `[en, zh]` / `[zh, en, zh]`)
    /// are phonemized as Mandarin pinyin via the bundled loanword
    /// dictionary instead of the standard English path.
    ///
    /// Pass `false` to opt out and route embedded English through the
    /// regular English phonemizer.
    #[wasm_bindgen(js_name = setZhEnDispatch)]
    /// No effect with `phoneme_type` `openjtalk` (no Chinese phonemizer).
    pub fn set_zh_en_dispatch(&mut self, enabled: bool) {
        if let Backend::Multilingual(multilingual) = &mut self.backend {
            multilingual.enable_zh_en_dispatch(enabled);
        }
    }

    /// Return whether ZH-EN code-switching dispatch is enabled.
    #[wasm_bindgen(js_name = isZhEnDispatchEnabled)]
    pub fn is_zh_en_dispatch_enabled(&self) -> bool {
        match &self.backend {
            Backend::Multilingual(multilingual) => multilingual.is_zh_en_dispatch_enabled(),
            Backend::OpenJTalk(_) => false,
        }
    }
}

/// Sentence-final tokens of the Japanese G2P that end an openjtalk
/// sentence: `$`, `?` and the question markers `?!` / `?.` / `?~` (looked
/// up by their PUA codepoint), Python's `_JA_SENTENCE_END_MARKERS`.
fn is_japanese_sentence_end(symbol: &str) -> bool {
    let mut chars = symbol.chars();
    let token = match (chars.next(), chars.next()) {
        (Some(ch), None) => piper_plus_g2p::token_map::pua_to_token(ch).unwrap_or(symbol),
        _ => symbol,
    };
    matches!(token, "$" | "?" | "?!" | "?." | "?~")
}

/// Phoneme ids of an openjtalk model, the layout of the Python runtime's
/// `PiperVoice.phonemes_to_ids` (`_phonemes_to_ids_and_rows`) and of
/// `piper_train.preprocess` for openjtalk: `BOS, id..., EOS` with no PAD.
///
/// `tokens` are the Japanese G2P's (`"^"`, phonemes, sentence-final token);
/// a multi-character phoneme is looked up by its PUA codepoint. A leading
/// `"^"` is the BOS and is not added twice. A final `$` / `?` / question
/// marker that the map has is the EOS; otherwise `$` is added. A symbol the
/// map lacks is dropped (and listed once in the third value, the final
/// marker excepted, since `$` takes its place). A phoneme with several ids
/// gives its prosody row to each; the BOS and an added `$` get `[0, 0, 0]`.
fn openjtalk_ids(
    tokens: &[String],
    prosody: &[Option<ProsodyInfo>],
    id_map: &PhonemeIdMap,
) -> (Vec<i64>, Vec<[i32; 3]>, Vec<String>) {
    const NO_PROSODY: [i32; 3] = [0, 0, 0];
    let symbol = |token: &String| {
        piper_plus_g2p::token_map::token_to_pua(token).map_or_else(|| token.clone(), String::from)
    };
    let mut body: Vec<(String, [i32; 3])> = tokens
        .iter()
        .enumerate()
        .map(|(i, token)| {
            let row = prosody
                .get(i)
                .copied()
                .flatten()
                .map_or(NO_PROSODY, |p| [p.a1, p.a2, p.a3]);
            (symbol(token), row)
        })
        .collect();
    if body.first().is_some_and(|(s, _)| s == "^") {
        body.remove(0);
    }
    // A trailing sentence-end symbol the map lacks is replaced by "$".
    let ends_with_eos = body
        .last()
        .is_some_and(|(s, _)| is_japanese_sentence_end(s) && id_map.contains_key(s));
    if !ends_with_eos
        && body
            .last()
            .is_some_and(|(s, _)| is_japanese_sentence_end(s))
    {
        body.pop();
    }

    let mut ids: Vec<i64> = Vec::with_capacity(body.len() + 2);
    let mut rows: Vec<[i32; 3]> = Vec::with_capacity(body.len() + 2);
    let mut dropped: Vec<String> = Vec::new();
    let mut push = |ids_of: &[i64], row: [i32; 3]| {
        ids.extend_from_slice(ids_of);
        rows.extend(std::iter::repeat_n(row, ids_of.len()));
    };
    if let Some(bos) = id_map.get("^") {
        push(bos, NO_PROSODY);
    }
    for (s, row) in &body {
        match id_map.get(s) {
            Some(id) => push(id, *row),
            None => {
                if !dropped.contains(s) {
                    dropped.push(s.clone());
                }
            }
        }
    }
    if !ends_with_eos && let Some(eos) = id_map.get("$") {
        push(eos, NO_PROSODY);
    }
    (ids, rows, dropped)
}

impl WasmPhonemizer {
    /// `Err(message)` when `code` (a Portuguese dialect code counts as `pt`)
    /// is not in the model's `language_id_map` (Issue #1019 / #1399).
    ///
    /// Without a `language_id_map`, a code no G2P of this runtime reads
    /// (`xx`) is `piper-plus: language_id: unknown-language-code (...)`
    /// (`docs/spec/cli-flag-contract.toml` `[language_resolution]`
    /// no_map_unknown_text_code), for an openjtalk model too, and any other
    /// code goes on, as piper-core's `PiperVoice` and the Python runtime
    /// take it (#1442, `tests/fixtures/config/config_interpretation_cases.json`
    /// `default_languages`): a multilingual config reads its Latin-script
    /// text with the code's rules (`sv` among them), a bilingual one keeps
    /// ja / en and reads it as English (`sv`, `es`, `pt-PT` included); an
    /// openjtalk model reads every text as Japanese (`no_map_openjtalk`).
    fn check_language(&self, code: &str) -> Result<(), String> {
        if !self.has_language_map {
            return piper_plus::config::check_g2p_language_code(code).map_err(|e| e.to_string());
        }
        if matches!(self.backend, Backend::OpenJTalk(_)) {
            return Ok(());
        }
        let key = piper_plus_g2p::language_code::language_id_key(code);
        if self.languages.iter().any(|l| l == key) {
            return Ok(());
        }
        let mut available = self.languages.clone();
        available.sort();
        Err(format!(
            "Language '{code}' is not available in this model. Available: {}",
            available.join(", ")
        ))
    }
}

// ===========================================================================
// Test helpers (shared by native + WASM test modules)
// ===========================================================================

/// Minimal JA+EN config for basic tests.
#[cfg(test)]
fn make_test_config() -> String {
    serde_json::json!({
        "audio": {"sample_rate": 22050},
        "num_speakers": 1,
        "num_languages": 2,
        "phoneme_type": "multilingual",
        "phoneme_id_map": {
            "^": [1],
            "_": [0],
            "$": [2],
            "a": [15],
            "k": [30],
            "o": [40],
            "N": [22],
            "\u{E000}": [45],
            "\u{E001}": [46]
        },
        "language_id_map": {
            "ja": 0,
            "en": 1
        }
    })
    .to_string()
}

/// Full 8-language config with broad character-level phoneme_id_map covering
/// Latin, CJK, Hangul, diacritics, and special tokens used by the various
/// language phonemizers and passthrough tokenization.
#[cfg(test)]
fn make_multilingual_config() -> String {
    let mut id_map = serde_json::Map::new();
    // Special tokens
    id_map.insert("^".into(), serde_json::json!([1]));
    id_map.insert("_".into(), serde_json::json!([0]));
    id_map.insert("$".into(), serde_json::json!([2]));
    // PUA tokens used by JA phonemizer
    id_map.insert("\u{E000}".into(), serde_json::json!([45]));
    id_map.insert("\u{E001}".into(), serde_json::json!([46]));

    // Latin letters (a-z) for EN/ES/FR/PT/SV passthrough and phonemizer output
    for (i, c) in ('a'..='z').enumerate() {
        id_map.insert(c.to_string(), serde_json::json!([100 + i as i64]));
    }
    // Uppercase Latin (A-Z) for passthrough
    for (i, c) in ('A'..='Z').enumerate() {
        id_map.insert(c.to_string(), serde_json::json!([130 + i as i64]));
    }
    // Common punctuation and whitespace
    for (i, c) in [' ', '.', ',', '!', '?', '-', '\'', '"', ':', ';', '(', ')']
        .iter()
        .enumerate()
    {
        id_map.insert(c.to_string(), serde_json::json!([200 + i as i64]));
    }
    // Digits 0-9
    for d in '0'..='9' {
        id_map.insert(
            d.to_string(),
            serde_json::json!([160 + (d as i64 - '0' as i64)]),
        );
    }
    // Common JA phoneme tokens (output of JapanesePhonemizer)
    for (i, tok) in ["k", "o", "N", "n", "i", "ch", "w", "a", "h"]
        .iter()
        .enumerate()
    {
        id_map
            .entry(tok.to_string())
            .or_insert(serde_json::json!([30 + i as i64]));
    }
    // Korean Hangul sample codepoints (KoreanPhonemizer output / passthrough)
    for (i, cp) in ['\u{AC00}', '\u{B098}', '\u{B2E4}', '\u{D55C}', '\u{AE00}']
        .iter()
        .enumerate()
    {
        id_map.insert(cp.to_string(), serde_json::json!([300 + i as i64]));
    }
    // Japanese Hiragana / Katakana / Kanji used in tests (passthrough)
    for (i, cp) in [
        '\u{4ECA}', '\u{65E5}', '\u{306F}', '\u{3067}', '\u{3059}', // 今日はです
        '\u{3053}', '\u{3093}', '\u{306B}', '\u{3061}', // こんにち
        '\u{6771}', '\u{4EAC}', '\u{30BF}', '\u{30EF}', '\u{30FC}', // 東京タワー
    ]
    .iter()
    .enumerate()
    {
        id_map.insert(cp.to_string(), serde_json::json!([250 + i as i64]));
    }
    // Chinese character samples (passthrough)
    for (i, cp) in ['\u{4F60}', '\u{597D}', '\u{5417}'].iter().enumerate() {
        id_map.insert(cp.to_string(), serde_json::json!([350 + i as i64]));
    }
    // Spanish-specific diacritics
    for (i, c) in [
        '\u{00E1}', '\u{00E9}', '\u{00ED}', '\u{00F3}', '\u{00FA}', '\u{00F1}', '\u{00BF}',
        '\u{00A1}',
    ]
    .iter()
    .enumerate()
    {
        id_map.insert(c.to_string(), serde_json::json!([400 + i as i64]));
    }
    // French-specific diacritics
    for (i, c) in [
        '\u{00E0}', '\u{00E8}', '\u{00EA}', '\u{00EB}', '\u{00E7}', '\u{00F9}', '\u{00FB}',
        '\u{00F4}', '\u{00EE}', '\u{00EF}',
    ]
    .iter()
    .enumerate()
    {
        id_map
            .entry(c.to_string())
            .or_insert(serde_json::json!([420 + i as i64]));
    }
    // Portuguese-specific diacritics
    for (i, c) in ['\u{00E3}', '\u{00F5}', '\u{00E2}'].iter().enumerate() {
        id_map
            .entry(c.to_string())
            .or_insert(serde_json::json!([440 + i as i64]));
    }
    // Swedish-specific characters
    for (i, c) in ['\u{00E5}', '\u{00E4}', '\u{00F6}'].iter().enumerate() {
        id_map
            .entry(c.to_string())
            .or_insert(serde_json::json!([460 + i as i64]));
    }

    serde_json::json!({
        "audio": {"sample_rate": 22050},
        "num_speakers": 1,
        "num_languages": 8,
        "phoneme_type": "multilingual",
        "phoneme_id_map": id_map,
        "language_id_map": {
            "ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5, "sv": 6, "ko": 7
        }
    })
    .to_string()
}

/// The 8-language test config plus an ID for every symbol of `golden`
/// (Python's phonemes, space-joined, with PUA spelled out), so that none is
/// skipped by the encoder.
#[cfg(test)]
#[allow(dead_code)]
fn config_with_golden_symbols(golden: &[String]) -> String {
    use piper_plus_g2p::token_map::token_to_pua;

    let mut config: serde_json::Value = serde_json::from_str(&make_multilingual_config()).unwrap();
    let id_map = config["phoneme_id_map"].as_object_mut().unwrap();
    for (i, token) in golden.iter().enumerate() {
        let symbols = token_to_pua(token).map_or_else(|| token.clone(), String::from);
        for (j, ch) in symbols.chars().enumerate() {
            id_map
                .entry(ch.to_string())
                .or_insert(serde_json::json!([600 + 10 * i as i64 + j as i64]));
        }
    }
    config.to_string()
}

/// Split a golden phoneme string: tokens are joined with one space, so the
/// word boundary token " " shows as three spaces.
#[cfg(test)]
#[allow(dead_code)]
fn golden_tokens(s: &str) -> Vec<String> {
    s.replace("   ", " _ ")
        .split(' ')
        .map(|t| if t == "_" { " " } else { t }.to_string())
        .collect()
}

/// The phoneme IDs `p` should return for `golden` (BOS/PAD/EOS included).
#[cfg(test)]
#[allow(dead_code)]
fn golden_ids(p: &WasmPhonemizer, golden: &[String]) -> Vec<i32> {
    let (ids, _) = p
        .encoder
        .encode_with_prosody_and_eos(golden, &vec![None; golden.len()], Some("$"))
        .unwrap();
    ids.iter().map(|&id| id as i32).collect()
}

/// `(word, br, eu)` of `tests/fixtures/g2p/pt_dialect_parity.json`, with the
/// fixture's IPA `tʃ` / `dʒ` written as the PUA codepoint the G2P emits.
/// Embedded so the wasm32 tests (Node, no file system) read it too.
#[cfg(test)]
#[allow(dead_code)]
fn pt_dialect_examples() -> Vec<(String, Vec<String>, Vec<String>)> {
    use piper_plus_g2p::token_map::token_to_pua;

    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/g2p/pt_dialect_parity.json"
    ))
    .unwrap();
    let tokens = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let t = t.as_str().unwrap();
                if t.chars().count() == 1 {
                    t.to_string()
                } else {
                    token_to_pua(t)
                        .unwrap_or_else(|| panic!("{t:?} has no PUA mapping"))
                        .to_string()
                }
            })
            .collect()
    };
    let mut out = Vec::new();
    for case in fixture["test_cases"].as_array().unwrap() {
        for example in case["examples"].as_array().unwrap() {
            out.push((
                example["word"].as_str().unwrap().to_string(),
                tokens(&example["br"]),
                tokens(&example["eu"]),
            ));
        }
    }
    assert!(!out.is_empty(), "fixture has no examples");
    out
}

/// A model with `es` / `fr` / `pt` whose `phoneme_id_map` holds every
/// fixture token (pad / BOS / EOS 0 / 1 / 2, the tokens 10 and up).
#[cfg(test)]
#[allow(dead_code)]
fn pt_dialect_config() -> String {
    let mut symbols = std::collections::BTreeSet::new();
    for (_, br, eu) in pt_dialect_examples() {
        symbols.extend(br);
        symbols.extend(eu);
    }
    let mut id_map = serde_json::Map::new();
    id_map.insert("_".into(), serde_json::json!([0]));
    id_map.insert("^".into(), serde_json::json!([1]));
    id_map.insert("$".into(), serde_json::json!([2]));
    for (i, s) in symbols.iter().enumerate() {
        id_map.insert(s.clone(), serde_json::json!([10 + i as i64]));
    }
    serde_json::json!({
        "audio": {"sample_rate": 22050},
        "num_speakers": 1,
        "num_languages": 3,
        "phoneme_type": "multilingual",
        "phoneme_id_map": id_map,
        "language_id_map": {"es": 0, "fr": 1, "pt": 2}
    })
    .to_string()
}

/// For each code of `[language_codes]`, the words whose phoneme IDs from
/// `phonemize(word, code)` differ from the fixture's dialect.
#[cfg(test)]
#[allow(dead_code)]
fn pt_dialect_failures() -> Vec<String> {
    let config = pt_dialect_config();
    let p = WasmPhonemizer::new(&config).unwrap();
    let id_map: serde_json::Value =
        serde_json::from_str::<serde_json::Value>(&config).unwrap()["phoneme_id_map"].clone();
    let mut failures = Vec::new();
    for code in piper_plus_g2p::language_code::PORTUGUESE_CODES {
        let european = matches!(code, "pt-PT" | "pt-pt");
        for (word, br, eu) in pt_dialect_examples() {
            let want: Vec<i32> = (if european { &eu } else { &br })
                .iter()
                .map(|t| id_map[t][0].as_i64().unwrap() as i32)
                .collect();
            let result = p.phonemize(&word, Some(code.to_string())).unwrap();
            let got: Vec<i32> = result
                .phoneme_ids()
                .into_iter()
                .filter(|id| *id > 2)
                .collect();
            if got != want {
                failures.push(format!("{code} {word}: got {got:?}, want {want:?}"));
            }
        }
    }
    failures
}

// ===========================================================================
// Native tests (run with `cargo test -p piper-plus-wasm`)
// ===========================================================================
// NOTE: Error-path tests that trigger `create_wasm_error()` /
// `js_sys::Error::new()` panic on non-wasm targets and therefore live in
// the `wasm_tests` module below (gated on `target_arch = "wasm32"`).

#[cfg(test)]
mod tests {
    use super::*;

    // -------------------------------------------------------------------
    // Constructor tests
    // -------------------------------------------------------------------

    #[test]
    fn test_constructor_valid_config() {
        let config = make_test_config();
        let result = WasmPhonemizer::new(&config);
        assert!(result.is_ok());
    }

    /// A config without language_id_map still loads
    /// (`docs/spec/onnx-io-signature.toml` [runtime_feed]
    /// config_gates_load = false, case lid-without-language-map): the
    /// phonemizer uses the languages the Python runtime and piper-core's
    /// `PiperVoice` use for such a config (`VoiceConfig::phonemizer_languages`).
    #[test]
    fn test_constructor_without_language_id_map() {
        let mut config: serde_json::Value =
            serde_json::from_str(&make_multilingual_config()).unwrap();
        let map = config.as_object_mut().unwrap();
        map.remove("language_id_map");
        map.remove("num_languages");
        map.insert("phoneme_type".into(), "multilingual".into());
        let phonemizer = WasmPhonemizer::new(&config.to_string())
            .unwrap_or_else(|_| panic!("a config without language_id_map must load"));
        let mut languages = phonemizer.get_supported_languages();
        languages.sort();
        assert_eq!(languages, ["en", "es", "fr", "ja", "pt", "zh"]);

        let mut empty: serde_json::Value = serde_json::from_str(&make_test_config()).unwrap();
        empty["language_id_map"] = serde_json::json!({});
        assert!(WasmPhonemizer::new(&empty.to_string()).is_ok());
    }

    /// `docs/spec/cli-flag-contract.toml` `[language_resolution]`
    /// config_counts: num_speakers (0, absent) and num_languages (0, absent,
    /// or disagreeing with language_id_map, as the producer's
    /// `max(id) + 1` does for a sparse map) never stop a config from
    /// loading. The languages are the map's codes.
    #[test]
    fn test_constructor_ignores_the_speaker_and_language_counts() {
        let base: serde_json::Value = serde_json::from_str(&make_multilingual_config()).unwrap();
        let patches = [
            serde_json::json!({"num_languages": 3, "language_id_map": {"ja": 0, "en": 1}}),
            serde_json::json!({"num_languages": 1, "language_id_map": {"ja": 0, "en": 1}}),
            serde_json::json!({"num_languages": 3, "language_id_map": {"ja": 0, "en": 2}}),
            serde_json::json!({"num_languages": 0, "language_id_map": {"ja": 0, "en": 1}}),
            serde_json::json!({"num_speakers": 0}),
        ];
        for patch in patches {
            let mut config = base.clone();
            for (key, value) in patch.as_object().unwrap() {
                config[key] = value.clone();
            }
            let phonemizer = WasmPhonemizer::new(&config.to_string())
                .unwrap_or_else(|_| panic!("{patch} must load"));
            assert!(!phonemizer.get_supported_languages().is_empty(), "{patch}");
        }
        let mut absent = base.clone();
        let map = absent.as_object_mut().unwrap();
        map.remove("num_speakers");
        map.remove("num_languages");
        assert!(WasmPhonemizer::new(&absent.to_string()).is_ok());
    }

    #[test]
    fn test_constructor_multilingual_config() {
        let config = make_multilingual_config();
        let result = WasmPhonemizer::new(&config);
        assert!(result.is_ok());
        let p = result.unwrap();
        assert_eq!(p.get_supported_languages().len(), 8);
    }

    // -------------------------------------------------------------------
    // Language detection tests
    // -------------------------------------------------------------------

    #[test]
    fn test_detect_language_ja() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("こんにちは"), "ja");
    }

    #[test]
    fn test_detect_language_en() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("Hello world"), "en");
    }

    #[test]
    fn test_detect_language_zh() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("你好世界"), "zh");
    }

    #[test]
    fn test_detect_language_ko() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("한국어 텍스트"), "ko");
    }

    #[test]
    fn test_detect_language_defaults_to_latin() {
        // Purely Latin text falls back to the default Latin language (EN).
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("abc"), "en");
    }

    // -------------------------------------------------------------------
    // Prosody alignment tests
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_result_prosody_alignment() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", None).unwrap();
        assert_eq!(result.prosody_features.len(), result.phoneme_ids.len() * 3,);
    }

    #[test]
    fn test_phonemize_prosody_divisible_by_three() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Hello", None).unwrap();
        assert_eq!(result.prosody_features.len() % 3, 0);
        assert_eq!(result.prosody_features.len(), result.phoneme_ids.len() * 3,);
    }

    // -------------------------------------------------------------------
    // Supported languages tests
    // -------------------------------------------------------------------

    #[test]
    fn test_get_supported_languages() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let langs = p.get_supported_languages();
        assert_eq!(langs.len(), 2);
        assert!(langs.contains(&"ja".to_string()));
        assert!(langs.contains(&"en".to_string()));
    }

    #[test]
    fn test_get_supported_languages_all_eight() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let langs = p.get_supported_languages();
        assert_eq!(langs.len(), 8);
        for code in &["ja", "en", "zh", "es", "fr", "pt", "sv", "ko"] {
            assert!(
                langs.contains(&code.to_string()),
                "missing language: {code}",
            );
        }
    }

    // -------------------------------------------------------------------
    // Language hint tests
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_with_language_hint() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", Some("ja".to_string()));
        assert!(result.is_ok());
    }

    // NOTE: test_phonemize_with_mismatched_hint is in the wasm_tests module
    // because a mismatched hint triggers `log::warn!` via wasm-logger which
    // calls into JS — panics on non-wasm targets.

    // -------------------------------------------------------------------
    // Per-language basic phonemization tests
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_japanese() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
        assert!(result.phoneme_ids.len() >= 3); // BOS + content + EOS minimum
    }

    #[test]
    fn test_phonemize_english() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Hello world", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
        assert!(result.phoneme_ids.len() >= 3);
    }

    #[test]
    fn test_phonemize_reports_dropped_symbols() {
        // make_test_config maps only a/k/o/N, so the passthrough letters of
        // "Hello" are dropped from the IDs and reported instead.
        let narrow = WasmPhonemizer::new(&make_test_config()).unwrap();
        let result = narrow.phonemize("Hello", None).unwrap();
        assert_eq!(result.dropped_symbols(), vec!["H", "e", "l"]);

        let full = WasmPhonemizer::new(&make_multilingual_config()).unwrap();
        let result = full.phonemize("Hello", None).unwrap();
        assert!(result.dropped_symbols().is_empty());
    }

    #[test]
    fn test_phonemize_chinese() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("你好", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    #[test]
    fn test_phonemize_korean() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("한글", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    #[test]
    fn test_phonemize_spanish() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Hola mundo", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    #[test]
    fn test_phonemize_french() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Bonjour le monde", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    #[test]
    fn test_phonemize_portuguese() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Bom dia", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    #[test]
    fn test_phonemize_swedish() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Hej världen", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    // -------------------------------------------------------------------
    // Mixed language text
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_mixed_ja_en() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちはWorld", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
        assert_eq!(result.prosody_features.len(), result.phoneme_ids.len() * 3,);
    }

    #[test]
    fn test_phonemize_mixed_ja_zh_en() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("Hello 你好 こんにちは", None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    // -------------------------------------------------------------------
    // Long input tests
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_long_input() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let sentence = "This is a test sentence for long input handling. ";
        let long_text: String = sentence.repeat(25); // ~1250 chars
        assert!(long_text.len() > 1000);
        let result = p.phonemize(&long_text, None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
        assert_eq!(result.prosody_features.len(), result.phoneme_ids.len() * 3,);
    }

    #[test]
    fn test_phonemize_long_japanese_input() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let sentence = "これはテストです。";
        let long_text: String = sentence.repeat(120); // ~1080 chars
        assert!(long_text.len() > 1000);
        let result = p.phonemize(&long_text, None).unwrap();
        assert!(!result.phoneme_ids.is_empty());
    }

    // -------------------------------------------------------------------
    // Multiple instances test
    // -------------------------------------------------------------------

    #[test]
    fn test_multiple_instances_independent() {
        let config_a = make_test_config();
        let config_b = make_multilingual_config();
        let p_a = WasmPhonemizer::new(&config_a).unwrap();
        let p_b = WasmPhonemizer::new(&config_b).unwrap();

        assert_eq!(p_a.get_supported_languages().len(), 2);
        assert_eq!(p_b.get_supported_languages().len(), 8);

        let result_a = p_a.phonemize("こんにちは", None).unwrap();
        let result_b = p_b.phonemize("こんにちは", None).unwrap();
        assert!(!result_a.phoneme_ids.is_empty());
        assert!(!result_b.phoneme_ids.is_empty());
    }

    // -------------------------------------------------------------------
    // PhonemizeResult accessor tests
    // -------------------------------------------------------------------

    #[test]
    fn test_phonemize_result_accessors() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", None).unwrap();
        assert_eq!(result.phoneme_count(), result.phoneme_ids().len());
        // Getters return cloned data — calling twice yields equal results
        let ids_1 = result.phoneme_ids();
        let ids_2 = result.phoneme_ids();
        assert_eq!(ids_1, ids_2);
    }

    // -------------------------------------------------------------------
    // API version test
    // -------------------------------------------------------------------

    #[test]
    fn test_get_api_version() {
        let version = get_api_version();
        assert!(!version.is_empty());
        assert!(
            version.contains('.'),
            "version string should be semver: {version}",
        );
    }

    // -------------------------------------------------------------------
    // Golden-file phoneme accuracy tests
    // -------------------------------------------------------------------
    // These tests pin the current phonemization output so that regressions
    // in G2P, token mapping, or post-processing are caught immediately.

    #[test]
    fn test_golden_japanese_konnichiwa() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p
            .phonemize("\u{3053}\u{3093}\u{306B}\u{3061}\u{306F}", None)
            .unwrap();
        let ids = result.phoneme_ids();
        assert!(
            ids.len() >= 3,
            "Expected at least BOS + phoneme + EOS, got {}",
            ids.len()
        );
        assert_eq!(ids[0], 1, "First ID should be BOS (^)");
        assert_eq!(ids[ids.len() - 1], 2, "Last ID should be EOS ($)");
        // Verify determinism: phonemizing the same input twice yields identical IDs
        let result2 = p
            .phonemize("\u{3053}\u{3093}\u{306B}\u{3061}\u{306F}", None)
            .unwrap();
        assert_eq!(
            ids,
            result2.phoneme_ids(),
            "Phonemization should be deterministic"
        );
    }

    #[test]
    fn test_golden_japanese_tokyo_tower() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p
            .phonemize("\u{6771}\u{4EAC}\u{30BF}\u{30EF}\u{30FC}", None)
            .unwrap();
        let ids = result.phoneme_ids();
        assert!(
            ids.len() >= 3,
            "Expected at least BOS + phoneme + EOS, got {}",
            ids.len()
        );
        assert_eq!(ids[0], 1, "First ID should be BOS (^)");
        assert_eq!(ids[ids.len() - 1], 2, "Last ID should be EOS ($)");
        // Tokyo Tower is longer than konnichiwa — verify it produces more tokens
        let konnichiwa = p
            .phonemize("\u{3053}\u{3093}\u{306B}\u{3061}\u{306F}", None)
            .unwrap();
        assert!(
            ids.len() >= konnichiwa.phoneme_ids().len(),
            "Tokyo Tower ({} tokens) should produce at least as many tokens as konnichiwa ({})",
            ids.len(),
            konnichiwa.phoneme_ids().len(),
        );
    }

    #[test]
    fn test_golden_english_hello() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("hello", None).unwrap();
        let ids = result.phoneme_ids();
        assert!(
            ids.len() >= 3,
            "Expected at least BOS + phoneme + EOS, got {}",
            ids.len()
        );
        assert_eq!(ids[0], 1, "First ID should be BOS (^)");
        assert_eq!(ids[ids.len() - 1], 2, "Last ID should be EOS ($)");
        // Determinism check
        let result2 = p.phonemize("hello", None).unwrap();
        assert_eq!(
            ids,
            result2.phoneme_ids(),
            "Phonemization should be deterministic"
        );
    }

    #[test]
    fn test_golden_mixed_ja_en() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        // "今日はgood dayです" — mixed JA + EN text
        let result = p
            .phonemize("\u{4ECA}\u{65E5}\u{306F}good day\u{3067}\u{3059}", None)
            .unwrap();
        let ids = result.phoneme_ids();
        assert!(
            ids.len() >= 3,
            "Expected at least BOS + phoneme + EOS, got {}",
            ids.len()
        );
        assert_eq!(ids[0], 1, "First ID should be BOS (^)");
        assert_eq!(ids[ids.len() - 1], 2, "Last ID should be EOS ($)");
        // Mixed text should produce more tokens than pure JA or pure EN alone
        let ja_only = p.phonemize("\u{4ECA}\u{65E5}\u{306F}", None).unwrap();
        let en_only = p.phonemize("good day", None).unwrap();
        assert!(
            ids.len() > ja_only.phoneme_ids().len(),
            "Mixed text ({} tokens) should be longer than JA-only ({})",
            ids.len(),
            ja_only.phoneme_ids().len(),
        );
        assert!(
            ids.len() > en_only.phoneme_ids().len(),
            "Mixed text ({} tokens) should be longer than EN-only ({})",
            ids.len(),
            en_only.phoneme_ids().len(),
        );
    }

    // NOTE: Empty-string and whitespace-only error tests live in the
    // `wasm_tests` module because the error path calls `js_sys::Error::new()`
    // which panics on non-wasm targets.

    #[test]
    fn test_golden_prosody_alignment_invariant() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        // Verify the prosody_features.len() == phoneme_ids.len() * 3 invariant
        // across multiple languages and inputs.
        let cases = vec![
            "\u{3053}\u{3093}\u{306B}\u{3061}\u{306F}", // Japanese
            "hello",                                    // English
            "\u{4ECA}\u{65E5}\u{306F}good day\u{3067}\u{3059}", // Mixed JA+EN
            "\u{6771}\u{4EAC}\u{30BF}\u{30EF}\u{30FC}", // Japanese (katakana)
            "Hola mundo",                               // Spanish
            "Bonjour",                                  // French
        ];
        for text in &cases {
            let result = p.phonemize(text, None).unwrap();
            assert_eq!(
                result.prosody_features().len(),
                result.phoneme_ids().len() * 3,
                "Prosody alignment violated for input '{}': prosody={} != ids*3={}",
                text,
                result.prosody_features().len(),
                result.phoneme_ids().len() * 3,
            );
        }
    }

    // -------------------------------------------------------------------
    // External dictionary tests (ja-external feature)
    // -------------------------------------------------------------------

    /// Source of this file, read at compile time for the cfg-contract test.
    const LIB_RS_SOURCE: &str = include_str!("lib.rs");

    /// `setJapaneseDictionary` must not exist on a build that already bundles
    /// the NAIST-JDIC dictionary.
    ///
    /// Cargo features are additive, so a downstream crate can select
    /// `--features "multilingual,ja-external"`. `create_phonemizer` prefers the
    /// bundled dictionary in that union, but a permissively gated setter would
    /// still be exported -- and calling it swaps the bundled Japanese
    /// phonemizer out via `replace_phonemizer`, silently changing Japanese
    /// output on a build that was supposed to be self-contained.
    ///
    /// This test is deliberately **feature-independent**: an absence contract
    /// ("must not exist in configuration X") cannot be expressed with
    /// `#[cfg]`, and no CI lane enables `ja` and `ja-external` together, so a
    /// feature-gated test would never run. Reading the source text means the
    /// contract is checked by the cheapest lane (`cargo test -p
    /// piper-plus-wasm`, no 19 MB dictionary download).
    #[test]
    fn test_ja_setter_is_gated_exclusively_against_bundled_ja() {
        // `concat!` keeps these needles from matching this test's own source.
        let anchor = concat!("pub fn set_japanese_", "dictionary(");
        let exclusive_gate = r#"all(not(feature = "ja"), feature = "ja-external")"#;
        let permissive_gate = r#"#[cfg(feature = "ja-external")]"#;

        let idx = LIB_RS_SOURCE
            .find(anchor)
            .expect("set_japanese_dictionary should exist in lib.rs");
        let window = &LIB_RS_SOURCE[idx.saturating_sub(400)..idx];

        assert!(
            window.contains(exclusive_gate),
            "set_japanese_dictionary must be gated with {exclusive_gate} so it \
             cannot coexist with the bundled `ja` dictionary"
        );
        assert!(
            !window.contains(permissive_gate),
            "set_japanese_dictionary is still gated with the permissive \
             {permissive_gate}; a `ja` + `ja-external` union would export a \
             setter that replaces the bundled Japanese phonemizer"
        );
    }

    #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
    #[test]
    fn test_ja_external_starts_with_passthrough() {
        // With ja-external (not ja), JA starts as PassthroughPhonemizer.
        // Phonemizing JA text should still work (character-level fallback).
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("あ", None).unwrap();
        assert!(
            !result.phoneme_ids.is_empty(),
            "passthrough should produce some IDs"
        );
    }

    #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
    #[test]
    fn test_set_japanese_dictionary_invalid_data() {
        // set_japanese_dictionary with invalid data should return Err.
        // Note: This test only works in native mode because create_wasm_error panics on non-wasm.
        // We test the underlying deserialization directly.
        use piper_plus_g2p::japanese::JapanesePhonemizer;
        let result = JapanesePhonemizer::new_from_serialized_dict(b"invalid bincode data");
        assert!(result.is_err(), "invalid dict data should fail");
    }

    // -------------------------------------------------------------------
    // English dictionary tests (en feature, Issue #847)
    // -------------------------------------------------------------------

    /// Digits in Chinese text go to the English segment. Once the CMU
    /// dictionary is set they are read as English numbers, as in Python
    /// (`tests/fixtures/g2p/phoneme_test_cases_golden.json`, zh "100"),
    /// instead of being passed through digit by digit.
    #[cfg(feature = "en")]
    #[test]
    fn test_zh_digits_are_read_as_english_numbers_after_set_english_dictionary() {
        let golden = golden_tokens("w ˈ ʌ n   h ˈ ʌ n d ɹ ə d");
        let mut p = WasmPhonemizer::new(&config_with_golden_symbols(&golden)).unwrap();

        let passthrough = p.phonemize("100", Some("zh".to_string())).unwrap();
        assert_ne!(passthrough.phoneme_ids, golden_ids(&p, &golden));

        p.set_english_dictionary(include_bytes!(
            "../../piper-plus-g2p/data/cmudict_data.json"
        ))
        .unwrap();
        let actual = p.phonemize("100", Some("zh".to_string())).unwrap();
        assert_eq!(actual.phoneme_ids, golden_ids(&p, &golden));
    }

    // -------------------------------------------------------------------
    // Training layout (Issue #1069)
    // -------------------------------------------------------------------

    /// `phonemize` writes, for the Japanese and Chinese texts of
    /// `tests/fixtures/g2p/encode_training_layout.json`, the IDs the training
    /// side writes (`_post_process_ids`, checked by
    /// `src/python/tests/test_encode_training_layout_fixture.py`), with the
    /// real 6-language phoneme_id_map. The browser package sends ja and zh to
    /// this phonemizer.
    #[cfg(any(feature = "ja", feature = "zh"))]
    fn assert_training_layout(language: &str, setup: impl Fn(&mut WasmPhonemizer)) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let read = |relative: &str| std::fs::read_to_string(root.join(relative)).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&read("tests/fixtures/g2p/encode_training_layout.json")).unwrap();
        let mut p = WasmPhonemizer::new(&read(doc["phoneme_id_map"].as_str().unwrap())).unwrap();
        setup(&mut p);

        let mut compared = 0;
        for case in doc["cases"].as_array().unwrap() {
            let Some(text) = case["text"].as_str() else {
                continue;
            };
            if case["language"] != language {
                continue;
            }
            let expected: Vec<i32> = serde_json::from_value(case["expected_ids"].clone()).unwrap();
            let actual = p.phonemize(text, Some(language.to_string())).unwrap();
            assert_eq!(actual.phoneme_ids, expected, "{language} {text:?}");
            assert_eq!(actual.prosody_features.len(), expected.len() * 3);
            compared += 1;
        }
        assert!(compared > 0, "no {language} case in the fixture");
    }

    #[cfg(feature = "ja")]
    #[test]
    fn test_japanese_ids_follow_the_training_layout() {
        assert_training_layout("ja", |_| {});
    }

    #[cfg(feature = "zh")]
    #[test]
    fn test_chinese_ids_follow_the_training_layout() {
        assert_training_layout("zh", |p| {
            p.set_chinese_dictionary(
                include_bytes!("../../piper-plus-g2p/data/pinyin_single.json"),
                include_bytes!("../../piper-plus-g2p/data/pinyin_phrases.json"),
            )
            .unwrap();
        });
    }

    // -------------------------------------------------------------------
    // phoneme_type "openjtalk" (#1082): the Japanese phonemizer alone, in
    // the layout of Python's PiperVoice.phonemes_to_ids for openjtalk
    // -------------------------------------------------------------------

    fn repo_json(relative: &str) -> serde_json::Value {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        serde_json::from_str(&std::fs::read_to_string(root.join(relative)).unwrap()).unwrap()
    }

    /// config.json of a single-language openjtalk model. It has no
    /// language_id_map: piper_train.preprocess writes none for openjtalk.
    fn openjtalk_config(phoneme_id_map: serde_json::Value) -> String {
        serde_json::json!({
            "audio": {"sample_rate": 22050},
            "num_speakers": 1,
            "num_languages": 1,
            "phoneme_type": "openjtalk",
            "phoneme_id_map": phoneme_id_map,
        })
        .to_string()
    }

    /// The cross-runtime fixture names openjtalk as its own phonemizer kind
    /// (tests/fixtures/config/config_interpretation_cases.json).
    #[test]
    fn test_fixture_openjtalk_is_its_own_phonemizer_kind() {
        let fixture = repo_json("tests/fixtures/config/config_interpretation_cases.json");
        let cases = fixture["phoneme_type"]["cases"].as_array().unwrap();
        let openjtalk = cases.iter().find(|c| c["name"] == "openjtalk").unwrap();
        assert_eq!(openjtalk["expected_kind"], "openjtalk");
        for name in ["omitted", "multilingual", "bilingual"] {
            let case = cases.iter().find(|c| c["name"] == name).unwrap();
            assert_eq!(case["expected_kind"], "multilingual", "{name}");
        }
    }

    /// The accepted `phoneme_type` cases of the fixture load, each with the
    /// phonemizer its `expected_kind` names. (The rejected ones fail with
    /// `unsupported-phoneme-type`; `js_sys::Error` needs a wasm32 target, so
    /// `wasm_tests` checks those.)
    #[test]
    fn test_fixture_accepted_phoneme_types_pick_their_phonemizer() {
        let fixture = repo_json("tests/fixtures/config/config_interpretation_cases.json");
        let cases = fixture["phoneme_type"]["cases"].as_array().unwrap();
        let mut checked = 0;
        for case in cases.iter().filter(|c| c.get("expected_kind").is_some()) {
            let mut config: serde_json::Value =
                serde_json::from_str(&make_multilingual_config()).unwrap();
            match case["present"].as_bool().unwrap() {
                true => config["phoneme_type"] = case["value"].clone(),
                false => {
                    config.as_object_mut().unwrap().remove("phoneme_type");
                }
            }
            // `config` (optional): other keys written next to phoneme_type.
            if let Some(extra) = case.get("config").and_then(|v| v.as_object()) {
                for (key, value) in extra {
                    config[key] = value.clone();
                }
            }
            let p = WasmPhonemizer::new(&config.to_string()).unwrap();
            let kind = match p.backend {
                Backend::Multilingual(_) => "multilingual",
                Backend::OpenJTalk(_) => "openjtalk",
            };
            let name = &case["name"];
            assert_eq!(kind, case["expected_kind"], "{name}");

            // What the synthesis path gets: the ids of phonemize(). The
            // multilingual layout puts a PAD (0) after the BOS; the openjtalk
            // one never does, whatever the language count, and reads the
            // whole text as Japanese (the hint is not used).
            let ids = p.phonemize("ab", None).unwrap().phoneme_ids;
            assert_eq!(ids.first(), Some(&1), "{name}: BOS in {ids:?}");
            assert_eq!(ids.last(), Some(&2), "{name}: EOS in {ids:?}");
            if kind == "openjtalk" {
                assert!(!ids.contains(&0), "{name}: PAD in {ids:?}");
                assert_eq!(p.get_supported_languages(), vec!["ja".to_string()]);
                assert_eq!(p.detect_language("hello"), "ja", "{name}");
                for hint in ["en", "ja", "es"] {
                    let hinted = p.phonemize("ab", Some(hint.to_string())).unwrap();
                    assert_eq!(hinted.phoneme_ids, ids, "{name}: hint {hint}");
                }
            } else {
                assert_eq!(ids.get(1), Some(&0), "{name}: no PAD in {ids:?}");
            }
            checked += 1;
        }
        assert_eq!(checked, 5);
    }

    /// The phonemizer does not use the speaker_embedding width, so every
    /// `speaker_embedding_dim` of the fixture's configs (a fraction, a
    /// string and a boolean included) loads: the browser package checks the
    /// value against the model graph itself (`resolveSpeakerEmbeddingDim`),
    /// and a model without a speaker_embedding input needs no width.
    #[test]
    fn test_fixture_speaker_embedding_dim_values_do_not_fail_the_phonemizer() {
        let fixture = repo_json("tests/fixtures/config/config_interpretation_cases.json");
        for case in fixture["speaker_embedding_dim"]["cases"]
            .as_array()
            .unwrap()
        {
            let mut config: serde_json::Value = serde_json::from_str(&make_test_config()).unwrap();
            if !case["config_dim"].is_null() {
                config["speaker_embedding_dim"] = case["config_dim"].clone();
            }
            assert!(
                WasmPhonemizer::new(&config.to_string()).is_ok(),
                "{}",
                case["name"]
            );
        }
    }

    // -------------------------------------------------------------------
    // Language codes (Issue #1399 / #1019)
    // -------------------------------------------------------------------

    #[cfg(feature = "pt")]
    #[test]
    fn test_every_portuguese_code_reads_its_dialect_from_the_fixture() {
        let failures = pt_dialect_failures();
        assert!(failures.is_empty(), "drift:\n{}", failures.join("\n"));
    }

    #[test]
    fn test_check_language_takes_the_model_codes_and_portuguese_dialects() {
        let p = WasmPhonemizer::new(&pt_dialect_config()).unwrap();
        for code in ["es", "fr", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"] {
            assert_eq!(p.check_language(code), Ok(()), "{code}");
        }
        for code in ["ja", "ko", "PT-pt", "pt_PT"] {
            let message = p.check_language(code).unwrap_err();
            assert_eq!(
                message,
                format!("Language '{code}' is not available in this model. Available: es, fr, pt")
            );
        }
    }

    /// An openjtalk config loads without a language_id_map, and every text
    /// goes to the Japanese phonemizer whatever its script or language hint
    /// (Python's PiperVoice uses phonemize_japanese alone for openjtalk).
    #[test]
    fn test_openjtalk_config_reads_every_text_as_japanese() {
        let config = openjtalk_config(serde_json::json!({
            "^": [1], "_": [0], "$": [2], "?": [3], "a": [4], "b": [5]
        }));
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.get_supported_languages(), vec!["ja".to_string()]);
        for text in [
            "ab",
            "hello",
            "\u{4F60}\u{597D}",
            "\u{C548}\u{B155}",
            "hola",
        ] {
            assert_eq!(p.detect_language(text), "ja", "{text:?}");
        }
        for text in ["ab", "hello world", "\u{4F60}\u{597D}ab"] {
            let plain = p.phonemize(text, None).unwrap();
            for hint in ["ja", "en", "zh", "es", "ko"] {
                let hinted = p.phonemize(text, Some(hint.to_string())).unwrap();
                assert_eq!(
                    hinted.phoneme_ids, plain.phoneme_ids,
                    "{text:?} hint {hint}"
                );
            }
        }
    }

    /// Without the bundled dictionary the Japanese phonemizer is the
    /// character passthrough, so the ids show the openjtalk layout directly:
    /// BOS, id..., EOS with no PAD (Python `_phonemes_to_ids_and_rows`),
    /// where the multilingual layout puts a PAD after every id.
    #[cfg(not(feature = "ja"))]
    #[test]
    fn test_openjtalk_layout_has_no_pad() {
        let id_map = serde_json::json!({"^": [1], "_": [0], "$": [2], "a": [4], "b": [5]});
        let openjtalk = WasmPhonemizer::new(&openjtalk_config(id_map.clone())).unwrap();
        assert_eq!(
            openjtalk.phonemize("ab", None).unwrap().phoneme_ids,
            vec![1, 4, 5, 2]
        );
        assert_eq!(
            openjtalk
                .phonemize("ab", Some("en".to_string()))
                .unwrap()
                .phoneme_ids,
            vec![1, 4, 5, 2]
        );

        let mut multilingual: serde_json::Value =
            serde_json::from_str(&openjtalk_config(id_map)).unwrap();
        multilingual["phoneme_type"] = serde_json::json!("multilingual");
        multilingual["language_id_map"] = serde_json::json!({"ja": 0});
        let multilingual = WasmPhonemizer::new(&multilingual.to_string()).unwrap();
        assert_eq!(
            multilingual
                .phonemize("ab", Some("ja".to_string()))
                .unwrap()
                .phoneme_ids,
            vec![1, 0, 4, 0, 5, 0, 2]
        );
    }

    /// The openjtalk layout of the Python runtime's phonemes, ids and
    /// prosody (tests/fixtures/g2p/ja_openjtalk_runtime_ids.json, made by
    /// scripts/regenerate_ja_openjtalk_runtime_ids.py from
    /// PiperVoice.phonemize / phonemes_to_ids): "^" and the sentence-final
    /// marker are the BOS and EOS, with no PAD.
    #[test]
    fn test_openjtalk_layout_matches_the_python_runtime() {
        let fixture = repo_json("tests/fixtures/g2p/ja_openjtalk_runtime_ids.json");
        let golden = repo_json("tests/fixtures/preprocess/legacy_paths_golden.json");
        let id_map: PhonemeIdMap =
            serde_json::from_value(golden["cases"]["ja"]["config"]["phoneme_id_map"].clone())
                .unwrap();
        let mut compared = 0;
        for case in fixture["cases"].as_array().unwrap() {
            for sentence in case["sentences"].as_array().unwrap() {
                let tokens: Vec<String> =
                    serde_json::from_value(sentence["phonemes"].clone()).unwrap();
                let expected_ids: Vec<i64> =
                    serde_json::from_value(sentence["phoneme_ids"].clone()).unwrap();
                let expected_prosody: Vec<[i32; 3]> =
                    serde_json::from_value(sentence["prosody"].clone()).unwrap();
                // Every phoneme of this map has one id, so the prosody row of
                // a phoneme is the row of its id.
                assert_eq!(tokens.len(), expected_ids.len(), "{}", sentence["text"]);
                let prosody: Vec<Option<ProsodyInfo>> = expected_prosody
                    .iter()
                    .map(|r| {
                        Some(ProsodyInfo {
                            a1: r[0],
                            a2: r[1],
                            a3: r[2],
                        })
                    })
                    .collect();
                let (ids, rows, dropped) = openjtalk_ids(&tokens, &prosody, &id_map);
                assert_eq!(ids, expected_ids, "{}", sentence["text"]);
                let mut want_rows = expected_prosody.clone();
                // The BOS row is [0, 0, 0] whatever the G2P gave "^".
                want_rows[0] = [0, 0, 0];
                assert_eq!(rows, want_rows, "{}", sentence["text"]);
                assert!(dropped.is_empty(), "{}: {dropped:?}", sentence["text"]);
                compared += 1;
            }
        }
        assert!(compared > 0);
    }

    /// The framing rules of Python's `_phonemes_to_ids_and_rows` for
    /// openjtalk: an EOS is added unless the phonemes end with a
    /// sentence-final marker the map has; a marker the map lacks is dropped
    /// and "$" ends the ids; a phoneme the map lacks is dropped.
    #[test]
    fn test_openjtalk_layout_framing_rules() {
        let id_map: PhonemeIdMap = serde_json::from_value(serde_json::json!({
            "^": [1], "_": [0], "$": [2], "?": [3], "a": [4], "k": [5, 6]
        }))
        .unwrap();
        let s = |v: &[&str]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        let none = |n: usize| vec![None; n];
        let ids = |tokens: Vec<String>| openjtalk_ids(&tokens, &none(tokens.len()), &id_map).0;
        // "^" ... "$" from the Japanese G2P: not framed a second time.
        assert_eq!(ids(s(&["^", "k", "a", "$"])), vec![1, 5, 6, 4, 2]);
        // A question ends with "?".
        assert_eq!(ids(s(&["^", "k", "a", "?"])), vec![1, 5, 6, 4, 3]);
        // "?!" (PUA) is not in this map: dropped, "$" is the EOS.
        assert_eq!(ids(s(&["^", "k", "a", "?!"])), vec![1, 5, 6, 4, 2]);
        // No BOS / EOS (the passthrough): both are added.
        assert_eq!(ids(s(&["a", "k"])), vec![1, 4, 5, 6, 2]);
        // An unknown phoneme is dropped and reported.
        let tokens = s(&["^", "a", "x", "a", "$"]);
        let (ids, rows, dropped) = openjtalk_ids(&tokens, &none(tokens.len()), &id_map);
        assert_eq!(ids, vec![1, 4, 4, 2]);
        assert_eq!(rows.len(), ids.len());
        assert_eq!(dropped, vec!["x".to_string()]);
    }

    /// End to end with the bundled dictionary: an openjtalk config gives
    /// the phoneme ids and prosody of the Python runtime
    /// (tests/fixtures/g2p/ja_openjtalk_runtime_ids.json) for each sentence,
    /// Latin letters included ("AIとロボット"), with a language hint that is
    /// not Japanese. The sentences below differ in the G2P itself: the Rust
    /// Japanese phonemizer (jpreprocess) places accents and reads numbers,
    /// pauses and fillers unlike pyopenjtalk-plus (the "rust" runtime of
    /// tests/fixtures/g2p/known_divergences.json), not in the layout, which
    /// `test_openjtalk_layout_matches_the_python_runtime` checks on them.
    #[cfg(feature = "ja")]
    #[test]
    fn test_openjtalk_ids_match_the_python_runtime() {
        const JA_G2P_DIVERGENCES: [&str; 9] = [
            "今日はいい天気ですね、散歩に行きましょう。",
            "そうなんですか…",
            "3度",
            "2026年12月18日、気温は-3度でした。",
            "ギットハブ",
            "ゴーゲンゴ入門",
            "apiキー",
            "こんにちは こんにちは",
            "数字は 1、 2、 3 です。",
        ];
        let fixture = repo_json("tests/fixtures/g2p/ja_openjtalk_runtime_ids.json");
        let golden = repo_json("tests/fixtures/preprocess/legacy_paths_golden.json");
        let config = openjtalk_config(golden["cases"]["ja"]["config"]["phoneme_id_map"].clone());
        let p = WasmPhonemizer::new(&config).unwrap();
        let mut mismatches = Vec::new();
        let mut compared = 0;
        for case in fixture["cases"].as_array().unwrap() {
            for sentence in case["sentences"].as_array().unwrap() {
                let text = sentence["text"].as_str().unwrap();
                if JA_G2P_DIVERGENCES.contains(&text) {
                    continue;
                }
                let expected_ids: Vec<i32> =
                    serde_json::from_value(sentence["phoneme_ids"].clone()).unwrap();
                let expected_prosody: Vec<[i32; 3]> =
                    serde_json::from_value(sentence["prosody"].clone()).unwrap();
                let result = p.phonemize(text, Some("en".to_string())).unwrap();
                let rows: Vec<[i32; 3]> = result
                    .prosody_features
                    .chunks(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                compared += 1;
                if result.phoneme_ids != expected_ids || rows != expected_prosody {
                    mismatches.push(format!(
                        "{text:?}\n  ids     {:?}\n  python  {expected_ids:?}\n  rows    {rows:?}\n  python  {expected_prosody:?}",
                        result.phoneme_ids
                    ));
                }
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
        assert!(compared >= 8, "compared {compared} sentences");
    }

    /// An empty language is no language: the text is auto-detected, with no
    /// UNSUPPORTED_LANGUAGE error (Issue #1399 rule 8).
    #[test]
    fn test_phonemize_reads_an_empty_language_as_auto_detection() {
        let p = WasmPhonemizer::new(&pt_dialect_config()).unwrap();
        for text in ["altitude", "olá mundo"] {
            let auto = p.phonemize(text, None).unwrap();
            let empty = p.phonemize(text, Some(String::new())).unwrap();
            assert_eq!(empty.phoneme_ids, auto.phoneme_ids, "{text}");
            assert_eq!(empty.prosody_features, auto.prosody_features, "{text}");
        }
    }

    /// `[language_resolution]` no_map_unknown_text_code: a model without a
    /// `language_id_map` (openjtalk, multilingual, `{}`) stops a code no G2P
    /// reads with the unknown-language-code line; a code a G2P reads goes on
    /// for openjtalk (read as Japanese).
    #[test]
    fn test_check_language_stops_unknown_codes_without_a_map() {
        let openjtalk = WasmPhonemizer::new(&openjtalk_config(serde_json::json!({
            "^": [1], "_": [0], "$": [2], "a": [4]
        })))
        .unwrap();
        let mut multilingual: serde_json::Value =
            serde_json::from_str(&make_multilingual_config()).unwrap();
        multilingual
            .as_object_mut()
            .unwrap()
            .remove("language_id_map");
        let mut empty = multilingual.clone();
        empty["language_id_map"] = serde_json::json!({});
        let map_less = WasmPhonemizer::new(&multilingual.to_string()).unwrap();
        let empty_map = WasmPhonemizer::new(&empty.to_string()).unwrap();
        for p in [&openjtalk, &map_less, &empty_map] {
            for code in ["xx", "de", "ja-en"] {
                let message = p.check_language(code).unwrap_err();
                assert!(
                    message.starts_with("piper-plus: language_id: unknown-language-code ("),
                    "{code}: {message}"
                );
            }
        }
        for code in ["ja", "en", "ko", "pt-PT"] {
            assert_eq!(openjtalk.check_language(code), Ok(()), "{code}");
        }
        assert_eq!(map_less.check_language("en"), Ok(()));
    }

    /// A combined code (`ja-en`, `es-pt-PT`) is not one language of the map
    /// (Issue #1399 rule 9).
    #[test]
    fn test_check_language_rejects_combined_codes() {
        let p = WasmPhonemizer::new(&pt_dialect_config()).unwrap();
        for code in ["es-fr", "es-pt-PT"] {
            assert!(p.check_language(code).is_err(), "{code}");
        }
    }

    #[test]
    fn test_supported_languages_are_the_model_codes() {
        let p = WasmPhonemizer::new(&pt_dialect_config()).unwrap();
        let mut langs = p.get_supported_languages();
        langs.sort();
        assert_eq!(langs, ["es", "fr", "pt"]);
    }
    /// Error of the #1442 tests below; they return it with `?` rather than
    /// unwrap (docs/spec/unwrap-density-budget.toml counts src/ tests too).
    type CaseResult<T> = Result<T, Box<dyn std::error::Error>>;

    fn field<'a>(
        value: &'a serde_json::Value,
        key: &str,
    ) -> CaseResult<&'a serde_json::Map<String, serde_json::Value>> {
        Ok(value[key]
            .as_object()
            .ok_or(format!("{key} is not an object"))?)
    }

    fn latin_phonemes(entry: &serde_json::Value) -> CaseResult<Vec<String>> {
        entry["phonemes"]
            .as_array()
            .ok_or("phonemes is not an array")?
            .iter()
            .map(|v| Ok(v.as_str().ok_or("phoneme is not a string")?.to_string()))
            .collect()
    }

    /// The config of `make_multilingual_config()` without its language set,
    /// edited by a `default_languages` case of
    /// `tests/fixtures/config/config_interpretation_cases.json` (#1442). The
    /// phonemes of `latin_texts` the map lacks get IDs from 300.
    fn default_languages_case_config(
        section: &serde_json::Value,
        case: &serde_json::Value,
    ) -> CaseResult<String> {
        let mut config: serde_json::Value = serde_json::from_str(&make_multilingual_config())?;
        let object = config.as_object_mut().ok_or("config is not an object")?;
        object.remove("language_id_map");
        object.remove("num_languages");
        object.remove("phoneme_type");
        let map = object["phoneme_id_map"]
            .as_object_mut()
            .ok_or("phoneme_id_map is not an object")?;
        let mut next = 300;
        for entry in field(section, "latin_texts")?.values() {
            for phoneme in latin_phonemes(entry)? {
                if !map.contains_key(&phoneme) {
                    map.insert(phoneme, serde_json::json!([next]));
                    next += 1;
                }
            }
        }
        for (key, value) in field(case, "config")? {
            config[key] = value.clone();
        }
        Ok(config.to_string())
    }

    fn default_languages_section() -> CaseResult<serde_json::Value> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let path = root.join("tests/fixtures/config/config_interpretation_cases.json");
        let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        Ok(fixture["default_languages"].clone())
    }

    fn cases_of(section: &serde_json::Value) -> CaseResult<&Vec<serde_json::Value>> {
        Ok(section["cases"].as_array().ok_or("cases is not an array")?)
    }

    /// A reading a `default_languages` case pins: `text` given `code` is
    /// (`same`) or is not the `phonemes` of a `latin_texts` entry.
    struct Reading {
        text: String,
        code: Option<String>,
        phonemes: Vec<String>,
        same: bool,
    }

    /// The fixture's rule: a case whose `latin_language` has a `latin_texts`
    /// entry reads that text, given the case's code, as its phonemes; a case
    /// whose code has an entry but whose `latin_language` differs does not.
    /// A case without a code does not read the Swedish word as Swedish.
    fn reading(
        section: &serde_json::Value,
        case: &serde_json::Value,
    ) -> CaseResult<Option<Reading>> {
        let texts = &section["latin_texts"];
        let code = case["language"].as_str();
        let latin = case["latin_language"].as_str();
        let (entry, same) = if let Some(entry) = latin.and_then(|l| texts.get(l)) {
            (entry, true)
        } else if let Some(entry) = code
            .filter(|c| Some(*c) != latin)
            .and_then(|c| texts.get(c))
        {
            (entry, false)
        } else if code.is_none() {
            (&section["swedish_text"], false)
        } else {
            return Ok(None);
        };
        Ok(Some(Reading {
            text: entry["text"].as_str().ok_or("text")?.to_string(),
            code: code.map(String::from),
            phonemes: latin_phonemes(entry)?,
            same,
        }))
    }

    /// The rule-based Latin G2Ps in place of the passthroughs of a build
    /// without the `es` / `fr` / `pt` / `sv` features (CI runs
    /// `--features ja-external`), so that the reading below runs there too:
    /// the language check and the routing are those of every build, the
    /// rules those of `--features multilingual(-external)`. piper-plus-g2p
    /// compiles them in every build (piper-core takes `all-languages`).
    /// `pt-PT` is registered only with the `pt` feature.
    fn with_rule_based_latin(p: &mut WasmPhonemizer, named: &[&str]) {
        let Backend::Multilingual(multilingual) = &mut p.backend else {
            return;
        };
        let registered: Vec<String> = multilingual
            .languages()
            .iter()
            .cloned()
            .chain(named.iter().map(|l| (*l).to_string()))
            .collect();
        let rule_based: Vec<(&str, Box<dyn Phonemizer>)> = vec![
            #[cfg(not(feature = "es"))]
            (
                "es",
                Box::new(piper_plus_g2p::spanish::SpanishPhonemizer::new()),
            ),
            #[cfg(not(feature = "fr"))]
            (
                "fr",
                Box::new(piper_plus_g2p::french::FrenchPhonemizer::new()),
            ),
            #[cfg(not(feature = "pt"))]
            (
                "pt",
                Box::new(piper_plus_g2p::portuguese::PortuguesePhonemizer::new()),
            ),
            #[cfg(not(feature = "sv"))]
            (
                "sv",
                Box::new(piper_plus_g2p::swedish::SwedishPhonemizer::new()),
            ),
        ];
        for (lang, phonemizer) in rule_based {
            if registered.iter().any(|l| l == lang) {
                multilingual.replace_phonemizer(lang, phonemizer);
            }
        }
    }

    /// A config without `language_id_map` takes every code of the fixture's
    /// cases (#1442), as piper-core's `PiperVoice` and the Python runtime
    /// take it: `sv` on a multilingual config, and `sv` / `es` / `pt-PT` on a
    /// bilingual one, which reads them over ja / en.
    #[test]
    fn test_check_language_takes_every_code_without_a_map() -> CaseResult<()> {
        let section = default_languages_section()?;
        let mut checked = 0;
        let mut stopped = Vec::new();
        for case in cases_of(&section)? {
            let name = case["name"].as_str().unwrap_or_default();
            let Some(code) = case["language"].as_str() else {
                continue;
            };
            let p = WasmPhonemizer::new(&default_languages_case_config(&section, case)?)
                .map_err(|e| format!("{name}: {e:?}"))?;
            if let Err(message) = p.check_language(code) {
                stopped.push(format!("{name}: {message}"));
            }
            checked += 1;
        }
        assert!(stopped.is_empty(), "stopped:\n{}", stopped.join("\n"));
        assert_eq!(checked, 16, "the fixture's cases with a code");
        Ok(())
    }

    /// `phonemize(text, code)` on a config without `language_id_map` reads
    /// each case by the fixture's `latin_texts` rule (#1442): a multilingual
    /// config reads Latin-script text with the code's rules (`sv`, `es`,
    /// `fr`, `pt` / `pt-BR`, `pt-PT`), a bilingual one reads it as English
    /// whatever the code, without stopping.
    #[test]
    fn test_phonemize_reads_latin_text_without_a_map_by_the_fixture() -> CaseResult<()> {
        let section = default_languages_section()?;
        let (mut same, mut different) = (0, 0);
        for case in cases_of(&section)? {
            let name = case["name"].as_str().unwrap_or_default();
            let Some(reading) = reading(&section, case)? else {
                continue;
            };
            let code = reading.code.clone();
            let european = code
                .as_deref()
                .is_some_and(|c| c.eq_ignore_ascii_case("pt-pt"));
            if reading.same && european && !cfg!(feature = "pt") {
                continue;
            }
            let config_json = default_languages_case_config(&section, case)?;
            let config: serde_json::Value = serde_json::from_str(&config_json)?;
            let id_map = field(&config, "phoneme_id_map")?;
            let want: Vec<i32> = reading
                .phonemes
                .iter()
                .filter_map(|p| id_map[p][0].as_i64())
                .map(|id| id as i32)
                .collect();
            assert_eq!(want.len(), reading.phonemes.len(), "{name}: ids");
            let mut p = WasmPhonemizer::new(&config_json).map_err(|e| format!("{name}: {e:?}"))?;
            let named = VoiceConfig::from_json_str(&config_json)?.code_only_languages();
            with_rule_based_latin(&mut p, named);
            // The error phonemize() builds is a JS object, which a native
            // test cannot make: the check it runs first names the case.
            if let Some(code) = code.as_deref() {
                p.check_language(code).map_err(|e| format!("{name}: {e}"))?;
            }
            let result = p
                .phonemize(&reading.text, code.clone())
                .map_err(|e| format!("{name}: phonemize: {e:?}"))?;
            let read: Vec<i32> = result
                .phoneme_ids
                .into_iter()
                .filter(|id| *id > 2)
                .collect();
            let text = &reading.text;
            if reading.same {
                same += 1;
                assert_eq!(read, want, "{name}: {text:?} with {code:?}");
            } else {
                if code.is_some() {
                    different += 1;
                }
                assert_ne!(read, want, "{name}: {text:?} with {code:?}");
            }
        }
        let european = usize::from(cfg!(feature = "pt"));
        assert_eq!(
            same,
            9 + european,
            "the fixture's cases with a latin_texts language"
        );
        assert_eq!(
            different, 3,
            "the fixture's bilingual cases with a latin_texts code"
        );
        Ok(())
    }
}

// ===========================================================================
// WASM-bindgen tests (run with `wasm-pack test --headless --chrome`)
// ===========================================================================
// These tests execute in a real WASM runtime and exercise the full
// wasm-bindgen boundary including `js_sys::Error` creation, the `.code`
// property on error objects, and `log::warn!` via wasm-logger.
//
// `js_sys::Error::new()` panics on non-wasm targets, so all error-path
// tests live here under the `target_arch = "wasm32"` gate.

#[cfg(test)]
#[cfg(target_arch = "wasm32")]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::*;

    // Run in Node.js via `wasm-pack test --node`. Node is the default runner
    // for wasm-bindgen-test 0.3, so we deliberately do NOT call
    // `wasm_bindgen_test_configure!(run_in_browser)` — that arm is the only
    // one the macro accepts and would force WebDriver/chromedriver. None of
    // these tests use browser-specific APIs (DOM, fetch, etc.).

    // -------------------------------------------------------------------
    // Constructor tests
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_phonemizer_valid_config() {
        let config = make_test_config();
        let result = WasmPhonemizer::new(&config);
        assert!(
            result.is_ok(),
            "constructor should succeed with valid config"
        );
    }

    #[wasm_bindgen_test]
    fn test_wasm_phonemizer_invalid_json() {
        let result = WasmPhonemizer::new("{invalid json!!!}");
        assert!(result.is_err(), "constructor should fail on invalid JSON");
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");
        let message = js_sys::Reflect::get(&err, &"message".into()).unwrap();
        assert!(
            message
                .as_string()
                .unwrap()
                .starts_with("piper-plus: config: invalid-json ("),
            "{message:?}"
        );
    }

    /// B-7 (`docs/spec/inference-input-contract.toml`
    /// `[config_file.wrong_dtype]`): the constructor reads the config as
    /// `VoiceConfig::from_json_str` does, and its message is the contract
    /// line. A null checked key is the absent key.
    #[wasm_bindgen_test]
    fn test_wasm_phonemizer_config_dtypes() {
        let base: serde_json::Value = serde_json::from_str(&make_test_config()).unwrap();
        let cases = [
            (
                "language_id_map",
                serde_json::json!({"ja": true}),
                Some(
                    "piper-plus: config: wrong-dtype (language_id_map[\"ja\"] is boolean, \
                     expected integer)",
                ),
            ),
            (
                "phoneme_id_map",
                serde_json::json!({"^": [1], "_": [0], "$": ["2"]}),
                Some(
                    "piper-plus: config: wrong-dtype (phoneme_id_map[\"$\"][0] is string, \
                     expected integer)",
                ),
            ),
            (
                "audio",
                serde_json::json!({"sample_rate": 0}),
                Some(
                    "piper-plus: config: out-of-range (audio.sample_rate is 0, expected 1 to \
                     2147483647)",
                ),
            ),
            ("num_speakers", serde_json::Value::Null, None),
        ];
        for (key, value, want) in cases {
            let mut config = base.clone();
            config[key] = value;
            let result = WasmPhonemizer::new(&config.to_string());
            match want {
                Some(want) => {
                    let err = result.err().unwrap_or_else(|| panic!("{key}: loaded"));
                    let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
                    assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR", "{key}");
                    let message = js_sys::Reflect::get(&err, &"message".into()).unwrap();
                    assert_eq!(message.as_string().unwrap(), want, "{key}");
                }
                None => assert!(result.is_ok(), "{key}: a null key must load"),
            }
        }
    }

    #[wasm_bindgen_test]
    fn test_wasm_phonemizer_empty_language_map() {
        let config = serde_json::json!({
            "audio": {"sample_rate": 22050},
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
            "language_id_map": {}
        })
        .to_string();
        // config_gates_load = false (onnx-io-signature.toml [runtime_feed]):
        // an empty language_id_map loads with the fallback languages.
        let phonemizer = WasmPhonemizer::new(&config)
            .unwrap_or_else(|_| panic!("empty language_id_map must load"));
        let mut languages = phonemizer.get_supported_languages();
        languages.sort();
        assert_eq!(languages, ["en", "es", "fr", "ja", "pt", "zh"]);
    }

    #[wasm_bindgen_test]
    fn test_wasm_phonemizer_missing_phoneme_id_map() {
        // phoneme_id_map defaults to empty HashMap via serde; validate() now
        // rejects this because required markers (^, _, $) are missing.
        let config = serde_json::json!({
            "audio": {"sample_rate": 22050},
            "language_id_map": {"ja": 0}
        })
        .to_string();
        let result = WasmPhonemizer::new(&config);
        assert!(
            result.is_err(),
            "empty phoneme_id_map should error after validate()"
        );
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");
    }

    // -------------------------------------------------------------------
    // Phonemize success tests
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_phonemize_japanese() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", None);
        assert!(result.is_ok(), "JA phonemization should succeed");
        let r = result.unwrap();
        assert!(!r.phoneme_ids.is_empty(), "phoneme_ids should not be empty");
        assert!(
            r.phoneme_ids.len() >= 3,
            "should have at least BOS + content + EOS",
        );
    }

    // -------------------------------------------------------------------
    // Phonemize error tests
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_phonemize_empty_text() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("", None);
        assert!(result.is_err(), "empty text should fail");
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "EMPTY_INPUT");
    }

    #[wasm_bindgen_test]
    fn test_wasm_phonemize_whitespace_only() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("   \t\n  ", None);
        assert!(result.is_err());
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "EMPTY_INPUT");
    }

    // -------------------------------------------------------------------
    // Prosody alignment test
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_prosody_alignment() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("こんにちは", None).unwrap();
        assert_eq!(
            result.prosody_features.len(),
            result.phoneme_ids.len() * 3,
            "prosody_features length must equal phoneme_count * 3",
        );
    }

    // -------------------------------------------------------------------
    // Language detection tests
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_detect_language() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("こんにちは"), "ja");
        assert_eq!(p.detect_language("Hello world"), "en");
    }

    #[wasm_bindgen_test]
    fn test_wasm_detect_language_multilingual() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        assert_eq!(p.detect_language("你好"), "zh");
        assert_eq!(p.detect_language("한국어"), "ko");
        assert_eq!(p.detect_language("こんにちは"), "ja");
    }

    // -------------------------------------------------------------------
    // Supported languages test
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_supported_languages() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let langs = p.get_supported_languages();
        assert_eq!(langs.len(), 8);
        for code in &["ja", "en", "zh", "es", "fr", "pt", "sv", "ko"] {
            assert!(
                langs.contains(&code.to_string()),
                "missing language: {code}",
            );
        }
    }

    // -------------------------------------------------------------------
    // Multiple instances test
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_multiple_instances() {
        let config_a = make_test_config();
        let config_b = make_multilingual_config();
        let p_a = WasmPhonemizer::new(&config_a).unwrap();
        let p_b = WasmPhonemizer::new(&config_b).unwrap();

        assert_eq!(p_a.get_supported_languages().len(), 2);
        assert_eq!(p_b.get_supported_languages().len(), 8);

        let r_a = p_a.phonemize("こんにちは", None).unwrap();
        let r_b = p_b.phonemize("こんにちは", None).unwrap();
        assert!(!r_a.phoneme_ids.is_empty());
        assert!(!r_b.phoneme_ids.is_empty());
    }

    // -------------------------------------------------------------------
    // Language hint tests
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_language_hint() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();

        // Matching hint: succeeds
        let result = p.phonemize("こんにちは", Some("ja".to_string()));
        assert!(result.is_ok());

        // Mismatched hint: still succeeds (logs a console warning)
        let result = p.phonemize("こんにちは", Some("en".to_string()));
        assert!(result.is_ok());
    }

    /// With the `zh` hint, English inside Chinese text is read as Mandarin
    /// through the ZH-EN loanword table, as Python does
    /// (`tests/fixtures/g2p/phoneme_test_cases_golden.json`), instead of
    /// reaching the Chinese phonemizer and being spelled as Latin letters.
    #[cfg(any(feature = "zh", feature = "zh-external"))]
    #[wasm_bindgen_test]
    fn test_wasm_zh_hint_reads_embedded_english_as_mandarin() {
        use piper_plus_g2p::token_map::token_to_pua;

        // Python's phonemes for "Apple 公司" (language zh).
        let golden: Vec<String> = "a tone1 pʰ oʊ tone1 k uŋ tone1 s ɨ tone1"
            .split(' ')
            .map(String::from)
            .collect();

        // Give every golden phoneme an ID so that none is skipped.
        let mut config: serde_json::Value =
            serde_json::from_str(&make_multilingual_config()).unwrap();
        let id_map = config["phoneme_id_map"].as_object_mut().unwrap();
        for (i, token) in golden.iter().enumerate() {
            let symbols = token_to_pua(token).map_or_else(|| token.clone(), String::from);
            for (j, ch) in symbols.chars().enumerate() {
                id_map
                    .entry(ch.to_string())
                    .or_insert(serde_json::json!([600 + 10 * i as i64 + j as i64]));
            }
        }

        let mut p = WasmPhonemizer::new(&config.to_string()).unwrap();
        p.set_chinese_dictionary(
            include_bytes!("../../piper-plus-g2p/data/pinyin_single.json"),
            include_bytes!("../../piper-plus-g2p/data/pinyin_phrases.json"),
        )
        .unwrap();

        let actual = p
            .phonemize("Apple 公司", Some("zh".to_string()))
            .unwrap()
            .phoneme_ids;
        let (expected, _) = p
            .encoder
            .encode_with_prosody_and_eos(&golden, &vec![None; golden.len()], Some("$"))
            .unwrap();
        let expected: Vec<i32> = expected.iter().map(|&id| id as i32).collect();
        assert_eq!(actual, expected);
    }

    /// Digits in Chinese text are read as English numbers once the CMU
    /// dictionary is set, as in Python (Issue #847), not digit by digit.
    #[cfg(feature = "en")]
    #[wasm_bindgen_test]
    fn test_wasm_zh_digits_are_read_as_english_numbers() {
        // Python's phonemes for zh "0" and "100".
        for (input, golden) in [("0", "z ˈ ɪ ɹ o ʊ"), ("100", "w ˈ ʌ n   h ˈ ʌ n d ɹ ə d")]
        {
            let golden = golden_tokens(golden);
            let mut p = WasmPhonemizer::new(&config_with_golden_symbols(&golden)).unwrap();
            p.set_english_dictionary(include_bytes!(
                "../../piper-plus-g2p/data/cmudict_data.json"
            ))
            .unwrap();
            let actual = p.phonemize(input, Some("zh".to_string())).unwrap();
            assert_eq!(actual.phoneme_ids, golden_ids(&p, &golden), "zh {input:?}");
        }
    }

    #[cfg(feature = "en")]
    #[wasm_bindgen_test]
    fn test_wasm_set_english_dictionary_rejects_invalid_json() {
        let mut p = WasmPhonemizer::new(&make_multilingual_config()).unwrap();
        let err = p.set_english_dictionary(b"not json").unwrap_err();
        let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
        assert_eq!(code.as_string().as_deref(), Some(ERROR_CONFIG_PARSE));
    }

    // -------------------------------------------------------------------
    // API version test
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_api_version() {
        let version = get_api_version();
        assert!(!version.is_empty());
        assert!(version.contains('.'), "version should be semver-like");
    }

    // -------------------------------------------------------------------
    // Error structure tests (WASM-only: require real JS Error objects)
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_error_has_message_and_code() {
        let result = WasmPhonemizer::new("<<<not json>>>");
        let err = result.unwrap_err();

        // .code property
        let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
        assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");

        // .message property (inherited from Error)
        let message = js_sys::Reflect::get(&err, &"message".into()).unwrap();
        let msg_str = message.as_string().unwrap();
        // The config contract line (`docs/spec/inference-input-contract.toml`
        // `[config_file]`, B-7): the constructor reads a string, so the
        // reason has no path.
        assert!(
            msg_str.starts_with("piper-plus: config: invalid-json (") && msg_str.ends_with(')'),
            "message should be the invalid-json line: {msg_str}",
        );
    }

    /// `phoneme_type` is checked when the config is read (#1082): espeak /
    /// text / unknown values, null and numbers fail the constructor with the
    /// contract code (`tests/fixtures/config/config_interpretation_cases.json`,
    /// every case with an `expected_error`).
    #[wasm_bindgen_test]
    fn test_wasm_unsupported_phoneme_type_fails_with_contract_code() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/config/config_interpretation_cases.json"
        ))
        .unwrap();
        let cases = fixture["phoneme_type"]["cases"].as_array().unwrap();
        let mut checked = 0;
        for case in cases.iter().filter(|c| c.get("expected_error").is_some()) {
            let value = &case["value"];
            let mut config: serde_json::Value = serde_json::from_str(&make_test_config()).unwrap();
            config["phoneme_type"] = value.clone();
            checked += 1;
            let err = WasmPhonemizer::new(&config.to_string()).unwrap_err();
            let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
            assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");
            let message = js_sys::Reflect::get(&err, &"message".into())
                .unwrap()
                .as_string()
                .unwrap();
            assert!(
                message.contains("piper-plus: config: unsupported-phoneme-type"),
                "{value:?}: {message}"
            );
        }
        assert!(checked >= 7, "only {checked} cases");
    }

    #[wasm_bindgen_test]
    fn test_wasm_empty_input_error_code() {
        let config = make_test_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("", None);
        let err = result.unwrap_err();
        let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
        assert_eq!(code.as_string().unwrap(), "EMPTY_INPUT");
    }

    // -------------------------------------------------------------------
    // Golden-file error tests (WASM-only: error path uses js_sys::Error)
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_golden_empty_string_error() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("", None);
        assert!(result.is_err(), "Empty string should produce an error");
        let err = result.unwrap_err();
        let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
        assert_eq!(code.as_string().unwrap(), "EMPTY_INPUT");
    }

    #[wasm_bindgen_test]
    fn test_golden_whitespace_only_error() {
        let config = make_multilingual_config();
        let p = WasmPhonemizer::new(&config).unwrap();
        let result = p.phonemize("   ", None);
        assert!(
            result.is_err(),
            "Whitespace-only string should produce an error"
        );
        let err = result.unwrap_err();
        let code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
        assert_eq!(code.as_string().unwrap(), "EMPTY_INPUT");
    }

    // -------------------------------------------------------------------
    // MS3-3: Config validation tests (validate() integration)
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_new_invalid_config() {
        // BOS marker (^) missing — validate() should reject
        let config = serde_json::json!({
            "audio": {"sample_rate": 22050},
            "phoneme_id_map": {"_": [0], "$": [2], "a": [15]},
            "language_id_map": {"ja": 0, "en": 1}
        })
        .to_string();
        let result = WasmPhonemizer::new(&config);
        assert!(result.is_err(), "missing BOS should fail validation");
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");
    }

    #[wasm_bindgen_test]
    fn test_wasm_new_valid_config() {
        // Fully valid config with all required markers
        let config = make_test_config();
        let result = WasmPhonemizer::new(&config);
        assert!(result.is_ok(), "valid config should succeed");
        let p = result.unwrap();
        assert_eq!(p.get_supported_languages().len(), 2);
    }

    // -------------------------------------------------------------------
    // External dictionary tests (ja-external feature)
    // -------------------------------------------------------------------

    #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
    #[wasm_bindgen_test]
    fn test_wasm_set_japanese_dictionary_invalid_data() {
        let config = make_test_config();
        let mut p = WasmPhonemizer::new(&config).unwrap();
        let result = p.set_japanese_dictionary(&[0, 1, 2, 3]);
        assert!(result.is_err(), "invalid dict data should return error");
        let err = result.unwrap_err();
        let code =
            js_sys::Reflect::get(&err, &"code".into()).expect("error should have a code property");
        assert_eq!(code.as_string().unwrap(), "CONFIG_PARSE_ERROR");
    }

    #[cfg(all(not(feature = "ja"), feature = "ja-external"))]
    #[wasm_bindgen_test]
    fn test_wasm_set_japanese_dictionary_empty_data() {
        let config = make_test_config();
        let mut p = WasmPhonemizer::new(&config).unwrap();
        let result = p.set_japanese_dictionary(&[]);
        assert!(result.is_err(), "empty dict data should return error");
    }

    // -------------------------------------------------------------------
    // SSML parser tests (parity with Python / Rust / C# / Go runtimes)
    //
    // The parser is feature-gate-free, so these tests run unconditionally.
    // Each segment in the JSON output mirrors the `SsmlSegment` shape from
    // piper_plus::ssml so JS callers can iterate without re-parsing XML.
    // -------------------------------------------------------------------

    #[wasm_bindgen_test]
    fn test_wasm_is_ssml_detection() {
        assert!(is_ssml("<speak>hello</speak>"));
        assert!(is_ssml("  <speak>leading whitespace</speak>"));
        assert!(is_ssml("<speak xml:lang=\"en\">attrs ok</speak>"));
        assert!(!is_ssml("plain text"));
        assert!(!is_ssml(""));
        assert!(!is_ssml("<other>not ssml</other>"));
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_over_size_limit_throws_range_error() {
        // #1080: an SSML input over MAX_SSML_CODE_POINTS code points throws
        // RangeError; at the limit (astral characters count once) it parses.
        use wasm_bindgen::JsCast;
        let limit = piper_plus::ssml::MAX_SSML_CODE_POINTS;
        let frame = "<speak></speak>".chars().count();
        let at_limit = format!("<speak>{}</speak>", "\u{20BB7}".repeat(limit - frame));
        assert!(parse_ssml(&at_limit).is_ok());
        let over = format!("<speak>{}</speak>", "a".repeat(limit - frame + 1));
        let err = parse_ssml(&over).unwrap_err();
        assert!(err.is_instance_of::<js_sys::RangeError>());
        // Plain text is not checked.
        assert!(parse_ssml(&"a".repeat(limit + 1)).is_ok());
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_plain_text_passthrough() {
        // Non-SSML input is returned as a single segment (graceful fallback).
        let json = parse_ssml("just plain text").unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let arr = v.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["text"].as_str().unwrap(), "just plain text");
        assert_eq!(arr[0]["breakMs"].as_u64().unwrap(), 0);
        assert!((arr[0]["rate"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_break_inserts_silence() {
        // <break time="500ms"/> attaches to the preceding text segment.
        let json = parse_ssml(r#"<speak>before<break time="500ms"/>after</speak>"#).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let arr = v.as_array().unwrap();
        // Two text-bearing segments; break_ms attaches to the first.
        let total_break: u64 = arr.iter().map(|s| s["breakMs"].as_u64().unwrap_or(0)).sum();
        assert_eq!(
            total_break, 500,
            "break time=500ms must surface as breakMs=500 across segments",
        );
        let joined: String = arr
            .iter()
            .map(|s| s["text"].as_str().unwrap_or("").to_string())
            .collect::<Vec<_>>()
            .join("");
        assert_eq!(joined, "beforeafter");
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_prosody_rate_applies() {
        // <prosody rate="slow"> maps to length_scale=1.25 per W3C named rates.
        let json =
            parse_ssml(r#"<speak><prosody rate="slow">slow text</prosody></speak>"#).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let arr = v.as_array().unwrap();
        let any_slow = arr.iter().any(|s| {
            s["text"].as_str().unwrap_or("").contains("slow")
                && s["rate"].as_f64().unwrap_or(1.0) > 1.0
        });
        assert!(any_slow, "rate=slow must produce a segment with rate > 1.0");
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_attack_unknown_tags() {
        // Mirrors `tests/test_ssml_attacks.rs` — unknown tags must NOT
        // break parsing; their text content is preserved (graceful degrade).
        let json = parse_ssml(r#"<speak><script>alert(1)</script>after</speak>"#).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let arr = v.as_array().unwrap();
        // Either text content from <script> is included as plain text, or
        // ignored — the important contract is "no panic, valid JSON output".
        assert!(!arr.is_empty(), "attack vector must yield ≥ 1 segment");
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_malformed_xml_falls_back() {
        // Unclosed tag — falls back to plain text without panic.
        let json = parse_ssml("<speak>oops").unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let arr = v.as_array().unwrap();
        assert!(!arr.is_empty(), "malformed SSML must still yield a segment");
    }

    #[wasm_bindgen_test]
    fn test_wasm_parse_ssml_returns_valid_json() {
        // The returned string must always be valid JSON, even on failure paths.
        for input in &[
            "",
            "<speak></speak>",
            "<speak>only text</speak>",
            r#"<speak>a<break time="1s"/>b<prosody rate="fast">c</prosody></speak>"#,
        ] {
            let json = parse_ssml(input).expect("parse_ssml should not error");
            let v: Result<serde_json::Value, _> = serde_json::from_str(&json);
            assert!(
                v.is_ok(),
                "parseSsml output must be valid JSON for input: {input:?}",
            );
            assert!(v.unwrap().is_array(), "output must be a JSON array");
        }
    }

    // Language codes (Issue #1399 / #1019)

    #[wasm_bindgen_test]
    fn test_wasm_every_portuguese_code_reads_its_dialect_from_the_fixture() {
        let failures = pt_dialect_failures();
        assert!(failures.is_empty(), "drift:\n{}", failures.join("\n"));
    }

    #[wasm_bindgen_test]
    fn test_wasm_language_outside_the_model_map_is_unsupported() {
        let p = WasmPhonemizer::new(&pt_dialect_config()).unwrap();
        for code in ["ja", "ko", "PT-pt"] {
            let err = p
                .phonemize("altitude", Some(code.to_string()))
                .expect_err(code);
            let error_code = js_sys::Reflect::get(&err, &"code".into()).unwrap();
            assert_eq!(
                error_code.as_string().as_deref(),
                Some(ERROR_UNSUPPORTED_LANGUAGE)
            );
        }
    }
}
