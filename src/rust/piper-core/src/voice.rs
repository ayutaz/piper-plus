//! PiperVoice — テキストから音声への高レベル API
//!
//! テキスト入力 → 音素化 → ID 変換 → ONNX 推論 → WAV 出力

use std::path::Path;

use crate::config::VoiceConfig;
use crate::engine::{OnnxEngine, SynthesisRequest, SynthesisResult};
use crate::error::PiperError;
use crate::phonemize::Phonemizer;
use crate::phonemize::adapter::G2pAdapter;

// === Issue #383 Phase 1: G2P parallelism across sentences ===
//
// Phase 1 of issue #383 parallelises G2P across sentences. The ORT inference
// itself is unchanged — only the per-sentence `phonemize_to_ids` call is run
// in a `std::thread::scope` thread pool when there are 2+ sentences.
//
// Auto cap is 4 because (a) the ONNX session uses ~4 intra-op threads which
// we do not want to oversubscribe, and (b) most G2P backends wrap C code
// where 2~4 threads already saturate the available work. Setting
// `PIPER_PLUS_G2P_PARALLELISM=1` restores the strictly-serial path for users who
// hit a thread-safety issue in a third-party G2P backend.
const G2P_AUTO_PARALLELISM_CAP: usize = 4;

/// Resolve the effective G2P parallelism for a batch of `n_sentences`.
///
/// * Returns `1` when the strictly-serial path should be taken (no spawned
///   threads, zero overhead).
/// * Returns `>= 2` to use the threaded path with that many workers.
///
/// Resolution order mirrors the Python runtime
/// (`src/python_run/piper_plus/voice.py::_resolve_g2p_parallelism`):
///   * `PIPER_PLUS_G2P_PARALLELISM=N` (N <= 1, including 0 and negative
///     values): force serial.
///   * `PIPER_PLUS_G2P_PARALLELISM=N` (N >= 2): force N workers (capped at
///     `n_sentences`).
///   * A value that is not a signed 64-bit integer (after trimming) warns
///     and falls back to auto, like an unset variable.
///   * Otherwise (auto): `min(n_sentences, max(2, cores / 2),
///     G2P_AUTO_PARALLELISM_CAP)`. Falls back to 1 when `n_sentences <= 1`.
pub fn resolve_g2p_parallelism(n_sentences: usize) -> usize {
    let raw = std::env::var("PIPER_PLUS_G2P_PARALLELISM").unwrap_or_default();
    let raw = raw.trim();
    if !raw.is_empty() {
        // Signed 64-bit, per docs/spec/ort-session-contract.toml
        // [env_vars.parsing]: `-1` must select the serial path, not auto.
        match raw.parse::<i64>() {
            Ok(n) if n <= 1 => return 1,
            Ok(n) => {
                return usize::try_from(n)
                    .unwrap_or(usize::MAX)
                    .min(n_sentences)
                    .max(1);
            }
            Err(_) => {
                tracing::warn!(
                    "Invalid PIPER_PLUS_G2P_PARALLELISM={:?}; falling back to auto",
                    raw
                );
            }
        }
    }

    if n_sentences <= 1 {
        return 1;
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);

    n_sentences
        .min((cores / 2).max(2))
        .min(G2P_AUTO_PARALLELISM_CAP)
}

/// Apply `f` to each item, optionally in parallel.
///
/// Spawns a `std::thread::scope` pool with up to `parallelism` workers when
/// `parallelism >= 2 && items.len() >= 2`. Otherwise runs strictly in the
/// caller's thread (no spawned threads). Output order matches input order.
pub(crate) fn map_sentences_parallel<I, O, F>(items: &[I], parallelism: usize, f: F) -> Vec<O>
where
    I: Sync,
    O: Send,
    F: Fn(&I) -> O + Sync,
{
    if parallelism <= 1 || items.len() <= 1 {
        return items.iter().map(&f).collect();
    }

    let n = items.len();
    // Clamp the worker count to the number of items so that callers passing
    // in a parallelism larger than `items.len()` (e.g. via direct API use,
    // not through `resolve_g2p_parallelism`) do not spawn one thread per
    // item. With `chunk_size = n.div_ceil(parallelism)` an unclamped
    // `parallelism > n` collapses to `chunk_size = 1` and silently
    // oversubscribes the system. Resolving via `resolve_g2p_parallelism`
    // already caps at `n_sentences`, but keep this defence-in-depth so the
    // helper is correct under any reasonable input.
    let workers = parallelism.min(n).max(1);
    let chunk_size = n.div_ceil(workers);
    let mut results: Vec<Option<O>> = (0..n).map(|_| None).collect();

    std::thread::scope(|scope| {
        let mut item_offset = 0usize;
        for result_chunk in results.chunks_mut(chunk_size) {
            let chunk_len = result_chunk.len();
            let item_chunk = &items[item_offset..item_offset + chunk_len];
            item_offset += chunk_len;
            let f_ref = &f;
            scope.spawn(move || {
                for (slot, item) in result_chunk.iter_mut().zip(item_chunk.iter()) {
                    *slot = Some(f_ref(item));
                }
            });
        }
    });

    results
        .into_iter()
        .map(|o| o.expect("each result slot must be filled by the worker pool"))
        .collect()
}

/// テキストレベルの合成パラメータ。
///
/// `PiperVoice::synthesize_with_params()` で使用する高レベル構造体。
/// `..Default::default()` パターンで、変更したいフィールドだけ指定できる。
///
/// # Examples
///
/// ```ignore
/// let result = voice.synthesize_with_params("こんにちは", &SynthesisParams {
///     speaker_id: Some(0),
///     language_override: Some("ja".into()),
///     ..Default::default()
/// })?;
/// ```
///
/// > **Note:** 低レベルの音素ID入力には既存の [`SynthesisRequest`] を使用してください。
///
/// `noise_scale` / `length_scale` / `noise_w` は呼び出し側が明示した値として
/// 推論に渡し、config.json の `inference` 節より優先する。`Default` の値は
/// 既定値 0.4 / 1.0 / 0.5。指定しなかった scale を config の `inference` 節
/// から取るには、[`PiperVoice::resolve_scales`] で決めた値を
/// [`SynthesisParams::with_scales`] で入れる (Issue #1071)。
#[derive(Debug, Clone)]
pub struct SynthesisParams {
    /// Insert silence by splitting synthesis at configured phoneme boundaries.
    pub phoneme_silence: std::collections::HashMap<String, f32>,
    /// 話者 ID (マルチスピーカーモデル用)
    pub speaker_id: Option<i64>,
    /// 言語オーバーライド (マルチリンガルモデル用、phonemizer の自動検出を上書き)
    ///
    /// language ID は [`VoiceConfig::resolve_text_language_id`] で決まる。モデルの
    /// `language_id_map` に無いコード (Issue #1019)、map の無いモデルでは
    /// どの G2P も読まないコード (`xx`) は [`PiperError::UnsupportedLanguage`]
    /// (`piper-plus: language_id: unknown-language-code (...)`)。map の無い
    /// モデルで G2P の読むコードは、voice ごとに 1 回警告して ID なしで続行。`pt` / `pt-BR` / `pt-br` はブラジル、`pt-PT` / `pt-pt`
    /// は欧州ポルトガル語として読み、どれも `"pt"` の ID を使う (Issue #1399)。
    /// `Some("")` は `None` と同じ (自動判定)。
    pub language_override: Option<String>,
    /// 呼び出し側が数値で指定した language ID (CLI の JSONL `text` 行の
    /// `language_id` など)。`Some` なら lid にこの ID を渡し、
    /// `language_override` や自動判定から引いた ID より優先する (phonemizer
    /// の言語は `language_override` か自動判定のまま)。モデルの言語の集合に
    /// 照らす ([`VoiceConfig::check_language_id`]、
    /// `docs/spec/cli-flag-contract.toml` `[language_resolution]`
    /// language_set): map の値 (map が無く `num_languages` N > 1 なら
    /// `[0, N)`) に無い ID・負の ID は `piper-plus: language_id: out-of-range
    /// (...)` で、推論の前に止める。map が無く N <= 1 なら ID を渡さず、voice
    /// ごとに 1 回警告する。
    pub language_id: Option<i64>,
    /// ノイズスケール (音声の変動量、0.0-1.0)
    pub noise_scale: f32,
    /// 長さスケール (話速、1.0 = 標準)
    pub length_scale: f32,
    /// ノイズスケール W (持続時間の変動量)
    pub noise_w: f32,
    /// Speaker embedding vector for voice cloning. May be set together with
    /// `speaker_id`: a graph that declares `sid` gets both (`sid` = `speaker_id`,
    /// else 0), the embedding and mask 1 (`docs/spec/onnx-io-signature.toml`
    /// `[runtime_feed]`).
    pub speaker_embedding: Option<Vec<f32>>,
    /// 文末の無音 (秒)。既定 0.2。
    ///
    /// - 平文: 非ストリーミングの合成 ([`PiperVoice::synthesize_with_params`] /
    ///   [`PiperVoice::synthesize_with_timing`] / [`PiperVoice::text_to_wav_file`])
    ///   が、文ごとに trunc(sentence_silence * sample_rate) サンプルを
    ///   最後の文の後にも足す (`docs/spec/streaming-api-contract.toml`
    ///   `[non_streaming]`、#1503)。0 なら何も足さない。
    /// - SSML: 出力があれば文書の最後に 1 回
    ///   round_half_even(sentence_silence * sample_rate) サンプルを足す
    ///   (`docs/spec/ssml-contract.toml` `[synthesis]`、#1080)。
    /// - ストリーミング ([`PiperVoice::synthesize_stream`] /
    ///   [`PiperVoice::synthesize_sentences`] / [`PiperVoice::synthesize_sentence_of_input`])
    ///   の平文の文には足さない (呼び出し側がチャンクの後に足す)。
    pub sentence_silence: f64,
}

impl Default for SynthesisParams {
    fn default() -> Self {
        Self {
            phoneme_silence: std::collections::HashMap::new(),
            speaker_id: None,
            language_override: None,
            language_id: None,
            noise_scale: crate::config::DEFAULT_NOISE_SCALE,
            length_scale: crate::config::DEFAULT_LENGTH_SCALE,
            noise_w: crate::config::DEFAULT_NOISE_W,
            speaker_embedding: None,
            sentence_silence: 0.2,
        }
    }
}

impl SynthesisParams {
    /// `scales` (ふつうは [`PiperVoice::resolve_scales`] で決めた値) を
    /// `noise_scale` / `length_scale` / `noise_w` に入れる。
    pub fn with_scales(mut self, scales: crate::config::Scales) -> Self {
        self.noise_scale = scales.noise_scale;
        self.length_scale = scales.length_scale;
        self.noise_w = scales.noise_w;
        self
    }
}

/// テキストから音声を合成する高レベル API
pub struct PiperVoice {
    config: VoiceConfig,
    engine: OnnxEngine,
    phonemizer: Box<dyn Phonemizer>,
    /// Whether this voice has logged [`NO_LANGUAGE_MAP_WARNING_TARGET`]'s
    /// warning (once per voice).
    no_language_map_warned: std::sync::atomic::AtomicBool,
}

/// The `tracing` target of the warning a [`PiperVoice`] logs once when it is
/// given a language code (`SynthesisParams::language_override`,
/// [`PiperVoice::phonemize_to_ids_with_language`]) and the model's config has
/// no `language_id_map` (`docs/spec/cli-flag-contract.toml`
/// `[language_resolution]` library_no_map_warning: once per voice, as the Go
/// / npm / C API libraries and the docker server do). The code only selects
/// the phonemizer; no language ID is passed (the graph's lid gets 0). A CLI
/// that prints its own warning for the same thing turns this target off, so
/// the user sees one line.
pub const NO_LANGUAGE_MAP_WARNING_TARGET: &str = "piper_plus::no_language_map";

impl PiperVoice {
    /// モデルとconfigを読み込んで初期化
    ///
    /// phoneme_type に基づいて適切な Phonemizer を自動選択:
    /// - OpenJTalk → JapanesePhonemizer (feature = "japanese")
    /// - Bilingual/Multilingual → MultilingualPhonemizer (Unicode言語検出)
    pub fn load(
        model_path: &Path,
        config_path: Option<&Path>,
        device: &str,
    ) -> Result<Self, PiperError> {
        let resolved_config = VoiceConfig::resolve_config_path(model_path, config_path)?;
        let config = VoiceConfig::load(&resolved_config)?;
        let model_dir = model_path.parent().map(|p| p.to_path_buf());

        // COLD-M3: phonemizer と engine の初期化を並列化。
        // 両者は独立しているため、max(phonemizer_time, engine_time) に短縮できる。

        // Native: std::thread::spawn で並列化
        #[cfg(not(target_arch = "wasm32"))]
        let (phonemizer, engine) = {
            let config_clone = config.clone();
            let model_dir_clone = model_dir.clone();
            let phonemizer_handle = std::thread::spawn(move || {
                Self::create_phonemizer(&config_clone, model_dir_clone.as_deref())
            });

            let engine = OnnxEngine::load(model_path, &config, device)?;

            let phonemizer = phonemizer_handle.join().map_err(|e| {
                let msg = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_string());
                PiperError::ModelLoad(format!("phonemizer init panicked: {}", msg))
            })??;

            (phonemizer, engine)
        };

        // WASM: 逐次実行 (std::thread::spawn は wasm32 で不可)
        #[cfg(target_arch = "wasm32")]
        let (phonemizer, engine) = {
            let phonemizer = Self::create_phonemizer(&config, model_dir.as_deref())?;
            let engine = OnnxEngine::load(model_path, &config, device)?;
            (phonemizer, engine)
        };

        Ok(Self {
            config,
            engine,
            phonemizer,
            no_language_map_warned: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// The language ID of a code the caller gave for text
    /// ([`VoiceConfig::resolve_text_language_id`]): a code the map lacks, or,
    /// for a model without a `language_id_map`, a code no G2P reads, is
    /// `piper-plus: language_id: unknown-language-code (...)`. `None` for a
    /// map-less model, with the warning of [`NO_LANGUAGE_MAP_WARNING_TARGET`]
    /// the first time for this voice (its end follows the `phoneme_type`:
    /// [`VoiceConfig::no_language_map_effect`]).
    fn resolve_caller_language_id(&self, code: &str) -> Result<Option<i64>, PiperError> {
        let id = self.config.resolve_text_language_id(code)?;
        if id.is_none()
            && !self
                .no_language_map_warned
                .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            tracing::warn!(
                target: NO_LANGUAGE_MAP_WARNING_TARGET,
                "language {code:?}: this model has no language_id_map, so no language ID is \
                 passed; {}",
                self.config.no_language_map_effect()
            );
        }
        Ok(id)
    }

    /// A numeric language id the caller gave ([`SynthesisParams::language_id`])
    /// against the model's languages ([`VoiceConfig::check_language_id`]):
    /// `Some(id)` to feed, an error outside the language set, `None` for a
    /// map-less model with one language, with the warning of
    /// [`NO_LANGUAGE_MAP_WARNING_TARGET`] the first time for this voice.
    fn check_caller_language_id(&self, id: i64) -> Result<Option<i64>, PiperError> {
        match self.config.check_language_id(id)? {
            crate::config::CallerLanguageId::Pass(id) => Ok(Some(id)),
            crate::config::CallerLanguageId::NoMap => {
                if !self
                    .no_language_map_warned
                    .swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    tracing::warn!(
                        target: NO_LANGUAGE_MAP_WARNING_TARGET,
                        "language_id {id}: this model has no language_id_map, so no language \
                         ID is passed"
                    );
                }
                Ok(None)
            }
        }
    }

    /// phoneme_type に基づいて Phonemizer を生成する。
    ///
    /// `model_dir` はモデルファイルの親ディレクトリ。辞書ファイルの検索に使用。
    /// テスト容易性のため独立関数として切り出し。
    /// `--test-mode` (CLI) で ONNX エンジンなしに phonemizer のみ使用する場合にも利用。
    pub fn create_phonemizer(
        config: &VoiceConfig,
        model_dir: Option<&Path>,
    ) -> Result<Box<dyn Phonemizer>, PiperError> {
        // `phoneme_type` was checked when the config was read: only openjtalk /
        // bilingual / multilingual come from config.json (#1082).
        match config.phoneme_type {
            #[cfg(feature = "japanese")]
            crate::config::PhonemeType::OpenJTalk => Ok(Box::new(G2pAdapter::new(Box::new(
                Self::create_japanese_phonemizer()?,
            )))),
            #[cfg(not(feature = "japanese"))]
            crate::config::PhonemeType::OpenJTalk => Err(PiperError::UnsupportedLanguage {
                code: "openjtalk (built without the `japanese` feature)".to_string(),
            }),
            crate::config::PhonemeType::Bilingual | crate::config::PhonemeType::Multilingual => {
                if config.language_id_map.is_empty() {
                    // A config without language_id_map still loads
                    // (`docs/spec/onnx-io-signature.toml` [runtime_feed]
                    // config_gates_load = false; the graph's lid gets 0).
                    tracing::info!(
                        "config has no language_id_map; phonemizing with {:?} (lid 0)",
                        config.phonemizer_languages()
                    );
                }
                let mut languages = config.phonemizer_languages();
                let default_latin = if languages.contains(&"en".to_string()) {
                    "en".to_string()
                } else {
                    languages
                        .iter()
                        .find(|l| matches!(l.as_str(), "es" | "fr" | "pt" | "sv"))
                        .cloned()
                        .unwrap_or_else(|| languages[0].clone())
                };
                let mut g2p_phonemizers: std::collections::HashMap<
                    String,
                    Box<dyn piper_plus_g2p::Phonemizer>,
                > = std::collections::HashMap::new();
                for lang in &languages {
                    let p = Self::create_language_g2p_phonemizer(lang, model_dir)?;
                    g2p_phonemizers.insert(lang.clone(), p);
                }
                // `pt-PT` / `pt-pt` read European Portuguese with the model's
                // `pt` ID (Issue #1399). Added after `default_latin` is chosen,
                // so auto-detection never picks it.
                piper_plus_g2p::language_code::register_portuguese_dialects(
                    &mut languages,
                    &mut g2p_phonemizers,
                );
                let mut multilingual = piper_plus_g2p::multilingual::MultilingualPhonemizer::new(
                    languages,
                    default_latin,
                    g2p_phonemizers,
                );
                // `sv` on a multilingual config without language_id_map is
                // read only for the code `sv` (#1442,
                // `VoiceConfig::code_only_languages`).
                for lang in config.code_only_languages() {
                    multilingual.add_named_language(
                        lang,
                        Self::create_language_g2p_phonemizer(lang, model_dir)?,
                    );
                }
                Ok(Box::new(G2pAdapter::new(Box::new(multilingual))))
            }
            // The deprecated `Espeak` / `Text` (never read from a config: the
            // load fails with `unsupported-phoneme-type`), when a caller builds
            // the config by hand.
            _ => Err(PiperError::UnsupportedLanguage {
                code: format!("{:?}", config.phoneme_type),
            }),
        }
    }

    /// 言語コードに基づいて適切な piper_plus_g2p::Phonemizer を生成する。
    ///
    /// 辞書が必要な言語 (ja, en, zh) は `model_dir` 配下またはデフォルトパスから
    /// 辞書を検索する。JA は dictionary_manager による自動ダウンロードも対応。
    /// 辞書が見つからない場合は PassthroughPhonemizer にフォールバックする。
    fn create_language_g2p_phonemizer(
        lang: &str,
        model_dir: Option<&Path>,
    ) -> Result<Box<dyn piper_plus_g2p::Phonemizer>, PiperError> {
        match lang {
            #[cfg(feature = "japanese")]
            "ja" => match Self::create_japanese_phonemizer() {
                Ok(p) => Ok(Box::new(p)),
                Err(e) => {
                    tracing::warn!("Japanese phonemizer unavailable ({}), using passthrough", e);
                    Ok(Box::new(
                        piper_plus_g2p::multilingual::PassthroughPhonemizer::new(lang),
                    ))
                }
            },
            "en" => match Self::create_english_phonemizer(model_dir) {
                Ok(p) => Ok(Box::new(p)),
                Err(e) => {
                    tracing::warn!("English phonemizer unavailable ({}), using passthrough", e);
                    Ok(Box::new(
                        piper_plus_g2p::multilingual::PassthroughPhonemizer::new(lang),
                    ))
                }
            },
            "zh" => match Self::create_chinese_phonemizer(model_dir) {
                Ok(p) => Ok(Box::new(p)),
                Err(e) => {
                    tracing::warn!("Chinese phonemizer unavailable ({}), using passthrough", e);
                    Ok(Box::new(
                        piper_plus_g2p::multilingual::PassthroughPhonemizer::new(lang),
                    ))
                }
            },
            "es" => Ok(Box::new(piper_plus_g2p::spanish::SpanishPhonemizer::new())),
            "fr" => Ok(Box::new(piper_plus_g2p::french::FrenchPhonemizer::new())),
            "pt" => Ok(Box::new(
                piper_plus_g2p::portuguese::PortuguesePhonemizer::new(),
            )),
            "ko" => Ok(Box::new(piper_plus_g2p::korean::KoreanPhonemizer::new())),
            "sv" => Ok(Box::new(piper_plus_g2p::swedish::SwedishPhonemizer::new())),
            _ => Ok(Box::new(
                piper_plus_g2p::multilingual::PassthroughPhonemizer::new(lang),
            )),
        }
    }

    /// EnglishPhonemizer を生成する (piper-plus-g2p)。
    ///
    /// CMU辞書を以下の順で検索:
    /// 1. `CMUDICT_PATH` 環境変数
    /// 2. `{model_dir}/cmudict_data.json`
    /// 3. `./cmudict_data.json`
    /// 4. `/usr/share/piper-plus/cmudict_data.json`
    fn create_english_phonemizer(
        model_dir: Option<&Path>,
    ) -> Result<piper_plus_g2p::english::EnglishPhonemizer, PiperError> {
        // Try model_dir first if available
        if let Some(dir) = model_dir {
            let model_dict = dir.join("cmudict_data.json");
            if model_dict.exists() {
                return piper_plus_g2p::english::EnglishPhonemizer::new_with_dict(&model_dict)
                    .map_err(PiperError::from);
            }
        }
        // Fall back to default search (env var, local, system)
        piper_plus_g2p::english::EnglishPhonemizer::new().map_err(PiperError::from)
    }

    /// ChinesePhonemizer を生成する (piper-plus-g2p)。
    ///
    /// Pinyin辞書を以下の順で検索:
    /// 1. `PINYIN_SINGLE_PATH` / `PINYIN_PHRASES_PATH` 環境変数
    /// 2. `{model_dir}/pinyin_single.json` + `{model_dir}/pinyin_phrases.json`
    /// 3. `./pinyin_single.json` + `./pinyin_phrases.json`
    fn create_chinese_phonemizer(
        model_dir: Option<&Path>,
    ) -> Result<piper_plus_g2p::chinese::ChinesePhonemizer, PiperError> {
        // 1. Environment variable override
        if let (Ok(single), Ok(phrases)) = (
            std::env::var("PINYIN_SINGLE_PATH"),
            std::env::var("PINYIN_PHRASES_PATH"),
        ) {
            let sp = std::path::PathBuf::from(&single);
            let pp = std::path::PathBuf::from(&phrases);
            if sp.exists() && pp.exists() {
                return piper_plus_g2p::chinese::ChinesePhonemizer::new(&sp, &pp)
                    .map_err(PiperError::from);
            }
        }

        // 2. model_dir
        if let Some(dir) = model_dir {
            let single = dir.join("pinyin_single.json");
            let phrases = dir.join("pinyin_phrases.json");
            if single.exists() && phrases.exists() {
                return piper_plus_g2p::chinese::ChinesePhonemizer::new(&single, &phrases)
                    .map_err(PiperError::from);
            }
        }

        // 3. Local development path
        let single = std::path::PathBuf::from("pinyin_single.json");
        let phrases = std::path::PathBuf::from("pinyin_phrases.json");
        if single.exists() && phrases.exists() {
            return piper_plus_g2p::chinese::ChinesePhonemizer::new(&single, &phrases)
                .map_err(PiperError::from);
        }

        Err(PiperError::DictionaryLoad {
            path: "pinyin_single.json / pinyin_phrases.json not found. \
                   Place dictionaries next to the model or set PINYIN_SINGLE_PATH / PINYIN_PHRASES_PATH env vars"
                .to_string(),
        })
    }

    /// テキストを音声に変換 (`SynthesisParams` 版)
    ///
    /// `SynthesisParams` で合成パラメータをまとめて指定する新 API。
    /// `..Default::default()` パターンで、変更したいフィールドだけ指定できる。
    ///
    /// 平文は [`crate::streaming::split_sentences`] で文に分け、文ごとに
    /// 音素化・推論して、各文の音声の後に `params.sentence_silence` の無音
    /// (trunc(sentence_silence * sample_rate) サンプル、最後の文の後にも) を
    /// 置いてつなぐ (`docs/spec/streaming-api-contract.toml` `[non_streaming]`、
    /// Issue #1503)。N 文なら推論は N 回。空白だけの入力は推論せず空の音声。
    /// SSML (`<speak>`) は 1 単位で、無音は文書の最後に 1 回。
    ///
    /// 短いテキスト (空白除く10文字以下) には自動的に Strategy C
    /// (音声の前後に無音) を適用する。判定は `text` 全体で 1 回で、当たれば
    /// 各文の音声の前後に置く。
    ///
    /// 文が 2 つ以上なら、返す `durations` / `phoneme_ids` は `None`
    /// (つないだ音声に対応する 1 本の durations は無い)。音素タイミングは
    /// [`Self::synthesize_with_timing`] を使う。
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let result = voice.synthesize_with_params("こんにちは", &SynthesisParams {
    ///     speaker_id: Some(0),
    ///     language_override: Some("ja".into()),
    ///     ..Default::default()
    /// })?;
    /// ```
    ///
    /// # Errors
    ///
    /// `params` の scale が契約の範囲外 ([`crate::scales`]) なら、推論前に
    /// `PiperError::InvalidArgument` (`piper-plus: scales: <code>`) を返す。
    pub fn synthesize_with_params(
        &mut self,
        text: &str,
        params: &SynthesisParams,
    ) -> Result<SynthesisResult, PiperError> {
        crate::scales::validate_scales(params.noise_scale, params.length_scale, params.noise_w)?;
        self.synthesize_checked(text, params)
    }

    /// scale を検査済みの `params` で合成する。
    ///
    /// SSML の `<prosody rate>` を掛けた `length_scale` は呼び出し側の値では
    /// なく内部で作った値なので、範囲の外に出ても拒まない (#1084)。
    fn synthesize_checked(
        &mut self,
        text: &str,
        params: &SynthesisParams,
    ) -> Result<SynthesisResult, PiperError> {
        // SSML (parser の検出規則) は segment ごとに合成する。segment には
        // 短文パディング (Strategy C) を付けず、文末の無音
        // (`params.sentence_silence`) を最後に 1 回足す。入力が
        // `MAX_SSML_CODE_POINTS` コードポイントを超えると
        // `PiperError::InvalidArgument` を返す (`SsmlParser::try_parse`、#1080)。
        // Python の `synthesize_stream_raw` と同じく、SSML を検出する前に
        // 制御文字 (Unicode Cc) を除く (`docs/spec/input-sanitize-contract.toml`)。
        // 除かないと U+001C<speak>… が平文として読まれる。
        let text = crate::streaming::strip_control_chars(text);
        let text = text.as_ref();
        if crate::ssml::SsmlParser::is_ssml(text) {
            return crate::segments::synthesize_ssml(
                text,
                self.config.audio.sample_rate,
                params.sentence_silence,
                |part, rate| {
                    let mut segment_params = params.clone();
                    segment_params.length_scale *= rate;
                    self.synthesize_plain(part, &segment_params, false)
                },
            );
        }
        Ok(self.synthesize_plain_sentences(text, params)?.result)
    }

    /// 制御文字を除いた SSML でない `text` を文ごとに合成してつなぐ
    /// ([`crate::segments::synthesize_text_sentences`]、Issue #1503)。
    fn synthesize_plain_sentences(
        &mut self,
        text: &str,
        params: &SynthesisParams,
    ) -> Result<crate::segments::JoinedSentences, PiperError> {
        crate::segments::synthesize_text_sentences(
            text,
            self.config.audio.sample_rate,
            params.sentence_silence,
            |sentence, input_is_short| self.synthesize_plain(sentence, params, input_is_short),
        )
    }

    /// [`Self::synthesize_with_params`] と同じ音声と、その音声に対する音素
    /// タイミングを返す (Issue #1503)。
    ///
    /// タイミングは文ごとの durations から作り、各文のエントリを、その文より
    /// 前に出したサンプル数 (前の文の音声と文末の無音) と、その文の
    /// Strategy C の先頭の無音の分だけ後ろにずらす。`total_duration_ms` は
    /// 返す音声の長さ (最後の文の無音を含む)
    /// (`docs/spec/phoneme-timing-contract.toml` `[concatenation]`)。
    /// PAD / BOS / EOS のエントリは出さない (`[calculation.special_ids]`)。
    ///
    /// タイミングが `None` になるのは、どの文の推論も durations を返さない
    /// とき (モデルに durations 出力が無い、`params.phoneme_silence` で区切った
    /// 合成など) と、SSML の入力 (segment と break を 1 本の音素列に対応
    /// させられない) のとき。
    ///
    /// # Errors
    ///
    /// [`Self::synthesize_with_params`] と同じ。
    pub fn synthesize_with_timing(
        &mut self,
        text: &str,
        params: &SynthesisParams,
    ) -> Result<(SynthesisResult, Option<crate::timing::TimingResult>), PiperError> {
        crate::scales::validate_scales(params.noise_scale, params.length_scale, params.noise_w)?;
        let text = crate::streaming::strip_control_chars(text);
        let text = text.as_ref();
        if crate::ssml::SsmlParser::is_ssml(text) {
            return Ok((self.synthesize_checked(text, params)?, None));
        }
        let joined = self.synthesize_plain_sentences(text, params)?;
        let timing = sentences_timing(&joined, &self.config)?;
        Ok((joined.result, timing))
    }

    /// 1 つの入力 (発話) の中の 1 文を合成する (Issue #1421)
    ///
    /// Strategy C (短テキストの音声前後の無音) を `text` ではなく
    /// `input_is_short` で決める。`input_is_short` は文を含む入力全体に
    /// [`crate::short_text::is_short_text`] を当てた結果で、同じ入力の
    /// 全部の文に同じ値を渡す。長い入力の中の短い文には無音を付けない
    /// (Python `PiperVoice.synthesize_stream_raw` と同じ)。Strategy A / B は
    /// 文の phoneme IDs で決まるので文ごとのまま。
    ///
    /// `text` が `<speak>` の SSML なら [`Self::synthesize_with_params`] と
    /// 同じ SSML 経路で合成し、`input_is_short` は使わない。
    ///
    /// 文の分割を呼び出し側で行い、合成も 1 文ずつ呼び出し側で回す場合
    /// (CLI の JSONL `text` 行など) に使う。iterator で足りるなら
    /// [`Self::synthesize_stream`] / [`Self::synthesize_sentences`] を使う。
    ///
    /// # Errors
    ///
    /// `params` の scale が契約の範囲外 ([`crate::scales`]) なら、推論前に
    /// `PiperError::InvalidArgument` (`piper-plus: scales: <code>`) を返す。
    pub fn synthesize_sentence_of_input(
        &mut self,
        text: &str,
        params: &SynthesisParams,
        input_is_short: bool,
    ) -> Result<SynthesisResult, PiperError> {
        crate::scales::validate_scales(params.noise_scale, params.length_scale, params.noise_w)?;
        self.synthesize_sentence_checked(text, params, input_is_short)
    }

    /// [`Self::synthesize_sentence_of_input`] から scale の範囲検査を除いたもの。
    ///
    /// 範囲を 1 回だけ検査したストリーム ([`Self::synthesize_stream`]) が文ごとに使う。
    fn synthesize_sentence_checked(
        &mut self,
        text: &str,
        params: &SynthesisParams,
        input_is_short: bool,
    ) -> Result<SynthesisResult, PiperError> {
        // synthesize_with_params と同じく、SSML を検出する前に制御文字を除く
        // (`docs/spec/input-sanitize-contract.toml`、#1080)。
        let text = crate::streaming::strip_control_chars(text);
        let text = text.as_ref();
        if crate::ssml::SsmlParser::is_ssml(text) {
            return self.synthesize_checked(text, params);
        }
        self.synthesize_plain(text, params, input_is_short)
    }

    /// SSML でないテキストを合成し、`is_short` なら Strategy C の無音を付ける。
    /// SSML の segment は false で呼ぶ (segment には短文パディングを付けない、#1080)。
    fn synthesize_plain(
        &mut self,
        text: &str,
        params: &SynthesisParams,
        is_short: bool,
    ) -> Result<SynthesisResult, PiperError> {
        // Strategy C は音声レベルで適用する (下の 7 番)。
        //
        // ここでは `wrap_short_text_ssml(text)` を呼んで、その SSML 文字列を
        // phonemizer に渡していた。`phonemize_with_prosody` は SSML を
        // 解釈しないので、`<speak>` `<break` `time=` が**英語として読み上げ
        // られていた** (issue #694)。`--timing json` の音素列に
        // `s p ˈ i ː k` (= speak) / `b ɹ ˈ e ɪ k` (= break) /
        // `t ˈ a ɪ m` (= time) が現れることで発覚した。
        //
        // contract (`[ssml_injection].silence_pad_ms`) は無音を「短テキスト
        // **音声**の前後に付与する」と規定しており、C# / Python も音声側で
        // 実装している。テキストラッパは SSML パーサを持つパイプライン向けの
        // 別 API として残す。
        //
        // 判定 (`is_short`) は呼び出し側が渡す。1 文の合成なら `text` 自身、
        // ストリームなら入力全体の判定 (Issue #1421)。SSML の segment は
        // false (#1080)。

        // --phoneme-silence のキーが別名なら、音素化・推論の前にエラー
        // (`docs/spec/phoneme-alias-contract.toml` `[phoneme_silence]`)。
        // 文ごと・SSML の segment ごとに通るが、最初の文で止まる。
        self.config.check_phoneme_silence(&params.phoneme_silence)?;

        // 指定された言語が language_id_map に無ければ音素化の前にエラー
        // (Issue #1019)。pt-BR / pt-PT などは map の "pt" の ID (Issue #1399)。
        // map の無いモデルは None (ID を渡さない)。
        // `Some("")` は指定なし (自動判定) と同じ (Issue #1399)。
        let language_override =
            piper_plus_g2p::language_code::specified(params.language_override.as_deref());
        let override_language_id = match language_override {
            Some(code) => self.resolve_caller_language_id(code)?,
            None => None,
        };
        // A numeric id the caller gave is checked against the model's
        // languages before phonemizing (`SynthesisParams::language_id`).
        let caller_language_id = match params.language_id {
            Some(id) => Some(self.check_caller_language_id(id)?),
            None => None,
        };

        // 1-4. 音素化して IDs (BOS/EOS/PAD 込み) と ID ごとの prosody 行にする。
        //      language_override があればラテン文字をその言語として読む。
        let (ids, prosody_tensor) = text_to_ids_and_prosody(
            self.phonemizer.as_ref(),
            &self.config,
            text,
            language_override,
        )?;

        // 5. language_id: language_override があれば上で引いた ID (map に無い
        //    コードはすでにエラー、pt-BR / pt-PT は "pt")。無ければテキストの
        //    最初の言語セグメントを検出した言語を language_id_map から引く
        //    (map に無い言語は 0)。config の num_languages では決めない
        //    (`docs/spec/onnx-io-signature.toml` [runtime_feed] lid /
        //    `config_gates_load = false`): num_languages の無い config でも、
        //    グラフが lid を宣言していれば言語の id を渡す。map が無ければ
        //    引くものが無いので None (engine は宣言された lid に 0 を渡す)。
        //    呼び出し側が数値の ID を指定していれば、それが勝つ
        //    (`SynthesisParams::language_id`。map が無く N <= 1 なら None)。
        let language_id = match (caller_language_id, language_override) {
            (Some(id), _) => id,
            (None, Some(_)) => override_language_id,
            (None, None) if self.config.language_id_map.is_empty() => None,
            (None, None) => Some(
                self.config
                    .language_id_map
                    .get(self.detect_language(text))
                    .copied()
                    .unwrap_or(0),
            ),
        };

        // 6. Build request and run inference
        let request = SynthesisRequest {
            phoneme_ids: ids,
            prosody_features: prosody_tensor,
            speaker_id: params.speaker_id,
            speaker_embedding: params.speaker_embedding.clone(),
            language_id,
            noise_scale: params.noise_scale,
            length_scale: params.length_scale,
            noise_w: params.noise_w,
        };

        let mut result = crate::segments::synthesize_phoneme_silence(
            &request,
            &params.phoneme_silence,
            &self.config.phoneme_id_map,
            self.config.audio.sample_rate,
            |phrase| self.engine.synthesize_inner(phrase),
        )?;

        // 7. Strategy C: 短テキストの音声前後に無音を挿入する。
        //    durations / phoneme_ids は合成された音声に対応したままなので、
        //    timing のオフセットはこのパッドを含まない。呼び出し側が timing を
        //    ストリーム位置として使う場合はパッド分を足す必要がある — それは
        //    #697 の扱いで、ここで暗黙に混ぜない。
        if is_short {
            apply_short_text_silence(&mut result);
        }

        Ok(result)
    }

    /// テキストを文単位で合成するストリーム (Issue #1126)
    ///
    /// `text` を [`crate::streaming::split_sentences`] で文に分け、返した
    /// iterator の `next()` 1 回ごとに 1 文を合成して 1 チャンクを返す。
    /// ストリームを作った時点では何も合成しない。入力全体をまとめて合成する
    /// ことはないので、最初のチャンクは 1 文ぶんの推論だけで出る。SSML の
    /// `<speak>` envelope は 1 文として扱う。
    ///
    /// Strategy C (短テキストの音声前後の無音) は `text` 全体で 1 回だけ
    /// 判定し、全部のチャンクに同じ結果を当てる (Issue #1421、Python
    /// `PiperVoice.synthesize_stream_raw` と同じ)。長い入力の中の短い文には
    /// 無音を付けない。Strategy A / B は文ごと。
    ///
    /// 合成に失敗した文ではそのエラーを返し、以降の文は合成しない。
    /// `params` の scale が契約の範囲外 ([`crate::scales`]) なら、最初の
    /// `next()` がその `PiperError::InvalidArgument` を返して終わる (文が
    /// 1 つも無い入力でも同じ)。範囲はストリームを作るときに 1 回だけ検査する。
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let params = SynthesisParams::default();
    /// for chunk in voice.synthesize_stream("一文目です。二文目です。", &params) {
    ///     let chunk = chunk?;
    ///     sink.write_chunk(&chunk.result.audio, chunk.result.sample_rate)?;
    /// }
    /// ```
    pub fn synthesize_stream(
        &mut self,
        text: &str,
        params: &SynthesisParams,
    ) -> crate::streaming::SentenceStream<'_, SynthesisResult> {
        // Python `synthesize_stream_raw` と同じく、制御文字を除いてから
        // Strategy C の判定と文の分割をする (input-sanitize-contract、#1080)。
        let text = crate::streaming::strip_control_chars(text);
        let input_is_short = crate::short_text::is_short_text(&text);
        self.stream_input(
            crate::streaming::split_sentences(&text),
            params,
            input_is_short,
        )
    }

    /// 呼び出し側が分けた文を 1 文ずつ合成するストリーム
    ///
    /// [`Self::synthesize_stream`] と同じだが、文の分割を呼び出し側で行う
    /// (文ごとにカスタム辞書を当てる場合など)。`sentences` の 1 要素が
    /// 1 回の合成・1 チャンクになる。
    ///
    /// `sentences` の並び全体を 1 つの入力 (発話) として扱い、Strategy C は
    /// 文を空白でつないだテキストで 1 回だけ判定して全部のチャンクに当てる
    /// (Issue #1421。空白は判定の文字数に入らないので、分ける前の入力で
    /// 判定するのと同じ)。別々の入力 (バッチの各行など) は別々に呼ぶ。
    pub fn synthesize_sentences(
        &mut self,
        sentences: Vec<String>,
        params: &SynthesisParams,
    ) -> crate::streaming::SentenceStream<'_, SynthesisResult> {
        let input_is_short = crate::short_text::is_short_text(&sentences.join(" "));
        self.stream_input(sentences, params, input_is_short)
    }

    /// 1 つの入力の文を、入力全体の Strategy C 判定で 1 文ずつ合成する。
    fn stream_input(
        &mut self,
        sentences: Vec<String>,
        params: &SynthesisParams,
        input_is_short: bool,
    ) -> crate::streaming::SentenceStream<'_, SynthesisResult> {
        let params = params.clone();
        // 範囲外なら最初の next() でエラーを返す。文が 1 つも無いと closure が
        // 呼ばれないので、そのときはエラーを返すための空の文を 1 つ置く。
        let mut scale_error =
            crate::scales::validate_scales(params.noise_scale, params.length_scale, params.noise_w)
                .err();
        let sentences = if scale_error.is_some() && sentences.is_empty() {
            vec![String::new()]
        } else {
            sentences
        };
        crate::streaming::SentenceStream::new(sentences, move |sentence| {
            if let Some(e) = scale_error.take() {
                return Err(e);
            }
            self.synthesize_sentence_checked(sentence, &params, input_is_short)
        })
    }

    /// テキストを音声に変換 (旧 API)
    ///
    /// `language_override` を指定すると、phonemizer の自動検出を上書きして
    /// 指定言語の language_id を使用する。多言語モデルで特定言語を強制する場合に使用。
    #[deprecated(
        since = "1.14.0",
        note = "Use `synthesize_with_params()` with `SynthesisParams` instead"
    )]
    pub fn synthesize_text(
        &mut self,
        text: &str,
        speaker_id: Option<i64>,
        language_override: Option<&str>,
        noise_scale: f32,
        length_scale: f32,
        noise_w: f32,
    ) -> Result<SynthesisResult, PiperError> {
        self.synthesize_with_params(
            text,
            &SynthesisParams {
                speaker_id,
                language_override: language_override.map(String::from),
                noise_scale,
                length_scale,
                noise_w,
                ..Default::default()
            },
        )
    }

    /// テキストを音素化して phoneme IDs を返す (ONNX 推論なし)
    ///
    /// `--test-mode` (CI用) で phonemization パイプラインのみ検証する場合に使用。
    pub fn phonemize_to_ids(&self, text: &str) -> Result<Vec<i64>, PiperError> {
        self.phonemize_to_ids_with_language(text, None)
    }

    /// [`Self::phonemize_to_ids`] で、`language` を指定した場合は
    /// [`SynthesisParams::language_override`] と同じくラテン文字をその言語として読む。
    /// モデルの `language_id_map` に無いコード、map の無いモデルでどの G2P も
    /// 読まないコードは [`PiperError::UnsupportedLanguage`] (合成と同じ)。
    /// `Some("")` は `None` と同じ (自動判定)。
    pub fn phonemize_to_ids_with_language(
        &self,
        text: &str,
        language: Option<&str>,
    ) -> Result<Vec<i64>, PiperError> {
        // The same check as synthesis: a code the model's language_id_map
        // lacks, or no G2P reads on a map-less model, is an error (Issue
        // #1019, `[language_resolution]` no_map_unknown_text_code), and "" is
        // no language (#1399).
        let language = piper_plus_g2p::language_code::specified(language);
        if let Some(code) = language {
            self.resolve_caller_language_id(code)?;
        }
        let (ids, _prosody) =
            text_to_ids_and_prosody(self.phonemizer.as_ref(), &self.config, text, language)?;
        Ok(ids)
    }

    /// 複数文を並列で音素化して phoneme IDs 列を返す (Issue #383 Phase 1)
    ///
    /// 各文に対する [`Self::phonemize_to_ids`] を `std::thread::scope` で
    /// 並列実行する。出力は入力と同じ順序を保つ。
    ///
    /// 並列度は環境変数 `PIPER_PLUS_G2P_PARALLELISM` で制御可能
    /// ([`resolve_g2p_parallelism`] 参照)。1 文時 / `parallelism=1` 時は
    /// スレッドを一切 spawn せず、`phonemize_to_ids` を順次呼び出すだけ。
    ///
    /// # Examples
    /// ```ignore
    /// let sentences = piper_plus::streaming::split_sentences(text);
    /// let id_lists: Vec<Result<Vec<i64>, _>> = voice.phonemize_sentences_to_ids(&sentences);
    /// for ids in id_lists.into_iter().flatten() {
    ///     // ORT 推論は順次 (engine は &mut self)
    ///     let request = SynthesisRequest { phoneme_ids: ids, ..Default::default() };
    ///     let _ = voice_engine.synthesize(&request)?;
    /// }
    /// ```
    pub fn phonemize_sentences_to_ids<S: AsRef<str> + Sync>(
        &self,
        sentences: &[S],
    ) -> Vec<Result<Vec<i64>, PiperError>> {
        let parallelism = resolve_g2p_parallelism(sentences.len());
        map_sentences_parallel(sentences, parallelism, |s| {
            self.phonemize_to_ids(s.as_ref())
        })
    }

    /// ZH-EN code-switching dispatch (Issue #384) を有効/無効化する。
    ///
    /// 多言語モデルで `[zh, en, *]` パターンの英語セグメントを中国語の
    /// loanword 経路に流すかを制御する。デフォルトは `true` (有効)。
    /// `false` に設定すると v1.11 と同じ CMU 直行動作に戻る。
    /// 単言語 phonemizer (例: 日本語のみ) では no-op。
    pub fn set_zh_en_dispatch(&mut self, enabled: bool) {
        self.phonemizer.set_zh_en_dispatch(enabled);
    }

    /// ZH-EN dispatch が現在有効かを返す。
    pub fn is_zh_en_dispatch_enabled(&self) -> bool {
        self.phonemizer.is_zh_en_dispatch_enabled()
    }

    /// テキストを WAV ファイルに出力 (scales は指定なしとして扱う)
    ///
    /// scales を受け取らないので、config.json の `inference` 節、無ければ
    /// 既定値 0.4 / 1.0 / 0.5 で合成する ([`Self::resolve_scales`]、Issue #1071)。
    /// 合成は [`Self::synthesize_with_params`] と同じく文ごとで、各文の後に
    /// 既定の 0.2 秒の無音が入る (Issue #1503)。
    pub fn text_to_wav_file(
        &mut self,
        text: &str,
        output: &Path,
        speaker_id: Option<i64>,
        speaker_embedding: Option<Vec<f32>>,
    ) -> Result<SynthesisResult, PiperError> {
        let params = SynthesisParams {
            speaker_id,
            speaker_embedding,
            ..Default::default()
        }
        .with_scales(self.resolve_scales(None, None, None));
        let result = self.synthesize_with_params(text, &params)?;
        crate::audio::write_wav(output, result.sample_rate, &result.audio)?;
        Ok(result)
    }

    /// テキストの主要言語を検出する。
    ///
    /// 多言語/バイリンガルモデルの場合、`MultilingualPhonemizer` の
    /// `detect_primary_language` を使用して最初の言語セグメントを検出。
    /// 単言語モデルの場合は phonemizer の `language_code()` にフォールバック。
    fn detect_language(&self, text: &str) -> &str {
        self.phonemizer.detect_primary_language(text)
    }

    /// JapanesePhonemizer を生成する (piper-plus-g2p)。
    ///
    /// `naist-jdic` feature が有効なら bundled 辞書を使用し、
    /// 無効なら `dictionary_manager::ensure_dictionary()` で外部辞書を
    /// 自動検索・ダウンロードする。
    #[cfg(feature = "japanese")]
    fn create_japanese_phonemizer()
    -> Result<piper_plus_g2p::japanese::JapanesePhonemizer, PiperError> {
        #[cfg(feature = "naist-jdic")]
        {
            piper_plus_g2p::japanese::JapanesePhonemizer::new_bundled().map_err(PiperError::from)
        }
        #[cfg(not(feature = "naist-jdic"))]
        {
            // Try dictionary_manager first (searches standard paths + auto-download)
            match crate::dictionary_manager::ensure_dictionary() {
                Ok(dict_path) => {
                    tracing::info!("Using OpenJTalk dictionary from {}", dict_path.display());
                    piper_plus_g2p::japanese::JapanesePhonemizer::new_with_dict(&dict_path)
                        .map_err(PiperError::from)
                }
                Err(e) => {
                    tracing::warn!(
                        "dictionary_manager failed ({}), falling back to JapanesePhonemizer::new()",
                        e
                    );
                    // Fall back to jpreprocess's own dictionary search
                    piper_plus_g2p::japanese::JapanesePhonemizer::new().map_err(PiperError::from)
                }
            }
        }
    }

    /// ORT warmup をこの Voice インスタンスで実行する。
    pub fn warmup(&mut self, runs: usize) -> Result<(), PiperError> {
        self.engine.warmup(runs)
    }

    /// config への参照を返す
    pub fn config(&self) -> &VoiceConfig {
        &self.config
    }

    /// 推論に渡す scales を決める (Issue #1071)。
    ///
    /// 呼び出し側が明示した値 (`Some`) > config.json の `inference` 節
    /// (`noise_w` が無ければ旧キー `noise_scale_w`) > 既定値 0.4 / 1.0 / 0.5
    /// ([`crate::config::resolve_scales`])。明示した値が既定値と同じでも明示が
    /// 勝つ。結果は [`SynthesisParams::with_scales`] で渡す:
    ///
    /// ```ignore
    /// let params = SynthesisParams::default()
    ///     .with_scales(voice.resolve_scales(None, Some(1.2), None));
    /// let result = voice.synthesize_with_params("こんにちは", &params)?;
    /// ```
    pub fn resolve_scales(
        &self,
        noise_scale: Option<f32>,
        length_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> crate::config::Scales {
        self.config
            .resolve_scales(noise_scale, length_scale, noise_w)
    }

    /// engine への参照を返す
    pub fn engine(&self) -> &OnnxEngine {
        &self.engine
    }
}

// ---------------------------------------------------------------------------
// ヘルパー関数
// ---------------------------------------------------------------------------

/// Strategy C: 短テキストの合成結果の音声前後に無音を足し、先頭に足した
/// 無音の秒数を `leading_silence_seconds` に書く
/// (`docs/spec/short-text-contract.toml` `[ssml_injection]`)。
///
/// `PiperVoice` が短い入力の文ごとに呼ぶ本番経路。偽の推論結果で timing の
/// 経路を通せるよう切り出してある (`tests/test_post_trim_timing_offset.rs`)。
///
/// Public only for those tests; the synthesis entry points apply it.
#[doc(hidden)]
pub fn apply_short_text_silence(result: &mut SynthesisResult) {
    let before = result.audio.len();
    result.audio = crate::short_text::pad_silence_for_short_text(&result.audio, result.sample_rate);
    result.audio_seconds = result.audio.len() as f64 / f64::from(result.sample_rate);
    // Half the inserted silence sits in FRONT of the speech, so every
    // timing entry is that much later in the stream the caller
    // receives. Publishing the amount lets the CLI shift them; not
    // publishing it would make short-text timing read 300 ms early.
    let inserted = result.audio.len().saturating_sub(before);
    result.leading_silence_seconds = (inserted / 2) as f64 / f64::from(result.sample_rate);
}

/// 1 回の合成 (1 文) の結果から音素タイミングを作る。durations が無ければ
/// `None`。
///
/// 音素名は config の `phoneme_id_map` から逆引きし (issue #656)、ID 列は
/// 実際に推論へ渡した `result.phoneme_ids` を使う (Strategy A の padding が
/// 前方に pad を足して index をずらすため、テキストから音素化し直すのは誤り)。
/// 長さが合わなければ位置のプレースホルダにする。フレームは
/// `audio.hop_size` サンプル (#1084)。PAD / BOS / EOS の entry は walk の後に
/// 落とす (`docs/spec/phoneme-timing-contract.toml` `[calculation.special_ids]`)。
/// Strategy C の先頭の無音 (`leading_silence_seconds`) の分だけ entry を後ろに
/// ずらし (#694)、post-trim が音声の先頭から削ったサンプル
/// (`front_trim_samples`) の分だけ前にずらす (#1447)。entry は
/// `result.audio` の中の位置を指す。`total_duration_ms` は `result.audio` の長さ。
pub fn synthesis_timing(
    result: &SynthesisResult,
    config: &VoiceConfig,
) -> Result<Option<crate::timing::TimingResult>, PiperError> {
    let Some(ref durations) = result.durations else {
        return Ok(None);
    };
    // 別名のキーは逆引きの候補にしない (`docs/spec/phoneme-alias-contract.toml`
    // `[reverse_map]`)。キーを並べて最初を採るため、飛ばさないと PAD が `!`、
    // `#` の ID が空白、ɐ̃ の ID が `ã` になる。
    let (tokens, resolved) = crate::timing::resolve_timing_tokens(
        result.phoneme_ids.as_deref(),
        durations.len(),
        &config.phoneme_id_map_without_aliases(),
        None,
    );
    if !resolved {
        // 長さが合わないなら対応が取れない。誤った音素名を出すより
        // プレースホルダのほうが害が小さい。
        tracing::warn!(
            "phoneme id count ({:?}) differs from durations ({}); \
             falling back to positional labels because the \
             id-to-duration alignment cannot be trusted",
            result.phoneme_ids.as_deref().map(<[i64]>::len),
            durations.len()
        );
    }
    let mut timing = crate::timing::durations_to_timing(
        durations,
        &tokens,
        result.sample_rate,
        config.audio.resolved_hop_size() as usize,
    )?;
    if let Some(ids) = result.phoneme_ids.as_deref() {
        crate::timing::drop_special_id_entries(&mut timing, ids);
    }
    // total は「呼び出し元が受け取るストリームの長さ」(cursor の合計は trim
    // された padding / EOS 区間も数えて実 WAV を超える。#660 / #662)。
    timing.total_duration_ms = result.audio.len() as f64 / f64::from(result.sample_rate) * 1000.0;
    // Strategy C の無音は音声の前に置かれるので、entry をその分後ろにずらす。
    // durations はモデルの音声 (post-trim の前) を歩いているので、post-trim
    // が先頭から削ったサンプル (Strategy A の BOS + 前の pad) の分だけ前に
    // ずらす (`docs/spec/phoneme-timing-contract.toml`
    // `[calculation.post_trim_offset]`、#1447)。
    // total は無音を含む trim 後の audio から取っているので足さない。
    let sample_rate = f64::from(result.sample_rate);
    let lead_samples = result.leading_silence_seconds * sample_rate;
    let offset_ms = (lead_samples - result.front_trim_samples as f64) / sample_rate * 1000.0;
    if offset_ms != 0.0 {
        for entry in &mut timing.phonemes {
            entry.start_ms += offset_ms;
            entry.end_ms += offset_ms;
        }
    }
    Ok(Some(timing))
}

/// 文ごとに合成してつないだ音声 ([`crate::segments::synthesize_text_sentences`])
/// の音素タイミング (`docs/spec/phoneme-timing-contract.toml`
/// `[concatenation]`、Issue #1503)。
///
/// 各文の entry ([`synthesis_timing`]) を、その文より前に出したサンプル数
/// (`SentenceUnit::offset_samples`) の分だけ後ろにずらしてつなぐ。
/// `total_duration_ms` はつないだ音声の長さ (最後の文の無音を含む)。
/// durations を返した文が 1 つも無ければ `None`。
///
/// Public only so that `tests/test_nonstreaming_sentences.rs` can check the
/// offsets with a fake model; use [`PiperVoice::synthesize_with_timing`].
#[doc(hidden)]
pub fn sentences_timing(
    joined: &crate::segments::JoinedSentences,
    config: &VoiceConfig,
) -> Result<Option<crate::timing::TimingResult>, PiperError> {
    let sample_rate = joined.result.sample_rate;
    let mut phonemes = Vec::new();
    let mut any = false;
    for unit in &joined.units {
        let Some(timing) = synthesis_timing(&unit.result, config)? else {
            continue;
        };
        any = true;
        let offset_ms = unit.offset_samples as f64 / f64::from(sample_rate) * 1000.0;
        phonemes.extend(timing.phonemes.into_iter().map(|mut entry| {
            entry.start_ms += offset_ms;
            entry.end_ms += offset_ms;
            entry
        }));
    }
    if !any {
        return Ok(None);
    }
    Ok(Some(crate::timing::TimingResult {
        phonemes,
        total_duration_ms: joined.result.audio.len() as f64 / f64::from(sample_rate) * 1000.0,
        sample_rate,
    }))
}

/// テキストを、モデルに渡す phoneme IDs と `prosody_features` 行に変換する
/// (ONNX 推論なし)。
///
/// [`PiperVoice::synthesize_with_params`] と
/// [`PiperVoice::phonemize_to_ids_with_language`] が使う経路そのもの。
/// `phonemizer` は [`PiperVoice::create_phonemizer`] で `config` から作ったもの、
/// `language` は [`SynthesisParams::language_override`] と同じ意味: 指定すると、
/// 多言語モデルではラテン文字のテキストをその言語として読む (es / fr / pt / sv は
/// 文字種だけでは英語と区別できないため、指定がないと英語として音素化される)。
///
/// 戻り値の prosody は ID ごとに 1 行 (`[a1, a2, a3]`)。BOS / PAD / EOS と
/// prosody の無い音素は `[0, 0, 0]`。どの行にも prosody が無ければ `None`。
pub fn text_to_ids_and_prosody(
    phonemizer: &dyn Phonemizer,
    config: &VoiceConfig,
    text: &str,
    language: Option<&str>,
) -> Result<(Vec<i64>, Option<Vec<crate::phonemize::ProsodyFeature>>), PiperError> {
    // 1. Phonemize: テキストをトークン列 + プロソディ情報 + 文末トークンに変換
    let (tokens, prosody, eos) = phonemizer.phonemize_with_eos(text, language)?;

    // 2-4. IDs (BOS/EOS/PAD 込み) と ID ごとの prosody 行にする
    tokens_to_ids_and_prosody(phonemizer, config, &tokens, &prosody, &eos)
}

/// [`text_to_ids_and_prosody`] の音素化より後: `phonemizer` が返したトークン列・
/// prosody・文末トークン (`Phonemizer::phonemize_with_eos` の戻り値) を、モデルに
/// 渡す phoneme IDs と `prosody_features` 行にする。
///
/// IDs は学習データの並び (`piper_train.tools.prepare_multilingual_dataset` の
/// `_post_process_ids`): `BOS, PAD, (id, PAD)..., EOS`。トークンは phonemizer が
/// 返す形 (多文字トークンは PUA 1 文字) で `phoneme_id_map` を引く。
/// `tests/fixtures/g2p/encode_training_layout.json` の golden で検査する
/// (`tests/test_encode_training_layout.rs`、Issue #1066)。
pub fn tokens_to_ids_and_prosody(
    phonemizer: &dyn Phonemizer,
    config: &VoiceConfig,
    tokens: &[String],
    prosody: &[Option<crate::phonemize::ProsodyInfo>],
    eos: &str,
) -> Result<(Vec<i64>, Option<Vec<crate::phonemize::ProsodyFeature>>), PiperError> {
    // 2. Convert tokens to IDs using phoneme_id_map (ID ごとに 1 行)
    let phoneme_id_map = phonemizer
        .get_phoneme_id_map()
        .unwrap_or(&config.phoneme_id_map);
    let (ids, prosody_feats) = tokens_to_ids_and_rows(tokens, prosody, phoneme_id_map);

    // 3. Post-process IDs (BOS/EOS/padding insertion, language-specific)
    let (ids, prosody_feats) =
        phonemizer.post_process_ids_with_eos(ids, prosody_feats, phoneme_id_map, eos);

    // 4. Build prosody tensor from post-processed features
    Ok((ids, build_prosody_tensor(&prosody_feats)))
}

/// トークン列を phoneme IDs と ID ごとの prosody 行にする。
///
/// 1 トークンが複数 ID になるときは、その全 ID に同じ行を付ける。学習データ
/// (`piper_train.tools.prepare_multilingual_dataset` の `_phonemize_single`) と
/// Python ランタイム (`_lookup_phoneme_ids_and_rows`) の並べ方。map に無い
/// トークンは、その prosody 行ごと捨てて警告を出す (学習データ・Python / C++ /
/// C# ランタイムと同じ。捨てたトークンの後に PAD は付かない。Issue #1066)。
fn tokens_to_ids_and_rows(
    tokens: &[String],
    prosody: &[Option<crate::phonemize::ProsodyInfo>],
    phoneme_id_map: &crate::config::PhonemeIdMap,
) -> (Vec<i64>, Vec<Option<crate::phonemize::ProsodyFeature>>) {
    let features = prosody_to_optional_features(prosody);
    let mut ids = Vec::with_capacity(tokens.len());
    let mut rows = Vec::with_capacity(tokens.len());
    for (i, token) in tokens.iter().enumerate() {
        let Some(id_list) = phoneme_id_map.get(token) else {
            tracing::warn!("Missing phoneme from id map: {token}");
            continue;
        };
        let row = features.get(i).copied().flatten();
        ids.extend_from_slice(id_list);
        rows.extend(std::iter::repeat_n(row, id_list.len()));
    }
    (ids, rows)
}

/// ProsodyInfo 列を Option<ProsodyFeature> 列に変換する。
///
/// `synthesize_text` で phonemizer の `post_process_ids` に渡すための中間形式。
fn prosody_to_optional_features(
    prosody: &[Option<crate::phonemize::ProsodyInfo>],
) -> Vec<Option<crate::phonemize::ProsodyFeature>> {
    prosody
        .iter()
        .map(|p| p.map(|info| [info.a1, info.a2, info.a3]))
        .collect()
}

/// Optional prosody features を ONNX 入力用の Vec<[i32; 3]> に変換する。
///
/// いずれかの要素が Some なら全体を Some(Vec) として返す。
/// 全要素が None なら None を返す (prosody テンソル不要)。
fn build_prosody_tensor(
    features: &[Option<crate::phonemize::ProsodyFeature>],
) -> Option<Vec<crate::phonemize::ProsodyFeature>> {
    if features.iter().any(|p| p.is_some()) {
        Some(features.iter().map(|p| p.unwrap_or([0, 0, 0])).collect())
    } else {
        None
    }
}

/// ProsodyInfo 列から ONNX 入力用の Option<Vec<[i32; 3]>> に直接変換する。
///
/// `prosody_to_optional_features` + `build_prosody_tensor` を 1 パスに統合。
/// 中間の `Vec<Option<[i32; 3]>>` を生成せず、いずれかが Some なら
/// Some(Vec<[i32; 3]>) を返す。全て None なら None を返す。
#[cfg(test)]
fn build_prosody_direct(
    prosody: &[Option<crate::phonemize::ProsodyInfo>],
) -> Option<Vec<crate::phonemize::ProsodyFeature>> {
    if prosody.iter().any(|p| p.is_some()) {
        Some(
            prosody
                .iter()
                .map(|p| match p {
                    Some(info) => [info.a1, info.a2, info.a3],
                    None => [0, 0, 0],
                })
                .collect(),
        )
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// テスト
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PhonemeType;
    use crate::engine::SynthesisRequest;
    use crate::phonemize::ProsodyInfo;
    use std::collections::HashMap;

    /// Helper: extract PiperError from a Result, panicking if Ok.
    fn expect_err<T>(result: Result<T, PiperError>) -> PiperError {
        match result {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        }
    }

    // -----------------------------------------------------------------------
    // 1. PiperVoice::load fails gracefully with missing model file
    // -----------------------------------------------------------------------
    #[test]
    fn test_load_fails_with_missing_model() {
        let result = PiperVoice::load(Path::new("/nonexistent/model.onnx"), None, "cpu");
        let err = expect_err(result);
        // config が見つからないためエラーになる
        let msg = format!("{err}");
        assert!(
            msg.contains("config") || msg.contains("not found") || msg.contains("Config"),
            "unexpected error message: {msg}"
        );
    }

    // -----------------------------------------------------------------------
    // 2. phoneme_type matching logic — all unsupported types return error
    // -----------------------------------------------------------------------
    #[test]
    fn test_unsupported_phoneme_types_fail_when_the_config_is_read() {
        // espeak / text never reach create_phonemizer: the config fails to
        // load with the contract code (#1082), so no phonemizer is guessed.
        for value in ["espeak", "text"] {
            let json = format!(r#"{{"phoneme_type": "{value}", "phoneme_id_map": {{"^": [1]}}}}"#);
            match VoiceConfig::from_json_str(&json) {
                Err(PiperError::InvalidConfig { reason }) => assert!(
                    reason.contains("piper-plus: config: unsupported-phoneme-type"),
                    "{value}: {reason}"
                ),
                other => panic!("{value}: expected InvalidConfig, got: {other:?}"),
            }
        }
    }

    #[test]
    fn test_create_phonemizer_bilingual_empty_language_id_map() {
        // A bilingual config without language_id_map still loads
        // (onnx-io-signature.toml [runtime_feed] config_gates_load = false):
        // the phonemizer reads Japanese and English, as the Python runtime.
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 1,
            num_symbols: 0,
            phoneme_type: PhonemeType::Bilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: HashMap::new(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let phonemizer = PiperVoice::create_phonemizer(&config, None)
            .unwrap_or_else(|e| panic!("bilingual config without language_id_map: {e}"));
        let (tokens, _, _) = phonemizer.phonemize_with_eos("hello", None).unwrap();
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_create_phonemizer_bilingual_success() {
        // Bilingual with populated language_id_map should succeed
        // Uses en+es (no "ja") to avoid NAIST-JDIC dependency in tests
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 330,
            num_symbols: 97,
            phoneme_type: PhonemeType::Bilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: [("en".into(), 0i64), ("es".into(), 1)]
                .into_iter()
                .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let result = PiperVoice::create_phonemizer(&config, None);
        assert!(result.is_ok(), "expected Ok, got: {:?}", result.err());
        let phonemizer = result.unwrap();
        // MultilingualPhonemizer returns default_latin_language as language_code
        assert_eq!(phonemizer.language_code(), "en");
    }

    #[test]
    fn test_create_phonemizer_multilingual_success() {
        // Multilingual with populated language_id_map should succeed
        // Uses en+zh+es+fr+pt (no "ja") to avoid NAIST-JDIC dependency in tests
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 571,
            num_symbols: 173,
            phoneme_type: PhonemeType::Multilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 5,
            language_id_map: [
                ("en".into(), 0i64),
                ("zh".into(), 1),
                ("es".into(), 2),
                ("fr".into(), 3),
                ("pt".into(), 4),
            ]
            .into_iter()
            .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let result = PiperVoice::create_phonemizer(&config, None);
        assert!(result.is_ok(), "expected Ok, got: {:?}", result.err());
        let phonemizer = result.unwrap();
        assert_eq!(phonemizer.language_code(), "en");
    }

    #[test]
    fn test_phonemize_text_uses_the_given_language_for_latin_text() {
        // es / fr / pt cannot be told from English by their letters, so the
        // language passed by the caller must reach the phonemizer.
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 1,
            num_symbols: 0,
            phoneme_type: PhonemeType::Multilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: [("en".into(), 0i64), ("es".into(), 1)]
                .into_iter()
                .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let phonemizer = PiperVoice::create_phonemizer(&config, None).unwrap();
        let (spanish, _) = piper_plus_g2p::Phonemizer::phonemize_with_prosody(
            &piper_plus_g2p::spanish::SpanishPhonemizer::new(),
            "perro grande",
        )
        .unwrap();

        let (tokens, _, _) = phonemizer
            .phonemize_with_eos("perro grande", Some("es"))
            .unwrap();
        assert_eq!(tokens, spanish);
        let (tokens, _, _) = phonemizer.phonemize_with_eos("perro grande", None).unwrap();
        assert_ne!(
            tokens, spanish,
            "without a language, Latin text is read as English"
        );
    }

    #[test]
    fn test_create_phonemizer_multilingual_empty_language_id_map() {
        // A multilingual config without language_id_map still loads
        // (onnx-io-signature.toml [runtime_feed] config_gates_load = false,
        // case lid-without-language-map): the phonemizer segments into the
        // six languages the Python runtime uses, so Latin text is English
        // and kana Japanese.
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 571,
            num_symbols: 173,
            phoneme_type: PhonemeType::Multilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 6,
            language_id_map: HashMap::new(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let phonemizer = PiperVoice::create_phonemizer(&config, None)
            .unwrap_or_else(|e| panic!("multilingual config without language_id_map: {e}"));
        let (tokens, _, _) = phonemizer.phonemize_with_eos("hello", None).unwrap();
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_create_phonemizer_multilingual_default_latin_fallback() {
        // When 'en' is not in language_id_map, should fall back to es/fr/pt
        // Uses zh+es (no "ja" or "en") to test fallback
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 100,
            num_symbols: 100,
            phoneme_type: PhonemeType::Multilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: [("zh".into(), 0i64), ("es".into(), 1)]
                .into_iter()
                .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let result = PiperVoice::create_phonemizer(&config, None);
        assert!(result.is_ok(), "expected Ok, got: {:?}", result.err());
        let phonemizer = result.unwrap();
        // Should fall back to "es" as the default Latin language
        assert_eq!(phonemizer.language_code(), "es");
    }

    #[test]
    fn test_create_phonemizer_multilingual_detect_language() {
        // Test that detect_primary_language works through the trait
        // Uses en+zh (no "ja") to avoid NAIST-JDIC dependency
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 330,
            num_symbols: 97,
            phoneme_type: PhonemeType::Bilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: [("en".into(), 0i64), ("zh".into(), 1)]
                .into_iter()
                .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        let phonemizer = PiperVoice::create_phonemizer(&config, None).unwrap();
        // English text should be detected as "en"
        assert_eq!(phonemizer.detect_primary_language("Hello world"), "en");
        // Chinese text should be detected as "zh"
        assert_eq!(phonemizer.detect_primary_language("你好世界"), "zh");
    }

    // -----------------------------------------------------------------------
    // 3. language_id determination
    // -----------------------------------------------------------------------
    #[test]
    fn test_language_id_single_language_no_lid() {
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 1,
            num_symbols: 0,
            phoneme_type: PhonemeType::OpenJTalk,
            phoneme_id_map: HashMap::new(),
            num_languages: 1,
            language_id_map: HashMap::new(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        // Single language: needs_lid() should return false
        assert!(!config.needs_lid());
        assert!(!config.is_multilingual());
    }

    #[test]
    fn test_language_id_multilingual_needs_lid() {
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 571,
            num_symbols: 173,
            phoneme_type: PhonemeType::Multilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 6,
            language_id_map: [
                ("ja".into(), 0i64),
                ("en".into(), 1),
                ("zh".into(), 2),
                ("es".into(), 3),
                ("fr".into(), 4),
                ("pt".into(), 5),
            ]
            .into_iter()
            .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        assert!(config.needs_lid());
        assert_eq!(config.language_id_map.get("ja"), Some(&0));
        assert_eq!(config.language_id_map.get("en"), Some(&1));
        assert_eq!(config.language_id_map.get("zh"), Some(&2));
        // Unknown language falls back to 0
        assert_eq!(config.language_id_map.get("ko").copied().unwrap_or(0), 0);
    }

    #[test]
    fn test_language_id_bilingual_needs_lid() {
        let config = VoiceConfig {
            audio: Default::default(),
            num_speakers: 330,
            num_symbols: 97,
            phoneme_type: PhonemeType::Bilingual,
            phoneme_id_map: HashMap::new(),
            num_languages: 2,
            language_id_map: [("ja".into(), 0i64), ("en".into(), 1)]
                .into_iter()
                .collect(),
            speaker_id_map: HashMap::new(),
            ..Default::default()
        };
        assert!(config.needs_lid());
        assert_eq!(config.language_id_map.get("ja"), Some(&0));
        assert_eq!(config.language_id_map.get("en"), Some(&1));
    }

    /// The openjtalk cases of the shared fixture
    /// (tests/fixtures/config/config_interpretation_cases.json), one of them
    /// with `num_languages` 2 and a `language_id_map` of ja / en, go through
    /// the synthesis path: `create_phonemizer` gives the Japanese phonemizer
    /// whatever the language count, it reads the whole text (no language
    /// detection, the hint ignored), and the ids are BOS, id..., EOS with no
    /// PAD between them (Python `PiperVoice.phonemes_to_ids` for openjtalk,
    /// #1082). The lid of a two-language config is that of "ja".
    #[test]
    fn test_openjtalk_fixture_cases_ignore_the_language_count()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let read = |relative: &str| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
            Ok(serde_json::from_str(&std::fs::read_to_string(
                root.join(relative),
            )?)?)
        };
        let fixture = read("tests/fixtures/config/config_interpretation_cases.json")?;
        // A full map with the Japanese phonemes and "_" (PAD).
        let model = read("test/models/multilingual-test-medium.onnx.json")?;
        let cases = fixture["phoneme_type"]["cases"]
            .as_array()
            .ok_or("phoneme_type.cases must be an array")?;
        let mut language_counts = Vec::new();
        #[cfg(feature = "japanese")]
        let mut first_ids: Option<Vec<i64>> = None;
        for case in cases.iter().filter(|c| c["expected_kind"] == "openjtalk") {
            let name = case["name"].as_str().ok_or("case name")?;
            let mut json = serde_json::json!({
                "phoneme_id_map": model["phoneme_id_map"].clone(),
                "phoneme_type": case["value"].clone(),
            });
            if let Some(extra) = case.get("config").and_then(|v| v.as_object()) {
                for (key, value) in extra {
                    json[key] = value.clone();
                }
            }
            let config = VoiceConfig::from_json_str(&json.to_string())?;
            language_counts.push(config.num_languages);
            let phonemizer = PiperVoice::create_phonemizer(&config, None);

            #[cfg(feature = "japanese")]
            {
                let phonemizer = phonemizer?;
                assert_eq!(phonemizer.language_code(), "ja", "{name}");
                for text in ["hello world", "\u{4F60}\u{597D}", "hola"] {
                    assert_eq!(phonemizer.detect_primary_language(text), "ja", "{name}");
                }
                if config.needs_lid() {
                    assert_eq!(config.language_id_map.get("ja"), Some(&0), "{name}");
                }

                let map = &config.phoneme_id_map;
                let id = |token: &str| map.get(token).and_then(|ids| ids.first()).copied();
                let pad = id("_").ok_or("map has no PAD")?;
                // No pause in the text, so no "_" phoneme from the G2P.
                let text = "こんにちはhello";
                let (ids, _) = text_to_ids_and_prosody(phonemizer.as_ref(), &config, text, None)?;
                assert!(!ids.contains(&pad), "{name}: PAD in {ids:?}");
                assert_eq!(ids.first().copied(), id("^"), "{name}: BOS");
                assert_eq!(ids.last().copied(), id("$"), "{name}: EOS");
                // Exactly the ids of the phonemes, in order: nothing inserted.
                let (tokens, _, _) = phonemizer.phonemize_with_eos(text, None)?;
                let mut want = Vec::new();
                for token in &tokens {
                    want.extend_from_slice(map.get(token).ok_or("token not in map")?);
                }
                assert_eq!(ids, want, "{name}: {tokens:?}");
                for hint in ["en", "ja", "zh", "es"] {
                    let (hinted, _) =
                        text_to_ids_and_prosody(phonemizer.as_ref(), &config, text, Some(hint))?;
                    assert_eq!(hinted, ids, "{name}: hint {hint}");
                }
                match &first_ids {
                    None => first_ids = Some(ids),
                    Some(first) => assert_eq!(&ids, first, "{name}: ids depend on the config"),
                }
            }
            #[cfg(not(feature = "japanese"))]
            assert!(
                matches!(phonemizer, Err(PiperError::UnsupportedLanguage { .. })),
                "{name}: openjtalk needs the `japanese` feature, whatever the language count"
            );
        }
        // Both a single-language and a two-language openjtalk config ran.
        assert!(language_counts.contains(&1), "{language_counts:?}");
        assert!(
            language_counts.iter().any(|&n| n >= 2),
            "{language_counts:?}"
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 4. SynthesisRequest construction
    // -----------------------------------------------------------------------
    #[test]
    fn test_synthesis_request_construction_basic() {
        let ids = vec![1i64, 8, 5, 39, 42, 10, 2];
        let request = SynthesisRequest {
            phoneme_ids: ids.clone(),
            prosody_features: None,
            speaker_id: Some(0),
            speaker_embedding: None,
            language_id: None,
            noise_scale: 0.4,
            length_scale: 1.0,
            noise_w: 0.5,
        };
        assert_eq!(request.phoneme_ids, ids);
        assert!(request.prosody_features.is_none());
        assert_eq!(request.speaker_id, Some(0));
        assert!(request.language_id.is_none());
        assert!(request.speaker_embedding.is_none());
    }

    #[test]
    fn test_synthesis_request_construction_with_prosody() {
        let prosody_feats = vec![[-2, 1, 5], [0, 2, 5], [1, 3, 5]];
        let request = SynthesisRequest {
            phoneme_ids: vec![1, 2, 3],
            prosody_features: Some(prosody_feats.clone()),
            speaker_id: Some(3),
            speaker_embedding: None,
            language_id: Some(0),
            noise_scale: 0.5,
            length_scale: 1.2,
            noise_w: 0.6,
        };
        assert_eq!(request.prosody_features.as_ref().unwrap().len(), 3);
        assert_eq!(request.prosody_features.as_ref().unwrap()[0], [-2, 1, 5]);
        assert_eq!(request.speaker_id, Some(3));
        assert_eq!(request.language_id, Some(0));
    }

    #[test]
    fn test_synthesis_request_construction_multilingual() {
        let request = SynthesisRequest {
            phoneme_ids: vec![1, 5, 10, 20],
            prosody_features: None,
            speaker_id: Some(100),
            speaker_embedding: None,
            language_id: Some(2), // zh
            noise_scale: 0.4,
            length_scale: 1.0,
            noise_w: 0.5,
        };
        assert_eq!(request.language_id, Some(2));
        assert_eq!(request.speaker_id, Some(100));
    }

    // -----------------------------------------------------------------------
    // 5. Prosody feature conversion
    // -----------------------------------------------------------------------
    #[test]
    fn test_prosody_to_optional_features_with_values() {
        let prosody = vec![
            Some(ProsodyInfo {
                a1: -2,
                a2: 1,
                a3: 5,
            }),
            None,
            Some(ProsodyInfo {
                a1: 0,
                a2: 3,
                a3: 5,
            }),
        ];
        let result = prosody_to_optional_features(&prosody);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], Some([-2, 1, 5]));
        assert_eq!(result[1], None);
        assert_eq!(result[2], Some([0, 3, 5]));
    }

    #[test]
    fn test_prosody_to_optional_features_all_none() {
        let prosody: Vec<Option<ProsodyInfo>> = vec![None, None, None];
        let result = prosody_to_optional_features(&prosody);
        assert!(result.iter().all(|p| p.is_none()));
    }

    #[test]
    fn test_prosody_to_optional_features_empty() {
        let prosody: Vec<Option<ProsodyInfo>> = vec![];
        let result = prosody_to_optional_features(&prosody);
        assert!(result.is_empty());
    }

    #[test]
    fn test_build_prosody_tensor_with_some() {
        let features = vec![Some([-2, 1, 5]), None, Some([0, 3, 5])];
        let tensor = build_prosody_tensor(&features);
        assert!(tensor.is_some());
        let t = tensor.unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0], [-2, 1, 5]);
        assert_eq!(t[1], [0, 0, 0]); // None -> zero-filled
        assert_eq!(t[2], [0, 3, 5]);
    }

    #[test]
    fn test_build_prosody_tensor_all_none() {
        let features: Vec<Option<[i32; 3]>> = vec![None, None];
        let tensor = build_prosody_tensor(&features);
        assert!(tensor.is_none());
    }

    #[test]
    fn test_build_prosody_tensor_empty() {
        let features: Vec<Option<[i32; 3]>> = vec![];
        let tensor = build_prosody_tensor(&features);
        assert!(tensor.is_none());
    }

    // -----------------------------------------------------------------------
    // 6. build_prosody_direct (consolidated single-pass conversion)
    // -----------------------------------------------------------------------
    #[test]
    fn test_build_prosody_direct_with_some() {
        let prosody = vec![
            Some(ProsodyInfo {
                a1: -2,
                a2: 1,
                a3: 5,
            }),
            None,
            Some(ProsodyInfo {
                a1: 0,
                a2: 3,
                a3: 5,
            }),
        ];
        let tensor = build_prosody_direct(&prosody);
        assert!(tensor.is_some());
        let t = tensor.unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0], [-2, 1, 5]);
        assert_eq!(t[1], [0, 0, 0]); // None -> zero-filled
        assert_eq!(t[2], [0, 3, 5]);
    }

    #[test]
    fn test_build_prosody_direct_all_none() {
        let prosody: Vec<Option<ProsodyInfo>> = vec![None, None];
        let tensor = build_prosody_direct(&prosody);
        assert!(tensor.is_none());
    }

    #[test]
    fn test_build_prosody_direct_empty() {
        let prosody: Vec<Option<ProsodyInfo>> = vec![];
        let tensor = build_prosody_direct(&prosody);
        assert!(tensor.is_none());
    }

    #[test]
    fn test_build_prosody_direct_matches_two_step() {
        // Verify build_prosody_direct produces the same result as
        // prosody_to_optional_features + build_prosody_tensor
        let prosody = vec![
            Some(ProsodyInfo {
                a1: 1,
                a2: 2,
                a3: 3,
            }),
            None,
            Some(ProsodyInfo {
                a1: -1,
                a2: 0,
                a3: 7,
            }),
            None,
        ];
        let two_step = build_prosody_tensor(&prosody_to_optional_features(&prosody));
        let direct = build_prosody_direct(&prosody);
        assert_eq!(two_step, direct);
    }

    // -----------------------------------------------------------------------
    // phoneme_converter integration (tokens_to_ids)
    // -----------------------------------------------------------------------
    #[test]
    fn test_tokens_to_ids_via_converter() {
        let mut id_map: HashMap<String, Vec<i64>> = HashMap::new();
        id_map.insert("a".into(), vec![5]);
        id_map.insert("k".into(), vec![10]);
        id_map.insert("o".into(), vec![15]);

        let tokens: Vec<String> = vec!["a".into(), "k".into(), "o".into()];
        let ids = piper_plus_g2p::encode::tokens_to_ids(&tokens, &id_map)
            .map_err(PiperError::from)
            .unwrap();
        assert_eq!(ids, vec![5, 10, 15]);
    }

    #[test]
    fn test_tokens_to_ids_unknown_phoneme() {
        let id_map: HashMap<String, Vec<i64>> = HashMap::new();
        let tokens: Vec<String> = vec!["xyz".into()];
        let result =
            piper_plus_g2p::encode::tokens_to_ids(&tokens, &id_map).map_err(PiperError::from);
        assert!(result.is_err());
        match result.unwrap_err() {
            PiperError::PhonemeIdNotFound { phoneme } => {
                assert_eq!(phoneme, "xyz");
            }
            other => panic!("expected PhonemeIdNotFound, got: {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // phonemize_to_ids — cannot be unit-tested without an ONNX model
    // -----------------------------------------------------------------------
    // `PiperVoice::phonemize_to_ids` requires a fully initialized `PiperVoice`
    // (ONNX engine + config), so it cannot be unit-tested without a real model
    // file. Its internals are covered by the component tests above:
    //   - phonemize_with_prosody: tested via language-specific phonemizer tests
    //   - tokens_to_ids: tested in phoneme_converter::tests and above
    //   - post_process_ids: tested in phonemizer trait tests
    // End-to-end testing of phonemize_to_ids is done via integration tests
    // (test_custom_dict_integration.rs) and CLI --test-mode.

    // -----------------------------------------------------------------------
    // 7. SynthesisParams default values and construction
    // -----------------------------------------------------------------------
    #[test]
    fn test_synthesis_params_default() {
        let params = SynthesisParams::default();
        assert!(params.speaker_id.is_none());
        assert!(params.language_override.is_none());
        assert!((params.noise_scale - 0.4).abs() < 1e-6);
        assert!((params.length_scale - 1.0).abs() < 1e-6);
        assert!((params.noise_w - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_params_partial_override() {
        let params = SynthesisParams {
            speaker_id: Some(42),
            language_override: Some("ja".into()),
            ..Default::default()
        };
        assert_eq!(params.speaker_id, Some(42));
        assert_eq!(params.language_override.as_deref(), Some("ja"));
        // Other fields should be default
        assert!((params.noise_scale - 0.4).abs() < 1e-6);
        assert!((params.length_scale - 1.0).abs() < 1e-6);
        assert!((params.noise_w - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_params_full_override() {
        let params = SynthesisParams {
            speaker_id: Some(5),
            language_override: Some("en".into()),
            language_id: Some(1),
            phoneme_silence: Default::default(),
            noise_scale: 0.333,
            length_scale: 1.5,
            noise_w: 0.5,
            speaker_embedding: None,
            sentence_silence: 0.2,
        };
        assert_eq!(params.speaker_id, Some(5));
        assert_eq!(params.language_override.as_deref(), Some("en"));
        assert_eq!(params.language_id, Some(1));
        assert!((params.noise_scale - 0.333).abs() < 1e-6);
        assert!((params.length_scale - 1.5).abs() < 1e-6);
        assert!((params.noise_w - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_params_clone() {
        let params = SynthesisParams {
            speaker_id: Some(1),
            language_override: Some("zh".into()),
            ..Default::default()
        };
        let cloned = params.clone();
        assert_eq!(cloned.speaker_id, params.speaker_id);
        assert_eq!(cloned.language_override, params.language_override);
        assert!((cloned.noise_scale - params.noise_scale).abs() < 1e-6);
    }

    #[test]
    fn test_synthesis_params_debug() {
        let params = SynthesisParams::default();
        let debug = format!("{:?}", params);
        assert!(debug.contains("SynthesisParams"));
        assert!(debug.contains("noise_scale"));
    }

    // === Issue #383 Phase 1 — resolve_g2p_parallelism / map_sentences_parallel ===
    //
    // These tests serialise on a single env mutex because Rust's tests run in
    // parallel by default and `PIPER_PLUS_G2P_PARALLELISM` is process-global.

    fn with_env_var<R>(key: &str, value: Option<&str>, f: impl FnOnce() -> R) -> R {
        // SAFETY: tests share the env, but the lock guarantees no other
        // test in this module mutates PIPER_PLUS_G2P_PARALLELISM concurrently.
        use std::sync::Mutex;
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var(key).ok();
        // SAFETY: env mutation is gated by ENV_LOCK above.
        unsafe {
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
        let r = f();
        // SAFETY: same lock still held.
        unsafe {
            match prev {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
        r
    }

    #[test]
    fn test_resolve_returns_1_for_zero_or_one_sentence() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", None, || {
            assert_eq!(resolve_g2p_parallelism(0), 1);
            assert_eq!(resolve_g2p_parallelism(1), 1);
        });
    }

    #[test]
    fn test_resolve_auto_parallel_for_multiple_sentences() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", None, || {
            let n = resolve_g2p_parallelism(8);
            assert!(
                (2..=G2P_AUTO_PARALLELISM_CAP).contains(&n),
                "expected 2..=cap, got {}",
                n
            );
            assert!(n <= 8);
        });
    }

    #[test]
    fn test_resolve_auto_capped_by_n_sentences() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", None, || {
            assert!(resolve_g2p_parallelism(2) <= 2);
        });
    }

    #[test]
    fn test_resolve_explicit_1_forces_serial() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", Some("1"), || {
            assert_eq!(resolve_g2p_parallelism(10), 1);
        });
    }

    #[test]
    fn test_resolve_explicit_n_overrides_auto() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", Some("8"), || {
            // capped at n_sentences
            assert_eq!(resolve_g2p_parallelism(3), 3);
            assert_eq!(resolve_g2p_parallelism(20), 8);
        });
    }

    #[test]
    fn test_resolve_invalid_falls_back_to_auto() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", Some("not_a_number"), || {
            let n = resolve_g2p_parallelism(8);
            assert!(n >= 2);
        });
    }

    #[test]
    fn test_resolve_zero_treated_as_serial() {
        with_env_var("PIPER_PLUS_G2P_PARALLELISM", Some("0"), || {
            assert_eq!(resolve_g2p_parallelism(10), 1);
        });
    }

    #[test]
    fn test_map_sentences_parallel_zero_items() {
        let items: Vec<&str> = vec![];
        let r: Vec<usize> = map_sentences_parallel(&items, 4, |s| s.len());
        assert!(r.is_empty());
    }

    #[test]
    fn test_map_sentences_parallel_one_item_no_thread() {
        // parallelism > 1 but len == 1 → must take the serial branch.
        let items = vec!["only-one"];
        let r: Vec<usize> = map_sentences_parallel(&items, 4, |s| s.len());
        assert_eq!(r, vec![8]);
    }

    #[test]
    fn test_map_sentences_parallel_preserves_order() {
        let items: Vec<String> = (0..16).map(|i| format!("item_{}", i)).collect();
        let serial: Vec<String> = map_sentences_parallel(&items, 1, |s| s.to_uppercase());
        let parallel: Vec<String> = map_sentences_parallel(&items, 4, |s| s.to_uppercase());
        assert_eq!(serial, parallel);
        // Sanity: order matches input
        for (i, out) in parallel.iter().enumerate() {
            assert_eq!(out, &format!("ITEM_{}", i));
        }
    }

    #[test]
    fn test_map_sentences_parallel_uneven_chunks() {
        // 7 items / 4 workers → chunks of [2,2,2,1]
        let items: Vec<i32> = (0..7).collect();
        let r: Vec<i32> = map_sentences_parallel(&items, 4, |x| x * 10);
        assert_eq!(r, vec![0, 10, 20, 30, 40, 50, 60]);
    }

    /// Pin the clamp behaviour for `parallelism > items.len()` (Issue #383
    /// follow-up review on PR #403). Direct callers that bypass
    /// `resolve_g2p_parallelism` (or future ones) must not silently
    /// oversubscribe the system: `chunk_size = n.div_ceil(workers)` would
    /// collapse to 1 and spawn `items.len()` threads. The clamp keeps the
    /// effective worker count bounded by `items.len()`.
    #[test]
    fn test_map_sentences_parallel_clamps_excess_parallelism() {
        use std::collections::HashSet;
        use std::sync::Mutex;
        use std::thread::ThreadId;

        let items: Vec<i32> = (0..3).collect();
        let observed_threads: Mutex<HashSet<ThreadId>> = Mutex::new(HashSet::new());

        let r: Vec<i32> = map_sentences_parallel(&items, 100, |x| {
            observed_threads
                .lock()
                .unwrap()
                .insert(std::thread::current().id());
            x * 10
        });

        assert_eq!(r, vec![0, 10, 20]);
        let n_threads = observed_threads.lock().unwrap().len();
        assert!(
            n_threads <= 3,
            "parallelism=100 with 3 items must clamp to <= 3 worker threads; \
             observed {} unique thread IDs",
            n_threads
        );
    }
}

/// Language codes through the `PiperVoice` entry (Issue #1399 / #1019).
///
/// `docs/spec/pt-dialect-contract.toml` `[language_codes]`: `pt` / `pt-BR` /
/// `pt-br` read Brazilian Portuguese, `pt-PT` / `pt-pt` European, and all
/// five take the model's `"pt"` language ID. A code the model's
/// `language_id_map` lacks is an error.
///
/// The tests go through [`PiperVoice::create_phonemizer`] and
/// [`text_to_ids_and_prosody`], the two functions [`PiperVoice::load`] and
/// [`PiperVoice::phonemize_to_ids_with_language`] /
/// [`PiperVoice::synthesize_with_params`] use, and through a loaded
/// `PiperVoice` when the test model is present. The expected tokens come
/// from `tests/fixtures/g2p/pt_dialect_parity.json` (`tʃ` / `dʒ` in IPA
/// there, one PUA codepoint here).
#[cfg(test)]
mod language_code_tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};
    use std::path::PathBuf;

    use piper_plus_g2p::token_map::token_to_pua;
    use serde_json::{Value, json};

    const PORTUGUESE_CODES: [&str; 5] = ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"];

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .expect("repository root")
            .to_path_buf()
    }

    fn load_fixture() -> Value {
        let path = repo_root().join("tests/fixtures/g2p/pt_dialect_parity.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
    }

    /// The fixture's IPA token, as the runtime emits it.
    fn expected_token(token: &str) -> String {
        if token.chars().count() == 1 {
            return token.to_string();
        }
        token_to_pua(token)
            .unwrap_or_else(|| panic!("multi-codepoint token {token:?} has no PUA mapping"))
            .to_string()
    }

    fn is_brazilian(code: &str) -> bool {
        match code {
            "pt" | "pt-BR" | "pt-br" => true,
            "pt-PT" | "pt-pt" => false,
            other => panic!("not a Portuguese code: {other}"),
        }
    }

    /// `(word, br tokens, eu tokens)` for every fixture example.
    fn examples() -> Vec<(String, Vec<String>, Vec<String>)> {
        let fixture = load_fixture();
        let tokens = |v: &Value| -> Vec<String> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|t| expected_token(t.as_str().unwrap()))
                .collect()
        };
        let mut out = Vec::new();
        for case in fixture["test_cases"].as_array().expect("test_cases") {
            for example in case["examples"].as_array().expect("examples") {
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

    /// A multilingual config whose `phoneme_id_map` holds every fixture
    /// token (pad / BOS / EOS are 0 / 1 / 2, the tokens 10 and up).
    fn pt_config() -> VoiceConfig {
        let mut symbols = BTreeSet::new();
        for (_, br, eu) in examples() {
            symbols.extend(br);
            symbols.extend(eu);
        }
        let mut id_map = serde_json::Map::new();
        id_map.insert("_".into(), json!([0]));
        id_map.insert("^".into(), json!([1]));
        id_map.insert("$".into(), json!([2]));
        for (i, s) in symbols.iter().enumerate() {
            id_map.insert(s.clone(), json!([10 + i as i64]));
        }
        serde_json::from_value(json!({
            "num_speakers": 1,
            "num_languages": 3,
            "phoneme_type": "multilingual",
            "phoneme_id_map": id_map,
            "language_id_map": {"es": 0, "fr": 1, "pt": 2},
        }))
        .unwrap()
    }

    fn token_ids(config: &VoiceConfig, tokens: &[String]) -> Vec<i64> {
        tokens
            .iter()
            .flat_map(|t| config.phoneme_id_map[t].clone())
            .collect()
    }

    #[test]
    fn every_portuguese_code_reads_its_dialect_through_the_voice_pipeline() {
        let config = pt_config();
        let phonemizer = PiperVoice::create_phonemizer(&config, None).unwrap();
        let mut failures = Vec::new();
        for code in PORTUGUESE_CODES {
            for (word, br, eu) in examples() {
                let want = token_ids(&config, if is_brazilian(code) { &br } else { &eu });
                match text_to_ids_and_prosody(phonemizer.as_ref(), &config, &word, Some(code)) {
                    Ok((ids, _)) => {
                        // Drop pad / BOS / EOS: the fixture holds the phonemes only.
                        let got: Vec<i64> = ids.into_iter().filter(|id| *id > 2).collect();
                        if got != want {
                            failures.push(format!("{code} {word}: got {got:?}, want {want:?}"));
                        }
                    }
                    Err(e) => failures.push(format!("{code} {word}: {e}")),
                }
            }
        }
        assert!(failures.is_empty(), "drift:\n{}", failures.join("\n"));
    }

    /// Auto-detection (no language) is unchanged: Latin text of a model
    /// whose first Latin language is `es` still reads as Spanish, and the
    /// added `pt-PT` phonemizer is never the default.
    #[test]
    fn auto_detection_does_not_pick_european_portuguese() {
        let config = pt_config();
        let phonemizer = PiperVoice::create_phonemizer(&config, None).unwrap();
        assert_eq!(phonemizer.detect_primary_language("altitude"), "es");
        assert_eq!(phonemizer.language_code(), "es");
    }

    /// A loaded `PiperVoice` with the 6-language test model
    /// (`language_id_map` ja/en/zh/es/fr/pt). The model's map lacks the EU
    /// symbol `ɫ`, so only examples whose tokens it maps are compared.
    #[test]
    fn loaded_voice_reads_portuguese_codes_and_rejects_unknown_ones() {
        let model = repo_root().join("test/models/multilingual-test-medium.onnx");
        if !model.exists() {
            eprintln!("skip: {} not found", model.display());
            return;
        }
        let voice = match PiperVoice::load(&model, None, "cpu") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skip: failed to load test model: {e}");
                return;
            }
        };
        let config = voice.config().clone();
        let pad_bos_eos: Vec<i64> = ["_", "^", "$"]
            .iter()
            .flat_map(|t| config.phoneme_id_map[*t].clone())
            .collect();
        let mut compared: HashMap<&str, usize> = HashMap::new();
        let mut failures = Vec::new();
        for code in PORTUGUESE_CODES {
            for (word, br, eu) in examples() {
                let want_tokens = if is_brazilian(code) { &br } else { &eu };
                if !want_tokens
                    .iter()
                    .all(|t| config.phoneme_id_map.contains_key(t))
                {
                    continue;
                }
                let want = token_ids(&config, want_tokens);
                let got: Vec<i64> = voice
                    .phonemize_to_ids_with_language(&word, Some(code))
                    .unwrap_or_else(|e| panic!("{code} {word}: {e}"))
                    .into_iter()
                    .filter(|id| !pad_bos_eos.contains(id))
                    .collect();
                if got != want {
                    failures.push(format!("{code} {word}: got {got:?}, want {want:?}"));
                }
                *compared.entry(code).or_insert(0) += 1;
            }
        }
        assert!(failures.is_empty(), "drift:\n{}", failures.join("\n"));
        for code in PORTUGUESE_CODES {
            assert!(
                compared.get(code).copied().unwrap_or(0) > 0,
                "{code}: nothing compared"
            );
        }

        for code in ["ko", "sv", "PT-pt", "ja-en", "ja-pt-PT"] {
            match voice.phonemize_to_ids_with_language("altitude", Some(code)) {
                Err(PiperError::UnsupportedLanguage { code: message }) => {
                    assert!(message.contains(code), "{message}");
                }
                other => panic!("{code}: expected UnsupportedLanguage, got {other:?}"),
            }
        }
    }

    /// An empty language code is no language: auto-detection, neither an
    /// error nor a warning (Issue #1399 rule 8). Both entries that take a
    /// code are checked: `phonemize_to_ids_with_language` and
    /// `synthesize_with_params` (`language_override`, which piper-python's
    /// `language=` and the CLI's `--language` fill).
    #[test]
    fn loaded_voice_reads_an_empty_language_as_auto_detection() {
        let model = repo_root().join("test/models/multilingual-test-medium.onnx");
        if !model.exists() {
            eprintln!("skip: {} not found", model.display());
            return;
        }
        let mut voice = match PiperVoice::load(&model, None, "cpu") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skip: failed to load test model: {e}");
                return;
            }
        };
        for text in ["altitude", "こんにちは", "你好"] {
            let want = voice.phonemize_to_ids(text).ok();
            assert!(want.is_some(), "{text}: auto-detection failed");
            assert_eq!(
                voice.phonemize_to_ids_with_language(text, Some("")).ok(),
                want,
                "{text}"
            );
        }
        let params = SynthesisParams {
            language_override: Some(String::new()),
            ..Default::default()
        };
        if let Err(e) = voice.synthesize_with_params("こんにちは", &params) {
            panic!("an empty language_override must auto-detect: {e}");
        }
    }
}

/// The languages of a config without a `language_id_map` and the language
/// code given with the text (#1442,
/// `tests/fixtures/config/config_interpretation_cases.json` `default_languages`).
///
/// A `multilingual` config (or one without `phoneme_type`) given a code reads
/// Latin-script text with that code's rules (`sv` adds Swedish, `pt-PT` reads
/// European Portuguese); a `bilingual` one keeps ja / en and reads it as
/// English whatever the code, without stopping. Each case is read by the
/// fixture's `latin_texts` rule. The tests go through
/// [`VoiceConfig::resolve_text_language_id`], [`PiperVoice::create_phonemizer`]
/// and [`text_to_ids_and_prosody`], the functions [`PiperVoice::load`] and
/// [`PiperVoice::phonemize_to_ids_with_language`] /
/// [`PiperVoice::synthesize_with_params`] use. They return errors with `?`
/// (docs/spec/unwrap-density-budget.toml counts src/ tests too).
#[cfg(test)]
mod default_language_tests {
    use super::*;

    use serde_json::{Value, json};

    type CaseResult<T> = Result<T, Box<dyn std::error::Error>>;

    fn section() -> CaseResult<Value> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/fixtures/config/config_interpretation_cases.json");
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        Ok(fixture["default_languages"].clone())
    }

    fn phonemes(entry: &Value) -> CaseResult<Vec<String>> {
        entry["phonemes"]
            .as_array()
            .ok_or("phonemes is not an array")?
            .iter()
            .map(|v| Ok(v.as_str().ok_or("phoneme is not a string")?.to_string()))
            .collect()
    }

    /// A reading a case pins: `text` given `code` is (`same`) or is not the
    /// `phonemes` of a `latin_texts` entry.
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
    fn reading(section: &Value, case: &Value) -> CaseResult<Option<Reading>> {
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
            phonemes: phonemes(entry)?,
            same,
        }))
    }

    #[test]
    fn a_code_reads_latin_text_by_the_fixture() -> CaseResult<()> {
        let section = section()?;
        // BOS / PAD / EOS, then one ID per phoneme of `latin_texts`: the IDs
        // of a reading are its phonemes the map knows.
        let mut id_map = json!({"_": [0], "^": [1], "$": [2]});
        let mut next = 3;
        for entry in section["latin_texts"]
            .as_object()
            .ok_or("latin_texts is not an object")?
            .values()
        {
            for phoneme in phonemes(entry)? {
                if id_map.get(&phoneme).is_none() {
                    id_map[phoneme] = json!([next]);
                    next += 1;
                }
            }
        }

        let (mut same, mut different) = (0, 0);
        for case in section["cases"].as_array().ok_or("cases is not an array")? {
            let name = case["name"].as_str().ok_or("name")?;
            let Some(reading) = reading(&section, case)? else {
                continue;
            };
            let mut config = json!({"phoneme_id_map": id_map.clone()});
            for (key, value) in case["config"].as_object().ok_or("config")? {
                config[key] = value.clone();
            }
            let config = VoiceConfig::from_json_str(&config.to_string())?;
            let code = reading.code.as_deref();
            if let Some(code) = code {
                // The check PiperVoice runs before reading: a code a G2P
                // reads does not stop a map-less config (bilingual included).
                config
                    .resolve_text_language_id(code)
                    .map_err(|e| format!("{name}: {e}"))?;
            }
            let phonemizer = PiperVoice::create_phonemizer(&config, None)?;
            let (ids, _) =
                text_to_ids_and_prosody(phonemizer.as_ref(), &config, &reading.text, code)
                    .map_err(|e| format!("{name}: {e}"))?;
            let read: Vec<i64> = ids.into_iter().filter(|id| *id > 2).collect();
            let want: Vec<i64> = reading
                .phonemes
                .iter()
                .filter_map(|p| id_map[p][0].as_i64())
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
        assert_eq!(same, 10, "the fixture's cases with a latin_texts language");
        assert_eq!(
            different, 3,
            "the fixture's bilingual cases with a latin_texts code"
        );
        Ok(())
    }
}
