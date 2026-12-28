use serde::{Deserialize, Deserializer};
use std::collections::HashMap;
use std::path::Path;

use crate::error::PiperError;

pub type PhonemeIdMap = HashMap<String, Vec<i64>>;

// ---------------------------------------------------------------------------
// How config.json is interpreted (Issues #1071 / #1082).
// The rules are in docs/spec/inference-input-contract.toml and every runtime's
// tests read tests/fixtures/config/config_interpretation_cases.json.
// ---------------------------------------------------------------------------

/// `noise_scale` used when neither the caller nor the config's `inference`
/// section gives one (`[scales].default_noise_scale`).
pub const DEFAULT_NOISE_SCALE: f32 = 0.4;

/// `length_scale` used when neither the caller nor the config's `inference`
/// section gives one (`[scales].default_length_scale`).
pub const DEFAULT_LENGTH_SCALE: f32 = 1.0;

/// `noise_w` used when neither the caller nor the config's `inference`
/// section gives one (`[scales].default_noise_w`).
pub const DEFAULT_NOISE_W: f32 = 0.5;

/// Prefix of the config interpretation errors (`phoneme_type`).
pub const CONFIG_ERROR_PREFIX: &str = "piper-plus: config: ";

/// Prefix of the `speaker_embedding` width errors.
pub const SPEAKER_EMBEDDING_ERROR_PREFIX: &str = "piper-plus: speaker_embedding: ";

/// Prefix of the error for a language code the model's `language_id_map`
/// lacks (`docs/spec/inference-input-contract.toml`
/// `[language_id.error_codes]` `unknown_code_error`).
pub const UNKNOWN_LANGUAGE_CODE_PREFIX: &str = "piper-plus: language_id: unknown-language-code ";

/// Prefix of the speaker id range error
/// (`docs/spec/inference-input-contract.toml` `[speaker_id]`).
pub const SPEAKER_ID_OUT_OF_RANGE_PREFIX: &str = "piper-plus: speaker_id: out-of-range ";

/// A caller's speaker id against the model's speakers
/// (`docs/spec/inference-input-contract.toml` `[speaker_id]`), before the
/// session runs:
///
/// - a negative id is `piper-plus: speaker_id: out-of-range` (onnxruntime's
///   Gather would read it from the end of the speaker table: the last
///   speaker's voice with no error);
/// - so is an id `>= num_speakers` when `num_speakers > 1`, whether or not
///   the graph declares `sid`; `num_speakers` 1 (or absent, read as 1) sets
///   no upper bound.
pub fn check_speaker_id(id: i64, num_speakers: usize) -> Result<(), PiperError> {
    if id < 0 {
        return Err(PiperError::InvalidArgument {
            reason: format!("{SPEAKER_ID_OUT_OF_RANGE_PREFIX}(got {id}; must be >= 0)"),
        });
    }
    if num_speakers > 1 && usize::try_from(id).map_or(true, |i| i >= num_speakers) {
        return Err(PiperError::InvalidArgument {
            reason: format!(
                "{SPEAKER_ID_OUT_OF_RANGE_PREFIX}(got {id}; the model has {num_speakers} speakers, \
                 ids 0..{})",
                num_speakers - 1
            ),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoiceConfig {
    #[serde(default)]
    pub audio: AudioConfig,

    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,

    #[serde(default)]
    pub num_symbols: usize,

    /// `phoneme_type`。キーが無ければ `multilingual`。`openjtalk` /
    /// `bilingual` / `multilingual` (小文字の完全一致) 以外は読み込み時に
    /// `piper-plus: config: unsupported-phoneme-type` で失敗する。
    #[serde(default)]
    pub phoneme_type: PhonemeType,

    #[serde(default)]
    pub phoneme_id_map: PhonemeIdMap,

    #[serde(default = "default_num_languages")]
    pub num_languages: usize,

    #[serde(default)]
    pub language_id_map: HashMap<String, i64>,

    #[serde(default)]
    pub speaker_id_map: HashMap<String, i64>,

    /// config.json の `inference` 節 (無ければ `None`)。合成に渡す scales は
    /// [`VoiceConfig::resolve_scales`] で決める。
    #[serde(default)]
    pub inference: Option<InferenceConfig>,

    /// config.json の任意キー `speaker_embedding_dim` (top-level、無いか
    /// `null` なら `None`)。JSON の整数でない値 (小数・文字列・真偽値など) も
    /// ここでは読み込みを止めずに [`ConfigDim::NotInteger`] として持ち、モデルの
    /// 読み込み時に [`resolve_speaker_embedding_dim`] が `invalid-config-dim`
    /// にする (モデルに `speaker_embedding` 入力が無ければ幅は使わないため)。
    #[serde(default, deserialize_with = "deserialize_config_dim")]
    pub speaker_embedding_dim: Option<ConfigDim>,
}

/// config.json の `speaker_embedding_dim` の値 (読んだまま)。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDim {
    /// JSON の整数 (0 以下も含む。検査は [`resolve_speaker_embedding_dim`])。
    Integer(i64),
    /// JSON の整数でない値 (`192.5` / `"192"` / `true` など)。JSON の表記を持つ。
    NotInteger(String),
}

impl From<i64> for ConfigDim {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl std::fmt::Display for ConfigDim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Integer(value) => write!(f, "{value}"),
            Self::NotInteger(json) => f.write_str(json),
        }
    }
}

/// `speaker_embedding_dim` は型を問わず受け取る (`null` = キーが無いのと同じ)。
/// 型の検査を serde の型エラーにせず、契約のコード `invalid-config-dim` で
/// 止めるため。
fn deserialize_config_dim<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ConfigDim>, D::Error> {
    Ok(match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Null => None,
        serde_json::Value::Number(n) => Some(
            n.as_i64()
                .map_or_else(|| ConfigDim::NotInteger(n.to_string()), ConfigDim::Integer),
        ),
        other => Some(ConfigDim::NotInteger(other.to_string())),
    })
}

impl Default for VoiceConfig {
    /// serde の既定値と同じ (`num_speakers` / `num_languages` = 1、
    /// `phoneme_type` = multilingual)。
    fn default() -> Self {
        Self {
            audio: AudioConfig::default(),
            num_speakers: default_num_speakers(),
            num_symbols: 0,
            phoneme_type: PhonemeType::default(),
            phoneme_id_map: PhonemeIdMap::new(),
            num_languages: default_num_languages(),
            language_id_map: HashMap::new(),
            speaker_id_map: HashMap::new(),
            inference: None,
            speaker_embedding_dim: None,
        }
    }
}

/// config.json の `inference` 節。どのキーも省略できる。
#[derive(Debug, Clone, Deserialize, Default, PartialEq)]
pub struct InferenceConfig {
    #[serde(default)]
    pub noise_scale: Option<f32>,
    #[serde(default)]
    pub length_scale: Option<f32>,
    #[serde(default)]
    pub noise_w: Option<f32>,
    /// 旧キー。`noise_w` が無いときだけ読む。
    #[serde(default)]
    pub noise_scale_w: Option<f32>,
}

impl InferenceConfig {
    /// `noise_w`、無ければ旧キー `noise_scale_w`。
    pub fn effective_noise_w(&self) -> Option<f32> {
        self.noise_w.or(self.noise_scale_w)
    }
}

/// 推論に渡す scales (`[noise_scale, length_scale, noise_w]`)。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
}

/// 推論に渡す scales を決める。全入口 (CLI・[`crate::PiperVoice`]・
/// `OnnxEngine::synthesize`・`WasmVoice`・Python binding) がこれを通る。
///
/// 優先順位: 呼び出し側が明示した値 (`Some`) > config.json の `inference` 節 >
/// [`DEFAULT_NOISE_SCALE`] / [`DEFAULT_LENGTH_SCALE`] / [`DEFAULT_NOISE_W`]。
/// 明示した値が既定値と同じでも明示が勝つ。config の `noise_w` が無ければ旧キー
/// `noise_scale_w` を読む。
pub fn resolve_scales(
    inference: Option<&InferenceConfig>,
    noise_scale: Option<f32>,
    length_scale: Option<f32>,
    noise_w: Option<f32>,
) -> Scales {
    let from_config = |pick: fn(&InferenceConfig) -> Option<f32>| inference.and_then(pick);
    Scales {
        noise_scale: noise_scale
            .or_else(|| from_config(|i| i.noise_scale))
            .unwrap_or(DEFAULT_NOISE_SCALE),
        length_scale: length_scale
            .or_else(|| from_config(|i| i.length_scale))
            .unwrap_or(DEFAULT_LENGTH_SCALE),
        noise_w: noise_w
            .or_else(|| from_config(InferenceConfig::effective_noise_w))
            .unwrap_or(DEFAULT_NOISE_W),
    }
}

/// モデルの `speaker_embedding` 入力の 2 番目の軸。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEmbeddingAxis {
    /// モデルに `speaker_embedding` 入力が無い。
    Absent,
    /// 静的な幅。
    Static(usize),
    /// 動的 (symbolic / -1 / 0 / 不明)。
    Dynamic,
}

impl SpeakerEmbeddingAxis {
    /// ONNX の入力形状の 2 番目の値 (`None` = 軸が無い) から作る。
    /// 正の値だけを静的な幅とみなし、-1 / 0 / 欠落は動的とする。
    pub fn from_declared_dim(dim: Option<i64>) -> Self {
        match dim {
            Some(d) if d > 0 => Self::Static(d as usize),
            _ => Self::Dynamic,
        }
    }
}

fn speaker_embedding_error(code: &str, detail: String) -> PiperError {
    PiperError::ModelLoad(format!("{SPEAKER_EMBEDDING_ERROR_PREFIX}{code} ({detail})"))
}

/// `speaker_embedding` 入力の幅をモデルの読み込み時に決める。
///
/// - 入力が無い (`Absent`): 幅は不要 → `Ok(None)` (config の値は見ない)。
/// - config の `speaker_embedding_dim` が JSON の整数でない、または 0 以下
///   → `invalid-config-dim`。
/// - 静的な軸: その値。config があって違えば `config-dim-mismatch`。
/// - 動的な軸: config の値。config も無ければ `dim-unknown`
///   (192 / 256 を黙って使わない)。
pub fn resolve_speaker_embedding_dim(
    axis: SpeakerEmbeddingAxis,
    config_dim: Option<&ConfigDim>,
) -> Result<Option<usize>, PiperError> {
    if axis == SpeakerEmbeddingAxis::Absent {
        return Ok(None);
    }
    let config_dim = match config_dim {
        Some(ConfigDim::Integer(d)) if *d > 0 => Some(*d as usize),
        Some(invalid) => {
            return Err(speaker_embedding_error(
                "invalid-config-dim",
                format!(
                    "config.json speaker_embedding_dim is {invalid}, must be a positive integer"
                ),
            ));
        }
        None => None,
    };
    match (axis, config_dim) {
        (SpeakerEmbeddingAxis::Static(graph), Some(config)) if graph != config => {
            Err(speaker_embedding_error(
                "config-dim-mismatch",
                format!(
                    "the model's speaker_embedding input is {graph} wide but config.json \
                     speaker_embedding_dim is {config}"
                ),
            ))
        }
        (SpeakerEmbeddingAxis::Static(graph), _) => Ok(Some(graph)),
        (SpeakerEmbeddingAxis::Dynamic, Some(config)) => Ok(Some(config)),
        (SpeakerEmbeddingAxis::Dynamic, None) => Err(speaker_embedding_error(
            "dim-unknown",
            "the model's speaker_embedding input has a dynamic width; set \
             speaker_embedding_dim in config.json"
                .to_string(),
        )),
        (SpeakerEmbeddingAxis::Absent, _) => Ok(None),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,

    /// VITS hop length (samples per acoustic frame).
    ///
    /// Required for converting frame-level ``durations`` (model output) into
    /// audio-sample positions during Strategy A post-trim. `audio.hop_size`
    /// when it is a positive whole number; a missing, zero or negative value
    /// (or one that does not fit in u32) reads as 256, as in every runtime
    /// (`docs/spec/short-text-contract.toml` `[trim] default_hop_size`,
    /// `trim.hop_size_cases` of `tests/fixtures/short_text/contract.json`).
    #[serde(
        default = "default_hop_size",
        deserialize_with = "deserialize_hop_size"
    )]
    pub hop_size: u32,
}

impl AudioConfig {
    /// The hop the trims and the timing use: `hop_size`, or 256 when it is
    /// 0 (an `AudioConfig` built in code; config.json is already resolved by
    /// the deserializer).
    pub fn resolved_hop_size(&self) -> u32 {
        if self.hop_size > 0 {
            self.hop_size
        } else {
            default_hop_size()
        }
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 22050,
            hop_size: default_hop_size(),
        }
    }
}

/// 呼び出し側が数値で指定した language ID の扱い
/// ([`VoiceConfig::check_language_id`])。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallerLanguageId {
    /// この ID を渡す。
    Pass(i64),
    /// `language_id_map` が無く `num_languages <= 1` のモデル: ID は渡さず、
    /// 呼び出し側が警告を 1 行出す (グラフが lid を宣言していれば 0)。
    NoMap,
}

/// config.json の `phoneme_type`。キーが無ければ [`PhonemeType::Multilingual`]。
///
/// 受け付けるのは小文字の完全一致 `openjtalk` / `bilingual` / `multilingual`
/// だけ。`espeak` / `text` / 未知の値 / 空文字 / 大文字違い / 文字列でない値は、
/// deserialize (= config の読み込み) の時点で
/// `piper-plus: config: unsupported-phoneme-type (...)` を含むエラーになる。
/// `bilingual` は旧名で、`multilingual` と同じ phonemizer を使う。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PhonemeType {
    /// 読み込み時に `unsupported-phoneme-type` で弾く値。config.json から
    /// この値になることはない (API 互換のために残している)。
    #[deprecated(note = "config.json `phoneme_type: espeak` fails to load with \
                `unsupported-phoneme-type` (#1082); no config reads as this value")]
    Espeak,
    OpenJTalk,
    Bilingual,
    #[default]
    Multilingual,
    /// 読み込み時に `unsupported-phoneme-type` で弾く値。config.json から
    /// この値になることはない (API 互換のために残している)。
    #[deprecated(note = "config.json `phoneme_type: text` fails to load with \
                `unsupported-phoneme-type` (#1082); no config reads as this value")]
    Text,
}

impl PhonemeType {
    /// 受け付ける値 (小文字の完全一致)。
    pub const ACCEPTED: [&'static str; 3] = ["openjtalk", "bilingual", "multilingual"];

    /// config.json の値を読む。受け付けない値は `unsupported-phoneme-type`。
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "openjtalk" => Ok(Self::OpenJTalk),
            "bilingual" => Ok(Self::Bilingual),
            "multilingual" => Ok(Self::Multilingual),
            other => Err(unsupported_phoneme_type(&format!("{other:?}"))),
        }
    }

    /// 使う phonemizer の種類: `Some("openjtalk")` か `Some("multilingual")`
    /// (`bilingual` は `multilingual` と同じ phonemizer)。非推奨の `Espeak` /
    /// `Text` は phonemizer が無いので `None`。
    pub fn phonemizer_kind(self) -> Option<&'static str> {
        match self {
            Self::OpenJTalk => Some("openjtalk"),
            Self::Bilingual | Self::Multilingual => Some("multilingual"),
            _ => None,
        }
    }
}

fn unsupported_phoneme_type(got: &str) -> String {
    format!(
        "{CONFIG_ERROR_PREFIX}unsupported-phoneme-type (phoneme_type is {got}; accepted: {})",
        PhonemeType::ACCEPTED.join(", ")
    )
}

impl<'de> Deserialize<'de> for PhonemeType {
    // The generic is named `__D` like serde's derive, so the listed public
    // API (cargo-public-api) is the same as before the manual impl.
    fn deserialize<__D>(deserializer: __D) -> Result<Self, __D::Error>
    where
        __D: Deserializer<'de>,
    {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(s) => Self::parse(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(unsupported_phoneme_type(
                &other.to_string(),
            ))),
        }
    }
}

fn default_num_speakers() -> usize {
    1
}
fn default_num_languages() -> usize {
    1
}
fn default_sample_rate() -> u32 {
    22050
}
fn default_hop_size() -> u32 {
    crate::timing::DEFAULT_HOP_LENGTH as u32
}

/// `audio.hop_size` -> hop: a positive whole number that fits in u32, else
/// [`default_hop_size`].
fn deserialize_hop_size<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    let hop = match &value {
        serde_json::Value::Number(n) => n.as_u64().or_else(|| {
            n.as_f64()
                .filter(|f| f.fract() == 0.0 && *f > 0.0)
                .map(|f| f as u64)
        }),
        _ => None,
    };
    Ok(hop
        .filter(|h| *h > 0)
        .and_then(|h| u32::try_from(h).ok())
        .unwrap_or_else(default_hop_size))
}

impl VoiceConfig {
    /// config.json を読み込む
    pub fn load(path: &Path) -> Result<Self, PiperError> {
        let content = std::fs::read_to_string(path).map_err(|_| PiperError::ConfigNotFound {
            path: path.display().to_string(),
        })?;
        Self::from_json_str(&content)
    }

    /// config.json の中身 (文字列) を読む。`phoneme_type` の検査はここで行い、
    /// 受け付けない値は [`PiperError::InvalidConfig`] (`unsupported-phoneme-type`)。
    pub fn from_json_str(content: &str) -> Result<Self, PiperError> {
        serde_json::from_str(content).map_err(|e| {
            let message = e.to_string();
            if message.contains(CONFIG_ERROR_PREFIX) {
                PiperError::InvalidConfig { reason: message }
            } else {
                PiperError::JsonParse(e)
            }
        })
    }

    /// 推論に渡す scales を決める ([`resolve_scales`] に config の `inference`
    /// 節を渡す)。`None` の項目は config、無ければ既定値になる。
    pub fn resolve_scales(
        &self,
        noise_scale: Option<f32>,
        length_scale: Option<f32>,
        noise_w: Option<f32>,
    ) -> Scales {
        resolve_scales(self.inference.as_ref(), noise_scale, length_scale, noise_w)
    }

    /// モデルがマルチスピーカーか
    pub fn is_multi_speaker(&self) -> bool {
        self.num_speakers > 1
    }

    /// モデルが多言語か
    pub fn is_multilingual(&self) -> bool {
        self.num_languages > 1
    }

    /// The languages a multilingual / bilingual phonemizer segments text
    /// into, sorted: the keys of `language_id_map`, or, when the config has
    /// none, the languages the Python runtime uses for such a config
    /// (`PiperVoice._multilingual_languages`): `["en", "ja"]` for bilingual,
    /// the six trained languages otherwise. A config without
    /// language_id_map still loads (`docs/spec/onnx-io-signature.toml`
    /// [runtime_feed] config_gates_load = false); the graph's lid gets 0.
    pub fn phonemizer_languages(&self) -> Vec<String> {
        let mut languages: Vec<String> = if self.language_id_map.is_empty() {
            let fallback: &[&str] = if self.phoneme_type == PhonemeType::Bilingual {
                &["ja", "en"]
            } else {
                &["ja", "en", "zh", "es", "fr", "pt"]
            };
            fallback.iter().map(|l| (*l).to_string()).collect()
        } else {
            self.language_id_map.keys().cloned().collect()
        };
        languages.sort();
        languages
    }

    /// sid テンソルが必要か
    pub fn needs_sid(&self) -> bool {
        self.is_multi_speaker() || self.is_multilingual()
    }

    /// config が多言語モデルを名乗っているか (`num_languages > 1`)。
    ///
    /// lid を渡すか・その値はこれで決めない: lid はグラフが宣言していれば
    /// 渡し、値は呼び出し側の言語を `language_id_map` から引く
    /// (`docs/spec/onnx-io-signature.toml` [runtime_feed] lid /
    /// `config_gates_load = false`、`PiperVoice` のテキスト経路)。
    pub fn needs_lid(&self) -> bool {
        self.is_multilingual()
    }

    /// 呼び出し側が指定した言語コードの language ID (Issue #1399 / #1019)。
    ///
    /// - `language_id_map` が空 (単一言語モデル): `Ok(None)`。ID は渡さない。
    /// - `pt` / `pt-BR` / `pt-br` / `pt-PT` / `pt-pt` は map の `"pt"` の ID
    ///   (`docs/spec/pt-dialect-contract.toml` `[language_codes]`)。方言は
    ///   phonemizer の選択にだけ効く。
    /// - map に無いコード: [`PiperError::UnsupportedLanguage`]。`code` は
    ///   1 行の `piper-plus: language_id: unknown-language-code (...)` で、
    ///   指定されたコードと map のコード一覧を入れる
    ///   (`docs/spec/inference-input-contract.toml` `[language_id.error_codes]`)。
    pub fn resolve_language_id(&self, code: &str) -> Result<Option<i64>, PiperError> {
        if self.language_id_map.is_empty() {
            return Ok(None);
        }
        let key = piper_plus_g2p::language_code::language_id_key(code);
        match self.language_id_map.get(key) {
            Some(&id) => Ok(Some(id)),
            None => Err(PiperError::UnsupportedLanguage {
                code: format!(
                    "{UNKNOWN_LANGUAGE_CODE_PREFIX}('{code}' is not in this model's \
                     language_id_map; available: {})",
                    self.available_languages().join(", ")
                ),
            }),
        }
    }

    /// `language_id_map` のコードを名前順に返す。
    pub fn available_languages(&self) -> Vec<&str> {
        let mut codes: Vec<&str> = self.language_id_map.keys().map(String::as_str).collect();
        codes.sort_unstable();
        codes
    }

    /// 入口 (CLI の JSONL `language_id` など) で呼び出し側が数値で指定した
    /// language ID を、モデルに照らして決める
    /// (`docs/spec/cli-flag-contract.toml` `[language_resolution]`)。
    ///
    /// - `language_id_map` があるモデル: `[0, N)` の ID は
    ///   [`CallerLanguageId::Pass`]、それ以外 (負を含む) は
    ///   `PiperError::InvalidArgument` (`piper-plus: language_id:
    ///   out-of-range (...)`、1 行)。N は `num_languages` と map の大きさの
    ///   大きい方 (`num_languages` の無い config は serde の既定値 1 になる
    ///   ため、map の大きさで数える。`num_languages > 1` なら読み込み時の
    ///   検証で両者は等しい)。
    /// - map が無く `num_languages <= 1`: [`CallerLanguageId::NoMap`]。
    ///   呼び出し側は警告を 1 行出し、ID は渡さない (グラフが lid を宣言
    ///   していれば 0 が渡る)。
    /// - map が無く `num_languages > 1`: `[0, num_languages)` の ID は
    ///   [`CallerLanguageId::Pass`]、それ以外は map のあるモデルと同じ
    ///   `piper-plus: language_id: out-of-range (...)` のエラー (`[language_resolution]`
    ///   unknown_code の「A numeric id outside the model's languages is the
    ///   same error」。正本は学習側 `check_unmapped_language_id`)。
    ///
    /// エンジンの層 ([`crate::engine::OnnxEngine::synthesize`] に
    /// `SynthesisRequest::language_id` を直接渡す経路) はこれを通さず、ID を
    /// 切り詰めない (`docs/spec/onnx-io-signature.toml` `[runtime_feed]` lid、
    /// #1471)。
    pub fn check_language_id(&self, id: i64) -> Result<CallerLanguageId, PiperError> {
        if self.language_id_map.is_empty() {
            if self.num_languages <= 1 {
                return Ok(CallerLanguageId::NoMap);
            }
            let count = self.num_languages;
            if usize::try_from(id).is_ok_and(|i| i < count) {
                return Ok(CallerLanguageId::Pass(id));
            }
            return Err(PiperError::InvalidArgument {
                reason: format!(
                    "piper-plus: language_id: out-of-range (language_id {id} is not in [0, {count}) \
                     for this model; it has no language_id_map)"
                ),
            });
        }
        let count = self.num_languages.max(self.language_id_map.len());
        if usize::try_from(id).is_ok_and(|i| i < count) {
            return Ok(CallerLanguageId::Pass(id));
        }
        let mut entries: Vec<(&str, i64)> = self
            .language_id_map
            .iter()
            .map(|(code, &id)| (code.as_str(), id))
            .collect();
        entries.sort_unstable_by_key(|&(code, id)| (id, code));
        let available = entries
            .iter()
            .map(|(code, id)| format!("{code}={id}"))
            .collect::<Vec<_>>()
            .join(", ");
        Err(PiperError::InvalidArgument {
            reason: format!(
                "piper-plus: language_id: out-of-range (language_id {id} is not in [0, {count}) \
                 for this model; available: {available})"
            ),
        })
    }

    /// A speaker id given by the caller (CLI flag, JSONL line, public API),
    /// checked against this config before the session runs
    /// ([`check_speaker_id`]).
    pub fn check_speaker_id(&self, id: i64) -> Result<(), PiperError> {
        check_speaker_id(id, self.num_speakers)
    }

    /// The bound a phoneme id must be below
    /// (`docs/spec/inference-input-contract.toml` `[phoneme_ids.jsonl]`
    /// `upper_bound`): `num_symbols` when it is > 0, else the largest id in
    /// `phoneme_id_map` + 1, else none.
    pub fn phoneme_id_upper_bound(&self) -> Option<i64> {
        if self.num_symbols > 0 {
            return i64::try_from(self.num_symbols).ok();
        }
        self.phoneme_id_map
            .values()
            .flatten()
            .max()
            .map(|max| max.saturating_add(1))
    }

    /// The phoneme ids of a JSONL line against this model: a negative id, or
    /// one at or above [`Self::phoneme_id_upper_bound`], is
    /// `piper-plus: phoneme_ids: out-of-range (...)` (onnxruntime's Gather
    /// would read a negative id from the end of the embedding table and fail
    /// on one past it).
    pub fn check_phoneme_ids(&self, ids: &[i64]) -> Result<(), PiperError> {
        let bound = self.phoneme_id_upper_bound();
        for (index, &id) in ids.iter().enumerate() {
            if id < 0 {
                return Err(PiperError::InvalidArgument {
                    reason: format!(
                        "piper-plus: phoneme_ids: out-of-range (element {index} is {id}; must be \
                         >= 0)"
                    ),
                });
            }
            if let Some(bound) = bound
                && id >= bound
            {
                return Err(PiperError::InvalidArgument {
                    reason: format!(
                        "piper-plus: phoneme_ids: out-of-range (element {index} is {id}; the \
                         model has {bound} symbols, ids 0..{})",
                        bound - 1
                    ),
                });
            }
        }
        Ok(())
    }

    /// prosody_features テンソルが必要か (config からの推定)
    ///
    /// 読み込める `phoneme_type` (`openjtalk` / `bilingual` / `multilingual`)
    /// はどれも prosody を使うので、config.json から読んだ設定では常に `true`。
    /// モデルが実際に `prosody_features` を受け取るかは ONNX の入力で決まる
    /// (`ModelCapabilities::has_prosody`)。
    #[deprecated(note = "every phoneme_type that loads uses prosody features (#1082); \
                check the model's `prosody_features` input \
                (`ModelCapabilities::has_prosody`) instead")]
    pub fn needs_prosody(&self) -> bool {
        self.phoneme_type.phonemizer_kind().is_some()
    }

    /// config.json のフォールバック検索
    /// 1. --config で明示指定
    /// 2. {model}.onnx.json
    /// 3. {model_dir}/config.json
    pub fn resolve_config_path(
        model_path: &Path,
        explicit_config: Option<&Path>,
    ) -> Result<std::path::PathBuf, PiperError> {
        if let Some(p) = explicit_config {
            if p.exists() {
                return Ok(p.to_path_buf());
            }
            return Err(PiperError::ConfigNotFound {
                path: p.display().to_string(),
            });
        }

        // {model}.onnx.json
        let onnx_json = model_path.with_extension("onnx.json");
        if onnx_json.exists() {
            return Ok(onnx_json);
        }

        // {model_dir}/config.json
        if let Some(dir) = model_path.parent() {
            let dir_config = dir.join("config.json");
            if dir_config.exists() {
                return Ok(dir_config);
            }
        }

        Err(PiperError::ConfigNotFound {
            path: format!("no config found for {}", model_path.display()),
        })
    }

    /// Validate the config for correctness.
    /// Returns Ok(()) if valid, or Err with a description of the first problem found.
    pub fn validate(&self) -> Result<(), String> {
        // 1. phoneme_id_map must not be empty
        if self.phoneme_id_map.is_empty() {
            return Err("phoneme_id_map is empty".to_string());
        }

        // 2-4. Required markers
        if !self.phoneme_id_map.contains_key("^") {
            return Err("phoneme_id_map missing required BOS marker '^'".to_string());
        }
        if !self.phoneme_id_map.contains_key("_") {
            return Err("phoneme_id_map missing required PAD marker '_'".to_string());
        }
        if !self.phoneme_id_map.contains_key("$") {
            return Err("phoneme_id_map missing required EOS marker '$'".to_string());
        }

        // 5. Each ID list must be non-empty
        for (key, ids) in &self.phoneme_id_map {
            if ids.is_empty() {
                return Err(format!("phoneme_id_map[\"{key}\"] has empty ID list"));
            }
        }

        // 6. sample_rate range check
        if self.audio.sample_rate < 8000 || self.audio.sample_rate > 48000 {
            return Err(format!(
                "audio.sample_rate={} out of range [8000, 48000]",
                self.audio.sample_rate
            ));
        }

        // 7-8. Multilingual/Bilingual: a language_id_map that is there must
        // match num_languages. An empty one is valid: the phonemizer falls
        // back to `phonemizer_languages()` and the graph's lid gets 0
        // (onnx-io-signature.toml [runtime_feed] config_gates_load = false).
        if matches!(
            self.phoneme_type,
            PhonemeType::Multilingual | PhonemeType::Bilingual
        ) && !self.language_id_map.is_empty()
            && self.num_languages > 1
            && self.language_id_map.len() != self.num_languages
        {
            return Err(format!(
                "num_languages={} but language_id_map has {} entries",
                self.num_languages,
                self.language_id_map.len()
            ));
        }

        // 9. speaker_id_map warning (non-blocking)
        if self.num_speakers > 1 && self.speaker_id_map.is_empty() {
            eprintln!(
                "warning: num_speakers={} but speaker_id_map is empty",
                self.num_speakers
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deserialize_minimal_config() {
        let json = r#"{"phoneme_id_map": {"a": [1]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.sample_rate, 22050);
        // hop_size defaults to 256 when missing — keeps older configs working.
        assert_eq!(config.audio.hop_size, 256);
        assert_eq!(config.num_speakers, 1);
        assert_eq!(config.num_languages, 1);
        assert!(!config.is_multilingual());
        assert!(!config.needs_lid());
    }

    #[test]
    fn test_deserialize_audio_hop_size() {
        // Explicit hop_size is honoured.
        let json =
            r#"{"phoneme_id_map": {"a": [1]}, "audio": {"sample_rate": 22050, "hop_size": 512}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.hop_size, 512);
    }

    #[test]
    fn test_deserialize_audio_default_hop_size_when_audio_missing() {
        // No audio section at all → both defaults apply.
        let json = r#"{"phoneme_id_map": {"a": [1]}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.audio.sample_rate, 22050);
        assert_eq!(config.audio.hop_size, 256);
    }

    #[test]
    fn test_audio_config_default() {
        // Ensure Default impl matches serde defaults.
        let audio = AudioConfig::default();
        assert_eq!(audio.sample_rate, 22050);
        assert_eq!(audio.hop_size, 256);
    }

    #[test]
    fn test_deserialize_multilingual_config() {
        let json = r#"{
            "num_speakers": 571,
            "num_languages": 6,
            "phoneme_type": "multilingual",
            "phoneme_id_map": {"^": [1], "_": [0]},
            "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.is_multilingual());
        assert!(config.needs_sid());
        assert!(config.needs_lid());
        assert_eq!(config.language_id_map.len(), 6);
    }

    #[test]
    fn test_phoneme_type_deserialization() {
        let json = r#"{"phoneme_type": "openjtalk"}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.phoneme_type, PhonemeType::OpenJTalk);
    }

    #[test]
    fn test_validate_minimal_valid() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": [15]},
            "audio": {"sample_rate": 22050}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_validate_empty_phoneme_id_map() {
        let json = r#"{"phoneme_id_map": {}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("empty"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_bos() {
        let json = r#"{"phoneme_id_map": {"_": [0], "$": [2]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("BOS"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_pad() {
        let json = r#"{"phoneme_id_map": {"^": [1], "$": [2]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("PAD"), "Error: {err}");
    }

    #[test]
    fn test_validate_missing_eos() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0]}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("EOS"), "Error: {err}");
    }

    #[test]
    fn test_validate_empty_id_list() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": []}, "audio": {"sample_rate": 22050}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("empty ID list"), "Error: {err}");
    }

    #[test]
    fn test_validate_sample_rate_zero() {
        let json =
            r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}, "audio": {"sample_rate": 0}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("out of range"), "Error: {err}");
    }

    #[test]
    fn test_validate_sample_rate_too_high() {
        let json = r#"{"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}, "audio": {"sample_rate": 100000}}"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("out of range"), "Error: {err}");
    }

    /// A multilingual / bilingual config without language_id_map is valid
    /// (`docs/spec/onnx-io-signature.toml` [runtime_feed]
    /// config_gates_load = false, case lid-without-language-map): the
    /// phonemizer falls back to the Python runtime's languages and the
    /// graph's lid gets 0. A map that is there must still match
    /// num_languages.
    #[test]
    fn test_validate_multilingual_empty_lang_map() {
        for (phoneme_type, expected) in [
            ("multilingual", vec!["en", "es", "fr", "ja", "pt", "zh"]),
            ("bilingual", vec!["en", "ja"]),
        ] {
            let json = format!(
                r#"{{
                "phoneme_id_map": {{"^": [1], "_": [0], "$": [2]}},
                "audio": {{"sample_rate": 22050}},
                "phoneme_type": "{phoneme_type}",
                "num_languages": 6,
                "language_id_map": {{}}
            }}"#
            );
            let config: VoiceConfig = serde_json::from_str(&json).unwrap();
            assert!(
                config.validate().is_ok(),
                "{phoneme_type}: {:?}",
                config.validate()
            );
            assert_eq!(config.phonemizer_languages(), expected, "{phoneme_type}");
        }
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
            "audio": {"sample_rate": 22050},
            "phoneme_type": "multilingual",
            "num_languages": 6,
            "language_id_map": {"ja": 0, "en": 1}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        let err = config.validate().unwrap_err();
        assert!(err.contains("num_languages=6"), "Error: {err}");
        assert_eq!(config.phonemizer_languages(), ["en", "ja"]);
    }

    #[test]
    fn test_validate_multilingual_valid() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2], "a": [15]},
            "audio": {"sample_rate": 22050},
            "phoneme_type": "multilingual",
            "num_languages": 6,
            "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_validate_single_lang_empty_lang_map_ok() {
        let json = r#"{
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
            "audio": {"sample_rate": 22050},
            "num_languages": 1,
            "language_id_map": {}
        }"#;
        let config: VoiceConfig = serde_json::from_str(json).unwrap();
        assert!(config.validate().is_ok());
    }

    // Language codes (Issue #1399 / #1019, docs/spec/pt-dialect-contract.toml
    // [language_codes]).

    fn six_language_config() -> VoiceConfig {
        serde_json::from_str(
            r#"{
                "num_languages": 6,
                "phoneme_type": "multilingual",
                "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn test_resolve_language_id_takes_pt_for_the_five_portuguese_codes() {
        let config = six_language_config();
        for code in ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"] {
            assert_eq!(config.resolve_language_id(code).unwrap(), Some(5), "{code}");
        }
        assert_eq!(config.resolve_language_id("ja").unwrap(), Some(0));
        assert_eq!(config.resolve_language_id("fr").unwrap(), Some(4));
    }

    #[test]
    fn test_resolve_language_id_rejects_a_code_outside_the_map() {
        let config = six_language_config();
        // ko / sv have phonemizers but this model has no ID for them; the
        // Portuguese spellings outside the contract are not Portuguese.
        // A combined code (`ja-en`, `ja-pt-PT`) is not a key of the map, so it
        // is rejected like any other unmapped code (Issue #1399 rule 9).
        for code in [
            "ko", "sv", "PT-pt", "pt_PT", "PT", "xx", "ja-en", "ja-pt-PT",
        ] {
            match config.resolve_language_id(code) {
                Err(PiperError::UnsupportedLanguage { code: message }) => {
                    assert!(message.contains(&format!("'{code}'")), "{message}");
                    assert!(
                        message.contains("available: en, es, fr, ja, pt, zh"),
                        "{message}"
                    );
                }
                other => panic!("{code}: expected UnsupportedLanguage, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_resolve_language_id_without_a_map_gives_no_id() {
        let config: VoiceConfig = serde_json::from_str(r#"{"phoneme_type": "openjtalk"}"#).unwrap();
        for code in ["ja", "pt-PT", "xx"] {
            assert_eq!(config.resolve_language_id(code).unwrap(), None, "{code}");
        }
    }

    /// `[language_resolution]` for a numeric id: [0, N) with a map (N is
    /// num_languages, or the map's size without it), dropped without a map
    /// and num_languages <= 1, [0, num_languages) without a map otherwise.
    #[test]
    fn check_language_id_follows_the_language_map() {
        let load = |json: &str| VoiceConfig::from_json_str(json).unwrap();
        let mapped = load(r#"{"num_languages": 2, "language_id_map": {"ja": 0, "en": 1}}"#);
        let map_only = load(r#"{"language_id_map": {"ja": 0, "en": 1}}"#);
        for config in [&mapped, &map_only] {
            assert_eq!(
                config.check_language_id(1).unwrap(),
                CallerLanguageId::Pass(1)
            );
            for id in [2, 4, -1] {
                let Err(PiperError::InvalidArgument { reason }) = config.check_language_id(id)
                else {
                    panic!("{id} must be refused");
                };
                assert!(
                    reason.starts_with("piper-plus: language_id: out-of-range (")
                        && reason.contains("ja=0, en=1"),
                    "{reason}"
                );
            }
        }
        let single = load("{}");
        assert_eq!(
            single.check_language_id(1).unwrap(),
            CallerLanguageId::NoMap
        );
        let many = load(r#"{"num_languages": 3}"#);
        assert_eq!(
            many.check_language_id(2).unwrap(),
            CallerLanguageId::Pass(2)
        );
        for id in [3, 5, -1] {
            let Err(PiperError::InvalidArgument { reason }) = many.check_language_id(id) else {
                panic!("{id} must be refused without a map too");
            };
            assert!(
                reason.starts_with("piper-plus: language_id: out-of-range (")
                    && reason.contains("[0, 3)"),
                "{reason}"
            );
        }
    }
}
